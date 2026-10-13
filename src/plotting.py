"""Lineage plot for one Root_ID (the paper-figure version): every object
instance in the lineage, laid out by time step, with edges colored by
transition type. Unchanged and Varied in Size share one "Persistence" color.
"""
from __future__ import annotations

import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt 
import matplotlib.patches as mpatches
from neo4j import GraphDatabase
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from neo4j.graph import Node


def set_figure_style() -> None:
    """High-quality display and export settings (call once before plotting)."""
    plt.rcParams["figure.dpi"] = 200
    plt.rcParams["savefig.dpi"] = 600
    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    plt.rcParams["text.antialiased"] = True
    plt.rcParams["lines.antialiased"] = True
    plt.rcParams["patch.antialiased"] = True

    try:
        from matplotlib_inline.backend_inline import set_matplotlib_formats
        set_matplotlib_formats("retina")
    except Exception:
        pass


def get_display_type(edge_type: str) -> str:
    """Group Unchanged and Varied in Size under one label: Persistence."""
    if edge_type in ["Unchanged", "Varied in Size"]:
        return "Persistence"
    return edge_type


# Global_IDs longer than this are drawn shortened in the lineage figure (and listed in full
# in a table below it); a name of hundreds of characters cannot be drawn in a node.
MAX_LABEL_CHARS = 20


def short_label(name: str, max_chars: int | None = MAX_LABEL_CHARS) -> str:
    """name for drawing: unchanged if at most max_chars long (or max_chars is None), else its
    start and end joined by "…", max_chars characters in total."""
    if max_chars is None or len(name) <= max_chars:
        return name
    head = (max_chars - 1) // 2
    tail = max_chars - 1 - head
    return f"{name[:head]}…{name[len(name) - tail:]}"


class LineagePlotterEnhanced:
    """Draws the lineage of one Root_ID from the graph in Neo4j (paper Figure 2); close() when done."""

    def __init__(self, uri: str, user: str, password: str, database: str | None = None) -> None:
        """Opens a connection to `database` (None: the server's default database)."""
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self.database = database

    def close(self) -> None:
        """Closes the connection."""
        self.driver.close()

    def _node_key(self, node: Node) -> str | None:
        """The node's app_id."""
        return node.get("app_id")

    def _node_props(self, node: Node) -> dict:
        """The node properties the figure uses: Global_ID, Root_ID, app_id, centroid and Time ("YYYY-MM-DD HH:MM")."""
        time_str = pd.to_datetime(node["Time"]).strftime("%Y-%m-%d %H:%M")
        return {
            "Global_ID": node.get("Global_ID"),
            "Root_ID": node.get("Root_ID"),
            "app_id": node.get("app_id"),
            "centroid_x": node.get("centroid_x"),
            "centroid_y": node.get("centroid_y"),
            "Time": time_str,
        }

    def fetch_lineage_data(self, root_id: str | int) -> tuple[dict[str, dict], list[tuple[str, str, dict]]]:
        """The storms of one lineage (Root_ID = root_id) and its edges, plus the edges from other
        lineages that merge into it (Merged / Split+Merged) with their parent storms. Returns
        (node_map: app_id -> properties, edge_list: (parent, child, {type, velocity,
        absolute_age_min of the child, iou, overlap}))."""
        node_query = """
        MATCH (n:ClusterRaw)
        WHERE n.Root_ID = $rid
        RETURN n
        ORDER BY n.Time, n.Global_ID
        """

        edge_query = """
        MATCH (p:ClusterRaw)-[r:EVOLVES_TO]->(c:ClusterRaw)
        WHERE c.Root_ID = $rid
          AND (
                p.Root_ID = $rid
                OR r.type IN ["Merged", "Split+Merged"]
              )
        RETURN p, r, c
        ORDER BY p.Time, c.Time, p.Global_ID, c.Global_ID
        """

        with self.driver.session(database=self.database) as session:
            node_records = list(session.run(node_query, rid=str(root_id)))
            edge_records = list(session.run(edge_query, rid=str(root_id)))

        node_map = {}
        edge_list = []

        for rec in node_records:
            n = rec["n"]
            key = self._node_key(n)
            if key is not None:
                node_map[key] = self._node_props(n)

        for rec in edge_records:
            p = rec["p"]
            c = rec["c"]
            r = rec["r"]

            k1 = self._node_key(p)
            k2 = self._node_key(c)

            if k1 is None or k2 is None:
                continue

            node_map.setdefault(k1, self._node_props(p))
            node_map.setdefault(k2, self._node_props(c))

            rel_props = {
                "type": r.get("type"),
                "velocity": None,
                "absolute_age_min": None,
                "iou": r.get("iou"),
                "overlap": r.get("overlap"),
            }

            if r.get("velocity_kph") is not None:
                rel_props["velocity"] = float(r.get("velocity_kph"))

            # Age is stored on the node now (not the edge): label each edge with
            # the age of the node it points to, same as before.
            if c.get("absolute_age_min") is not None:
                rel_props["absolute_age_min"] = float(c.get("absolute_age_min"))

            edge_list.append((k1, k2, rel_props))

        print(f"Fetched {len(node_map)} nodes and {len(edge_list)} edges for root {root_id}")

        # No saved names (a database built before Stage 3 wrote Global_IDs): rebuild them
        missing = [k for k, v in node_map.items() if v["Global_ID"] is None]
        if missing:
            names = self.compute_global_ids(missing)
            for k in missing:
                node_map[k]["Global_ID"] = names[k]
            print(f"Global_ID not saved: rebuilt from the graph for {len(missing)} storms")
        return node_map, edge_list

    def full_names(self, root_id: str | int) -> pd.DataFrame:
        """Every storm of lineage root_id, in time order, with its saved Global_ID (shortened when
        longer than GLOBAL_ID_MAX_LENGTH) and its full name rebuilt from the graph
        (compute_global_ids). Columns: app_id, Time, Global_ID, full_name, full_length."""
        query = """
        MATCH (n:ClusterRaw) WHERE n.Root_ID = $rid
        RETURN n.app_id AS app_id, n.Time AS Time, n.Global_ID AS Global_ID
        ORDER BY n.Time, n.app_id
        """
        with self.driver.session(database=self.database) as session:
            rows = session.run(query, rid=str(root_id)).data()
        columns = ["app_id", "Time", "Global_ID", "full_name", "full_length"]
        if not rows:
            return pd.DataFrame(columns=columns)
        names = self.compute_global_ids([r["app_id"] for r in rows])
        df = pd.DataFrame(rows)
        df["full_name"] = df["app_id"].map(names)
        df["full_length"] = df["full_name"].str.len()
        return df[columns]

    def compute_global_ids(self, app_ids: list[str]) -> dict[str, str]:
        """Full Global_IDs (no length limit) of the given storms, rebuilt from the graph. Walks
        back from the storms through their parents to the lineage starts, collects the edges
        (with types), the children of every storm reached (split suffixes need all siblings'
        positions) and the stored Root_IDs, then applies Stage 3's own rule (assign_lineage,
        starts labelled by their Root_ID, max_name_length=None). Gives the names Stage 3 would
        save without a length limit. For a family that splits and re-merges very often the
        full names can be extremely long."""
        from src.neo4j_client import parse_time
        from src.stage3 import assign_lineage

        node_q = """
        MATCH (c:ClusterRaw) WHERE c.app_id IN $ids
        OPTIONAL MATCH (p:ClusterRaw)-[r:EVOLVES_TO]->(c)
        RETURN c.app_id AS c, c.Time AS time, c.Cluster_ID AS cluster_id, c.centroid_x AS cx,
               c.centroid_y AS cy, c.Root_ID AS rid, p.app_id AS p, r.type AS type
        """
        children_q = """
        MATCH (p:ClusterRaw)-[:EVOLVES_TO]->(c:ClusterRaw) WHERE p.app_id IN $ids
        RETURN p.app_id AS p, c.app_id AS c, c.centroid_x AS cx, c.centroid_y AS cy
        """
        time_, cx, cy, cluster_id, root = {}, {}, {}, {}, {}
        parents, children = defaultdict(list), defaultdict(list)
        with self.driver.session(database=self.database) as session:
            frontier = set(app_ids)
            while frontier:                      # one query per step back in time
                found = set()
                for r in session.run(node_q, ids=sorted(frontier)).data():
                    c = r["c"]
                    if c not in time_:
                        time_[c] = parse_time(r["time"])
                        cx[c] = float(r["cx"]) if r["cx"] is not None else None
                        cy[c] = float(r["cy"]) if r["cy"] is not None else None
                        cluster_id[c] = int(r["cluster_id"]) if r["cluster_id"] is not None else 0
                        root[c] = r["rid"]
                    if r["p"] is not None:
                        parents[c].append((r["p"], r["type"] or ""))
                        found.add(r["p"])
                frontier = found - set(time_)
            for r in session.run(children_q, ids=sorted(time_)).data():
                children[r["p"]].append(r["c"])
                cx.setdefault(r["c"], float(r["cx"]) if r["cx"] is not None else None)
                cy.setdefault(r["c"], float(r["cy"]) if r["cy"] is not None else None)

        order = sorted(time_, key=lambda a: (time_[a], cluster_id[a], a))
        graph = {"time": time_, "cx": cx, "cy": cy, "cluster_id": cluster_id,
                 "parents": parents, "children": children, "order": order}
        gid, _, _ = assign_lineage(graph, root_labels=root, max_name_length=None)
        return {a: gid[a] for a in app_ids}

    def build_graph(self, node_map: dict[str, dict], edge_list: list[tuple[str, str, dict]]) -> nx.DiGraph:
        """The lineage as a networkx DiGraph: nodes by app_id, edges with the attributes in edge_list."""
        G = nx.DiGraph()

        for key, data in node_map.items():
            G.add_node(
                key,
                Time=data["Time"],
                Global_ID=data["Global_ID"],
                Root_ID=data["Root_ID"],
                app_id=data["app_id"],
            )

        for u, v, props in edge_list:
            G.add_edge(u, v, **props)

        return G

    def compute_layout(self, G: nx.DiGraph, x_gap: float = 3.2, sibling_gap: float = 0.9,
                       root_base_y: float = 0.0) -> tuple[dict[str, tuple[float, float]], list[pd.Timestamp]]:
        """Positions for the figure: one column per time step, x_gap apart. Storms that share the same
        parents are centred on their parents' height, sibling_gap apart, and shifted by sibling_gap
        until they do not overlap a spot already used in that column; storms without a parent are
        placed after them. Returns (position of each node, the sorted time steps)."""
        timestamps = {
            n: pd.to_datetime(G.nodes[n]["Time"])
            for n in G.nodes
        }

        unique_ts = sorted(set(timestamps.values()))
        x_map = {ts: i for i, ts in enumerate(unique_ts)}
        nodes_by_x = defaultdict(list)

        for n, ts in timestamps.items():
            nodes_by_x[x_map[ts]].append(n)

        pos = {}
        computed_y = {}
        next_free_y = defaultdict(lambda: root_base_y)
        # Spots already taken in each time column -- a merge/split+merge storm's
        # sibling group is keyed by its own parent set, computed independently of
        # every other sibling group, so two unrelated groups can land on the same
        # y by coincidence (e.g. a lone merge child landing where another
        # storm's single-parent sibling pair already placed one of its kids).
        occupied_y = defaultdict(set)

        for x in sorted(nodes_by_x.keys()):
            nodes = sorted(
                nodes_by_x[x],
                key=lambda n: (
                    str(G.nodes[n].get("Global_ID")),
                    str(G.nodes[n].get("app_id")),
                ),
            )

            parent_first = [
                n for n in nodes
                if len(list(G.predecessors(n))) > 0
            ]

            no_parent = [
                n for n in nodes
                if len(list(G.predecessors(n))) == 0
            ]

            sibling_groups = defaultdict(list)

            for n in parent_first:
                preds = tuple(sorted(G.predecessors(n)))
                sibling_groups[preds].append(n)

            for preds, kids in sibling_groups.items():
                kids_sorted = sorted(
                    kids,
                    key=lambda k: (
                        str(G.nodes[k].get("Global_ID")),
                        str(G.nodes[k].get("app_id")),
                    ),
                )

                parent_ys = [
                    computed_y.get(p, next_free_y[x])
                    for p in preds
                ]

                parent_mean = (
                    sum(parent_ys) / len(parent_ys)
                    if parent_ys
                    else next_free_y[x]
                )

                mid = (len(kids_sorted) - 1) / 2.0

                for idx, kid in enumerate(kids_sorted):
                    y = parent_mean + (idx - mid) * sibling_gap
                    while any(abs(y - taken) < sibling_gap * 0.5 for taken in occupied_y[x]):
                        y += sibling_gap
                    pos[kid] = (x * x_gap, y)
                    computed_y[kid] = y
                    occupied_y[x].add(y)
                    next_free_y[x] = max(next_free_y[x], y + sibling_gap)

            for n in no_parent:
                y = next_free_y[x]
                pos[n] = (x * x_gap, y)
                computed_y[n] = y
                occupied_y[x].add(y)
                next_free_y[x] = y + sibling_gap

        return pos, unique_ts

    def plot_lineage(
        self,
        root_id: str | int,
        show_velocity: bool = False,
        show_node_age: bool = False,
        show_edge_age: bool = True,
        figsize: tuple[float, float] = (22, 7),
        save_path_prefix: str | Path | None = None,
        max_label_length: int | None = MAX_LABEL_CHARS,
    ) -> None:
        """Figure 2: draws the lineage of root_id (fetch_lineage_data, build_graph, compute_layout) with
        edges coloured by transition type (Persistence = Unchanged + Varied in Size) and, if asked,
        velocity, node-age and edge-age labels. With save_path_prefix, also saves it as .svg, .eps,
        .pdf and .png (600 dpi). Global_IDs longer than max_label_length are drawn shortened
        (short_label) and listed in full in a table printed below the figure (also saved as
        <save_path_prefix>_full_names.csv); if no name is that long, nothing extra is printed.
        max_label_length=None draws every name in full."""
        node_map, edge_list = self.fetch_lineage_data(root_id)

        if not node_map:
            print("No lineage found for root:", root_id)
            return

        G = self.build_graph(node_map, edge_list)

        node_age = {}

        for u, v, data in G.edges(data=True):
            age = data.get("absolute_age_min")
            if age is not None:
                node_age[v] = age

        pos, unique_ts = self.compute_layout(
            G,
            x_gap=4.2,
            sibling_gap=1.35,
        )

        # Put 11AB below 11AC-11B-432.
        node_11ab = next(
            (n for n in G.nodes if str(G.nodes[n].get("Global_ID")) == "11AB"),
            None,
        )

        node_11ac_merged = next(
            (
                n for n in G.nodes
                if str(G.nodes[n].get("Global_ID")) == "11AC-11B-432"
            ),
            None,
        )

        if node_11ab is not None and node_11ac_merged is not None:
            x_ab, y_ab = pos[node_11ab]
            x_merged, y_merged = pos[node_11ac_merged]

            if y_ab > y_merged:
                pos[node_11ab] = (x_ab, y_merged)
                pos[node_11ac_merged] = (x_merged, y_ab)

        # Consolidated color map: Unchanged and Varied in Size share one
        # "Persistence" category and color.
        color_map = {
            "Split": "#F59E0B",
            "Merged": "#7C3AED",
            "Split+Merged": "#EF4444",
            "Persistence": "#0D9488",
        }

        edge_colors = [
            color_map.get(get_display_type(data.get("type")), "#64748B")
            for _, _, data in G.edges(data=True)
        ]

        max_age = max(node_age.values()) if node_age else 1.0

        node_sizes = []
        node_colors = []

        for n in G.nodes:
            age = node_age.get(n, 0.0)
            rel_age = age / max_age if max_age > 0 else 0.0

            node_sizes.append(1400 + 2200 * rel_age)
            node_colors.append(plt.cm.Blues(0.25 + 0.55 * rel_age))

        fig, ax = plt.subplots(figsize=figsize, dpi=300)
        fig.patch.set_facecolor("white")
        ax.set_facecolor("#FAFAFA")

        x_gap = 4.2
        x_positions = [i * x_gap for i in range(len(unique_ts))]

        for xp in x_positions:
            ax.axvline(x=xp, color="#E5E7EB", linewidth=1.4, zorder=0)

        nx.draw_networkx_edges(
            G,
            pos,
            edge_color=edge_colors,
            arrows=True,
            arrowstyle="-|>",
            arrowsize=28,
            width=3.4,
            alpha=1.0,
            connectionstyle="arc3,rad=0.03",
            ax=ax,
        )

        nx.draw_networkx_nodes(
            G,
            pos,
            node_color=node_colors,
            node_size=node_sizes,
            edgecolors="white",
            linewidths=3.0,
            alpha=1.0,
            ax=ax,
        )

        for n in G.nodes:
            x, y = pos[n]
            label = short_label(str(G.nodes[n].get("Global_ID")), max_label_length)

            if show_node_age:
                age = node_age.get(n)
                if age is not None:
                    label += f"\n{age:.0f} min"

            ax.text(
                x,
                y,
                label,
                fontsize=12,
                ha="center",
                va="center",
                color="#111827",
                bbox=dict(
                    boxstyle="round,pad=0.35",
                    facecolor="white",
                    edgecolor="#D1D5DB",
                    alpha=1.0,
                ),
                zorder=5,
            )

        for u, v, data in G.edges(data=True):
            texts = []

            if show_velocity and data.get("velocity") is not None:
                texts.append(f"{data.get('velocity'):.1f} km/h")

            if show_edge_age and data.get("absolute_age_min") is not None:
                texts.append(f"{data.get('absolute_age_min'):.0f} min")

            if texts:
                x1, y1 = pos[u]
                x2, y2 = pos[v]

                label_x = (x1 + x2) / 2
                label_y = (y1 + y2) / 2 + 0.24

                edge_age = data.get("absolute_age_min")
                node_labels = {
                    str(G.nodes[u].get("Global_ID")),
                    str(G.nodes[v].get("Global_ID")),
                }

                if edge_age is not None and round(edge_age) == 300:
                    if node_labels == {"11B-432", "11AC-11B-432"}:
                        label_x = x1 + 0.50 * (x2 - x1)
                        label_y = y1 + 0.50 * (y2 - y1) + 0.18

                    elif node_labels == {"11A", "11AA"}:
                        label_x = x1 + 0.48 * (x2 - x1)
                        label_y = y1 + 0.48 * (y2 - y1) - 0.05

                    elif node_labels & {"11AB", "11AC-11B-432", "11B-432"}:
                        label_y = (y1 + y2) / 2 - 0.08

                ax.text(
                    label_x,
                    label_y,
                    "\n".join(texts),
                    fontsize=11,
                    ha="center",
                    va="bottom",
                    color="#374151",
                    bbox=dict(
                        boxstyle="round,pad=0.25",
                        facecolor="white",
                        edgecolor="#E5E7EB",
                        alpha=1.0,
                    ),
                    zorder=6,
                )

        x_labels = [
            ts.strftime("%Y-%m-%d\n%H:%M")
            for ts in unique_ts
        ]

        ax.set_xticks(x_positions)
        ax.set_xticklabels(x_labels, fontsize=12, color="#374151")

        ax.tick_params(
            axis="x",
            which="both",
            bottom=True,
            labelbottom=True,
            length=0,
            pad=16,
        )

        ax.set_xlabel("Graph node time step (UTC)", fontsize=14, labelpad=22)
        ax.set_yticks([])

        for spine in ["top", "right", "left"]:
            ax.spines[spine].set_visible(False)

        ax.spines["bottom"].set_visible(True)
        ax.spines["bottom"].set_color("#D1D5DB")

        legend_items = [
            mpatches.Patch(color=color, label=edge_type)
            for edge_type, color in color_map.items()
        ]

        ax.legend(
            handles=legend_items,
            loc="center left",
            bbox_to_anchor=(1.01, 0.5),
            frameon=True,
            title="Transition type",
            fontsize=13,
            title_fontsize=14,
            borderpad=1.0,
            labelspacing=0.8,
            handlelength=1.8,
        )

        ax.set_title(
            f"Example Reconstructed Storm-Cluster Lineage for Root ID {root_id}",
            fontsize=22,
            fontweight="bold",
            pad=18,
        )

        ax.set_xlim(min(x_positions) - 1.0, max(x_positions) + 1.0)

        y_values = [p[1] for p in pos.values()]
        y_min, y_max = min(y_values), max(y_values)
        y_range = y_max - y_min
        y_pad = max(0.35, y_range * 0.12)

        ax.set_ylim(y_min - y_pad, y_max + y_pad)

        fig.subplots_adjust(
            left=0.04,
            right=0.83,
            bottom=0.22,
            top=0.86,
        )

        if save_path_prefix is not None:
            save_path_prefix = Path(save_path_prefix)
            save_path_prefix.parent.mkdir(parents=True, exist_ok=True)

            svg_path = save_path_prefix.with_suffix(".svg")
            eps_path = save_path_prefix.with_suffix(".eps")
            pdf_path = save_path_prefix.with_suffix(".pdf")
            png_path = save_path_prefix.with_suffix(".png")

            save_kwargs = {
                "bbox_inches": "tight",
                "pad_inches": 0.04,
                "facecolor": "white",
            }

            fig.savefig(svg_path, format="svg", **save_kwargs)
            fig.savefig(eps_path, format="eps", **save_kwargs)
            fig.savefig(pdf_path, format="pdf", **save_kwargs)
            fig.savefig(png_path, format="png", dpi=600, **save_kwargs)

            print(f"Saved SVG: {svg_path.name}")
            print(f"Saved EPS: {eps_path.name}")
            print(f"Saved PDF: {pdf_path.name}")
            print(f"Saved PNG: {png_path.name}")

        plt.show()

        # Names shortened in the figure: their full names as a table (none: nothing printed)
        long_names = {n: str(G.nodes[n].get("Global_ID")) for n in G.nodes
                      if short_label(str(G.nodes[n].get("Global_ID")), max_label_length)
                      != str(G.nodes[n].get("Global_ID"))}
        if long_names:
            cut = [n for n, name in long_names.items() if "...[" in name]   # saved shortened too
            full = self.compute_global_ids(cut) if cut else {}
            rows = sorted(((G.nodes[n].get("Time"), short_label(name, max_label_length), full.get(n, name))
                           for n, name in long_names.items()), key=lambda r: (r[0], r[2]))
            table = pd.DataFrame(rows, columns=["Time", "Label in figure", "Full Global_ID"])
            table["Characters"] = table["Full Global_ID"].str.len()
            print(f"\n{len(table)} Global_IDs in this figure are longer than {max_label_length} "
                  f"characters and are drawn shortened. Full names:")
            w = max(len("Label in figure"), int(table["Label in figure"].str.len().max()))
            print(f"{'Time':<16}  {'Label in figure':<{w}}  {'Characters':>10}  Full Global_ID")
            for t, label, full_name, n_chars in table.itertuples(index=False):
                print(f"{t:<16}  {label:<{w}}  {n_chars:>10,}  {full_name}")
            if save_path_prefix is not None:
                csv_path = Path(f"{save_path_prefix}_full_names.csv")
                table.to_csv(csv_path, index=False)
                print(f"Saved CSV: {csv_path.name}")
