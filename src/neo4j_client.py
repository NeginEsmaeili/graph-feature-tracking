"""Neo4j access for all three GFT stages, Experiment 1 and the sampling OSSE.

One connection class (Neo4jClient) shared by Stage 1, 2 and 3, Experiment 1
and the OSSE. Connecting, closing and index creation are common to every stage;
the other methods are the queries each part needs. Every Cypher query is
unchanged from the code this replaces (ClusterNeo4jWriter in Stage 1, Neo4j in
Stage 2, the separate database functions in Stage 3, the Experiment 1 notebook
cells, and Neo4jReader in the OSSE notebook), except read_lineage_sizes (new)
and read_graph_counts (the notebook's one query with CALL subqueries, which
Neo4j 5 reports as deprecated, split into two plain queries; same results).
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
from neo4j import GraphDatabase

# How the Time property is stored on ClusterRaw nodes (text, minute resolution).
TIME_FMT = "%Y-%m-%d %H:%M"

# Lookup index name for each indexed ClusterRaw property.
INDEX_NAMES = {
    "Time": "clusterraw_time",
    "app_id": "clusterraw_app_id",
    "Root_ID": "clusterraw_root",
}


def parse_time(t: str | pd.Series) -> pd.Timestamp | pd.Series:
    """Times stored as text (TIME_FMT) to UTC pandas times; unreadable values become NaT."""
    return pd.to_datetime(t, format=TIME_FMT, errors="coerce", utc=True)


class Neo4jClient:
    """Connection to one Neo4j database (`database`) and the queries GFT needs; close() when done."""

    def __init__(self, uri: str, user: str, password: str, database: str) -> None:
        """Opens a driver for the Neo4j server at uri; every query runs on `database`."""
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self.database = database

    def close(self) -> None:
        """Closes the connection."""
        self.driver.close()

    def create_indexes(self, *properties: str) -> None:
        """Make sure a lookup index exists on each given ClusterRaw property.

        Each stage passes only the properties its own queries look nodes up by.
        IF NOT EXISTS makes re-creating an existing index a no-op. Indexes
        change speed only, never results.
        """
        with self.driver.session(database=self.database) as s:
            for prop in properties:
                s.run(f"CREATE INDEX {INDEX_NAMES[prop]} IF NOT EXISTS FOR (c:ClusterRaw) ON (c.{prop})")
            s.run("CALL db.awaitIndexes()")
        print(f"✓ Indexes ready: {', '.join(properties)}")

    # ============================================================
    # STAGE 1 — object identification
    # ============================================================
    def save_clusters(self, cluster_list: list[dict], *, batch_size: int) -> None:
        """
        cluster_list: list of dicts. Each dict must have flat 'cells' as a list of ints.

        Writes Stage 1 storm dicts (stage1.process_frame) as ClusterRaw nodes, batch_size
        per query; a node is matched on Time + Cluster_ID and keeps an existing app_id.
        """
        if not cluster_list:
            return
        query = """
        UNWIND $rows AS row
        MERGE (c:ClusterRaw {Time: row.time, Cluster_ID: row.cluster_id})
        SET c.app_id = coalesce(c.app_id, row.app_id),
            c.centroid_x = row.centroid_x,
            c.centroid_y = row.centroid_y,
            c.bbox_geometry = row.bbox_geometry,
            c.number_of_cells = row.number_of_cells,
            c.Average_Precipitation = row.Average_Precipitation,
            c.Max_Precipitation = row.Max_Precipitation,
            c.Total_Weighted_Precipitation = row.Total_Weighted_Precipitation,
            c.area = row.area,
            c.cells = row.cells,
            c.crosses_antimeridian = row.crosses_antimeridian
        """

        with self.driver.session(database=self.database) as session:
            # write in batches
            for i in range(0, len(cluster_list), batch_size):
                batch = cluster_list[i:i+batch_size]
                session.run(query, rows=batch)

    def clear_stage1_nodes(self) -> None:
        """Deletes every ClusterRaw node, with its edges."""
        query = "MATCH (c:ClusterRaw) DETACH DELETE c"
        with self.driver.session(database=self.database) as session:
            session.run(query)
        print("✓ Cleared existing ClusterRaw nodes from database.")

    # ============================================================
    # STAGE 2 — temporal association
    # ============================================================
    def clear_stage2_outputs(self) -> None:
        """
        Clears old Stage 2 edges and stale Stage 3 labels.
        This is useful because if edges are rebuilt, old lineage labels
        are no longer guaranteed to match the new graph.
        """
        q_edges = "MATCH ()-[r:EVOLVES_TO]->() DELETE r"

        q_labels = """
        MATCH (c:ClusterRaw)
        REMOVE c.Global_ID,
               c.Root_ID
        """

        with self.driver.session(database=self.database) as s:
            s.run(q_edges)
            s.run(q_labels)

        print("✓ Cleared existing EVOLVES_TO relationships.")
        print("✓ Removed stale Global_ID and Root_ID node properties.")

    def fetch(self, time_str: str) -> list[dict]:
        """The storms at one time step (Stage 2 input), ordered by Cluster_ID: dicts with id
        (Cluster_ID), app_id, time (UTC), cx / cy (centroid, degrees) and cells (flat grid
        indices). Raises if a node has no app_id."""
        q = """
        MATCH (c:ClusterRaw {Time:$t})
        RETURN c.Cluster_ID AS id,
               c.app_id AS app_id,
               c.Time AS time,
               c.centroid_x AS cx,
               c.centroid_y AS cy,
               c.cells AS cells
        ORDER BY c.Cluster_ID
        """

        with self.driver.session(database=self.database) as s:
            rows = s.run(q, t=time_str).data()

        if not rows:
            return []

        t = parse_time(time_str)

        out = []
        for r in rows:
            if r.get("app_id") is None:
                raise RuntimeError(
                    f"Node at Time={time_str}, Cluster_ID={r.get('id')} has missing app_id. "
                    "Run the updated Stage 1 before Stage 2."
                )

            cells = r.get("cells") or []

            out.append({
                "id": int(r["id"]),
                "app_id": str(r["app_id"]),
                "time": t,
                "cx": float(r["cx"]) if r["cx"] is not None else np.nan,
                "cy": float(r["cy"]) if r["cy"] is not None else np.nan,
                "cells": cells,
            })

        return out

    def write_edges(self, edges: list[dict]) -> None:
        """Writes edge records (stage2.make_edge_record) as EVOLVES_TO relationships between
        the parent and child nodes, matched by app_id; writing an edge again updates it."""
        if not edges:
            return

        q = """
        UNWIND $E AS e
        MATCH (p:ClusterRaw {app_id:e.p_appid})
        MATCH (c:ClusterRaw {app_id:e.c_appid})
        MERGE (p)-[r:EVOLVES_TO]->(c)
        SET r.type = e.type,
            r.iou = e.iou,
            r.overlap = e.overlap,
            r.delta_area = e.da,
            r.velocity_kph = e.v,
            r.parent_cluster_id = e.p_id,
            r.child_cluster_id = e.c_id,
            r.parent_time = e.p_t,
            r.child_time = e.c_t
        """

        with self.driver.session(database=self.database) as s:
            s.run(q, E=edges)

    # ============================================================
    # STAGE 3 — lineage assignment  (2 reads + batched writes — no per-node queries)
    # ============================================================
    def read_graph(self) -> dict:
        """The whole graph for Stage 3, in memory: time, cx, cy and cluster_id by app_id;
        parents (child -> [(parent app_id, edge type)]); children (parent -> [child app_id]);
        order (app_ids by time, then Cluster_ID, then app_id); n_nodes; n_edges."""
        node_q = """
        MATCH (c:ClusterRaw)
        RETURN c.app_id AS app_id, c.Time AS time, c.Cluster_ID AS cluster_id,
               c.centroid_x AS cx, c.centroid_y AS cy
        """
        edge_q = """
        MATCH (p:ClusterRaw)-[r:EVOLVES_TO]->(c:ClusterRaw)
        RETURN p.app_id AS p, c.app_id AS c, r.type AS type
        """
        with self.driver.session(database=self.database) as s:
            node_rows = s.run(node_q).data()
            edge_rows = s.run(edge_q).data()

        time_, cx, cy, cluster_id = {}, {}, {}, {}
        for r in node_rows:
            aid = r["app_id"]
            time_[aid] = parse_time(r["time"])
            cx[aid] = float(r["cx"]) if r["cx"] is not None else None
            cy[aid] = float(r["cy"]) if r["cy"] is not None else None
            cluster_id[aid] = int(r["cluster_id"]) if r["cluster_id"] is not None else 0

        parents  = defaultdict(list)   # child  -> [(parent_app_id, edge_type), ...]
        children = defaultdict(list)   # parent -> [child_app_id, ...]
        for r in edge_rows:
            p, c, t = r["p"], r["c"], (r["type"] or "")
            parents[c].append((p, t))
            children[p].append(c)

        # time order => every parent (earlier time) is assigned before its child
        order = sorted(time_.keys(), key=lambda a: (time_[a], cluster_id[a], a))

        return {"time": time_, "cx": cx, "cy": cy, "cluster_id": cluster_id,
                "parents": parents, "children": children, "order": order,
                "n_nodes": len(time_), "n_edges": len(edge_rows)}

    def clear_stage3(self) -> None:
        """Removes the Stage 3 properties (Global_ID, Root_ID and both ages) from every node; edges are kept."""
        with self.driver.session(database=self.database) as s:
            s.run("MATCH (n:ClusterRaw) REMOVE n.Global_ID, n.Root_ID, "
                  "n.absolute_age_min, n.relative_age")

    def write_labels(self, gid: dict[str, str] | None, rid: dict[str, str], *, batch_size: int) -> None:
        """Writes Global_ID and Root_ID onto the nodes (dicts by app_id), batch_size per query.
        gid=None: writes only Root_ID (Stage 3 with write_global_id=False)."""
        if gid is None:
            rows = [{"nid": a, "rid": rid[a]} for a in rid]
            q = """
            UNWIND $rows AS r
            MATCH (n:ClusterRaw {app_id:r.nid})
            SET n.Root_ID = r.rid
            """
        else:
            rows = [{"nid": a, "gid": gid[a], "rid": rid[a]} for a in gid]
            q = """
        UNWIND $rows AS r
        MATCH (n:ClusterRaw {app_id:r.nid})
        SET n.Global_ID = r.gid, n.Root_ID = r.rid
        """
        with self.driver.session(database=self.database) as s:
            for i in range(0, len(rows), batch_size):
                s.run(q, rows=rows[i:i + batch_size])

    def write_ages(self, age_results: list[tuple[str, float, float]], *, batch_size: int) -> None:
        """Writes absolute_age_min and relative_age onto the nodes, from (app_id, absolute age,
        relative age) tuples (stage3.compute_ages_for_chunk), batch_size per query."""
        # Age describes an object instance's own place in its lineage, not a
        # transition between two instances, so it is written directly onto the
        # ClusterRaw node -- not the incoming EVOLVES_TO edge. This way every node,
        # including the first node of a lineage (no incoming edge), gets an age (0).
        rows = [{"nid": a, "abs_age": ab, "rel_age": rl} for (a, ab, rl) in age_results]
        q = """
        UNWIND $rows AS r
        MATCH (n:ClusterRaw {app_id:r.nid})
        SET n.absolute_age_min = r.abs_age, n.relative_age = r.rel_age
        """
        with self.driver.session(database=self.database) as s:
            for i in range(0, len(rows), batch_size):
                s.run(q, rows=rows[i:i + batch_size])

    def stage3_summary(self) -> tuple[int, list[dict], int]:
        """Counts for the end-of-Stage-3 check: (nodes with Root_ID, edge-type counts, nodes with an age)."""
        with self.driver.session(database=self.database) as s:
            labeled = s.run(
                "MATCH (n:ClusterRaw) WHERE n.Root_ID IS NOT NULL RETURN count(n) AS c"
            ).single()["c"]
            edge_types = s.run(
                "MATCH ()-[r:EVOLVES_TO]->() RETURN r.type AS t, count(*) AS c ORDER BY c DESC"
            ).data()
            aged = s.run(
                "MATCH (n:ClusterRaw) WHERE n.absolute_age_min IS NOT NULL "
                "RETURN count(n) AS c"
            ).single()["c"]
        return labeled, edge_types, aged

    # ============================================================
    # EXPERIMENT 1 — graph summary and storage (read only)
    # ============================================================
    def read_graph_counts(self) -> dict:
        """Node and edge counts, number of distinct time steps, and first/last node time."""
        with self.driver.session(database=self.database) as s:
            nodes = s.run(
                "MATCH (n:ClusterRaw) "
                "RETURN count(n) AS node_count, count(DISTINCT n.Time) AS unique_time_steps, "
                "min(n.Time) AS time_min, max(n.Time) AS time_max"
            ).single().data()
            edges = s.run("MATCH ()-[r:EVOLVES_TO]->() RETURN count(r) AS edge_count").single().data()
        return {**nodes, **edges}

    def read_lineage_sizes(self) -> pd.Series:
        """Number of nodes in each lineage (Root_ID), as a pandas Series indexed by Root_ID."""
        with self.driver.session(database=self.database) as s:
            rows = s.run(
                "MATCH (n:ClusterRaw) WHERE n.Root_ID IS NOT NULL "
                "RETURN n.Root_ID AS root, count(n) AS size"
            ).data()
        return pd.DataFrame(rows, columns=["root", "size"]).set_index("root")["size"]

    def read_all_properties(self) -> tuple[list[dict], list[dict]]:
        """properties() of every ClusterRaw node and of every EVOLVES_TO edge (two lists of dicts)."""
        with self.driver.session(database=self.database) as s:
            nodes = s.run("MATCH (n:ClusterRaw) RETURN properties(n) AS props").data()
            edges = s.run("MATCH ()-[r:EVOLVES_TO]->() RETURN properties(r) AS props").data()
        return [row["props"] for row in nodes], [row["props"] for row in edges]

    # ============================================================
    # OSSE — storm export for the sampling OSSE (read only)
    # ============================================================
    def read_region_nodes(self, *, start_time: str, end_time: str, lon_min: float, lon_max: float,
                          lat_min: float, lat_max: float) -> pd.DataFrame:
        """ClusterRaw nodes with centroid inside the box and Time from start_time to end_time
        (inclusive), with their lineage IDs and ages, ordered by Time then Cluster_ID."""
        # Age is read directly from the ClusterRaw node: it is a lineage-derived property of
        # the object instance itself, not of the incoming EVOLVES_TO edge (was: OPTIONAL MATCH
        # ()-[r:EVOLVES_TO]->(n) ... coalesce(max(r.relative_age), 0.0) / coalesce(max(r.absolute_age_min), 0.0)).
        query = """
        MATCH (n:ClusterRaw)
        WHERE n.Time >= $start_time
          AND n.Time <= $end_time
          AND n.centroid_x >= $lon_min
          AND n.centroid_x <= $lon_max
          AND n.centroid_y >= $lat_min
          AND n.centroid_y <= $lat_max
        RETURN n.app_id AS app_id,
               n.Time AS time,
               n.Cluster_ID AS cluster_id,
               n.centroid_x AS lon,
               n.centroid_y AS lat,
               n.Root_ID AS Root_ID,
               n.Global_ID AS Global_ID,
               n.number_of_cells AS number_of_cells,
               n.area AS area,
               n.Average_Precipitation AS Average_Precipitation,
               n.Max_Precipitation AS Max_Precipitation,
               n.Total_Weighted_Precipitation AS Total_Weighted_Precipitation,
               coalesce(n.relative_age, 0.0) AS relative_age,
               coalesce(n.absolute_age_min, 0.0) AS absolute_age_min
        ORDER BY n.Time, n.Cluster_ID
        """

        params = {
            "start_time": start_time,
            "end_time": end_time,
            "lon_min": lon_min,
            "lon_max": lon_max,
            "lat_min": lat_min,
            "lat_max": lat_max,
        }

        with self.driver.session(database=self.database) as session:
            rows = session.run(query, **params).data()

        return pd.DataFrame(rows)

    def count_region_edges(self, *, start_time: str, end_time: str, lon_min: float, lon_max: float,
                           lat_min: float, lat_max: float) -> int:
        """Number of EVOLVES_TO edges whose parent AND child are both region nodes
        (same box and time window as read_region_nodes)."""
        inside = (
            "{v}.Time >= $start_time AND {v}.Time <= $end_time "
            "AND {v}.centroid_x >= $lon_min AND {v}.centroid_x <= $lon_max "
            "AND {v}.centroid_y >= $lat_min AND {v}.centroid_y <= $lat_max"
        )
        query = f"""
        MATCH (p:ClusterRaw)-[r:EVOLVES_TO]->(c:ClusterRaw)
        WHERE {inside.format(v="p")}
          AND {inside.format(v="c")}
        RETURN count(r) AS n
        """

        with self.driver.session(database=self.database) as session:
            return session.run(
                query,
                start_time=start_time, end_time=end_time,
                lon_min=lon_min, lon_max=lon_max, lat_min=lat_min, lat_max=lat_max,
            ).single()["n"]
