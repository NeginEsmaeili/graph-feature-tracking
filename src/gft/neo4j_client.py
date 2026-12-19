"""Neo4j access: the queries of the Neo4j graph store (gft.graph.store.Neo4jStore) and of
Experiments 1 and 2.

One connection class (Neo4jClient). The pipeline's queries (save_nodes, fetch / fetch_many,
write_edges, read_graph, write_lineage, the clears) are those of the paper's pipeline, run
through Neo4jStore so the stages also work on the in-memory and Parquet stores; every write runs
in a managed transaction (retried on transient errors). The other methods are the
Neo4j-specific counts Experiment 1 reads. read_graph_counts splits the notebook's one query with
CALL subqueries (deprecated in Neo4j 5) into two plain queries (same results).
"""
from __future__ import annotations

import logging
from collections import defaultdict

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# How the Time property is stored on ClusterRaw nodes (text, minute resolution).
TIME_FMT = "%Y-%m-%d %H:%M"

# Lookup index name for each indexed ClusterRaw property.
INDEX_NAMES = {
    "Time": "clusterraw_time",
    "app_id": "clusterraw_app_id",
    "Root_ID": "clusterraw_root",
}
# app_id is unique in the graph: a uniqueness constraint (with its own index) rather than a
# plain index, so a second node with the same app_id is refused instead of written.
UNIQUE_PROPERTIES = {"app_id": "clusterraw_app_id_unique"}


def graph_database():
    """The neo4j driver's GraphDatabase, imported when first needed so that the rest of GFT
    (the in-memory and Parquet graph stores) works without the driver installed."""
    try:
        from neo4j import GraphDatabase  # pylint: disable=import-outside-toplevel
    except ImportError as err:
        raise ImportError("Neo4j access needs the neo4j driver: pip install -e \".[neo4j]\"") from err
    return GraphDatabase


def _run_write(tx, query: str, **params) -> None:
    """Runs one write query in a managed transaction (session.execute_write retries it on
    transient errors) and waits for it to finish."""
    tx.run(query, **params).consume()


def parse_time(t: str | pd.Series) -> pd.Timestamp | pd.Series:
    """Times stored as text (TIME_FMT) to UTC pandas times; unreadable values become NaT (a
    single missing time, None, gives None)."""
    return pd.to_datetime(t, format=TIME_FMT, errors="coerce", utc=True)


class Neo4jClient:
    """Connection to one Neo4j database (`database`) and the queries GFT needs; close() when done."""

    def __init__(self, uri: str, user: str, password: str, database: str) -> None:
        """Opens a driver for the Neo4j server at uri; every query runs on `database`. Neo4j's
        notices about unknown labels or properties are off: a new database has none yet, and the
        stages read it before writing (other notices, such as deprecations, stay on)."""
        self.driver = graph_database().driver(uri, auth=(user, password),
                                              notifications_disabled_classifications=["UNRECOGNIZED"])
        self.database = database

    def close(self) -> None:
        """Closes the connection."""
        self.driver.close()

    def create_indexes(self, *properties: str) -> None:
        """Make sure a lookup index exists on each given ClusterRaw property; app_id gets a
        uniqueness constraint (UNIQUE_PROPERTIES), which replaces an earlier plain index on it.

        Each stage passes only the properties its own queries look nodes up by.
        IF NOT EXISTS makes re-creating an existing index a no-op. Indexes
        change speed only, never results; the constraint refuses a duplicate app_id.
        """
        with self.driver.session(database=self.database) as s:
            for prop in properties:
                if prop in UNIQUE_PROPERTIES:
                    s.run(f"DROP INDEX {INDEX_NAMES[prop]} IF EXISTS").consume()
                    s.run(f"CREATE CONSTRAINT {UNIQUE_PROPERTIES[prop]} IF NOT EXISTS "
                          f"FOR (c:ClusterRaw) REQUIRE c.{prop} IS UNIQUE").consume()
                else:
                    s.run(f"CREATE INDEX {INDEX_NAMES[prop]} IF NOT EXISTS "
                          f"FOR (c:ClusterRaw) ON (c.{prop})").consume()
            s.run("CALL db.awaitIndexes()").consume()
        logger.info(f"✓ Indexes ready: {', '.join(properties)}")

    # ============================================================
    # STAGE 1 — object identification
    # ============================================================
    def save_nodes(self, nodes: list[dict], *, batch_size: int) -> None:
        """
        nodes: storm dicts (stage1.process_frame), one per node; each has flat 'cells' as a list of ints.

        Writes Stage 1 storm dicts (stage1.process_frame) as ClusterRaw nodes, batch_size
        per query; a node is matched on Time + Cluster_ID and keeps an existing app_id.
        """
        if not nodes:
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
            # write in batches, each in its own transaction
            for i in range(0, len(nodes), batch_size):
                session.execute_write(_run_write, query, rows=nodes[i:i + batch_size])

    @staticmethod
    def _window(var: str, start: str | None, end: str | None) -> str:
        """A WHERE condition on {var}.Time from $t_start to $t_end (only the bounds given)."""
        parts = ([f"{var}.Time >= $t_start"] if start is not None else []) + \
                ([f"{var}.Time <= $t_end"] if end is not None else [])
        return " AND ".join(parts)

    def clear_stage1_nodes(self, start: str | None = None, end: str | None = None) -> None:
        """Deletes every ClusterRaw node, with its edges; given start / end (text, TIME_FMT), only
        the nodes with Time from start to end."""
        where = self._window("c", start, end)
        query = "MATCH (c:ClusterRaw)" + (f" WHERE {where}" if where else "") + " DETACH DELETE c"
        with self.driver.session(database=self.database) as session:
            session.run(query, t_start=start, t_end=end).consume()
        logger.info("✓ Cleared existing ClusterRaw nodes" + (" in the window." if where else " from database."))

    # ============================================================
    # STAGE 2 — temporal association
    # ============================================================
    def clear_stage2_outputs(self, start: str | None = None, end: str | None = None) -> None:
        """
        Deletes the old Stage 2 edges (given start / end, text in TIME_FMT, only those whose
        parent and child Time are both from start to end) and removes Global_ID and Root_ID from
        the nodes: once the edges are rebuilt, the old lineage labels may no
        longer match the graph. The ages (also Stage 3 outputs) are left;
        Stage 3 removes them with the labels before it writes new ones
        (clear_stage3, when clear_existing=True).
        """
        where = " AND ".join(w for w in (self._window("p", start, end), self._window("c", start, end)) if w)
        q_edges = ("MATCH (p:ClusterRaw)-[r:EVOLVES_TO]->(c:ClusterRaw)" + (f" WHERE {where}" if where else "")
                   + " DELETE r")

        q_labels = """
        MATCH (c:ClusterRaw)
        REMOVE c.Global_ID,
               c.Root_ID
        """

        with self.driver.session(database=self.database) as s:
            s.run(q_edges, t_start=start, t_end=end).consume()
            s.run(q_labels).consume()

        logger.info("✓ Cleared existing EVOLVES_TO relationships.")
        logger.info("✓ Removed stale Global_ID and Root_ID node properties.")

    def fetch_many(self, time_strs: list[str]) -> dict[str, list[dict]]:
        """The storms of several time steps in one query: {time_str: fetch(time_str)}, an empty
        list for a time without storms."""
        q = """
        MATCH (c:ClusterRaw) WHERE c.Time IN $ts
        RETURN c.Cluster_ID AS id,
               c.app_id AS app_id,
               c.Time AS time,
               c.centroid_x AS cx,
               c.centroid_y AS cy,
               c.cells AS cells
        ORDER BY c.Time, c.Cluster_ID
        """
        with self.driver.session(database=self.database) as s:
            rows = s.run(q, ts=list(time_strs)).data()
        by_time = defaultdict(list)
        for r in rows:
            by_time[r["time"]].append(r)
        return {t: self._stage2_nodes(t, by_time.get(t, [])) for t in time_strs}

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
        return self._stage2_nodes(time_str, rows)

    @staticmethod
    def _stage2_nodes(time_str: str, rows: list[dict]) -> list[dict]:
        """Query rows (id, app_id, cx, cy, cells) of one time step as the dicts fetch returns."""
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
            s.execute_write(_run_write, q, E=edges)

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
        from gft.graph.convert import graph_dict  # pylint: disable=import-outside-toplevel

        with self.driver.session(database=self.database) as s:
            node_rows = s.run(node_q).data()
            edge_rows = s.run(edge_q).data()

        nodes = pd.DataFrame(node_rows, columns=["app_id", "time", "cluster_id", "cx", "cy"]).rename(
            columns={"app_id": "node_id", "cluster_id": "label", "cx": "lon", "cy": "lat"})
        nodes["time"] = parse_time(nodes["time"])       # one vectorized parse, not one per node
        edges = pd.DataFrame(edge_rows, columns=["p", "c", "type"]).rename(columns={"p": "parent", "c": "child"})
        return graph_dict(nodes, edges)

    def clear_stage3(self) -> None:
        """Removes the Stage 3 properties (Global_ID, Root_ID and both ages) from every node; edges are kept."""
        with self.driver.session(database=self.database) as s:
            s.run("MATCH (n:ClusterRaw) REMOVE n.Global_ID, n.Root_ID, "
                  "n.absolute_age_min, n.relative_age")

    def write_lineage(self, table: pd.DataFrame, *, batch_size: int) -> None:
        """Writes the lineage columns given in table (lineage -> Root_ID, branch -> Global_ID,
        age_min -> absolute_age_min, relative_age) onto the nodes matched by node_id (app_id),
        all in one pass, batch_size nodes per query."""
        from gft.graph.schema import LINEAGE_COLUMNS, NODE_PROPERTIES  # pylint: disable=import-outside-toplevel

        columns = [c for c in LINEAGE_COLUMNS if c in table.columns]
        if not columns or table.empty:
            return
        sets = ", ".join(f"n.{NODE_PROPERTIES[c]} = r.{c}" for c in columns)
        q = f"""
        UNWIND $rows AS r
        MATCH (n:ClusterRaw {{app_id:r.node_id}})
        SET {sets}
        """
        rows = [
            {"node_id": str(row[0]), **{c: (None if pd.isna(v) else (float(v) if c in ("age_min", "relative_age") else str(v)))
                                        for c, v in zip(columns, row[1:])}}
            for row in table[["node_id", *columns]].itertuples(index=False, name=None)
        ]
        with self.driver.session(database=self.database) as s:
            for i in range(0, len(rows), batch_size):
                s.execute_write(_run_write, q, rows=rows[i:i + batch_size])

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

