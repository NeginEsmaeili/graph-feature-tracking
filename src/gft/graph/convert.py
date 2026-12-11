"""Turning the node and edge tables (gft.graph.schema) into the forms the code uses: the graph dict
Stage 3 reads (graph_dict), a networkx DiGraph (to_networkx); and moving or comparing whole
graphs between stores (copy_graph, compare_tables)."""
from __future__ import annotations

import logging
import math
from collections import defaultdict
from typing import TYPE_CHECKING

import pandas as pd

from gft.graph.schema import EDGE_COLUMNS, LINEAGE_COLUMNS, NODE_COLUMNS

if TYPE_CHECKING:
    import networkx as nx

    from gft.graph.store import GraphStore, StoreSpec

logger = logging.getLogger(__name__)


def graph_dict(nodes: pd.DataFrame, edges: pd.DataFrame) -> dict:
    """The graph as Stage 3 reads it (stage3.assign_lineage): time, cx, cy and cluster_id by
    node_id; parents (child -> [(parent, edge type)]); children (parent -> [child]); order
    (node_ids by time, then label, then node_id); n_nodes; n_edges. nodes needs node_id, time,
    label, lon and lat; edges parent, child and type. Raises if a node has no (valid) time:
    the time order would be undefined."""
    ids = nodes["node_id"].tolist()
    times = pd.to_datetime(nodes["time"], utc=True)
    if times.isna().any():
        bad = nodes.loc[times.isna().to_numpy(), "node_id"].head(5).tolist()
        raise ValueError(f"{int(times.isna().sum())} node(s) have no valid time, e.g. {bad}; "
                         "Stage 3 needs every node's time (rerun Stage 1).")
    time_ = dict(zip(ids, times.tolist()))
    cx = dict(zip(ids, (None if pd.isna(v) else float(v) for v in nodes["lon"])))
    cy = dict(zip(ids, (None if pd.isna(v) else float(v) for v in nodes["lat"])))
    cluster_id = dict(zip(ids, (0 if pd.isna(v) else int(v) for v in nodes["label"])))

    parents = defaultdict(list)    # child  -> [(parent node_id, edge type), ...]
    children = defaultdict(list)   # parent -> [child node_id, ...]
    for p, c, t in zip(edges["parent"], edges["child"], edges["type"]):
        parents[c].append((p, t if isinstance(t, str) else ""))
        children[p].append(c)

    # time order => every parent (earlier time) is assigned before its child
    order = sorted(time_, key=lambda a: (time_[a], cluster_id[a], a))

    return {"time": time_, "cx": cx, "cy": cy, "cluster_id": cluster_id,
            "parents": parents, "children": children, "order": order,
            "n_nodes": len(time_), "n_edges": len(edges)}


def to_networkx(nodes: pd.DataFrame, edges: pd.DataFrame) -> nx.DiGraph:
    """The graph as a networkx DiGraph: one node per node_id with the other node columns as
    attributes (except the cells), one edge per edge row with its columns as attributes."""
    import networkx as nx  # pylint: disable=import-outside-toplevel

    G = nx.DiGraph()
    attrs = nodes.drop(columns=[c for c in ("cells",) if c in nodes.columns]).set_index("node_id")
    G.add_nodes_from(attrs.to_dict("index").items())
    edge_attrs = edges.drop(columns=["parent", "child"]).to_dict("records")
    G.add_edges_from((p, c, a) for p, c, a in zip(edges["parent"], edges["child"], edge_attrs))
    return G


def copy_graph(source: StoreSpec | GraphStore, target: StoreSpec | GraphStore, *,
               batch_size: int = 5000) -> dict[str, int]:
    """Copies the whole graph (every node with its lineage labels and ages, every edge) from
    source into target, replacing what target holds; for example the reference graph from
    Neo4j into Parquet files. Returns the numbers of nodes and edges copied."""
    from gft.graph.store import open_store  # pylint: disable=import-outside-toplevel

    src, dst = open_store(source), open_store(target)
    try:
        nodes = src.read_nodes()
        edges = src.read_edges()
        dst.prepare(1)
        dst.clear_nodes()
        dst.write_nodes(nodes, batch_size=batch_size)
        dst.prepare(2)
        dst.write_edges(edges, batch_size=batch_size)
        labeled = nodes.dropna(subset=["lineage"])
        if len(labeled):
            dst.prepare(3)
            dst.write_lineage(labeled[["node_id", *LINEAGE_COLUMNS]], batch_size=batch_size)
    finally:
        if src is not source:
            src.close()
        if dst is not target:
            dst.close()
    logger.info(f"Copied {len(nodes):,} nodes and {len(edges):,} edges.")
    return {"nodes": len(nodes), "edges": len(edges)}


def compare_tables(new: tuple[pd.DataFrame, pd.DataFrame], reference: tuple[pd.DataFrame, pd.DataFrame],
                   *, max_examples: int = 5) -> dict:
    """Compares two graphs given as (nodes, edges) tables: every node (by node_id) and every
    edge (by parent and child) with every column. Floats are equal when they are the same
    number (or both NaN); cells as lists. Returns a dict: identical (bool), and for nodes and
    edges the ids only in new, only in reference, and the columns that differ with up to
    max_examples ids each."""
    report = {}
    for kind, key, columns, a, b in (("nodes", ["node_id"], NODE_COLUMNS, new[0], reference[0]),
                                     ("edges", ["parent", "child"], EDGE_COLUMNS, new[1], reference[1])):
        a = a.set_index(key)
        b = b.set_index(key)
        only_new = a.index.difference(b.index)
        only_ref = b.index.difference(a.index)
        both = a.index.intersection(b.index)
        differ = {}
        for c in columns:
            if c in key:
                continue
            x = a.loc[both, c] if c in a.columns else pd.Series(None, index=both)
            y = b.loc[both, c] if c in b.columns else pd.Series(None, index=both)
            bad = [i for i, u, v in zip(both, x, y) if not _same(u, v)]
            if bad:
                differ[c] = {"count": len(bad), "examples": bad[:max_examples]}
        report[kind] = {"only_new": list(only_new[:max_examples]), "n_only_new": len(only_new),
                        "only_reference": list(only_ref[:max_examples]), "n_only_reference": len(only_ref),
                        "differ": differ, "n_compared": len(both)}
    report["identical"] = all(not r["n_only_new"] and not r["n_only_reference"] and not r["differ"]
                              for r in (report["nodes"], report["edges"]))
    return report


def _same(u, v) -> bool:
    """Equal values: numbers equal (or both missing), sequences element by element."""
    if _missing(u) and _missing(v):
        return True
    if _missing(u) or _missing(v):
        return False
    if hasattr(u, "__len__") and not isinstance(u, str):
        return hasattr(v, "__len__") and not isinstance(v, str) and len(u) == len(v) and all(
            _same(p, q) for p, q in zip(u, v))
    if isinstance(u, pd.Timestamp) or isinstance(v, pd.Timestamp):
        return pd.Timestamp(u) == pd.Timestamp(v)
    return bool(u == v)


def _missing(v) -> bool:
    """None, NaN or NaT."""
    if v is None:
        return True
    if isinstance(v, float) and math.isnan(v):
        return True
    return v is pd.NaT
