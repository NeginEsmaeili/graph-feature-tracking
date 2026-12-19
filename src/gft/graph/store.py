"""Where the graph is kept: one interface (GraphStore), three stores.

  MemoryStore   the node and edge tables in pandas, in this process
  ParquetStore  the tables in a folder of Parquet files (nodes.parquet, edges.parquet)
  Neo4jStore    the property graph in a Neo4j database (ClusterRaw nodes, EVOLVES_TO edges),
                as the paper builds it

The three stages and the analyses read and write the graph only through these methods, so each
runs on any store. A *spec* says how to open a store (Neo4jSpec, ParquetSpec; a MemoryStore is
its own spec); the stages' parallel workers each open their own store from it.

Every store keeps Neo4j's rules for writing, so all three hold the same graph:
  - write_nodes matches a node on (time, label): an existing node keeps its node_id, its other
    Stage 1 columns are replaced; a node_id already used by another node is refused;
  - write_edges matches an edge on (parent, child) and replaces its columns; an edge whose
    parent or child is not in the graph is not written;
  - clear_nodes deletes every node and every edge (or, given a window, the nodes in it and their
    edges); clear_edges deletes every edge (or the edges with both nodes in a window) and the
    lineage labels (lineage, branch) of every node (Stage 3 then removes the ages);
    clear_lineage removes the lineage labels and ages.
"""
from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, Protocol, Sequence, runtime_checkable

import numpy as np
import pandas as pd

from gft.graph.convert import graph_dict
from gft.graph.schema import (EDGE_COLUMNS, EDGE_PROPERTIES, LINEAGE_COLUMNS, NODE_COLUMNS, NODE_PROPERTIES,
                              STAGE1_COLUMNS, TIME_FMT, edge_records, empty_edges, empty_nodes, format_times,
                              node_records, parse_times, stage2_nodes)

logger = logging.getLogger(__name__)

# The columns Stage 2 reads for each node
STAGE2_COLUMNS = ("node_id", "time", "label", "lon", "lat", "cells")
# The columns Stage 3 reads for each node
STAGE3_COLUMNS = ("node_id", "time", "label", "lon", "lat")


@runtime_checkable
class GraphStore(Protocol):
    """The operations the stages and analyses need from a graph store."""

    def prepare(self, stage: int) -> None:
        """Gets ready for a stage (1, 2 or 3): Neo4j creates the lookup indexes it needs."""

    def clear_nodes(self, start=None, end=None) -> None:
        """Deletes every node and every edge; given start and end, only the nodes with time from
        start to end (inclusive) and their edges."""

    def clear_edges(self, start=None, end=None) -> None:
        """Deletes every edge (given start and end, only the edges whose parent and child times
        are both from start to end), and the lineage labels (lineage, branch) of every node."""

    def clear_lineage(self) -> None:
        """Removes the lineage labels and ages of every node; edges are kept."""

    def write_nodes(self, nodes: pd.DataFrame, *, batch_size: int) -> None:
        """Writes nodes (their Stage 1 columns), matched on (time, label)."""

    def nodes_at(self, times: Sequence[str]) -> dict[str, list[dict]]:
        """The nodes of each time step (text, TIME_FMT) as Stage 2 reads them
        (schema.stage2_nodes), an empty list for a time without nodes."""

    def fetch(self, time_str: str) -> list[dict]:
        """The nodes of one time step as Stage 2 reads them."""

    def write_edges(self, edges: pd.DataFrame, *, batch_size: int) -> None:
        """Writes edges, matched on (parent, child)."""

    def read_graph(self) -> dict:
        """The whole graph as Stage 3 reads it (convert.graph_dict)."""

    def write_lineage(self, table: pd.DataFrame, *, batch_size: int) -> None:
        """Writes the lineage columns given in table (lineage, branch, age_min, relative_age)
        onto the nodes, by node_id."""

    def summary(self) -> tuple[int, list[dict], int]:
        """(nodes with a lineage, [{"t": edge type, "c": count}] by count, nodes with an age)."""

    def read_nodes(self, *, start=None, end=None, bbox: tuple[float, float, float, float] | None = None,
                   lineage: str | None = None, ids: Iterable[str] | None = None,
                   columns: Sequence[str] | None = None) -> pd.DataFrame:
        """The nodes (schema node table) with time from start to end and centroid inside bbox
        (lon_min, lon_max, lat_min, lat_max), all inclusive; of one lineage; with the given
        node_ids. Each filter left as None selects every node. columns: the node columns to read
        (default all)."""

    def read_edges(self, *, parents: Iterable[str] | None = None, children: Iterable[str] | None = None,
                   child_lineage: str | None = None) -> pd.DataFrame:
        """The edges (schema edge table) from the given parents, to the given children, into
        the nodes of one lineage; filters left as None select every edge."""

    def flush(self) -> None:
        """Saves what was written (ParquetStore); nothing for the other stores."""

    def close(self) -> None:
        """Saves what was written and lets go of the store's resources."""


class StoreSpec(Protocol):
    """How to open a store: picklable, so parallel workers can open their own."""

    def open(self) -> GraphStore:
        """Opens the store."""


def open_store(spec_or_store: StoreSpec | GraphStore) -> GraphStore:
    """The store a spec opens, or the store itself if one is given."""
    return spec_or_store.open() if hasattr(spec_or_store, "open") else spec_or_store


def resolve_store(store: StoreSpec | GraphStore | None, *, neo4j_uri: str | None = None,
                  neo4j_user: str | None = None, neo4j_password: str | None = None,
                  database: str | None = None) -> StoreSpec | GraphStore:
    """The store a stage runs on: `store` if given, otherwise the Neo4j database named by the
    connection settings (the paper's pipeline)."""
    if store is not None:
        return store
    missing = [n for n, v in (("neo4j_uri", neo4j_uri), ("neo4j_user", neo4j_user),
                              ("neo4j_password", neo4j_password), ("database", database)) if v is None]
    if missing:
        raise ValueError(f"Give a graph store (store=...) or the Neo4j settings; missing: {', '.join(missing)}")
    return Neo4jSpec(neo4j_uri, neo4j_user, neo4j_password, database)


@contextmanager
def using_store(spec_or_store: StoreSpec | GraphStore) -> Iterator[GraphStore]:
    """Opens the store for a with-block and saves what was written at its end; closes the store
    if it opened it (a store given as itself stays open)."""
    store = open_store(spec_or_store)
    try:
        yield store
        store.flush()
    finally:
        if store is not spec_or_store:
            store.close()


# ==========================================================
# IN MEMORY
# ==========================================================

class MemoryStore:
    """The graph as two pandas tables in this process (schema.NODE_COLUMNS, EDGE_COLUMNS).

    A MemoryStore is also its own spec: a parallel worker gets a copy of the tables, which is
    enough for Stage 2's workers (they only read nodes; the main process writes the edges).
    """

    def __init__(self, nodes: pd.DataFrame | None = None, edges: pd.DataFrame | None = None) -> None:
        self._nodes = empty_nodes() if nodes is None else _node_table(nodes)
        self._edges = empty_edges() if edges is None else _edge_table(edges)
        self._ids: set[str] | None = None

    # --- spec ---
    def open(self) -> MemoryStore:
        """A MemoryStore opens as itself."""
        return self

    # --- the graph as tables ---
    @property
    def nodes(self) -> pd.DataFrame:
        """The node table."""
        return self._nodes

    @property
    def edges(self) -> pd.DataFrame:
        """The edge table."""
        return self._edges

    def _changed(self) -> None:
        """Called after every change (ParquetStore saves on flush)."""
        self._ids = None

    def _node_ids(self) -> set[str]:
        if self._ids is None:
            self._ids = set(self._nodes["node_id"].dropna())
        return self._ids

    # --- GraphStore ---
    def prepare(self, stage: int) -> None:
        return None

    def clear_nodes(self, start=None, end=None) -> None:
        if start is None and end is None:
            self._nodes, self._edges = empty_nodes(), empty_edges()
        else:
            inside = _in_window(self._nodes["time"], start, end)
            gone = set(self._nodes.loc[inside, "node_id"])
            self._nodes = self._nodes[~inside].reset_index(drop=True)
            self._edges = self._edges[~(self._edges["parent"].isin(gone) | self._edges["child"].isin(gone))
                                      ].reset_index(drop=True)
        self._changed()

    def clear_edges(self, start=None, end=None) -> None:
        if start is None and end is None:
            self._edges = empty_edges()
        else:
            e = self._edges
            inside = _in_window(e["parent_time"], start, end) & _in_window(e["child_time"], start, end)
            self._edges = e[~inside].reset_index(drop=True)
        self._nodes = self._nodes.assign(lineage=None, branch=None)
        self._changed()

    def clear_lineage(self) -> None:
        self._nodes = self._nodes.assign(lineage=None, branch=None, age_min=np.nan, relative_age=np.nan)
        self._changed()

    def write_nodes(self, nodes: pd.DataFrame, *, batch_size: int = 0) -> None:
        new = _node_table(nodes[[c for c in STAGE1_COLUMNS if c in nodes.columns]])
        new = new.drop_duplicates(["time", "label"], keep="last")
        if self._nodes.empty:
            merged = new
        else:
            old = self._nodes.set_index(["time", "label"])
            new = new.set_index(["time", "label"])
            both = new.index.intersection(old.index)
            if len(both):
                # an existing node keeps its node_id (Neo4j: coalesce(c.app_id, row.app_id))
                keep_id = old.loc[both, "node_id"]
                new.loc[both, "node_id"] = keep_id.where(keep_id.notna(), new.loc[both, "node_id"])
                stage1 = [c for c in new.columns if c in STAGE1_COLUMNS]
                old.loc[both, stage1] = new.loc[both, stage1]
                new = new.drop(both)
            merged = _node_table(pd.concat([old, new]).reset_index())
        ids = merged["node_id"].dropna()
        if ids.duplicated().any():   # Neo4j: the uniqueness constraint on app_id
            raise ValueError(f"node_id must be unique: {sorted(set(ids[ids.duplicated()]))[:5]} "
                             "would belong to more than one node")
        self._nodes = merged
        self._changed()

    def nodes_at(self, times: Sequence[str]) -> dict[str, list[dict]]:
        return _group_stage2(self._nodes, times)

    def fetch(self, time_str: str) -> list[dict]:
        return self.nodes_at([time_str])[time_str]

    def write_edges(self, edges: pd.DataFrame, *, batch_size: int = 0) -> None:
        new = _edge_table(edges)
        ids = self._node_ids()
        new = new[new["parent"].isin(ids) & new["child"].isin(ids)]
        new = new.drop_duplicates(["parent", "child"], keep="last")
        if self._edges.empty:
            self._edges = new.reset_index(drop=True)
        else:
            old = self._edges.set_index(["parent", "child"])
            new = new.set_index(["parent", "child"])
            both = new.index.intersection(old.index)
            if len(both):
                old.loc[both, list(EDGE_PROPERTIES)] = new.loc[both, list(EDGE_PROPERTIES)]
                new = new.drop(both)
            self._edges = _edge_table(pd.concat([old, new]).reset_index())
        self._changed()

    def read_graph(self) -> dict:
        return graph_dict(self._nodes, self._edges)

    def write_lineage(self, table: pd.DataFrame, *, batch_size: int = 0) -> None:
        position = pd.Index(self._nodes["node_id"]).get_indexer(table["node_id"])
        found = position >= 0
        nodes = self._nodes.copy()
        for c in LINEAGE_COLUMNS:
            if c in table.columns:
                values = table[c].to_numpy()[found]
                column = nodes[c].astype(object) if c in ("lineage", "branch") else nodes[c].astype(float)
                column.iloc[position[found]] = values
                nodes[c] = column
        self._nodes = nodes
        self._changed()

    def summary(self) -> tuple[int, list[dict], int]:
        counts = self._edges["type"].value_counts()
        return (int(self._nodes["lineage"].notna().sum()),
                [{"t": t, "c": int(c)} for t, c in counts.items()],
                int(self._nodes["age_min"].notna().sum()))

    def read_nodes(self, *, start=None, end=None, bbox=None, lineage=None, ids=None, columns=None) -> pd.DataFrame:
        df = self._nodes
        keep = pd.Series(True, index=df.index)
        if start is not None:
            keep &= df["time"] >= _timestamp(start)
        if end is not None:
            keep &= df["time"] <= _timestamp(end)
        if bbox is not None:
            lon_min, lon_max, lat_min, lat_max = bbox
            keep &= df["lon"].between(lon_min, lon_max) & df["lat"].between(lat_min, lat_max)
        if lineage is not None:
            keep &= df["lineage"] == str(lineage)
        if ids is not None:
            keep &= df["node_id"].isin(set(ids))
        out = df[keep]
        return out[list(columns)].reset_index(drop=True) if columns else out.reset_index(drop=True)

    def read_edges(self, *, parents=None, children=None, child_lineage=None) -> pd.DataFrame:
        df = self._edges
        keep = pd.Series(True, index=df.index)
        if parents is not None:
            keep &= df["parent"].isin(set(parents))
        if children is not None:
            keep &= df["child"].isin(set(children))
        if child_lineage is not None:
            members = self._nodes.loc[self._nodes["lineage"] == str(child_lineage), "node_id"]
            keep &= df["child"].isin(set(members))
        return df[keep].reset_index(drop=True)

    def flush(self) -> None:
        return None

    def close(self) -> None:
        return None


# ==========================================================
# PARQUET FILES
# ==========================================================

@dataclass(frozen=True)
class ParquetSpec:
    """A graph kept as Parquet files in the folder `path` (created when first saved)."""

    path: str

    def open(self) -> ParquetStore:
        """Opens the store (reads the files when first needed)."""
        return ParquetStore(self.path)


class ParquetStore(MemoryStore):
    """The graph as two Parquet files in one folder: nodes.parquet (one row per node, in time
    order, with its cells as a list column) and edges.parquet. Reads them when first needed,
    keeps them in memory while writing, and saves them on flush() / close(). Stage 2's workers
    read only the time steps they need, straight from nodes.parquet."""

    NODES_FILE = "nodes.parquet"
    EDGES_FILE = "edges.parquet"
    ROW_GROUP_SIZE = 20_000   # nodes per row group: lets a read of a few time steps skip the rest

    def __init__(self, path: str) -> None:  # pylint: disable=super-init-not-called
        self.path = Path(path)
        self._loaded = False
        self._dirty = False
        self._ids = None
        self.__nodes: pd.DataFrame | None = None
        self.__edges: pd.DataFrame | None = None

    # The tables, read from the files when first used
    @property
    def _nodes(self) -> pd.DataFrame:
        self._load()
        return self.__nodes

    @_nodes.setter
    def _nodes(self, value: pd.DataFrame) -> None:
        self._load()
        self.__nodes = value

    @property
    def _edges(self) -> pd.DataFrame:
        self._load()
        return self.__edges

    @_edges.setter
    def _edges(self, value: pd.DataFrame) -> None:
        self._load()
        self.__edges = value

    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        nodes_file, edges_file = self.path / self.NODES_FILE, self.path / self.EDGES_FILE
        self.__nodes = _node_table(pd.read_parquet(nodes_file)) if nodes_file.exists() else empty_nodes()
        self.__edges = _edge_table(pd.read_parquet(edges_file)) if edges_file.exists() else empty_edges()

    def _changed(self) -> None:
        super()._changed()
        self._dirty = True

    def open(self) -> ParquetStore:
        """A ParquetStore opens as itself."""
        return self

    def nodes_at(self, times: Sequence[str]) -> dict[str, list[dict]]:
        nodes_file = self.path / self.NODES_FILE
        if self._loaded or not nodes_file.exists():
            return super().nodes_at(times)
        # straight from the file: only the row groups of these time steps
        wanted = list(parse_times(list(times)).dropna())
        df = pd.read_parquet(nodes_file, columns=list(STAGE2_COLUMNS),
                             filters=[("time", "in", wanted)] if wanted else None)
        return _group_stage2(_node_table(df), times)

    def flush(self) -> None:
        if not self._dirty:
            return
        self.path.mkdir(parents=True, exist_ok=True)
        nodes = self._nodes.sort_values(["time", "label"], kind="stable")
        _write_parquet(nodes, self.path / self.NODES_FILE, row_group_size=self.ROW_GROUP_SIZE)
        _write_parquet(self._edges, self.path / self.EDGES_FILE)
        self._dirty = False

    def close(self) -> None:
        self.flush()


def _write_parquet(df: pd.DataFrame, path: Path, **kwargs) -> None:
    """Writes df to path through a temporary file, so a reader never sees half a file."""
    tmp = path.with_suffix(".parquet.tmp")
    df = df.copy()
    if "cells" in df.columns:
        df["cells"] = [None if c is None else np.asarray(c, dtype=np.int64) for c in df["cells"]]
    for c in ("lineage", "branch", "bbox_wkt", "node_id", "parent", "child", "type"):
        if c in df.columns:
            df[c] = df[c].astype("string")
    df.to_parquet(tmp, index=False, **kwargs)
    os.replace(tmp, path)


# ==========================================================
# NEO4J
# ==========================================================

@dataclass(frozen=True)
class Neo4jSpec:
    """A graph in the Neo4j database `database` at uri."""

    uri: str
    user: str
    password: str = field(repr=False)
    database: str

    def open(self) -> Neo4jStore:
        """Connects to the database."""
        return Neo4jStore(self)


# Indexes each stage needs (Neo4jClient.create_indexes)
_STAGE_INDEXES = {1: ("Time", "app_id"), 2: ("Time", "app_id"), 3: ("app_id", "Root_ID")}


class Neo4jStore:
    """The graph in Neo4j, through Neo4jClient (the queries the paper's pipeline uses)."""

    def __init__(self, spec: Neo4jSpec) -> None:
        from gft.neo4j_client import Neo4jClient  # pylint: disable=import-outside-toplevel

        self.spec = spec
        self.client = Neo4jClient(spec.uri, spec.user, spec.password, spec.database)

    def _session(self):
        return self.client.driver.session(database=self.client.database)

    def prepare(self, stage: int) -> None:
        self.client.create_indexes(*_STAGE_INDEXES[stage])

    def clear_nodes(self, start=None, end=None) -> None:
        self.client.clear_stage1_nodes(*_window_text(start, end))

    def clear_edges(self, start=None, end=None) -> None:
        self.client.clear_stage2_outputs(*_window_text(start, end))

    def clear_lineage(self) -> None:
        self.client.clear_stage3()

    def write_nodes(self, nodes: pd.DataFrame, *, batch_size: int) -> None:
        self.client.save_nodes(node_records(nodes), batch_size=batch_size)

    def nodes_at(self, times: Sequence[str]) -> dict[str, list[dict]]:
        return self.client.fetch_many(list(times))

    def fetch(self, time_str: str) -> list[dict]:
        return self.client.fetch(time_str)

    def write_edges(self, edges: pd.DataFrame, *, batch_size: int) -> None:
        records = edge_records(edges)
        for i in range(0, len(records), max(1, batch_size)):
            self.client.write_edges(records[i:i + batch_size])

    def read_graph(self) -> dict:
        return self.client.read_graph()

    def write_lineage(self, table: pd.DataFrame, *, batch_size: int) -> None:
        self.client.write_lineage(table, batch_size=batch_size)

    def summary(self) -> tuple[int, list[dict], int]:
        return self.client.stage3_summary()

    def read_nodes(self, *, start=None, end=None, bbox=None, lineage=None, ids=None, columns=None) -> pd.DataFrame:
        columns = list(columns) if columns else list(NODE_COLUMNS)
        where, params = [], {}
        if start is not None:
            where.append("n.Time >= $t_start")
            params["t_start"] = _timestamp(start).strftime(TIME_FMT)
        if end is not None:
            where.append("n.Time <= $t_end")
            params["t_end"] = _timestamp(end).strftime(TIME_FMT)
        if bbox is not None:
            where.append("n.centroid_x >= $lon_min AND n.centroid_x <= $lon_max "
                         "AND n.centroid_y >= $lat_min AND n.centroid_y <= $lat_max")
            params.update(zip(("lon_min", "lon_max", "lat_min", "lat_max"), map(float, bbox)))
        if lineage is not None:
            where.append("n.Root_ID = $rid")
            params["rid"] = str(lineage)
        if ids is not None:
            where.append("n.app_id IN $ids")
            params["ids"] = sorted(set(ids))
        query = ("MATCH (n:ClusterRaw)" + (" WHERE " + " AND ".join(where) if where else "")
                 + " RETURN " + ", ".join(f"n.{NODE_PROPERTIES[c]} AS {c}" for c in columns))
        with self._session() as s:
            rows = s.run(query, **params).data()
        df = pd.DataFrame(rows, columns=columns)
        if "time" in df.columns:
            df["time"] = parse_times(df["time"])
        return df

    def read_edges(self, *, parents=None, children=None, child_lineage=None) -> pd.DataFrame:
        where, params = [], {}
        if parents is not None:
            where.append("p.app_id IN $parents")
            params["parents"] = sorted(set(parents))
        if children is not None:
            where.append("c.app_id IN $children")
            params["children"] = sorted(set(children))
        if child_lineage is not None:
            where.append("c.Root_ID = $rid")
            params["rid"] = str(child_lineage)
        query = ("MATCH (p:ClusterRaw)-[r:EVOLVES_TO]->(c:ClusterRaw)"
                 + (" WHERE " + " AND ".join(where) if where else "")
                 + " RETURN p.app_id AS parent, c.app_id AS child, "
                 + ", ".join(f"r.{prop} AS {c}" for c, prop in EDGE_PROPERTIES.items()))
        with self._session() as s:
            rows = s.run(query, **params).data()
        return _edge_table(pd.DataFrame(rows, columns=list(EDGE_COLUMNS)))

    def flush(self) -> None:
        return None

    def close(self) -> None:
        self.client.close()


# ==========================================================
# HELPERS
# ==========================================================

CLEAR_SCOPES = ("all", "window")


def clear_window(writer: GraphStore, kind: str, start, end, scope: str) -> None:
    """Clears a stage's old output before it writes new: kind "nodes" (Stage 1: nodes and their
    edges) or "edges" (Stage 2: edges and lineage labels). scope "all" clears the whole graph,
    "window" only start to end; logs how many nodes / edges outside the window are deleted or
    kept."""
    if scope not in CLEAR_SCOPES:
        raise ValueError(f"clear_scope must be one of {CLEAR_SCOPES}, not {scope!r}")
    if kind == "nodes":
        times = writer.read_nodes(columns=["time"])["time"]
        n_outside = int((~_in_window(times, start, end)).sum())
    else:
        e = writer.read_edges()
        n_outside = int((~(_in_window(e["parent_time"], start, end)
                           & _in_window(e["child_time"], start, end))).sum())
    window = " to ".join("open" if t is None else f"{_timestamp(t):%Y-%m-%d %H:%M}" for t in (start, end))
    if scope == "all":
        if n_outside:
            logger.warning(f"Deleting all {kind}, also {n_outside:,} outside the window {window} "
                           "(clear_scope='window' keeps them).")
        getattr(writer, f"clear_{kind}")()
    else:
        if n_outside:
            logger.info(f"Keeping {n_outside:,} {kind} outside the window {window}.")
        getattr(writer, f"clear_{kind}")(start, end)


def _in_window(times: pd.Series, start=None, end=None) -> pd.Series:
    """times from start to end (inclusive; None: no bound)."""
    keep = pd.Series(True, index=times.index)
    if start is not None:
        keep &= times >= _timestamp(start)
    if end is not None:
        keep &= times <= _timestamp(end)
    return keep


def _window_text(start=None, end=None) -> tuple[str | None, str | None]:
    """start and end as Neo4j's time text (None stays None)."""
    return tuple(None if t is None else _timestamp(t).strftime(TIME_FMT) for t in (start, end))


def _timestamp(t) -> pd.Timestamp:
    """A time (text in TIME_FMT, datetime or Timestamp; naive means UTC) as a UTC Timestamp."""
    t = pd.Timestamp(t)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _node_table(df: pd.DataFrame) -> pd.DataFrame:
    """df with every node column, times as UTC datetimes and the lineage columns as objects."""
    df = df.copy()
    for c in NODE_COLUMNS:
        if c not in df.columns:
            df[c] = np.nan if c in ("age_min", "relative_age") else None
    if not pd.api.types.is_datetime64_any_dtype(df["time"]):
        df["time"] = parse_times(df["time"]) if len(df) else pd.Series(dtype="datetime64[ns, UTC]")
    else:
        df["time"] = pd.to_datetime(df["time"], utc=True)
    for c in ("node_id", "lineage", "branch", "bbox_wkt"):
        df[c] = df[c].astype(object).where(df[c].notna(), None)
    return df[list(NODE_COLUMNS)].reset_index(drop=True)


def _edge_table(df: pd.DataFrame) -> pd.DataFrame:
    """df with every edge column and times as UTC datetimes."""
    df = df.copy()
    for c in EDGE_COLUMNS:
        if c not in df.columns:
            df[c] = None
    for c in ("parent_time", "child_time"):
        if not pd.api.types.is_datetime64_any_dtype(df[c]):
            df[c] = parse_times(df[c]) if len(df) else pd.Series(dtype="datetime64[ns, UTC]")
        else:
            df[c] = pd.to_datetime(df[c], utc=True)
    for c in ("parent", "child", "type"):
        df[c] = df[c].astype(object).where(df[c].notna(), None)
    return df[list(EDGE_COLUMNS)].reset_index(drop=True)


def _group_stage2(nodes: pd.DataFrame, times: Sequence[str]) -> dict[str, list[dict]]:
    """The nodes of each of `times` (text) as Stage 2 reads them."""
    wanted = parse_times(list(times))
    selected = nodes[nodes["time"].isin(wanted.dropna())]
    groups = {t: g for t, g in selected.groupby("time", sort=False)}
    return {s: stage2_nodes(groups[t]) if t in groups else [] for s, t in zip(times, wanted)}
