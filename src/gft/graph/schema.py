"""The GFT graph as two tables, and their names in Neo4j and in the stages' records.

Nodes (one row per feature instance, a storm at one time step) and edges (one row per temporal
association, parent at one time step -> child at the next). The column names follow TAT-C's
conventions (snake_case, units in the name, `time` as UTC datetimes, `lon` / `lat` centroids,
`{reduction}_{variable}` as `tatc.preprocess.find_features` names them), so the same tables can
move into TAT-C. Neo4j keeps the property names the paper uses (`Time`, `Cluster_ID`,
`app_id`, `Root_ID`, `Global_ID`, ...): `NODE_PROPERTIES` and `EDGE_PROPERTIES` map one to the
other, and every graph store reads and writes these tables.

The stages keep their own record formats (Stage 1's storm dicts, Stage 2's edge records):
`nodes_from_records` / `edges_from_records` turn them into tables, and `node_records` /
`edge_records` back.
"""
from __future__ import annotations

from typing import Literal, get_args

import numpy as np
import pandas as pd

# How Neo4j and the stages store times: text at minute resolution.
TIME_FMT = "%Y-%m-%d %H:%M"

EdgeType = Literal["Unchanged", "Varied in Size", "Split", "Merged", "Split+Merged"]
EDGE_TYPES: tuple[str, ...] = get_args(EdgeType)
# Edge types that join lineages (the child keeps one parent's lineage)
MERGE_TYPES: tuple[str, ...] = ("Merged", "Split+Merged")

# Node columns -> Neo4j ClusterRaw properties
NODE_PROPERTIES: dict[str, str] = {
    "node_id": "app_id",                            # time + hash of the cells: unique in the graph
    "time": "Time",                                 # UTC
    "label": "Cluster_ID",                          # label in its time step (1, 2, ...)
    "n_cells": "number_of_cells",
    "area_m2": "area",
    "lon": "centroid_x",                            # degrees (area-weighted centroid)
    "lat": "centroid_y",                            # degrees
    "bbox_wkt": "bbox_geometry",                    # WKT, of the cells' edges (MULTIPOLYGON across the seam)
    "mean_PRECTOT": "Average_Precipitation",        # kg m-2 s-1, area-weighted mean
    "max_PRECTOT": "Max_Precipitation",             # kg m-2 s-1
    "integral_PRECTOT": "Total_Weighted_Precipitation",  # kg s-1: sum of precipitation x cell area
    "cells": "cells",                               # flat grid indices, row * ncols + col
    "crosses_antimeridian": "crosses_antimeridian", # its cells' polygon crosses +/-180
    "lineage": "Root_ID",                           # Stage 3
    "branch": "Global_ID",                          # Stage 3
    "age_min": "absolute_age_min",                  # Stage 3: minutes since the lineage began
    "relative_age": "relative_age",                 # Stage 3: age / lineage duration
}
NODE_COLUMNS: tuple[str, ...] = tuple(NODE_PROPERTIES)
LINEAGE_COLUMNS: tuple[str, ...] = ("lineage", "branch", "age_min", "relative_age")
# Columns Stage 1 writes (the rest are Stage 3's)
STAGE1_COLUMNS: tuple[str, ...] = tuple(c for c in NODE_COLUMNS if c not in LINEAGE_COLUMNS)

# Edge columns -> Neo4j EVOLVES_TO properties (parent and child are the endpoints' node_ids)
EDGE_PROPERTIES: dict[str, str] = {
    "type": "type",
    "iou": "iou",
    "overlap": "overlap",                           # A(parent and child) / A(child)
    "area_change": "delta_area",                    # |A(child) - A(parent)| / A(parent)
    "speed_kph": "velocity_kph",                    # centroid speed
    "parent_label": "parent_cluster_id",
    "child_label": "child_cluster_id",
    "parent_time": "parent_time",
    "child_time": "child_time",
}
EDGE_COLUMNS: tuple[str, ...] = ("parent", "child", *EDGE_PROPERTIES)

# Stage 1 storm dict keys (stage1.process_frame) -> node columns
_STAGE1_KEYS = {
    "app_id": "node_id", "time": "time", "cluster_id": "label", "number_of_cells": "n_cells",
    "area": "area_m2", "centroid_x": "lon", "centroid_y": "lat", "bbox_geometry": "bbox_wkt",
    "Average_Precipitation": "mean_PRECTOT", "Max_Precipitation": "max_PRECTOT",
    "Total_Weighted_Precipitation": "integral_PRECTOT", "cells": "cells",
    "crosses_antimeridian": "crosses_antimeridian",
}
# Stage 2 edge record keys (stage2.make_edge_record) -> edge columns
_STAGE2_KEYS = {
    "p_appid": "parent", "c_appid": "child", "p_id": "parent_label", "c_id": "child_label",
    "p_t": "parent_time", "c_t": "child_time", "iou": "iou", "overlap": "overlap",
    "da": "area_change", "v": "speed_kph", "type": "type",
}
_EDGE_TIMES = ("parent_time", "child_time")


def parse_times(values) -> pd.Series:
    """Times stored as text (TIME_FMT) to UTC times; unreadable values become NaT."""
    return pd.to_datetime(pd.Series(values, dtype=object), format=TIME_FMT, errors="coerce", utc=True)


def format_times(values: pd.Series) -> list:
    """UTC times as text (TIME_FMT), None for missing times."""
    times = pd.to_datetime(values, utc=True)
    return [None if pd.isna(t) else t.strftime(TIME_FMT) for t in times]


def empty_nodes() -> pd.DataFrame:
    """A node table without rows."""
    return _with_types(pd.DataFrame({c: [] for c in NODE_COLUMNS}), NODE_COLUMNS)


def empty_edges() -> pd.DataFrame:
    """An edge table without rows."""
    return _with_types(pd.DataFrame({c: [] for c in EDGE_COLUMNS}), EDGE_COLUMNS)


def _with_types(df: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    """The table with every column of `columns` (missing ones empty) in that order, and times as
    UTC datetimes."""
    df = df.copy()
    for c in columns:
        if c not in df.columns:
            df[c] = None
    for c in ("time", *_EDGE_TIMES):
        if c in df.columns and not pd.api.types.is_datetime64_any_dtype(df[c]):
            df[c] = parse_times(df[c]) if len(df) else pd.Series(dtype="datetime64[ns, UTC]")
    return df[list(columns) + [c for c in df.columns if c not in columns]]


def nodes_from_records(records: list[dict]) -> pd.DataFrame:
    """Stage 1 storm dicts (stage1.process_frame) as a node table."""
    if not records:
        return empty_nodes()
    df = pd.DataFrame.from_records(records).rename(columns=_STAGE1_KEYS)
    return _with_types(df, NODE_COLUMNS)


def node_records(nodes: pd.DataFrame) -> list[dict]:
    """A node table as Stage 1 storm dicts (time as text), the rows Neo4jClient.save_nodes writes."""
    df = nodes[[c for c in STAGE1_COLUMNS if c in nodes.columns]].copy()
    df["time"] = format_times(df["time"])
    df = df.rename(columns={v: k for k, v in _STAGE1_KEYS.items()})
    return _native_records(df)


def edges_from_records(records: list[dict]) -> pd.DataFrame:
    """Stage 2 edge records (stage2.make_edge_record) as an edge table."""
    if not records:
        return empty_edges()
    df = pd.DataFrame.from_records(records).rename(columns=_STAGE2_KEYS)
    return _with_types(df, EDGE_COLUMNS)


def edge_records(edges: pd.DataFrame) -> list[dict]:
    """An edge table as Stage 2 edge records (times as text), the rows Neo4jClient.write_edges writes."""
    df = edges[list(EDGE_COLUMNS)].copy()
    for c in _EDGE_TIMES:
        df[c] = format_times(df[c])
    df = df.rename(columns={v: k for k, v in _STAGE2_KEYS.items()})
    return _native_records(df)


def stage2_nodes(nodes: pd.DataFrame) -> list[dict]:
    """The storms of one time step as Stage 2 reads them (Neo4jClient.fetch): dicts with id
    (label), app_id, time, cx / cy (centroid; NaN if missing) and cells, ordered by label."""
    if nodes.empty:
        return []
    nodes = nodes.sort_values("label", kind="stable")
    if nodes["node_id"].isna().any():
        bad = nodes[nodes["node_id"].isna()].iloc[0]
        raise RuntimeError(f"Node at time {bad['time']}, label {bad['label']} has no node_id "
                           "(app_id). Run Stage 1 before Stage 2.")
    return [
        {"id": int(label), "app_id": str(node_id), "time": t,
         "cx": np.nan if pd.isna(cx) else float(cx), "cy": np.nan if pd.isna(cy) else float(cy),
         "cells": [] if cells is None else cells}
        for label, node_id, t, cx, cy, cells in zip(
            nodes["label"], nodes["node_id"], nodes["time"], nodes["lon"], nodes["lat"], nodes["cells"])
    ]


def lineage_table(gid: dict[str, str], rid: dict[str, str],
                  ages: list[tuple[str, float, float]] | None = None) -> pd.DataFrame:
    """Stage 3's results as a table: node_id, lineage (Root_ID), branch (Global_ID) and, if
    `ages` (stage3.compute_ages_for_chunk) are given, age_min and relative_age."""
    df = pd.DataFrame({"node_id": list(gid), "lineage": [rid[a] for a in gid],
                       "branch": list(gid.values())})
    if ages is not None:
        age = pd.DataFrame(ages, columns=["node_id", "age_min", "relative_age"])
        df = df.merge(age, on="node_id", how="outer")
    return df


def _native_records(df: pd.DataFrame) -> list[dict]:
    """Rows as dicts of plain Python values (what the Neo4j driver takes); NaN in text columns
    becomes None."""
    records = df.to_dict("records")
    for r in records:
        for k, v in r.items():
            if isinstance(v, np.generic):
                r[k] = v.item()
            elif isinstance(v, np.ndarray):
                r[k] = v.tolist()
    return records
