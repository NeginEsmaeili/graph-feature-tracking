"""
Stage 1 -- storm-object identification, with chunked parallelism.
Each worker opens the NetCDF once and processes a chunk of time steps.

run_object_identification() runs the whole stage; the pipeline notebook's Stage 1 cell sets
its settings (number of workers, threshold, batch size, ...).

The storms are found by TAT-C (tatc.preprocess.find_features): a cell is cold when
LWTUP < lwtup_threshold, and cold cells sharing an edge or a corner form one storm object,
also across the +/-180 antimeridian when the grid goes around the globe. Every cell is
weighted by its exact spherical area (gft.area, the same areas Stage 2's overlaps use), given
to TAT-C as the mask's `cell_area` coordinate:
  - area: the sum of the cells' areas;
  - centroid: the area-weighted mean of the cells' unit vectors (so a storm across the
    antimeridian gets a centroid next to it, not on the other side of the planet);
  - Average_Precipitation: the area-weighted mean; Total_Weighted_Precipitation: the sum of
    precipitation times area (the precipitation rate integrated over the storm);
  - bbox_geometry: the bounds of the polygon of the storm's cells (cell edges halfway
    between the cell centers); one rectangle per side for a storm across the antimeridian.
"""
from __future__ import annotations

import hashlib
import logging
import time
from datetime import timedelta, timezone
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import xarray as xr
from joblib import Parallel, delayed

from gft.area import build_cell_area_weights
from gft.graph.schema import TIME_FMT, nodes_from_records
from gft.graph.store import clear_window, resolve_store, using_store

if TYPE_CHECKING:
    from datetime import datetime

    from gft.graph.store import GraphStore, StoreSpec

logger = logging.getLogger(__name__)

# Time steps given to one find_features call (bounds a worker's memory on the global grid).
FRAMES_PER_CALL = 48
# Each feature's frame duration (TAT-C needs one for a single time step); the graph keeps only
# the time step, not the frame, so its value does not change any node.
FRAME_DURATION = timedelta(hours=1)
# Within this distance (degrees) of +/-180, a polygon part touches the antimeridian.
_SEAM_TOLERANCE = 1e-9


def utc_naive(t: datetime | pd.Timestamp) -> np.datetime64:
    """A time as the naive UTC datetime64 the data file uses (aware times converted to UTC)."""
    stamp = pd.Timestamp(t)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert("UTC").tz_localize(None)
    return np.datetime64(stamp.to_datetime64())


def _box_wkt(bounds: tuple[float, float, float, float]) -> str:
    """One WKT rectangle ring from (min lon, min lat, max lon, max lat)."""
    x0, y0, x1, y1 = (float(v) for v in bounds)
    return f"(({x0} {y0}, {x1} {y0}, {x1} {y1}, {x0} {y1}, {x0} {y0}))"


def bbox_wkt(geometry) -> tuple[str, bool]:
    """The bounding box of a storm's polygon as WKT, and whether the polygon crosses the
    antimeridian. Across the antimeridian (TAT-C splits the polygon there), a MULTIPOLYGON
    with one rectangle per side, the side near +180 first; otherwise one POLYGON."""
    parts = list(getattr(geometry, "geoms", [geometry]))
    crosses = (any(p.bounds[2] >= 180 - _SEAM_TOLERANCE for p in parts)
               and any(p.bounds[0] <= -180 + _SEAM_TOLERANCE for p in parts))
    if not crosses:
        return "POLYGON" + _box_wkt(geometry.bounds), False
    boxes = []
    for side in ([p for p in parts if p.centroid.x > 0], [p for p in parts if p.centroid.x <= 0]):
        if side:
            b = np.array([p.bounds for p in side])
            boxes.append(_box_wkt((b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max())))
    return "MULTIPOLYGON(" + ", ".join(boxes) + ")", True


def _cells_by_label(labels: np.ndarray) -> dict[int, list[int]]:
    """The flat indices (row * ncols + col, ascending) of the cells of each label of one frame."""
    flat = labels.ravel()
    index = np.flatnonzero(flat)
    label = flat[index]
    order = np.argsort(label, kind="stable")
    bounds = np.flatnonzero(np.diff(label[order])) + 1
    return {int(label[g[0]]): index[g].tolist() for g in np.split(order, bounds) if len(g)}


def find_storms(ds: xr.Dataset, times: list[datetime], lwtup_threshold: float,
                const_area: np.ndarray) -> list[dict]:
    """
    The storm objects at the given times of an open dataset (LWTUP and PRECTOT over time, lat,
    lon); times not in the file are skipped. const_area: cell areas (m^2) as a (lat, lon) grid
    in the file's order. Returns one dict per storm, ordered by time then cluster_id: time,
    cluster_id (label in its time step, 1, 2, ...), app_id (time + hash of the cells),
    number_of_cells, centroid_x / centroid_y (degrees), bbox_geometry (WKT),
    Average_ / Max_ / Total_Weighted_Precipitation, area (m^2), cells (flat indices) and
    crosses_antimeridian.
    """
    # pylint: disable=import-outside-toplevel
    from tatc.preprocess import find_features

    in_file = set(ds["time"].values)
    wanted = [t for t in dict.fromkeys(utc_naive(t) for t in times) if t in in_file]
    records = []
    for b in range(0, len(wanted), FRAMES_PER_CALL):
        subset = ds.sel(time=wanted[b:b + FRAMES_PER_CALL])
        lwtup = subset["LWTUP"]
        mask = (lwtup < lwtup_threshold).assign_coords(cell_area=(lwtup.dims[1:], const_area))
        features, labels = find_features(
            mask, variables={"PRECTOT": subset["PRECTOT"]}, reductions=("mean", "max", "integral"),
            frame_duration=FRAME_DURATION, connectivity=2, return_labels=True,
        )
        labels = labels.transpose("time", *lwtup.dims[1:]).to_numpy()
        for frame, group in features.groupby("frame", sort=True):
            cells = _cells_by_label(labels[frame])
            for row in group.itertuples(index=False):
                flat = cells[int(row.label)]
                when = pd.Timestamp(row.time)
                stable_hash = hashlib.sha1(",".join(map(str, flat)).encode()).hexdigest()[:10]
                bbox, crosses = bbox_wkt(row.geometry)
                records.append({
                    "time": when.strftime(TIME_FMT),
                    "cluster_id": int(row.label),
                    "app_id": f"{when.strftime('%Y%m%d%H%M')}_{stable_hash}",
                    "number_of_cells": int(row.n_cells),
                    "centroid_x": float(row.lon),
                    "centroid_y": float(row.lat),
                    "bbox_geometry": bbox,
                    "Average_Precipitation": float(row.mean_PRECTOT),
                    "Max_Precipitation": float(row.max_PRECTOT),
                    "Total_Weighted_Precipitation": float(row.integral_PRECTOT),
                    "area": float(row.area_m2),
                    "cells": flat,
                    "crosses_antimeridian": crosses,
                })
    return records


def process_frame(ds: xr.Dataset, plot_time: datetime, lwtup_threshold: float,
                  const_area: np.ndarray) -> list[dict]:
    """The storm objects at one time step (find_storms); a time not in the file gives []."""
    return find_storms(ds, [plot_time], lwtup_threshold, const_area)

# ===============================
# Worker: process a chunk of times (each worker opens dataset once)
# ===============================

def process_frame_chunk(times_chunk: list[datetime], met_path: str, lwtup_threshold: float,
                        const_area: np.ndarray) -> list[dict]:
    """
    times_chunk: list of python datetime objects
    Each worker opens met_path once and processes all times in the chunk.
    Returns the storm dicts of all those times (find_storms).
    """
    if len(times_chunk) == 0:
        return []
    with xr.open_dataset(met_path, decode_times=True) as ds:
        return find_storms(ds, list(times_chunk), lwtup_threshold, const_area)

# ===============================
# RUNNER (chunked parallel)
# ===============================

def run_node_generation(start: datetime, end: datetime, n_jobs: int = 4, *, met_path: str, lwtup_threshold: float,
                        const_area: np.ndarray) -> list[dict]:
    """
    start, end : datetime objects (aware, or naive UTC)
    n_jobs : number of parallel workers (1 == no-parallel)
    returns: list of cluster dicts
    """
    with xr.open_dataset(met_path, decode_times=True) as ds:
        times = pd.DatetimeIndex(ds.time.values)

    times_to_process = [t.to_pydatetime() for t in times[(times >= utc_naive(start)) & (times <= utc_naive(end))]]

    logger.info(f"Processing {len(times_to_process)} time steps with n_jobs={n_jobs}...")

    if n_jobs is None or n_jobs <= 1:
        return process_frame_chunk(times_to_process, met_path, lwtup_threshold, const_area)

    # split into chunks for each worker
    chunks = np.array_split(np.array(times_to_process, dtype=object), n_jobs)

    # Launch parallel workers; each worker opens the dataset once
    results = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(process_frame_chunk)(list(chunk), met_path, lwtup_threshold, const_area) for chunk in chunks
    )

    # flatten
    return [item for sublist in results for item in sublist]

# ===============================
# RUN STAGE 1 (called from the notebook's Stage 1 cell)
# ===============================

def run_object_identification(start: datetime, end: datetime, *, met_path: str, const_path: str,
                              lwtup_threshold: float, grid_size: float, n_jobs: int, batch_size: int,
                              clear_scope: str = "all", store: StoreSpec | GraphStore | None = None, neo4j_uri: str | None = None,
                              neo4j_user: str | None = None, neo4j_password: str | None = None,
                              database: str | None = None) -> dict[str, float]:
    """
    Stage 1 end to end: find the storm objects at every time step from start
    to end (naive times are UTC) and save them as the graph's nodes, replacing the
    ones already there: all of them (clear_scope "all", with a warning if some are
    outside the window) or those of the window ("window"). Prints the total time and how it splits between
    finding storms and the database work, and returns those times (seconds)
    as a dict. The graph is kept in `store` (gft.graph: a MemoryStore, a
    ParquetSpec, a Neo4jSpec), or else in the Neo4j database the neo4j_*
    settings and `database` name (ClusterRaw nodes), as the paper's pipeline does.
    """
    store = resolve_store(store, neo4j_uri=neo4j_uri, neo4j_user=neo4j_user,
                          neo4j_password=neo4j_password, database=database)
    # Area note: cell areas are computed from the latitude (src/gft/area.py). The G5NR constants
    # file's 'agrid_cell_area' is the native ~7 km cell area, not the 0.5-degree cell area.
    logger.debug("Computing the analytic (spherical) cell areas ...")
    weights_flat, nlat, nlon = build_cell_area_weights(const_path, grid_size)
    const_area = weights_flat.reshape(nlat, nlon)   # same analytic areas Stage 2 uses, as a (lat, lon) grid
    logger.debug(f"CONST_AREA computed analytically: {const_area.shape}")

    start_time = time.time()

    # naive times are UTC; aware times are converted to UTC
    start, end = (pd.Timestamp(utc_naive(t)).tz_localize(timezone.utc).to_pydatetime() for t in (start, end))

    # Time split: finding storms (parallel workers) vs the database work.
    t0 = time.time()
    cluster_data = run_node_generation(
        start, end, n_jobs=n_jobs,
        met_path=met_path, lwtup_threshold=lwtup_threshold,
        const_area=const_area,
    )
    t_find = time.time() - t0
    logger.info(f"Total clusters detected: {len(cluster_data)}")
    logger.info(f"Antimeridian-crossing clusters: {sum(1 for c in cluster_data if c['crosses_antimeridian'])}")

    with using_store(store) as writer:
        t0 = time.time()
        # Time index and the app_id uniqueness constraint first (Neo4j), so writing is fast even on a
        # brand-new database and a duplicate app_id is refused
        writer.prepare(1)

        # Start clean: deletes the old nodes with their edges, every one (clear_scope "all") or
        # those of this window ("window")
        clear_window(writer, "nodes", start, end, clear_scope)
        t_db_setup = time.time() - t0

        # write the storm nodes (timed on its own; Experiment 3 times the computing without it)
        t0 = time.time()
        writer.write_nodes(nodes_from_records(cluster_data), batch_size=batch_size)
        writer.flush()
        t_db_write = time.time() - t0

    end_time = time.time()
    elapsed = end_time - start_time

    hours = int(elapsed // 3600)
    minutes = int((elapsed % 3600) // 60)
    seconds = elapsed % 60

    logger.info("======================================")
    logger.info(f"Time window: {start.strftime('%Y-%m-%d %H:%M')} → {end.strftime('%Y-%m-%d %H:%M')}")
    logger.info(f"Stage 1 completed in {hours}h {minutes}m {seconds:.2f}s")
    logger.info(f"  {t_find:7.2f}s  finding storms (n_jobs={n_jobs}): reading the data file + computing")
    logger.info(f"  {t_db_setup:7.2f}s  database setup: index + clearing old nodes")
    logger.info(f"  {t_db_write:7.2f}s  writing nodes to the graph store")
    logger.info("======================================")

    return {"total": elapsed, "find_storms": t_find, "db_setup": t_db_setup, "db_write": t_db_write}
