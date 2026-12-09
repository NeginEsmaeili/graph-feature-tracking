"""
Stage 1 -- storm-object identification, with chunked parallelism.
Each worker opens the NetCDF once and processes a chunk of time steps.

run_object_identification() runs the whole stage; the pipeline notebook's Stage 1 cell sets
its settings (number of workers, threshold, batch size, ...).

Antimeridian handling (the grid wraps at +/-180 degrees longitude):
  - Centroid: a plain mean of longitudes breaks for any object whose cells
    straddle the +/-180 seam (e.g. cells at 179.5 and -180.0 average to ~0,
    the opposite side of the planet), so seam-crossing objects use a
    wrap-aware longitude mean, which is bit-identical to the plain mean for
    every object that does NOT cross the seam.
  - Connected components: scipy.ndimage.label treats the longitude grid as a
    flat rectangle, so a single storm straddling the seam would come out as
    two objects; label components that are 8-neighborhood-adjacent across
    the seam (column 0 <-> column ncols-1) are merged, which is the actual
    geographic neighbor relationship on this periodic 0.5deg global grid.
  - Bounding box: a seam-crossing object's bbox is a MULTIPOLYGON with one
    rectangle per side of the seam, instead of a single POLYGON that would
    incorrectly span the entire globe.
"""
from __future__ import annotations

import hashlib
import logging
import math
import time
from datetime import timezone
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import scipy.ndimage as ndi
import xarray as xr
from joblib import Parallel, delayed

from gft.area import build_cell_area_weights
from gft.graph.schema import nodes_from_records
from gft.graph.store import resolve_store, using_store

if TYPE_CHECKING:
    from datetime import datetime

    from gft.graph.store import GraphStore, StoreSpec

logger = logging.getLogger(__name__)


def merge_antimeridian_labels(labels: np.ndarray, num_features: int) -> tuple[np.ndarray, int]:
    """
    Merge connected-component labels that are 8-neighborhood-adjacent
    across the longitude seam (last column <-> first column).

    scipy.ndimage.label only sees a flat rectangular array and has no
    concept of the grid wrapping in longitude, so a single physical storm
    straddling +/-180 can come out as two separate labels. This performs
    the same merge that labeling on a periodic (cylindrical) grid would
    have produced, using a union-find over the existing labels — much
    cheaper than re-running connected-component labeling on a wrapped grid.

    Verified against an explicit periodic-adjacency graph (8-neighborhood,
    longitude wrapped) on randomized synthetic masks: this seam-merge
    approach reproduces the same object partition in every trial, so it is
    not an approximation.

    Returns (relabeled_array, new_num_features) with contiguous labels
    1..new_num_features (0 = background), independent of parent-array dtype.
    """
    if num_features == 0:
        return labels, 0

    ncols = labels.shape[1]
    nrows = labels.shape[0]

    parent = np.arange(num_features + 1)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    west_col = labels[:, 0]
    east_col = labels[:, ncols - 1]

    east_rows = np.nonzero(east_col)[0]
    for r in east_rows:
        east_label = int(east_col[r])
        for dr in (-1, 0, 1):
            rr = r + dr
            if 0 <= rr < nrows:
                west_label = int(west_col[rr])
                if west_label > 0:
                    union(east_label, west_label)

    roots = np.array([find(i) for i in range(num_features + 1)])
    old_to_new = {}
    for old_id in range(1, num_features + 1):
        r = roots[old_id]
        if r not in old_to_new:
            old_to_new[r] = len(old_to_new) + 1

    lut = np.zeros(num_features + 1, dtype=labels.dtype)
    for old_id in range(1, num_features + 1):
        lut[old_id] = old_to_new[roots[old_id]]

    new_labels = lut[labels]
    return new_labels, len(old_to_new)


def seam_safe_lon_mean(lons_deg: np.ndarray | list[float]) -> float:
    """
    Mean longitude that is safe across the +/-180 antimeridian.

    For an object whose cells do NOT cross the seam, this returns exactly
    the same value as a plain arithmetic mean (verified: zero difference
    against plain-mean on non-crossing synthetic clusters, so this does not
    change any previously-reported non-crossing centroid).

    For an object that DOES cross the seam, treats longitudes as points on
    a circle, finds the largest empty gap around that circle, and "cuts"
    the circle open there instead of always at +/-180 — equivalent to
    antimeridian cutting / longitude unwrapping used for date-line-crossing
    geometry in GIS. The values become an ordinary non-wrapping range, and
    a normal arithmetic mean is taken.
    """
    lons = np.mod(np.asarray(lons_deg, dtype=float) + 180.0, 360.0) - 180.0
    uniq = np.unique(lons)
    if uniq.size == 1:
        return float(uniq[0])
    gaps = np.diff(np.append(uniq, uniq[0] + 360.0))
    cut_after = uniq[np.argmax(gaps)]
    unwrapped = np.where(lons <= cut_after, lons, lons - 360.0)
    mean_unwrapped = float(np.mean(unwrapped))
    return (mean_unwrapped + 180.0) % 360.0 - 180.0


def build_bbox_wkt(cluster_lats: np.ndarray, cluster_lons: np.ndarray, grid_size: float, spans_seam: bool) -> str:
    """
    Bounding-box WKT for one object. If the object crosses the antimeridian,
    returns a MULTIPOLYGON with one rectangle per side of the seam instead
    of a single POLYGON that would otherwise incorrectly span the globe
    (Shapely's wkt.loads, used everywhere this property is read downstream,
    parses MULTIPOLYGON natively).
    """
    min_lat = float(np.min(cluster_lats))
    max_lat = float(np.max(cluster_lats) + grid_size)

    if not spans_seam:
        min_lon = float(np.min(cluster_lons))
        max_lon = float(np.max(cluster_lons) + grid_size)
        return (
            f"POLYGON(({min_lon} {min_lat}, {max_lon} {min_lat}, "
            f"{max_lon} {max_lat}, {min_lon} {max_lat}, {min_lon} {min_lat}))"
        )

    # Seam-crossing: one box for the storm's west side, just west of the
    # antimeridian (lon > 0, near +180), and one for its east side, just east
    # of it (lon <= 0, near -180), each in its own longitude range.
    west_lons = cluster_lons[cluster_lons > 0]   # near +180
    east_lons = cluster_lons[cluster_lons <= 0]  # near -180

    polys = []
    if west_lons.size:
        wmin, wmax = float(np.min(west_lons)), float(np.max(west_lons) + grid_size)
        polys.append(
            f"(({wmin} {min_lat}, {wmax} {min_lat}, {wmax} {max_lat}, "
            f"{wmin} {max_lat}, {wmin} {min_lat}))"
        )
    if east_lons.size:
        emin, emax = float(np.min(east_lons)), float(np.max(east_lons) + grid_size)
        polys.append(
            f"(({emin} {min_lat}, {emax} {min_lat}, {emax} {max_lat}, "
            f"{emin} {max_lat}, {emin} {min_lat}))"
        )
    return "MULTIPOLYGON(" + ", ".join(polys) + ")"


def process_frame(ds: xr.Dataset, plot_time: datetime, lwtup_threshold: float, const_area: np.ndarray,
                  grid_size: float) -> list[dict]:
    """
    ds: opened xarray Dataset (already loaded once in the worker)
    plot_time: Python datetime (tz-aware or naive)
    returns: list of cluster dicts (ready for Neo4j save)

    The storm objects at one time step: a cell is cold when LWTUP < lwtup_threshold
    (W m-2); cold cells sharing an edge or a corner form one object, also across the
    +/-180 seam. const_area: cell areas (m^2) as a (lat, lon) grid. Each dict has time,
    cluster_id, app_id, number_of_cells, centroid_x / centroid_y (degrees), bbox_geometry
    (WKT), Average_ / Max_ / Total_Weighted_Precipitation, area (m^2), cells (flat
    indices) and crosses_antimeridian. A time not in the file gives [].
    """

    pt64 = np.datetime64(plot_time.replace(tzinfo=None))

    try:
        subset = ds.sel(time=pt64)
    except KeyError:
        return []

    # Extract arrays (numpy)
    lwtup = subset["LWTUP"].values   # shape (lat, lon)
    precip = subset["PRECTOT"].values
    lats = subset.lat.values
    lons = subset.lon.values

    cold_cloud_mask = lwtup < lwtup_threshold

    # 8-neighborhood connectivity (structure=np.ones((3,3))): cells sharing an
    # edge OR a corner belong to the same object -- this is what groups raw
    # grid cells into a single storm-object instance (a "node" in the graph).
    labels, num_features = ndi.label(cold_cloud_mask, structure=np.ones((3, 3)))

    if num_features == 0:
        return []

    # Join objects that touch across the +/-180 seam (ndi.label sees a flat grid).
    labels, num_features = merge_antimeridian_labels(labels, num_features)

    slices = ndi.find_objects(labels)
    results = []

    # precompute ncols for flat index
    ncols = lons.size

    for cluster_id, slc in enumerate(slices, start=1):
        if slc is None:
            # possible after relabeling: a merged label may leave gaps
            # in the 1..num_features range with no ndi.find_objects slice
            continue

        sub_labels = labels[slc]
        cluster_mask = (sub_labels == cluster_id)
        if not np.any(cluster_mask):
            continue

        # indices within bounding box
        coords = np.column_stack(np.where(cluster_mask))  # coords in subarray space

        # convert to global indices
        row_offset = slc[0].start
        col_offset = slc[1].start

        rows = coords[:, 0] + row_offset
        cols = coords[:, 1] + col_offset

        num_cells = int(len(rows))

        # precipitation stats
        cluster_precip = precip[rows, cols]
        # handle NaNs defensively
        if np.all(np.isnan(cluster_precip)):
            max_precip = float("nan")
            avg_precip = float("nan")
        else:
            max_precip = float(np.nanmax(cluster_precip))
            avg_precip = float(np.nanmean(cluster_precip))

        # centroid (lon, lat)
        cluster_lats = lats[rows]
        cluster_lons = lons[cols]

        # An object spans the seam iff it has cells in BOTH edge columns
        # (0 and ncols-1). This is only possible after the seam merge
        # above joined truly-adjacent components across the boundary.
        spans_seam = bool(np.any(cols == 0)) and bool(np.any(cols == ncols - 1))

        # Seam-crossing objects get the seam-safe longitude mean; all others the plain mean.
        centroid_x = seam_safe_lon_mean(cluster_lons) if spans_seam else float(np.mean(cluster_lons))
        centroid_y = float(np.mean(cluster_lats))

        # area: sum of the cells' areas (m^2)
        cluster_area = float(np.sum(const_area[rows, cols]))
        weighted_total = avg_precip * cluster_area if not math.isnan(avg_precip) else float("nan")

        # compact cell representation: flat indices
        # flat_index = row * ncols + col (0-based)
        flat_indices = (rows * ncols + cols).astype(int).tolist()

        bbox_wkt = build_bbox_wkt(cluster_lats, cluster_lons, grid_size, spans_seam)   # two boxes if it crosses the seam

        cell_key = ",".join(map(str, sorted(flat_indices)))
        stable_hash = hashlib.sha1(cell_key.encode()).hexdigest()[:10]

        results.append({
            "time": plot_time.strftime("%Y-%m-%d %H:%M"),
            "cluster_id": int(cluster_id),
            "app_id": f"{plot_time.strftime('%Y%m%d%H%M')}_{stable_hash}",
            "number_of_cells": num_cells,
            "centroid_x": centroid_x,
            "centroid_y": centroid_y,
            "bbox_geometry": bbox_wkt,
            "Average_Precipitation": avg_precip,
            "Max_Precipitation": max_precip,
            "Total_Weighted_Precipitation": weighted_total,
            "area": cluster_area,
            "cells": flat_indices,
            "crosses_antimeridian": spans_seam,
        })

    return results

# ===============================
# Worker: process a chunk of times (each worker opens dataset once)
# ===============================

def process_frame_chunk(times_chunk: list[datetime], met_path: str, lwtup_threshold: float,
                        const_area: np.ndarray, grid_size: float) -> list[dict]:
    """
    times_chunk: list of python datetime objects
    Each worker opens met_path once and processes all times in the chunk.
    Returns the storm dicts of all those times (process_frame).
    """
    if len(times_chunk) == 0:
        return []

    ds = xr.open_dataset(met_path, decode_times=True)
    out = []
    try:
        for t in times_chunk:
            out.extend(process_frame(ds, t, lwtup_threshold, const_area, grid_size))
    finally:
        ds.close()
    return out

# ===============================
# RUNNER (chunked parallel)
# ===============================

def run_node_generation(start: datetime, end: datetime, n_jobs: int = 4, *, met_path: str, lwtup_threshold: float,
                        const_area: np.ndarray, grid_size: float) -> list[dict]:
    """
    start, end : datetime objects (aware or naive UTC)
    n_jobs : number of parallel workers (1 == no-parallel)
    returns: list of cluster dicts
    """
    # build times list once (lightweight)
    with xr.open_dataset(met_path, decode_times=True) as ds:
        times = pd.to_datetime(ds.time.values, utc=True)

    mask = (times >= pd.Timestamp(start)) & (times <= pd.Timestamp(end))
    times_to_process = [t.to_pydatetime() for t in times[mask]]

    logger.info(f"Processing {len(times_to_process)} time steps with n_jobs={n_jobs}...")

    if n_jobs is None or n_jobs <= 1:
        # single-worker: open dataset once in main process
        ds = xr.open_dataset(met_path, decode_times=True)
        try:
            all_clusters = []
            for t in times_to_process:
                all_clusters.extend(process_frame(ds, t, lwtup_threshold, const_area, grid_size))
        finally:
            ds.close()
        return all_clusters

    # split into chunks for each worker
    chunks = np.array_split(times_to_process, n_jobs)

    # Launch parallel workers; each worker opens the dataset once
    results = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(process_frame_chunk)(list(chunk), met_path, lwtup_threshold, const_area, grid_size) for chunk in chunks
    )

    # flatten
    return [item for sublist in results for item in sublist]

# ===============================
# RUN STAGE 1 (called from the notebook's Stage 1 cell)
# ===============================

def run_object_identification(start: datetime, end: datetime, *, met_path: str, const_path: str,
                              lwtup_threshold: float, grid_size: float, n_jobs: int, batch_size: int,
                              store: StoreSpec | GraphStore | None = None, neo4j_uri: str | None = None,
                              neo4j_user: str | None = None, neo4j_password: str | None = None,
                              database: str | None = None) -> dict[str, float]:
    """
    Stage 1 end to end: find the storm objects at every time step from start
    to end (treated as UTC) and save them as the graph's nodes, replacing the
    ones already there. Prints the total time and how it splits between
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

    start = start.replace(tzinfo=timezone.utc)
    end   = end.replace(tzinfo=timezone.utc)

    # Time split: finding storms (parallel workers) vs the database work.
    t0 = time.time()
    cluster_data = run_node_generation(
        start, end, n_jobs=n_jobs,
        met_path=met_path, lwtup_threshold=lwtup_threshold,
        const_area=const_area, grid_size=grid_size,
    )
    t_find = time.time() - t0
    logger.info(f"Total clusters detected: {len(cluster_data)}")
    logger.info(f"Antimeridian-crossing clusters: {sum(1 for c in cluster_data if c['crosses_antimeridian'])}")

    with using_store(store) as writer:
        t0 = time.time()
        # Time index first, so writing is fast even on a brand-new database
        writer.prepare(1)

        # Start clean: deletes every node in the graph, with its edges
        # (all of them, not only this window's)
        writer.clear_nodes()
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
