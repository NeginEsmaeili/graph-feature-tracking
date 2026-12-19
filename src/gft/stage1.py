"""
Stage 1 -- storm-object identification, with chunked parallelism.
Each worker opens the NetCDF once and processes a chunk of time steps.

run_object_identification() runs the whole stage; the pipeline notebook's Stage 1 cell sets
its settings (number of workers, threshold, batch size, ...).

A cell is cold when LWTUP < lwtup_threshold, and cold cells sharing an edge or a corner form
one storm object. Every cell is weighted by its exact spherical area (gft.area, the same
areas Stage 2's overlaps use):
  - area: the sum of the cells' areas;
  - centroid: the area-weighted mean of the cells' unit vectors;
  - Average_Precipitation: the area-weighted mean; Total_Weighted_Precipitation: the sum of
    precipitation times area (the precipitation rate integrated over the storm);
  - bbox_geometry: the bounds of the storm's cells out to their edges, half a grid step
    from the cell centers (latitudes within the poles).

Antimeridian handling (a grid that goes around the globe wraps at +/-180 degrees longitude):
  - Connected components: scipy.ndimage.label treats the longitude grid as a
    flat rectangle, so a single storm straddling the seam would come out as
    two objects; label components that are 8-neighborhood-adjacent across
    the seam (column 0 <-> column ncols-1) are merged, which is the actual
    geographic neighbor relationship on this periodic 0.5deg global grid.
    On a regional grid the first and last columns are not neighbors.
  - Centroid: a plain mean of longitudes breaks for any object whose cells
    straddle the +/-180 seam (e.g. cells at 179.5 and -180.0 average to ~0,
    the opposite side of the planet); the mean of the cells' unit vectors has
    no seam, so such an object's centroid lies next to it.
  - Bounding box: an object whose cells reach across the seam (counting the
    cells' edges: the cell centered at -180.0 spans -180.25 to -179.75) gets a
    MULTIPOLYGON with one rectangle per side of the seam, instead of a single
    POLYGON that would incorrectly span the entire globe.
"""
from __future__ import annotations

import functools
import hashlib
import logging
import time
from datetime import timezone
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import scipy.ndimage as ndi
import xarray as xr
from joblib import Parallel, delayed

from gft.area import build_cell_area_weights
from gft.graph.schema import TIME_FMT, nodes_from_records
from gft.graph.store import clear_window, resolve_store, using_store

if TYPE_CHECKING:
    from datetime import datetime

    from gft.graph.store import GraphStore, StoreSpec

logger = logging.getLogger(__name__)

# A grid goes around the globe when its columns span 360 degrees, within this tolerance.
_AROUND_TOLERANCE = 1e-6


def utc_naive(t: datetime | pd.Timestamp) -> np.datetime64:
    """A time as the naive UTC datetime64 the data file uses (aware times converted to UTC)."""
    stamp = pd.Timestamp(t)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert("UTC").tz_localize(None)
    return np.datetime64(stamp.to_datetime64())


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


def unit_vectors(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """
    Earth-centered unit vectors (x, y, z) of every cell of a lat x lon grid,
    shape (nlat * nlon, 3), flattened in row-major order (row * ncols + col).
    Computed once per grid (the grid is the same at every time step).
    """
    lats, lons = np.asarray(lats, dtype=float), np.asarray(lons, dtype=float)
    return _grid_unit_vectors(lats.tobytes(), lons.tobytes())


@functools.lru_cache(maxsize=4)
def _grid_unit_vectors(lat_bytes: bytes, lon_bytes: bytes) -> np.ndarray:
    """unit_vectors of the grid whose float64 latitudes and longitudes are these bytes."""
    lon_grid, lat_grid = np.meshgrid(np.frombuffer(lon_bytes), np.frombuffer(lat_bytes))
    lon = np.radians(lon_grid.ravel())
    lat = np.radians(lat_grid.ravel())
    vectors = np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    vectors.flags.writeable = False     # shared by every call on this grid
    return vectors


def vectors_to_lon_lat(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Longitudes and latitudes (degrees) of Earth-centered vectors, shape (n, 3)."""
    lon = np.degrees(np.arctan2(vectors[:, 1], vectors[:, 0]))
    lat = np.degrees(np.arctan2(vectors[:, 2], np.hypot(vectors[:, 0], vectors[:, 1])))
    return lon, lat


def cell_lon_edges(cluster_lons: np.ndarray, grid_size: float) -> tuple[np.ndarray, np.ndarray]:
    """
    West and east edges (degrees) of cells centered at cluster_lons, half a grid
    step from their centers, with the centers taken in [-180, 180): a cell
    centered within half a step of +/-180 has an edge beyond it.
    """
    centers = (np.asarray(cluster_lons, dtype=float) + 180.0) % 360.0 - 180.0
    half = grid_size / 2
    return centers - half, centers + half


def crosses_antimeridian(cluster_lons: np.ndarray, grid_size: float) -> bool:
    """
    Whether an object's cells, out to their edges, reach across +/-180: one of
    its cells straddles the seam, or cells on both sides of the grid's
    first/last columns (joined by merge_antimeridian_labels) meet at it.
    """
    west, east = cell_lon_edges(cluster_lons, grid_size)
    straddles = bool(np.any(west < -180.0)) or bool(np.any(east > 180.0))
    meets = bool(np.any(east >= 180.0)) and bool(np.any(west <= -180.0))
    return straddles or meets


def _box_wkt(min_lon: float, min_lat: float, max_lon: float, max_lat: float) -> str:
    """One WKT rectangle ring."""
    return (
        f"(({min_lon} {min_lat}, {max_lon} {min_lat}, "
        f"{max_lon} {max_lat}, {min_lon} {max_lat}, {min_lon} {min_lat}))"
    )


def build_bbox_wkt(cluster_lats: np.ndarray, cluster_lons: np.ndarray, grid_size: float, spans_seam: bool) -> str:
    """
    Bounding-box WKT for one object: the bounds of its cells out to their
    edges, half a grid step from the cell centers (latitudes within the
    poles). If the object crosses the antimeridian (crosses_antimeridian),
    returns a MULTIPOLYGON with one rectangle per side of the seam instead
    of a single POLYGON that would otherwise incorrectly span the globe
    (Shapely's wkt.loads, used everywhere this property is read downstream,
    parses MULTIPOLYGON natively).
    """
    half = grid_size / 2
    south = np.clip(np.asarray(cluster_lats, dtype=float) - half, -90.0, 90.0)
    north = np.clip(np.asarray(cluster_lats, dtype=float) + half, -90.0, 90.0)
    west, east = cell_lon_edges(cluster_lons, grid_size)

    if not spans_seam:
        return "POLYGON" + _box_wkt(float(np.min(west)), float(np.min(south)),
                                    float(np.max(east)), float(np.max(north)))

    # Seam-crossing: one box for the storm's west side, just west of the
    # antimeridian (near +180), and one for its east side, just east of it
    # (near -180), each in its own longitude range. A cell straddling the
    # seam is cut there, with one piece on each side.
    over_west, over_east = west < -180.0, east > 180.0      # straddles -180 / +180
    cut = over_west | over_east
    piece_west = np.concatenate([np.where(over_west, -180.0, west),
                                 np.where(over_west, west + 360.0, -180.0)[cut]])
    piece_east = np.concatenate([np.where(over_east, 180.0, east),
                                 np.where(over_west, 180.0, east - 360.0)[cut]])
    piece_south = np.concatenate([south, south[cut]])
    piece_north = np.concatenate([north, north[cut]])

    near_plus_180 = (piece_west + piece_east) / 2 > 0
    polys = []
    for side in (near_plus_180, ~near_plus_180):           # near +180 first
        if side.any():
            polys.append(_box_wkt(float(np.min(piece_west[side])), float(np.min(piece_south[side])),
                                  float(np.max(piece_east[side])),
                                  float(np.max(piece_north[side]))))
    return "MULTIPOLYGON(" + ", ".join(polys) + ")"


def process_frame(ds: xr.Dataset, plot_time: datetime, lwtup_threshold: float, const_area: np.ndarray,
                  grid_size: float) -> list[dict]:
    """
    ds: opened xarray Dataset (already loaded once in the worker)
    plot_time: Python datetime (tz-aware, or naive UTC)
    returns: list of cluster dicts (ready for Neo4j save)

    The storm objects at one time step: a cell is cold when LWTUP < lwtup_threshold
    (W m-2); cold cells sharing an edge or a corner form one object, also across the
    +/-180 seam when the grid goes around the globe. const_area: cell areas (m^2) as a
    (lat, lon) grid. Each dict has time, cluster_id, app_id, number_of_cells, centroid_x /
    centroid_y (degrees), bbox_geometry (WKT), Average_ / Max_ / Total_Weighted_Precipitation,
    area (m^2), cells (flat indices) and crosses_antimeridian. A time not in the file gives [].
    """

    pt64 = utc_naive(plot_time)
    when = pd.Timestamp(pt64)

    try:
        subset = ds.sel(time=pt64)
    except KeyError:
        return []

    # Extract arrays (numpy)
    lwtup = subset["LWTUP"].values   # shape (lat, lon)
    precip = np.asarray(subset["PRECTOT"].values, dtype=float)
    lats = subset.lat.values
    lons = subset.lon.values

    cold_cloud_mask = lwtup < lwtup_threshold

    # 8-neighborhood connectivity (structure=np.ones((3,3))): cells sharing an
    # edge OR a corner belong to the same object -- this is what groups raw
    # grid cells into a single storm-object instance (a "node" in the graph).
    labels, num_features = ndi.label(cold_cloud_mask, structure=np.ones((3, 3)))

    if num_features == 0:
        return []

    # Join objects that touch across the +/-180 seam (ndi.label sees a flat grid),
    # only when the grid goes around the globe in longitude.
    if lons.size * grid_size >= 360.0 - _AROUND_TOLERANCE:
        labels, num_features = merge_antimeridian_labels(labels, num_features)

    # Area-weighted sums over each object's cells, added in the cells' row-major order
    # (np.bincount), so every run gives the same values to the last bit.
    labelled = np.flatnonzero(labels)                 # flat indices of the objects' cells
    cell_labels = labels.ravel()[labelled]
    cell_area = const_area.ravel()[labelled]

    def per_object(weights: np.ndarray) -> np.ndarray:
        return np.bincount(cell_labels, weights=weights, minlength=num_features + 1)[1:]

    cluster_areas = per_object(cell_area)
    vectors = unit_vectors(lats, lons)[labelled] * cell_area[:, None]
    centroid_lons, centroid_lats = vectors_to_lon_lat(
        np.column_stack([per_object(vectors[:, axis]) for axis in range(3)]))
    # precipitation: cells without a value (NaN) are left out
    cell_precip = precip.ravel()[labelled]
    has_precip = np.isfinite(cell_precip)
    precip_integrals = per_object(np.where(has_precip, cell_precip * cell_area, 0.0))
    precip_areas = per_object(np.where(has_precip, cell_area, 0.0))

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
        k = cluster_id - 1

        # precipitation stats: area-weighted mean, maximum, and the integral (sum of
        # precipitation x cell area); NaN if no cell has a value
        cluster_precip = precip[rows, cols]
        if np.all(np.isnan(cluster_precip)):
            max_precip = float("nan")
            avg_precip = float("nan")
            weighted_total = float("nan")
        else:
            max_precip = float(np.nanmax(cluster_precip))
            avg_precip = float(precip_integrals[k] / precip_areas[k])
            weighted_total = float(precip_integrals[k])

        cluster_lats = lats[rows]
        cluster_lons = lons[cols]

        spans_seam = crosses_antimeridian(cluster_lons, grid_size)

        # compact cell representation: flat indices
        # flat_index = row * ncols + col (0-based)
        flat_indices = (rows * ncols + cols).astype(int).tolist()

        bbox_wkt = build_bbox_wkt(cluster_lats, cluster_lons, grid_size, spans_seam)   # two boxes if it crosses the seam

        cell_key = ",".join(map(str, sorted(flat_indices)))
        stable_hash = hashlib.sha1(cell_key.encode()).hexdigest()[:10]

        results.append({
            "time": when.strftime(TIME_FMT),
            "cluster_id": int(cluster_id),
            "app_id": f"{when.strftime('%Y%m%d%H%M')}_{stable_hash}",
            "number_of_cells": num_cells,
            "centroid_x": float(centroid_lons[k]),
            "centroid_y": float(centroid_lats[k]),
            "bbox_geometry": bbox_wkt,
            "Average_Precipitation": avg_precip,
            "Max_Precipitation": max_precip,
            "Total_Weighted_Precipitation": weighted_total,
            "area": float(cluster_areas[k]),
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
    start, end : datetime objects (aware, or naive UTC)
    n_jobs : number of parallel workers (1 == no-parallel)
    returns: list of cluster dicts
    """
    # build times list once (lightweight)
    with xr.open_dataset(met_path, decode_times=True) as ds:
        times = pd.DatetimeIndex(ds.time.values)

    mask = (times >= utc_naive(start)) & (times <= utc_naive(end))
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
        const_area=const_area, grid_size=grid_size,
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
