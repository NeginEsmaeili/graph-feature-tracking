"""Sampling OSSE -- which storm objects one sun-synchronous satellite would observe.

Demonstration of the GFT graph (paper Figures 3 and 4). The storm objects of a
region, with their Stage 3 lineage IDs and ages, are exported from the graph.
For each satellite design (LTAN x true anomaly), TAT-C 3.9
(tatc.analysis.collect_feature_observations) samples the satellite's rectangular
footprint every OBS_SAMPLE_STEP_SECONDS over each storm's polygon while the storm
exists (its node's interval, centered on G5NR's hourly time stamps); a storm counts
as observed when more than MIN_VIEWED_FRACTION of its polygon is viewed. Footprints
are computed on the WGS-84 ellipsoid.

scripts/OSSE.ipynb runs the steps in this order; each saves its result in one
output folder:
  export_truth_storms()                              -> TRUTH_NODES_CSV, TRUTH_LINEAGES_CSV,
                                                        TRUTH_LINEAGES_LONG_CSV (+ prints the
                                                        subset numbers the paper reports)
  plot_temporal_lineage_age_density_shifted_linear() -> Figure 3
  run_sampling_sweep()                               -> SUMMARY_CSV, STATS_CSV, RUNTIME_CSV
  plot_node_observability_by_ltan()                  -> Figure 4

Every OSSE setting (region, time window, orbit, swath, sampling) is passed in
from the notebook; this module has no built-in scientific defaults.
"""
from __future__ import annotations

import logging
import os
from datetime import time
from time import perf_counter
from typing import TYPE_CHECKING

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from matplotlib.path import Path
from matplotlib.transforms import Affine2D
import shapely
from tatc import utils
from tatc.analysis import collect_feature_observations
from tatc.schemas import PointedInstrument, Satellite, SunSynchronousOrbit
from tatc.utils import split_polygon

from gft.graph.schema import TIME_FMT
from gft.graph.store import resolve_store, using_store

if TYPE_CHECKING:
    from datetime import datetime

    from gft.graph.store import GraphStore, StoreSpec

logger = logging.getLogger(__name__)

# File names inside the OSSE output folder.
TRUTH_NODES_CSV = "truth_nodes_southwest.csv"
TRUTH_LINEAGES_CSV = "truth_lineage_lifetime.csv"
TRUTH_LINEAGES_LONG_CSV = "truth_lineage_lifetime_long.csv"
SUMMARY_CSV = "summary_by_design_all_ltan_true_anomaly.csv"
STATS_CSV = "stats_by_ltan_true_anomaly.csv"
RUNTIME_CSV = "runtime_by_design_all_ltan_true_anomaly.csv"
FIG3_PNG = "temporal_lineage_age_density_all_shifted_linear.png"
FIG4_PNG = "expected_node_observability_by_ltan_mean_sem_colorful.png"
FIG4_PDF = "expected_node_observability_by_ltan_mean_sem_colorful.pdf"

# Coordinates of every geometry here: longitude/latitude. TAT-C computes each footprint on the
# WGS-84 ellipsoid and returns it in these coordinates, and the region and the storm polygons are
# given in them, so no map projection is involved.
GEO_CRS = "EPSG:4326"


# ==========================================================
# SMALL HELPERS
# ==========================================================

def format_ltan_minutes(ltan_minutes: int) -> str:
    """An LTAN given in minutes after midnight as "HH:MM" (wraps past 24 h)."""
    total_minutes = int(ltan_minutes) % (24 * 60)
    hh = total_minutes // 60
    mm = total_minutes % 60
    return f"{hh:02d}:{mm:02d}"


def ltan_minutes_to_time_obj(ltan_minutes: int) -> time:
    """An LTAN given in minutes after midnight as a datetime.time (wraps past 24 h)."""
    total_minutes = int(ltan_minutes) % (24 * 60)
    hh = total_minutes // 60
    mm = total_minutes % 60
    return time(hh, mm)


# ==========================================================
# STEP 1: EXPORT STORMS FROM THE GRAPH
# ==========================================================

# The storm columns of the truth table (TRUTH_NODES_CSV): graph node column -> name in the table
TRUTH_COLUMNS = {
    "node_id": "app_id", "time": "time", "label": "cluster_id", "lon": "lon", "lat": "lat",
    "lineage": "Root_ID", "branch": "Global_ID", "n_cells": "number_of_cells", "area_m2": "area",
    "mean_PRECTOT": "Average_Precipitation", "max_PRECTOT": "Max_Precipitation",
    "integral_PRECTOT": "Total_Weighted_Precipitation", "relative_age": "relative_age",
    "age_min": "absolute_age_min",
}


def read_region_storms(graph: GraphStore, *, start_time: str, end_time: str,
                       region: tuple[float, float, float, float],
                       grid: tuple[np.ndarray, np.ndarray] | None = None) -> tuple[pd.DataFrame, int]:
    """The storms whose centroid is inside region (lon_min, lon_max, lat_min, lat_max) with time
    from start_time to end_time (inclusive), as the truth table (TRUTH_COLUMNS, time as text,
    ordered by time and label), and the number of edges with both storms among them. Given the
    grid (its latitudes and longitudes, read_grid), also each storm's polygon (`geometry`, WKT;
    storm_polygons)."""
    columns = list(TRUTH_COLUMNS) + (["cells"] if grid is not None else [])
    nodes = graph.read_nodes(start=start_time, end=end_time, bbox=region, columns=columns)
    nodes = nodes.sort_values(["time", "label"], kind="stable")
    ids = nodes["node_id"].tolist()
    n_edges = len(graph.read_edges(parents=ids, children=ids)) if ids else 0
    truth_df = nodes[list(TRUTH_COLUMNS)].rename(columns=TRUTH_COLUMNS).reset_index(drop=True)
    if grid is not None:
        polygons = storm_polygons(nodes["cells"], nodes["lon"].to_numpy(), *grid)
        truth_df["geometry"] = shapely.to_wkt(polygons, rounding_precision=-1)
    truth_df["time"] = truth_df["time"].dt.strftime(TIME_FMT)
    for c in ("relative_age", "absolute_age_min"):
        truth_df[c] = truth_df[c].astype(float)      # missing stays missing (not 0: Stage 3 not run)
        if truth_df[c].isna().any():
            logger.warning(f"{int(truth_df[c].isna().sum())} of {len(truth_df)} storms have no {c} "
                           "(run Stage 3 first).")
    return truth_df, n_edges


def export_truth_storms(output_dir: str, *, start_time: str, end_time: str,
                        region: tuple[float, float, float, float], min_lineage_node_count: int,
                        grid_path: str, store: StoreSpec | GraphStore | None = None, neo4j_uri: str | None = None,
                        neo4j_user: str | None = None, neo4j_password: str | None = None,
                        database: str | None = None) -> pd.DataFrame:
    """Reads the storm objects of the region (lon_min, lon_max, lat_min, lat_max) between
    start_time and end_time from the graph (`store`, or else the Neo4j database of the neo4j_*
    settings), with lineage IDs, ages and polygons (of their cells, on the grid of the data
    file grid_path), and saves to output_dir:
    TRUTH_NODES_CSV (the storms), TRUTH_LINEAGES_CSV (lifetime and size of every lineage) and
    TRUTH_LINEAGES_LONG_CSV (lineages with at least min_lineage_node_count storms). Prints the
    subset numbers the paper reports (see truth_subset_summary). Read-only on the graph."""
    truth_start = perf_counter()
    spec = resolve_store(store, neo4j_uri=neo4j_uri, neo4j_user=neo4j_user,
                         neo4j_password=neo4j_password, database=database)
    with using_store(spec) as graph:
        truth_df, n_edges = read_region_storms(graph, start_time=start_time, end_time=end_time, region=region,
                                               grid=read_grid(grid_path))

    if truth_df.empty:
        raise RuntimeError(
            "No truth nodes were returned. Check the graph store, time window, and region bounds."
        )

    truth_df["time_dt"] = pd.to_datetime(truth_df["time"], format=TIME_FMT, utc=True)
    truth_df["time_key"] = truth_df["time_dt"].dt.strftime(TIME_FMT)

    missing_root = truth_df["Root_ID"].isna().sum()
    if missing_root > 0:
        raise RuntimeError(
            f"{missing_root} truth nodes have missing Root_ID. Run Stage 3 before running the sampling OSSE."
        )

    truth_export_elapsed = perf_counter() - truth_start

    truth_path = os.path.join(output_dir, TRUTH_NODES_CSV)
    truth_df.to_csv(truth_path, index=False)

    lineage_truth_df = compute_truth_lineage_table(truth_df)
    lineage_truth_long_df = lineage_truth_df[
        lineage_truth_df["lineage_node_count"] >= min_lineage_node_count
    ].copy()
    lineages_path = os.path.join(output_dir, TRUTH_LINEAGES_CSV)
    lineages_long_path = os.path.join(output_dir, TRUTH_LINEAGES_LONG_CSV)
    lineage_truth_df.to_csv(lineages_path, index=False)
    lineage_truth_long_df.to_csv(lineages_long_path, index=False)

    print("Truth subset:")
    print(f"  true nodes    = {truth_df['app_id'].nunique()}")
    print(f"  true lineages = {truth_df['Root_ID'].nunique()}")
    print(f"  unique times  = {truth_df['time_key'].nunique()}")
    print(f"  time range    = {truth_df['time'].min()} to {truth_df['time'].max()}")
    print(f"  truth export  = {truth_export_elapsed:.2f} s")
    print(f"Saved: {truth_path}")
    print(f"       {lineages_path}")
    print(f"       {lineages_long_path}")

    print()
    print("Subset numbers reported in the paper:")
    for label, value in truth_subset_summary(truth_df, lineage_truth_df, n_edges).items():
        print(f"  {label:<38} {value}")

    return truth_df


def truth_subset_summary(truth_df: pd.DataFrame, lineage_truth_df: pd.DataFrame, n_edges: int) -> dict:
    """The regional-subset numbers the paper reports: storm objects, temporal edges between
    them, lineages, single- vs multi-node lineages, and the lifetime of multi-node lineages
    (first to last storm, in minutes)."""
    n_lineages = len(lineage_truth_df)
    sizes = lineage_truth_df["lineage_node_count"]
    single = int((sizes == 1).sum())
    multi = lineage_truth_df[sizes >= 2]
    lifetime_min = multi["lineage_lifetime_hours"] * 60.0

    return {
        "storm objects": int(truth_df["app_id"].nunique()),
        "temporal edges (both storms in subset)": int(n_edges),
        "lineages": int(n_lineages),
        "single-node lineages": f"{single} ({100.0 * single / n_lineages:.1f}%)",
        "multi-node lineages": f"{len(multi)} ({100.0 * len(multi) / n_lineages:.1f}%)",
        "  with 2-5 nodes": int(sizes.between(2, 5).sum()),
        "  with 6 or more nodes": int((sizes >= 6).sum()),
        "multi-node lineage lifetime": (
            f"median {lifetime_min.median():.0f} min, mean {lifetime_min.mean():.0f} min, "
            f"max {lifetime_min.max():.0f} min"
        ),
    }


def load_truth_storms(output_dir: str) -> pd.DataFrame:
    """Reads the storms saved by Step 1, with the same time columns the export adds."""
    # Read back exactly what the export gave: IDs as text (as stored in the graph), and every number
    # unchanged (round_trip; pandas' default reader can change the last digit).
    truth_df = pd.read_csv(
        os.path.join(output_dir, TRUTH_NODES_CSV),
        dtype={"app_id": str, "Root_ID": str, "Global_ID": str},
        float_precision="round_trip"
    )
    truth_df["time_dt"] = pd.to_datetime(truth_df["time"], format=TIME_FMT, utc=True)
    truth_df["time_key"] = truth_df["time_dt"].dt.strftime(TIME_FMT)
    return truth_df


# ==========================================================
# STORM POLYGONS
# ==========================================================

def read_grid(grid_path: str) -> tuple[np.ndarray, np.ndarray]:
    """The latitudes and longitudes (cell centers, degrees) of the grid of a data file: the grid
    whose flat cell indices (row * number of longitudes + column) the nodes' cells are."""
    import xarray as xr  # pylint: disable=import-outside-toplevel

    with xr.open_dataset(grid_path) as ds:
        return ds["lat"].to_numpy().astype(float), ds["lon"].to_numpy().astype(float)


def _cell_edges(centers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The lower and upper edge of each cell of a monotonic coordinate: halfway between
    neighboring centers, half a spacing beyond the outer ones (as TAT-C's find_features)."""
    order = np.argsort(centers, kind="stable")
    c = centers[order]
    middle = (c[1:] + c[:-1]) / 2
    edges = np.concatenate([[c[0] - (c[1] - c[0]) / 2], middle, [c[-1] + (c[-1] - c[-2]) / 2]])
    lower, upper = np.empty_like(centers), np.empty_like(centers)
    lower[order], upper[order] = edges[:-1], edges[1:]
    return lower, upper


def storm_polygons(cells: pd.Series | list, reference_lon: np.ndarray, lat: np.ndarray,
                   lon: np.ndarray) -> np.ndarray:
    """The polygon of each storm: the union of its cells (flat indices on the lat x lon grid),
    each bounded by the edges halfway between cell centers (latitudes within the poles), as
    TAT-C's find_features draws features. Longitudes are unwrapped near the storm's
    reference longitude (its centroid) and the polygon is split at the antimeridian."""
    lat_lo, lat_hi = (np.clip(e, -90, 90) for e in _cell_edges(lat))
    lon_lo, lon_hi = _cell_edges(lon)
    nlon = len(lon)
    polygons = []
    for flat, ref in zip(cells, reference_lon):
        flat = np.asarray(flat, dtype=np.int64)
        rows, cols = flat // nlon, flat % nlon
        center = (lon_lo[cols] + lon_hi[cols]) / 2
        shift = (center - ref + 180) % 360 - 180 + ref - center      # move each cell next to ref
        boxes = shapely.box(lon_lo[cols] + shift, lat_lo[rows], lon_hi[cols] + shift, lat_hi[rows])
        polygons.append(split_polygon(shapely.union_all(boxes)))
    return np.array(polygons, dtype=object)


# ==========================================================
# SATELLITE HELPERS
# ==========================================================

def create_single_sso_satellite(ltan_minutes: int, true_anomaly_deg: float, *, altitude_m: float,
                                swath_width_m: float, epoch: datetime,
                                obs_sample_step_seconds: float) -> tuple[Satellite, PointedInstrument]:
    """One sun-synchronous satellite (ascending node at the LTAN, starting at true_anomaly_deg at
    epoch) carrying one rectangular instrument: swath_width_m across track at altitude_m, and
    along track the distance the ground track advances in obs_sample_step_seconds
    (tatc.utils.compute_along_track_field_of_view), so the footprints of consecutive samples
    tile the swath. Returns (satellite, instrument)."""
    orbit = SunSynchronousOrbit(
        mean_altitude=altitude_m,
        equator_crossing_time=ltan_minutes_to_time_obj(ltan_minutes),
        equator_crossing_ascending=True,
        true_anomaly=float(true_anomaly_deg),
        epoch=epoch
    )
    cross_track = utils.swath_width_to_field_of_view(altitude_m, swath_width_m)
    instrument = PointedInstrument(
        name=f"Swath_{swath_width_m / 1000:.0f}_km",
        field_of_regard=cross_track,
        cross_track_field_of_view=cross_track,
        along_track_field_of_view=utils.compute_along_track_field_of_view(
            altitude_m, obs_sample_step_seconds, orbit.get_inclination()),
        is_rectangular=True,
    )

    satellite = Satellite(
        name=(
            f"Single_SSO_Ltan_{format_ltan_minutes(ltan_minutes).replace(':', '')}"
            f"_TA_{int(true_anomaly_deg):03d}"
        ),
        orbit=orbit,
        instruments=[instrument]
    )

    return satellite, instrument


def get_node_interval(node_time: datetime | pd.Timestamp, *, node_interval_hours: float,
                      node_window_mode: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Time interval a graph node stands for: "forward" = [node_time, node_time + interval),
    "centered" = [node_time - interval/2, node_time + interval/2) (as for G5NR's hourly means,
    centered on their time stamps)."""
    node_time = pd.Timestamp(node_time)

    if node_time.tzinfo is None:
        node_time = node_time.tz_localize("UTC")
    else:
        node_time = node_time.tz_convert("UTC")

    interval = pd.Timedelta(hours=node_interval_hours)

    if node_window_mode == "forward":
        start = node_time
        end = node_time + interval
    elif node_window_mode == "centered":
        start = node_time - interval / 2
        end = node_time + interval / 2
    else:
        raise ValueError("node_window_mode must be 'forward' or 'centered'.")

    return start, end


def build_sample_times(node_times: pd.Series, *, node_interval_hours: float, node_window_mode: str,
                       obs_sample_step_seconds: float) -> pd.DatetimeIndex:
    """The times at which the satellite is sampled: every obs_sample_step_seconds from the start
    of each node's interval (get_node_interval) up to, not including, its end; each time once."""
    step = pd.Timedelta(seconds=obs_sample_step_seconds)
    parts = []
    for node_time in pd.to_datetime(pd.Series(node_times), utc=True).drop_duplicates():
        start, end = get_node_interval(node_time, node_interval_hours=node_interval_hours,
                                       node_window_mode=node_window_mode)
        parts.append(pd.date_range(start, end, freq=step, inclusive="left"))
    if not parts:
        return pd.DatetimeIndex([], tz="UTC")
    return parts[0].append(parts[1:]).unique().sort_values()


# ==========================================================
# OBSERVABILITY LOGIC
# ==========================================================

def make_truth_geodataframe(truth_df: pd.DataFrame, *, node_interval_hours: float,
                            node_window_mode: str) -> gpd.GeoDataFrame:
    """The storms as TAT-C features: their polygons (the `geometry` WKT of the truth table;
    EPSG:4326), each existing over its node's interval (`start`, `end`; get_node_interval)."""
    gdf = gpd.GeoDataFrame(truth_df.copy(), geometry=gpd.GeoSeries.from_wkt(truth_df["geometry"]),
                           crs=GEO_CRS)
    intervals = [get_node_interval(t, node_interval_hours=node_interval_hours,
                                   node_window_mode=node_window_mode) for t in gdf["time_dt"]]
    gdf["start"] = pd.DatetimeIndex([a for a, _ in intervals])
    gdf["end"] = pd.DatetimeIndex([b for _, b in intervals])
    return gdf


def observe_storms(truth_gdf: gpd.GeoDataFrame, satellite: Satellite, times: pd.DatetimeIndex, *,
                   min_viewed_fraction: float) -> pd.DataFrame:
    """The storms one satellite observes (tatc.analysis.collect_feature_observations: the
    footprints at `times` over each storm while it exists): the truth rows whose viewed fraction
    of the polygon exceeds min_viewed_fraction, with the observation's time
    (`observation_time`, of the footprint that covers most of the storm), `viewed_fraction` and
    `viewed_area` (m^2)."""
    features = truth_gdf.reset_index(drop=True)
    observations = collect_feature_observations(features, satellite, list(times.to_pydatetime()))
    observations = observations[observations["viewed_fraction"] > min_viewed_fraction]
    observed = features.loc[observations["feature"].to_numpy()].copy()
    observed["observation_time"] = observations["time"].to_numpy()
    observed["viewed_fraction"] = observations["viewed_fraction"].to_numpy()
    observed["viewed_area"] = observations["viewed_area"].to_numpy()
    return pd.DataFrame(observed.drop(columns="geometry")).reset_index(drop=True)


# ==========================================================
# METRICS
# ==========================================================

def summarize_design(ltan_minutes: int, true_anomaly_deg: float, truth_df: pd.DataFrame,
                     observed_df: pd.DataFrame) -> dict:
    """One design's result row: true and observed storm counts and their fraction, true and
    observed lineage counts (a lineage is observed if any of its storms is) and their fraction,
    and the mean / median relative age of each observed lineage's first observed storm."""
    true_nodes = truth_df["app_id"].nunique()
    observed_nodes = observed_df["app_id"].nunique()

    true_lineages = truth_df["Root_ID"].nunique()
    observed_lineages = observed_df["Root_ID"].nunique()

    node_fraction = observed_nodes / true_nodes if true_nodes > 0 else np.nan
    lineage_fraction = observed_lineages / true_lineages if true_lineages > 0 else np.nan

    if observed_df.empty:
        mean_first_age = np.nan
        median_first_age = np.nan
    else:
        first_obs = (
            observed_df
            .sort_values("time_dt")
            .groupby("Root_ID", as_index=False)
            .first()
        )
        mean_first_age = first_obs["relative_age"].mean()
        median_first_age = first_obs["relative_age"].median()

    return {
        "LTAN_min": int(ltan_minutes),
        "LTAN_label": format_ltan_minutes(ltan_minutes),
        "true_anomaly_deg": float(true_anomaly_deg),

        "true_nodes": int(true_nodes),
        "observed_nodes": int(observed_nodes),
        "node_observation_fraction": float(node_fraction),

        "true_lineages": int(true_lineages),
        "observed_lineages": int(observed_lineages),
        "lineage_observation_fraction": float(lineage_fraction),

        "mean_first_observed_relative_age": (
            float(mean_first_age) if not pd.isna(mean_first_age) else np.nan
        ),
        "median_first_observed_relative_age": (
            float(median_first_age) if not pd.isna(median_first_age) else np.nan
        ),
    }


def lineage_observation_table(ltan_minutes: int, true_anomaly_deg: float, observed_df: pd.DataFrame) -> pd.DataFrame:
    """One row per observed lineage of a design: time and relative age of its first observed
    storm, and how many of its storms were observed."""
    columns = [
        "LTAN_min",
        "LTAN_label",
        "true_anomaly_deg",
        "Root_ID",
        "first_observed_time",
        "first_observed_relative_age",
        "number_observed_nodes"
    ]

    if observed_df.empty:
        return pd.DataFrame(columns=columns)

    first_obs = (
        observed_df
        .sort_values("time_dt")
        .groupby("Root_ID", as_index=False)
        .agg(
            first_observed_time=("time", "first"),
            first_observed_relative_age=("relative_age", "first"),
            number_observed_nodes=("app_id", "nunique")
        )
    )

    first_obs.insert(0, "true_anomaly_deg", float(true_anomaly_deg))
    first_obs.insert(0, "LTAN_label", format_ltan_minutes(ltan_minutes))
    first_obs.insert(0, "LTAN_min", int(ltan_minutes))

    return first_obs


def compute_truth_lineage_table(truth_df: pd.DataFrame) -> pd.DataFrame:
    """One row per lineage (Root_ID) of the storms: first and last time, number of storms,
    and lifetime in hours (last - first time)."""
    lineage_df = (
        truth_df
        .groupby("Root_ID", as_index=False)
        .agg(
            lineage_start=("time_dt", "min"),
            lineage_end=("time_dt", "max"),
            lineage_node_count=("app_id", "nunique"),
        )
    )

    lineage_df["lineage_lifetime_hours"] = (
        lineage_df["lineage_end"] - lineage_df["lineage_start"]
    ).dt.total_seconds() / 3600.0

    return lineage_df


def add_lineage_lifetime_to_observed_lineages(
    observed_lineages_df: pd.DataFrame,
    lineage_truth_df: pd.DataFrame
) -> pd.DataFrame:
    """The observed-lineage rows with each lineage's lifetime and number of storms added."""
    if observed_lineages_df.empty:
        return pd.DataFrame()

    out = observed_lineages_df.merge(
        lineage_truth_df[
            ["Root_ID", "lineage_lifetime_hours", "lineage_node_count"]
        ],
        on="Root_ID",
        how="left"
    )

    out["first_observed_relative_age"] = pd.to_numeric(
        out["first_observed_relative_age"],
        errors="coerce"
    )

    return out


def filter_long_lived_lineages(
    lineage_truth_df: pd.DataFrame,
    observed_lineages_with_lifetime_df: pd.DataFrame,
    min_node_count: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Only the lineages with at least min_node_count storms, in both tables (truth, observed)."""
    valid_roots = set(
        lineage_truth_df.loc[
            lineage_truth_df["lineage_node_count"] >= min_node_count,
            "Root_ID"
        ].tolist()
    )

    filtered_truth = lineage_truth_df[
        lineage_truth_df["Root_ID"].isin(valid_roots)
    ].copy()

    filtered_observed = observed_lineages_with_lifetime_df[
        observed_lineages_with_lifetime_df["Root_ID"].isin(valid_roots)
    ].copy()

    return filtered_truth, filtered_observed


def compute_stats_by_ltan(summary_df: pd.DataFrame) -> pd.DataFrame:
    """One row per LTAN over its true-anomaly designs: mean, standard deviation, standard error
    (sd / sqrt(n)), min, max and quartiles of the node and lineage fractions; mean and sd of
    the observed counts; and the true-anomaly-0 design's fractions and their difference from
    the mean."""
    rows = []

    for ltan_min, group in summary_df.groupby("LTAN_min"):
        group = group.sort_values("true_anomaly_deg")
        n = len(group)

        node_mean = group["node_observation_fraction"].mean()
        node_std = group["node_observation_fraction"].std(ddof=1) if n > 1 else 0.0
        node_sem = node_std / np.sqrt(n) if n > 1 else 0.0

        lineage_mean = group["lineage_observation_fraction"].mean()
        lineage_std = group["lineage_observation_fraction"].std(ddof=1) if n > 1 else 0.0
        lineage_sem = lineage_std / np.sqrt(n) if n > 1 else 0.0

        ta0 = group.loc[group["true_anomaly_deg"] == 0]

        if not ta0.empty:
            ta0 = ta0.iloc[0]
            ta0_node = ta0["node_observation_fraction"]
            ta0_lineage = ta0["lineage_observation_fraction"]
            ta0_node_minus_mean = ta0_node - node_mean
            ta0_lineage_minus_mean = ta0_lineage - lineage_mean
        else:
            ta0_node = np.nan
            ta0_lineage = np.nan
            ta0_node_minus_mean = np.nan
            ta0_lineage_minus_mean = np.nan

        rows.append({
            "LTAN_min": int(ltan_min),
            "LTAN_label": format_ltan_minutes(ltan_min),
            "n_true_anomaly_samples": int(n),

            "node_fraction_mean": node_mean,
            "node_fraction_std": node_std,
            "node_fraction_sem": node_sem,
            "node_fraction_min": group["node_observation_fraction"].min(),
            "node_fraction_max": group["node_observation_fraction"].max(),
            "node_fraction_q25": group["node_observation_fraction"].quantile(0.25),
            "node_fraction_q75": group["node_observation_fraction"].quantile(0.75),

            "lineage_fraction_mean": lineage_mean,
            "lineage_fraction_std": lineage_std,
            "lineage_fraction_sem": lineage_sem,
            "lineage_fraction_min": group["lineage_observation_fraction"].min(),
            "lineage_fraction_max": group["lineage_observation_fraction"].max(),
            "lineage_fraction_q25": group["lineage_observation_fraction"].quantile(0.25),
            "lineage_fraction_q75": group["lineage_observation_fraction"].quantile(0.75),

            "observed_nodes_mean": group["observed_nodes"].mean(),
            "observed_nodes_std": group["observed_nodes"].std(ddof=1) if n > 1 else 0.0,

            "observed_lineages_mean": group["observed_lineages"].mean(),
            "observed_lineages_std": group["observed_lineages"].std(ddof=1) if n > 1 else 0.0,

            "ta0_node_fraction": ta0_node,
            "ta0_lineage_fraction": ta0_lineage,

            "ta0_minus_mean_node_fraction": ta0_node_minus_mean,
            "ta0_minus_mean_lineage_fraction": ta0_lineage_minus_mean,

            "ta0_minus_mean_node_fraction_percent_points": 100.0 * ta0_node_minus_mean,
            "ta0_minus_mean_lineage_fraction_percent_points": 100.0 * ta0_lineage_minus_mean,
        })

    return pd.DataFrame(rows).sort_values("LTAN_min")


# ==========================================================
# PARALLEL WORKER
# ==========================================================

def run_one_design(ltan_minutes: int, true_anomaly_deg: float, truth_df: pd.DataFrame,
                   truth_gdf: gpd.GeoDataFrame, sample_times: pd.DatetimeIndex, *, altitude_m: float,
                   swath_width_m: float, epoch: datetime, obs_sample_step_seconds: float,
                   min_viewed_fraction: float) -> dict:
    """One satellite design: the storms it observes (observe_storms) at sample_times, its
    result row, its observed storms and lineages, and its run time. A failure is returned as
    a "failed" runtime row with the error (run_sampling_sweep then raises)."""
    design_start = perf_counter()

    try:
        satellite, _ = create_single_sso_satellite(
            ltan_minutes, true_anomaly_deg, altitude_m=altitude_m, swath_width_m=swath_width_m,
            epoch=epoch, obs_sample_step_seconds=obs_sample_step_seconds,
        )
        observe_start = perf_counter()
        observed_df = observe_storms(truth_gdf, satellite, sample_times, min_viewed_fraction=min_viewed_fraction)
        observe_elapsed = perf_counter() - observe_start

        summary_row = summarize_design(
            ltan_minutes=ltan_minutes,
            true_anomaly_deg=true_anomaly_deg,
            truth_df=truth_df,
            observed_df=observed_df
        )

        observed_nodes_df = pd.DataFrame()
        if not observed_df.empty:
            observed_nodes_df = observed_df.copy()
            observed_nodes_df.insert(0, "true_anomaly_deg", float(true_anomaly_deg))
            observed_nodes_df.insert(0, "LTAN_label", format_ltan_minutes(ltan_minutes))
            observed_nodes_df.insert(0, "LTAN_min", int(ltan_minutes))

        observed_lineages_df = lineage_observation_table(
            ltan_minutes=ltan_minutes,
            true_anomaly_deg=true_anomaly_deg,
            observed_df=observed_df
        )

        design_elapsed = perf_counter() - design_start

        runtime_row = {
            "LTAN_min": int(ltan_minutes),
            "LTAN_label": format_ltan_minutes(ltan_minutes),
            "true_anomaly_deg": float(true_anomaly_deg),
            "observation_seconds": float(observe_elapsed),
            "total_design_seconds": float(design_elapsed),
            "observed_nodes": int(observed_df["app_id"].nunique()),
            "observed_lineages": int(observed_df["Root_ID"].nunique()),
            "status": "success",
            "error_message": "",
        }

        print(
            f"Done LTAN={format_ltan_minutes(ltan_minutes)}, "
            f"TA={true_anomaly_deg:>3} | "
            f"nodes={runtime_row['observed_nodes']}, "
            f"lineages={runtime_row['observed_lineages']}, "
            f"time={design_elapsed:.1f}s"
        )

        return {
            "summary_row": summary_row,
            "runtime_row": runtime_row,
            "observed_nodes_df": observed_nodes_df,
            "observed_lineages_df": observed_lineages_df,
        }

    except Exception as e:  # pylint: disable=broad-exception-caught
        design_elapsed = perf_counter() - design_start

        runtime_row = {
            "LTAN_min": int(ltan_minutes),
            "LTAN_label": format_ltan_minutes(ltan_minutes),
            "true_anomaly_deg": float(true_anomaly_deg),
            "observation_seconds": np.nan,
            "total_design_seconds": float(design_elapsed),
            "observed_nodes": np.nan,
            "observed_lineages": np.nan,
            "status": "failed",
            "error_message": f"{type(e).__name__}: {e}",
        }

        print(
            f"FAILED LTAN={format_ltan_minutes(ltan_minutes)}, "
            f"TA={true_anomaly_deg}: {e}"
        )

        return {
            "summary_row": None,
            "runtime_row": runtime_row,
            "observed_nodes_df": pd.DataFrame(),
            "observed_lineages_df": pd.DataFrame(),
        }


# ==========================================================
# STEP 2: SAMPLING SWEEP
# ==========================================================

def run_sampling_sweep(output_dir: str, *, ltan_values: list[int], true_anomaly_values: list[float],
                       n_workers: int, altitude_m: float, swath_width_m: float, epoch: datetime,
                       obs_sample_step_seconds: float, node_interval_hours: float, node_window_mode: str,
                       min_viewed_fraction: float, min_lineage_node_count: int,
                       save_detailed_tables: bool) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Runs every LTAN x true-anomaly design on the storms saved by Step 1 and saves
    SUMMARY_CSV, STATS_CSV and RUNTIME_CSV in output_dir. A storm is observed when the swath
    covers more than min_viewed_fraction of its polygon during its node's interval
    (node_interval_hours, node_window_mode: "centered" or "forward"), sampled every
    obs_sample_step_seconds. With save_detailed_tables, also saves the four observed-storm and
    observed-lineage tables of every design (long-lived = at least min_lineage_node_count
    nodes). Raises if any design fails (after saving RUNTIME_CSV with the errors)."""
    total_start = perf_counter()

    truth_df = load_truth_storms(output_dir)
    print(f"Storms from {os.path.join(output_dir, TRUTH_NODES_CSV)}:")
    print(f"  true nodes    = {truth_df['app_id'].nunique()}")
    print(f"  true lineages = {truth_df['Root_ID'].nunique()}")

    truth_gdf = make_truth_geodataframe(truth_df, node_interval_hours=node_interval_hours,
                                        node_window_mode=node_window_mode)
    sample_times = build_sample_times(truth_df["time_dt"], node_interval_hours=node_interval_hours,
                                      node_window_mode=node_window_mode,
                                      obs_sample_step_seconds=obs_sample_step_seconds)
    design_settings = dict(altitude_m=altitude_m, swath_width_m=swath_width_m, epoch=epoch,
                           obs_sample_step_seconds=obs_sample_step_seconds,
                           min_viewed_fraction=min_viewed_fraction)

    design_grid = [
        (ltan_min, ta)
        for ltan_min in ltan_values
        for ta in true_anomaly_values
    ]

    print()
    print("Experiment configuration:")
    print(f"  LTAN count             = {len(ltan_values)}")
    print(f"  True anomaly samples   = {true_anomaly_values}")
    print(f"  Total designs          = {len(design_grid)}")
    print(f"  Sample times           = {len(sample_times)} ({node_window_mode} node intervals)")
    print(f"  Parallel workers       = {n_workers}")
    print()

    results = Parallel(n_jobs=n_workers, backend="loky", verbose=10)(
        delayed(run_one_design)(
            ltan_min,
            ta,
            truth_df,
            truth_gdf,
            sample_times,
            **design_settings
        )
        for ltan_min, ta in design_grid
    )

    summary_rows = [
        r["summary_row"]
        for r in results
        if r["summary_row"] is not None
    ]

    runtime_rows = [
        r["runtime_row"]
        for r in results
    ]

    runtime_df = pd.DataFrame(runtime_rows).sort_values(
        ["LTAN_min", "true_anomaly_deg"]
    )
    runtime_df.to_csv(os.path.join(output_dir, RUNTIME_CSV), index=False)

    # A failed design would leave a hole in every statistic: stop, with the errors (also in RUNTIME_CSV).
    failed = runtime_df[runtime_df["status"] == "failed"]
    if not failed.empty:
        examples = "; ".join(f"LTAN {r.LTAN_label}, TA {r.true_anomaly_deg:g}: {r.error_message}"
                             for r in failed.head(3).itertuples())
        raise RuntimeError(f"{len(failed)} of {len(runtime_df)} designs failed (see {RUNTIME_CSV}), "
                           f"e.g. {examples}")

    summary_df = pd.DataFrame(summary_rows).sort_values(
        ["LTAN_min", "true_anomaly_deg"]
    )

    stats_df = compute_stats_by_ltan(summary_df)

    summary_df.to_csv(os.path.join(output_dir, SUMMARY_CSV), index=False)
    stats_df.to_csv(os.path.join(output_dir, STATS_CSV), index=False)

    if save_detailed_tables:
        observed_nodes_parts = [
            r["observed_nodes_df"]
            for r in results
            if r["observed_nodes_df"] is not None and not r["observed_nodes_df"].empty
        ]

        observed_lineages_parts = [
            r["observed_lineages_df"]
            for r in results
            if r["observed_lineages_df"] is not None and not r["observed_lineages_df"].empty
        ]

        observed_nodes_df = (
            pd.concat(observed_nodes_parts, ignore_index=True)
            if observed_nodes_parts else pd.DataFrame()
        )

        observed_lineages_df = (
            pd.concat(observed_lineages_parts, ignore_index=True)
            if observed_lineages_parts else pd.DataFrame()
        )

        lineage_truth_df = compute_truth_lineage_table(truth_df)

        observed_lineages_with_lifetime_df = add_lineage_lifetime_to_observed_lineages(
            observed_lineages_df,
            lineage_truth_df
        )

        # (the truth lineage tables themselves are saved by Step 1)
        _, observed_lineages_long_df = filter_long_lived_lineages(
            lineage_truth_df,
            observed_lineages_with_lifetime_df,
            min_node_count=min_lineage_node_count
        )

        for name, df in [
            ("observed_nodes_all_ltan_true_anomaly.csv", observed_nodes_df),
            ("observed_lineages_all_ltan_true_anomaly.csv", observed_lineages_df),
            ("observed_lineages_with_lifetime_all_ltan_true_anomaly.csv", observed_lineages_with_lifetime_df),
            ("observed_lineages_long_lifetime_all_ltan_true_anomaly.csv", observed_lineages_long_df),
        ]:
            df.to_csv(os.path.join(output_dir, name), index=False)

    total_elapsed = perf_counter() - total_start

    print()
    print("Completed all LTAN x true-anomaly designs.")
    print("-----------------------------------------")
    print(f"Successful designs      = {(runtime_df['status'] == 'success').sum()}")
    print(f"Failed designs          = {(runtime_df['status'] == 'failed').sum()}")
    print(f"Total script runtime    = {total_elapsed:.2f} s")
    print(f"Total script runtime    = {total_elapsed / 60.0:.2f} min")
    print(f"Total script runtime    = {total_elapsed / 3600.0:.2f} hr")
    print()
    print("Mean successful design runtime:")
    successful = runtime_df[runtime_df["status"] == "success"]
    if not successful.empty:
        print(f"  {successful['total_design_seconds'].mean():.2f} s")
        print(f"  observation mean      = {successful['observation_seconds'].mean():.2f} s")
    print()
    print(f"Outputs saved to: {output_dir}")

    return summary_df, stats_df, runtime_df


# ==========================================================
# FIGURE 3: LINEAGE-AGE DENSITY BY TIME OF DAY
# ==========================================================

SHIFT_START_HOUR = 18.0     # linear x-axis starts at 18:00
Y_STEP_MIN = 60
Y_DATA_MAX = 420
Y_PADDING = 30

HOUR_BIN_WIDTH = 0.5        # hours
AGE_BIN_WIDTH = 60          # minutes


def hour_of_day_decimal(dt_series: pd.Series) -> pd.Series:
    """Time of day in decimal hours (e.g. 18:30 -> 18.5)."""
    return (
        dt_series.dt.hour
        + dt_series.dt.minute / 60.0
        + dt_series.dt.second / 3600.0
    )


def shifted_hour(hour_decimal: float | np.ndarray | list[float],
                 start_hour: float = SHIFT_START_HOUR) -> np.ndarray:
    """
    Shift circular time so x-axis starts at start_hour.
    Example with start_hour=18:
        18:00 -> 0
        00:00 -> 6
        06:00 -> 12
        12:00 -> 18
    (the axis covers one day: 17:59 -> 23.98, and 18:00 starts again at 0)
    """
    return (np.asarray(hour_decimal, dtype=float) - start_hour) % 24.0


def shifted_tick_labels(start_hour: float = SHIFT_START_HOUR) -> tuple[np.ndarray, list[str]]:
    """Tick positions every 2 h on the shifted axis, and their UTC labels ("HH:00")."""
    tick_positions = np.arange(0, 25, 2)
    tick_hours = (start_hour + tick_positions) % 24
    tick_labels = [f"{int(h):02d}:00" for h in tick_hours]
    return tick_positions, tick_labels


def lineage_age_points(truth_df: pd.DataFrame) -> pd.DataFrame:
    """Storm objects (from load_truth_storms) with lineage age in minutes and shifted plot hour."""
    df = truth_df.copy()

    df["Root_ID"] = df["Root_ID"].astype(str)
    df["time_dt"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
    df = df.dropna(subset=["time_dt"]).copy()

    df["age_min"] = pd.to_numeric(df["absolute_age_min"], errors="coerce")
    df = df.dropna(subset=["age_min"]).copy()

    df["utc_hour"] = hour_of_day_decimal(df["time_dt"])
    df["plot_hour"] = shifted_hour(df["utc_hour"])

    df = df.sort_values(["Root_ID", "time_dt"]).copy()
    return df


def plot_temporal_lineage_age_density_shifted_linear(
    df: pd.DataFrame,
    title: str,
    output_path: str | None = None,
    y_step_min: int = Y_STEP_MIN,
    y_data_max: int = Y_DATA_MAX,
    y_padding: int = Y_PADDING,
    figure_dir: str | None = None,
) -> None:
    """Figure 3. df: output of lineage_age_points. With figure_dir, a copy is also saved there as
    FIG3_PNG (the folder that collects the paper's figures)."""
    if df.empty:
        raise RuntimeError("Input dataframe is empty.")

    df = df.copy()
    df["plot_hour"] = pd.to_numeric(df["plot_hour"], errors="coerce")
    df["age_min"] = pd.to_numeric(df["age_min"], errors="coerce")
    df = df.dropna(subset=["plot_hour", "age_min"]).copy()

    df = df[(df["age_min"] >= 0) & (df["age_min"] <= y_data_max)].copy()

    if df.empty:
        raise RuntimeError("No valid ages to plot.")

    y_axis_min = -y_padding
    y_axis_max = y_data_max + y_padding

    print()
    print(title)
    print("Shifted linear version")
    print(f"X-axis starts at {int(SHIFT_START_HOUR):02d}:00 UTC")
    print(f"Maximum plotted age: {y_data_max} minutes")
    print(f"Y-axis shown from {y_axis_min} to {y_axis_max} minutes")

    fig, ax = plt.subplots(figsize=(11.5, 6.8))

    # ------------------------------------------------------
    # Density/count layer
    # ------------------------------------------------------
    df["hour_bin"] = np.floor(df["plot_hour"] / HOUR_BIN_WIDTH) * HOUR_BIN_WIDTH
    df["age_bin"] = np.floor(df["age_min"] / AGE_BIN_WIDTH) * AGE_BIN_WIDTH

    bin_counts = (
        df
        .groupby(["hour_bin", "age_bin"])
        .size()
        .reset_index(name="node_count")
    )

    df = df.merge(
        bin_counts,
        on=["hour_bin", "age_bin"],
        how="left"
    )

    df["log10_node_count"] = np.log10(df["node_count"])

    oval_marker = Path.unit_circle().transformed(
        Affine2D().scale(2.0, 1.0)
    )

    sc = ax.scatter(
        df["plot_hour"],
        df["age_min"],
        s=220,
        marker=oval_marker,
        c=df["log10_node_count"],
        cmap="viridis",
        alpha=0.95,
        edgecolors="none",
        linewidths=0,
        zorder=3
    )

    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("log10(node count)")

    # ------------------------------------------------------
    # Very faint lineage traces
    # ------------------------------------------------------
    for root_id, g in df.groupby("Root_ID"):
        g = g.sort_values("time_dt")

        x = g["plot_hour"].to_numpy(dtype=float)
        y = g["age_min"].to_numpy(dtype=float)

        valid_g = np.isfinite(x) & np.isfinite(y) & (y >= 0) & (y <= y_data_max)
        x = x[valid_g]
        y = y[valid_g]

        if len(x) == 0:
            continue

        if len(x) < 2:
            ax.scatter(x, y, s=4, alpha=0.03, color="black", zorder=2)
            continue

        # Break lines across shifted-axis wrap-around.
        break_points = np.where(np.abs(np.diff(x)) > 12.0)[0] + 1
        segments = np.split(np.arange(len(x)), break_points)

        for seg in segments:
            if len(seg) >= 2:
                ax.plot(
                    x[seg],
                    y[seg],
                    color="black",
                    linewidth=0.6,
                    alpha=0.02,
                    zorder=1
                )
            else:
                ax.scatter(
                    x[seg],
                    y[seg],
                    color="black",
                    s=4,
                    alpha=0.03,
                    zorder=2
                )

    # ------------------------------------------------------
    # Axis formatting
    # ------------------------------------------------------
    tick_positions, tick_labels = shifted_tick_labels()

    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels)
    ax.set_xlim(0, 24)

    ax.set_ylim(y_axis_min, y_axis_max)
    ax.set_yticks(np.arange(0, y_data_max + 1, y_step_min))

    ax.set_xlabel("UTC hour of day")
    ax.set_ylabel("Lineage age (min)")
    ax.set_title(title)
    ax.grid(True, alpha=0.2)

    # dashed line at midnight (00:00 UTC)
    midnight_position = shifted_hour(0.0)
    ax.axvline(midnight_position, color="black", linestyle="--", linewidth=1.0, alpha=0.35)
    ax.text(
        midnight_position,
        y_axis_max,
        "00:00",
        ha="center",
        va="bottom",
        fontsize=9,
        color="black",
        alpha=0.7
    )

    fig.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"Saved figure to: {output_path}")
    if figure_dir:
        os.makedirs(figure_dir, exist_ok=True)
        fig.savefig(os.path.join(figure_dir, FIG3_PNG), dpi=300, bbox_inches="tight")

    plt.show()


# ==========================================================
# FIGURE 4: NODE OBSERVABILITY BY LTAN
# ==========================================================

def plot_node_observability_by_ltan(summary_df: pd.DataFrame, stats_df: pd.DataFrame, *,
                                    desirable_regions: list[tuple[float, float, str]],
                                    png_path: str, pdf_path: str, figure_dir: str | None = None) -> None:
    """Figure 4: mean observed node fraction over the true anomalies (with +/-1 standard
    error band) and the true-anomaly-0 design, by LTAN. desirable_regions: list of
    (start_hour, end_hour, label) shaded on the plot. With figure_dir, copies are also saved
    there as FIG4_PNG and FIG4_PDF (the folder that collects the paper's figures)."""
    summary_df = summary_df.sort_values(["LTAN_min", "true_anomaly_deg"]).copy()
    stats_df = stats_df.sort_values("LTAN_min").copy()

    summary_df["LTAN_hour"] = summary_df["LTAN_min"] / 60.0
    stats_df["LTAN_hour"] = stats_df["LTAN_min"] / 60.0

    ta0_df = summary_df[summary_df["true_anomaly_deg"] == 0].copy()

    # ==================================================
    # PREPARE VALUES
    # ==================================================
    x = stats_df["LTAN_hour"].to_numpy()

    node_mean = 100.0 * stats_df["node_fraction_mean"].to_numpy()
    node_sem = 100.0 * stats_df["node_fraction_sem"].to_numpy()
    node_lower = np.maximum(0.0, node_mean - node_sem)
    node_upper = node_mean + node_sem

    ta0_node = None

    if not ta0_df.empty:
        ta0_x = ta0_df["LTAN_hour"].to_numpy()
        ta0_node = 100.0 * ta0_df["node_observation_fraction"].to_numpy()

    # ==================================================
    # Y-LIMITS
    # ==================================================
    node_max_candidates = [np.nanmax(node_upper)]

    if ta0_node is not None:
        node_max_candidates.append(np.nanmax(ta0_node))

    node_ymax = max(node_max_candidates)
    node_ylim = (0, np.ceil(node_ymax + 1.0))

    # ==================================================
    # PLOT STYLE
    # ==================================================
    node_mean_color = "#B215E6"
    node_sem_color = "#CB71DF"

    ta0_color = "#2A9D8F"
    region_color = "#F1BA14"
    region_text_color = "#6B4E00"

    # ==================================================
    # The figure (one panel)
    # ==================================================
    fig, ax = plt.subplots(
        nrows=1,
        ncols=1,
        figsize=(10.5, 4.2)
    )

    def add_desirable_regions(ax, y_position_fraction=0.92):
        ymin, ymax = ax.get_ylim()
        y_text = ymin + y_position_fraction * (ymax - ymin)

        for start, end, label in desirable_regions:
            ax.axvspan(
                start,
                end,
                color=region_color,
                alpha=0.42,
                zorder=0
            )

            ax.text(
                (start + end) / 2,
                y_text,
                label,
                ha="center",
                va="center",
                fontsize=8,
                color=region_text_color,
                fontweight="bold"
            )

    # --------------------------
    # Panel A: Node observability
    # --------------------------
    ax.set_ylim(*node_ylim)
    add_desirable_regions(ax)

    ax.fill_between(
        x,
        node_lower,
        node_upper,
        color=node_sem_color,
        alpha=0.30,
        label="±1 standard error",
        zorder=1
    )

    ax.plot(
        x,
        node_mean,
        color=node_mean_color,
        linewidth=2.5,
        label="Mean across true anomalies",
        zorder=3
    )

    if ta0_node is not None:
        ax.plot(
            ta0_x,
            ta0_node,
            color=ta0_color,
            linestyle="--",
            linewidth=1.9,
            alpha=0.95,
            label="True anomaly = 0°",
            zorder=2
        )

    ax.set_ylabel("Observed node fraction (%)")
    ax.set_xlabel("LTAN (local solar time)")
    n_samples = summary_df["true_anomaly_deg"].nunique()
    ax.set_title(f"Expected storm-object observability by LTAN ({n_samples} Samples)")

    # Keep only horizontal grid lines
    ax.grid(False)
    ax.yaxis.grid(True, alpha=0.2)
    ax.xaxis.grid(False)

    ax.legend(loc="upper center", frameon=True, fontsize=9)

    # --------------------------
    # X-axis formatting
    # --------------------------
    ax.set_xlim(0, 24)
    ax.set_xticks(np.arange(0, 25, 2))
    ax.set_xticklabels([f"{int(h):02d}:00" for h in np.arange(0, 25, 2)])

    fig.tight_layout()

    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    if figure_dir:
        os.makedirs(figure_dir, exist_ok=True)
        fig.savefig(os.path.join(figure_dir, FIG4_PNG), dpi=300, bbox_inches="tight")
        fig.savefig(os.path.join(figure_dir, FIG4_PDF), bbox_inches="tight")

    plt.show()

    print(f"Saved PNG: {png_path}")
    print(f"Saved PDF: {pdf_path}")
