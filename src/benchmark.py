"""Experiment 3 -- parallel runtime scaling of each pipeline stage (Figures 5, 6, 7).

Each benchmark times the COMPUTE part of a stage only (no Neo4j writing),
for several numbers of workers and three ways of splitting the work:
  - fine-grained chunking:   one unit (time step / time-step pair / lineage) per task
  - medium-grained chunking: fixed-size chunks of units, scheduled dynamically
  - coarse-grained chunking: one chunk per worker
The work being timed is the pipeline's own code (src/stage1.py,
src/stage2.py, src/stage3.py). In Stages 1 and 2 the benchmark workers
only count the results instead of sending them back to the main process;
in Stage 3 the ages are sent back, as in the pipeline. The whole-stage
test (run_whole_stage_scaling_experiment) times each full stage, database
reads and writes included.

With results_dir, each experiment also saves its result tables as CSV (save_tables), and
redraw_experiment3_figures redraws the figures from them without rerunning anything.
"""
from __future__ import annotations

import contextlib
import io
import math
import os
import time
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from joblib import Parallel, delayed

from src.area import build_cell_area_weights
from src.neo4j_client import Neo4jClient, TIME_FMT
from src.stage1 import process_frame_chunk, run_object_identification
from src.stage2 import chunk_list, compute_edges_for_pair_chunk, run_event_association
from src.stage3 import assign_lineage, group_by_root, compute_ages_for_chunk, run_lineage_assignment

if TYPE_CHECKING:
    from datetime import datetime, timedelta

    from matplotlib.axes import Axes

FINE_GRAINED = "fine-grained chunking"
MEDIUM_GRAINED = "medium-grained chunking"
COARSE_GRAINED = "coarse-grained chunking"


# ==========================================================
# SHARED HELPERS (Stage 1 and Stage 2 tables)
# ==========================================================

def standard_error(values: np.ndarray | pd.Series | list[float]) -> float:
    """Standard error of the mean: sample standard deviation (ddof=1) / sqrt(n); 0 for fewer than two values."""
    values = np.asarray(values, dtype=float)

    if len(values) <= 1:
        return 0.0

    return float(np.std(values, ddof=1) / np.sqrt(len(values)))


def get_best_methods(summary_df: pd.DataFrame) -> pd.DataFrame:
    """For each workload and number of workers, the summary row of the method with the lowest mean runtime."""
    rows = []

    for (workload, n_jobs), grp in summary_df.groupby(["workload", "n_jobs"]):
        best = grp.loc[grp["mean_runtime_sec"].idxmin()]
        rows.append(best)

    return pd.DataFrame(rows).sort_values(["workload", "n_jobs"])


# ==========================================================
# STAGE 1 (Figure 5) -- object identification
# ==========================================================

def get_times_to_process(start: datetime, end: datetime, met_path: str) -> list[datetime]:
    """The time steps in the data file from start to end (inclusive; UTC)."""
    with xr.open_dataset(met_path, decode_times=True) as ds:
        times = pd.to_datetime(ds.time.values, utc=True)

    mask = (times >= pd.Timestamp(start)) & (times <= pd.Timestamp(end))
    return [t.to_pydatetime() for t in times[mask]]


def count_clusters_in_time_chunk(times_chunk: list[datetime], return_full_records: bool = False, *,
                                 met_path: str, lwtup_threshold: float, const_area: np.ndarray,
                                 grid_size: float) -> dict:
    """
    Benchmark worker: runs the pipeline's Stage 1 worker (process_frame_chunk
    in src/stage1.py) on one chunk of time steps, but returns only the number
    of clusters found (the records themselves only if return_full_records),
    so the timing excludes sending results back.
    """
    records = process_frame_chunk(list(times_chunk), met_path, lwtup_threshold, const_area, grid_size)

    return {
        "n_time_steps": len(times_chunk),
        "n_clusters": len(records),
        "records": records if return_full_records else None,
    }


def make_time_chunks(times_to_process: list[datetime], n_jobs: int, method: str,
                     medium_time_steps_per_task: int) -> list[list[datetime]]:
    """Splits the time steps into tasks: one per time step (fine), medium_time_steps_per_task per task
    (medium), or about one task per worker (coarse). One worker: a single task with everything."""
    if n_jobs is None or n_jobs <= 1:
        return [times_to_process]

    if method == FINE_GRAINED:
        return [[t] for t in times_to_process]

    if method == MEDIUM_GRAINED:
        return chunk_list(times_to_process, medium_time_steps_per_task)

    if method == COARSE_GRAINED:
        chunks = np.array_split(times_to_process, n_jobs)
        return [list(chunk) for chunk in chunks if len(chunk) > 0]

    raise ValueError(f"Unknown method: {method}")


def run_stage1_compute_only(start: datetime, end: datetime, n_jobs: int, method: str, *, met_path: str,
                            lwtup_threshold: float, const_area: np.ndarray, grid_size: float,
                            medium_time_steps_per_task: int, return_full_records: bool) -> dict:
    """One timed run of Stage 1's computation (reading the data file and finding storms; no Neo4j)
    with n_jobs workers and one chunking method. Returns runtime_sec, throughput_steps_per_sec,
    total_time_steps, total_chunks, min / max / mean chunk size and total_clusters."""
    times_to_process = get_times_to_process(start, end, met_path)
    total_time_steps = len(times_to_process)

    chunks = make_time_chunks(
        times_to_process=times_to_process,
        n_jobs=n_jobs,
        method=method,
        medium_time_steps_per_task=medium_time_steps_per_task,
    )

    chunk_sizes = [len(chunk) for chunk in chunks]

    worker_settings = dict(
        met_path=met_path, lwtup_threshold=lwtup_threshold, const_area=const_area, grid_size=grid_size,
    )

    start_time = time.perf_counter()

    if n_jobs is None or n_jobs <= 1:
        results = [
            count_clusters_in_time_chunk(
                times_to_process,
                return_full_records=return_full_records,
                **worker_settings,
            )
        ]
    else:
        results = Parallel(
            n_jobs=n_jobs,
            backend="loky",
            verbose=0,
        )(
            delayed(count_clusters_in_time_chunk)(
                chunk,
                return_full_records,
                **worker_settings,
            )
            for chunk in chunks
        )

    elapsed = time.perf_counter() - start_time

    total_clusters = sum(r["n_clusters"] for r in results)
    throughput = total_time_steps / elapsed if elapsed > 0 else np.nan

    return {
        "runtime_sec": elapsed,
        "throughput_steps_per_sec": throughput,
        "total_time_steps": total_time_steps,
        "total_chunks": len(chunks),
        "min_chunk_size": int(np.min(chunk_sizes)) if chunk_sizes else 0,
        "max_chunk_size": int(np.max(chunk_sizes)) if chunk_sizes else 0,
        "mean_chunk_size": float(np.mean(chunk_sizes)) if chunk_sizes else 0.0,
        "total_clusters": total_clusters,
    }


def run_stage1_parallelization_experiment(*, met_path: str, const_path: str, lwtup_threshold: float,
                                          grid_size: float, workloads: dict[str, dict], methods: list[str],
                                          n_jobs_values: list[int], n_repeats: int,
                                          medium_time_steps_per_task: int,
                                          return_full_records: bool,
                                          figure_dir: str | None = None,
                                          figure_names: list[str] | None = None,
                                          results_dir: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Figure 5: times Stage 1's computation for every workload ({name: {"start", "end"}}),
    chunking method and number of workers, n_repeats times each (plus the one-worker baseline),
    prints the tables, draws the figures (also saved in figure_dir, if given; only those named in
    figure_names, if given: plot_stage1_results) and returns (actual_run_df, analysis_run_df,
    summary_df, best_df). With results_dir, the runs and the summary are also saved there as
    stage1_runs.csv and stage1_summary.csv (save_tables)."""
    print("Computing analytic (spherical) cell areas...")
    weights_flat, nlat, nlon = build_cell_area_weights(const_path, grid_size)
    const_area = weights_flat.reshape(nlat, nlon)   # same analytic areas the pipeline's Stage 1 uses
    print(f"CONST_AREA computed analytically: {const_area.shape}")

    run_settings = dict(
        met_path=met_path, lwtup_threshold=lwtup_threshold, const_area=const_area, grid_size=grid_size,
        medium_time_steps_per_task=medium_time_steps_per_task, return_full_records=return_full_records,
    )

    print("\n============================================================")
    print("Stage 1 parallelization strategy experiment")
    print("============================================================")
    print(f"Methods: {methods}")
    print(f"n_jobs values: {n_jobs_values}")
    print(f"Medium chunk size: {medium_time_steps_per_task} time steps per task")
    print(f"Number of repeats: {n_repeats}")
    print(f"RETURN_FULL_RECORDS: {return_full_records}")
    print("Neo4j writing is excluded from timing.")
    print("============================================================\n")

    actual_run_rows = []

    for workload_name, cfg in workloads.items():
        start = cfg["start"]
        end = cfg["end"]

        times_to_process = get_times_to_process(start, end, met_path)
        n_steps = len(times_to_process)

        print("\n------------------------------------------------------------")
        print(f"Workload: {workload_name}")
        print(f"Start: {start.strftime('%Y-%m-%d %H:%M')}")
        print(f"End:   {end.strftime('%Y-%m-%d %H:%M')}")
        print(f"Total Stage 1 units: {n_steps} time steps")
        print("------------------------------------------------------------")

        print("\nSequential baseline: n_jobs = 1")
        for repeat in range(1, n_repeats + 1):
            result = run_stage1_compute_only(
                start=start,
                end=end,
                n_jobs=1,
                method="sequential_baseline",
                **run_settings,
            )

            print(
                f"  repeat {repeat}/{n_repeats} | "
                f"chunks={result['total_chunks']} | "
                f"chunk_size={result['min_chunk_size']} | "
                f"clusters={result['total_clusters']} | "
                f"runtime={result['runtime_sec']:.3f} s | "
                f"throughput={result['throughput_steps_per_sec']:.3f} steps/s"
            )

            actual_run_rows.append({
                "workload": workload_name,
                "method": "sequential_baseline",
                "n_jobs": 1,
                "repeat": repeat,
                **result,
            })

        for method in methods:
            for n_jobs in [p for p in n_jobs_values if p > 1]:
                print(f"\nMethod: {method} | n_jobs = {n_jobs}")

                for repeat in range(1, n_repeats + 1):
                    result = run_stage1_compute_only(
                        start=start,
                        end=end,
                        n_jobs=n_jobs,
                        method=method,
                        **run_settings,
                    )

                    print(
                        f"  repeat {repeat}/{n_repeats} | "
                        f"chunks={result['total_chunks']} | "
                        f"chunk_size_min={result['min_chunk_size']} | "
                        f"chunk_size_max={result['max_chunk_size']} | "
                        f"clusters={result['total_clusters']} | "
                        f"runtime={result['runtime_sec']:.3f} s | "
                        f"throughput={result['throughput_steps_per_sec']:.3f} steps/s"
                    )

                    actual_run_rows.append({
                        "workload": workload_name,
                        "method": method,
                        "n_jobs": n_jobs,
                        "repeat": repeat,
                        **result,
                    })

    actual_run_df = pd.DataFrame(actual_run_rows)

    analysis_run_df = build_stage1_analysis_run_table(actual_run_df, methods)
    summary_df = build_stage1_summary_table(analysis_run_df)

    print("\n\n============================================================")
    print("ACTUAL RUNS")
    print("============================================================")
    print(actual_run_df.to_string(index=False))

    print("\n\n============================================================")
    print("ANALYSIS RUN TABLE")
    print("Includes duplicated n_jobs=1 baseline for each method.")
    print("Speedup and efficiency are computed relative to the sequential baseline.")
    print("============================================================")
    print(analysis_run_df.to_string(index=False))

    print("\n\n============================================================")
    print("SUMMARY TABLE")
    print("Mean ± standard error over repeated runs")
    print("============================================================")
    print(summary_df.to_string(index=False))

    print("\n\n============================================================")
    print("BEST METHOD BY WORKLOAD AND n_jobs")
    print("Lower mean runtime is better.")
    print("============================================================")
    best_df = get_best_methods(summary_df)
    print(best_df.to_string(index=False))

    save_tables(results_dir, {"stage1_runs": actual_run_df, "stage1_summary": summary_df})
    plot_stage1_results(summary_df, methods, n_jobs_values, save_dir=figure_dir, save_names=figure_names)

    return actual_run_df, analysis_run_df, summary_df, best_df


def build_stage1_analysis_run_table(actual_run_df: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    """Adds speedup and efficiency to every run: speedup = the same repeat's one-worker runtime /
    this run's runtime; efficiency = speedup / n_jobs. The one-worker runs are repeated under
    every method (speedup 1), so each method's curve starts at one worker."""
    rows = []

    baseline_df = actual_run_df[
        actual_run_df["method"] == "sequential_baseline"
    ].copy()

    parallel_df = actual_run_df[
        actual_run_df["method"] != "sequential_baseline"
    ].copy()

    for _, row in baseline_df.iterrows():
        for method in methods:
            out = row.to_dict()
            out["method"] = method
            out["speedup"] = 1.0
            out["efficiency"] = 1.0
            rows.append(out)

    baseline_lookup = baseline_df[
        ["workload", "repeat", "runtime_sec"]
    ].rename(columns={"runtime_sec": "baseline_runtime_sec"})

    merged = parallel_df.merge(
        baseline_lookup,
        on=["workload", "repeat"],
        how="left",
    )

    for _, row in merged.iterrows():
        out = row.to_dict()
        speedup = row["baseline_runtime_sec"] / row["runtime_sec"]
        efficiency = speedup / row["n_jobs"]

        out["speedup"] = float(speedup)
        out["efficiency"] = float(efficiency)

        rows.append(out)

    analysis_run_df = pd.DataFrame(rows)

    ordered_cols = [
        "workload",
        "method",
        "n_jobs",
        "repeat",
        "runtime_sec",
        "throughput_steps_per_sec",
        "speedup",
        "efficiency",
        "total_time_steps",
        "total_chunks",
        "min_chunk_size",
        "max_chunk_size",
        "mean_chunk_size",
        "total_clusters",
    ]

    return analysis_run_df[ordered_cols]


def build_stage1_summary_table(analysis_run_df: pd.DataFrame) -> pd.DataFrame:
    """Per workload, method and number of workers: mean and standard error over the repeats of
    runtime, throughput, speedup and efficiency, with chunk and storm counts."""
    rows = []

    group_cols = ["workload", "method", "n_jobs"]

    for keys, grp in analysis_run_df.groupby(group_cols):
        workload, method, n_jobs = keys

        rows.append({
            "workload": workload,
            "method": method,
            "n_jobs": n_jobs,
            "mean_runtime_sec": float(np.mean(grp["runtime_sec"])),
            "stderr_runtime_sec": standard_error(grp["runtime_sec"]),
            "mean_throughput_steps_per_sec": float(np.mean(grp["throughput_steps_per_sec"])),
            "stderr_throughput_steps_per_sec": standard_error(grp["throughput_steps_per_sec"]),
            "mean_speedup": float(np.mean(grp["speedup"])),
            "stderr_speedup": standard_error(grp["speedup"]),
            "mean_efficiency": float(np.mean(grp["efficiency"])),
            "stderr_efficiency": standard_error(grp["efficiency"]),
            "total_time_steps": int(grp["total_time_steps"].iloc[0]),
            "mean_chunks": float(np.mean(grp["total_chunks"])),
            "mean_min_chunk_size": float(np.mean(grp["min_chunk_size"])),
            "mean_max_chunk_size": float(np.mean(grp["max_chunk_size"])),
            "mean_clusters": float(np.mean(grp["total_clusters"])),
        })

    summary_df = pd.DataFrame(rows)

    method_order = {
        FINE_GRAINED: 0,
        MEDIUM_GRAINED: 1,
        COARSE_GRAINED: 2,
    }

    summary_df["method_order"] = summary_df["method"].map(method_order)
    summary_df = summary_df.sort_values(
        ["workload", "method_order", "n_jobs"]
    ).drop(columns=["method_order"])

    return summary_df


def show_and_save(name: str, save_dir: str | None = None, save_names: list[str] | None = None) -> None:
    """Shows the current figure; with save_dir, first saves it there as <name>.png (300 dpi) and
    <name>.pdf (the folder is created if needed). With save_names, only a figure whose name is
    in it is saved."""
    if save_dir is not None and (save_names is None or name in save_names):
        os.makedirs(save_dir, exist_ok=True)
        fig = plt.gcf()
        fig.savefig(os.path.join(save_dir, f"{name}.png"), dpi=300, bbox_inches="tight")
        fig.savefig(os.path.join(save_dir, f"{name}.pdf"), bbox_inches="tight")
    plt.show()


def plot_stage1_results(summary_df: pd.DataFrame, methods: list[str], n_jobs_values: list[int],
                        save_dir: str | None = None, save_names: list[str] | None = None) -> None:
    """Runtime, speedup (Figure 5), efficiency and throughput against the number of workers, one
    line per method; error bars are the standard error over repeats. With save_dir, each plot is
    also saved there as stage1_<metric>_<workload>.png and .pdf, or only those named in
    save_names (show_and_save)."""
    metric_specs = [
        {
            "name": "runtime",
            "mean": "mean_runtime_sec",
            "stderr": "stderr_runtime_sec",
            "ylabel": "Mean runtime (seconds)",
            "title": "Object Identification runtime vs number of workers",
        },
        {
            "name": "speedup",
            "mean": "mean_speedup",
            "stderr": "stderr_speedup",
            "ylabel": "Mean speedup",
            "title": "Object Identification speedup vs number of workers",
        },
        {
            "name": "efficiency",
            "mean": "mean_efficiency",
            "stderr": "stderr_efficiency",
            "ylabel": "Mean efficiency",
            "title": "Object Identification vs number of workers",
        },
        {
            "name": "throughput",
            "mean": "mean_throughput_steps_per_sec",
            "stderr": "stderr_throughput_steps_per_sec",
            "ylabel": "Mean throughput (time steps/second)",
            "title": "Object Identification throughput vs number of workers",
        },
    ]

    workloads = list(summary_df["workload"].unique())

    for workload in workloads:
        workload_df = summary_df[summary_df["workload"] == workload]

        for spec in metric_specs:
            plt.figure(figsize=(7, 5))

            for method in methods:
                sub = workload_df[
                    workload_df["method"] == method
                ].sort_values("n_jobs")

                plt.errorbar(
                    sub["n_jobs"],
                    sub[spec["mean"]],
                    yerr=sub[spec["stderr"]],
                    marker="o",
                    capsize=4,
                    label=method,
                )

            plt.xlabel("Number of workers")
            plt.ylabel(spec["ylabel"])
            # plt.title(f"{spec['title']} ({workload})")
            if spec["mean"] == "mean_speedup":
                plt.title(spec["title"])
            else:
                plt.title(f"{spec['title']} ({workload})")

            plt.xticks(n_jobs_values)
            plt.grid(True)
            plt.legend()
            show_and_save(f"stage1_{spec['name']}_{workload}", save_dir, save_names)


# ==========================================================
# STAGE 2 (Figure 6) -- event association and classification
# ==========================================================

def build_time_pairs(start: datetime, end: datetime, step: timedelta) -> tuple[list[str], list[tuple[str, str]]]:
    """The time steps from start to end every step (as text) and the consecutive (t0, t1) pairs."""
    times = []
    t = start
    while t <= end:
        times.append(t.strftime(TIME_FMT))
        t += step

    pair_list = list(zip(times[:-1], times[1:]))
    return times, pair_list


def make_pair_chunks(pair_list: list[tuple[str, str]], n_jobs: int, method: str,
                     medium_pairs_per_task: int) -> list[list[tuple[str, str]]]:
    """Splits the time-step pairs into tasks, as make_time_chunks does for time steps."""
    if n_jobs is None or n_jobs <= 1:
        return [pair_list]

    if method == FINE_GRAINED:
        return [[pair] for pair in pair_list]

    if method == MEDIUM_GRAINED:
        return chunk_list(pair_list, medium_pairs_per_task)

    if method == COARSE_GRAINED:
        chunks = np.array_split(pair_list, n_jobs)
        return [list(chunk) for chunk in chunks if len(chunk) > 0]

    raise ValueError(f"Unknown method: {method}")


def count_edges_in_pair_chunk(pair_chunk: list[tuple[str, str]], weights_flat: np.ndarray, *,
                              neo4j_uri: str, neo4j_user: str, neo4j_password: str, database: str,
                              iou_thresh: float, overlap_thresh: float, size_thresh: float) -> dict:
    """
    Benchmark worker: same work as the pipeline's Stage 2 worker
    (process_pair_chunk_joblib in src/stage2.py) -- reads each time step's
    nodes from Neo4j and computes the edges -- but returns only the number
    of edges, so the timing excludes sending edges back and writing them.
    """
    neo = Neo4jClient(neo4j_uri, neo4j_user, neo4j_password, database)
    try:
        edges = compute_edges_for_pair_chunk(
            pair_chunk, neo, weights_flat,
            iou_thresh=iou_thresh, overlap_thresh=overlap_thresh, size_thresh=size_thresh,
        )
        return {
            "chunk_start": pair_chunk[0][0],
            "chunk_end": pair_chunk[-1][1],
            "n_pairs": len(pair_chunk),
            "n_edges": len(edges),
        }
    finally:
        neo.close()


def run_stage2_compute_only(start: datetime, end: datetime, n_jobs: int, method: str, weights_flat: np.ndarray, *,
                            step: timedelta, medium_pairs_per_task: int, neo4j_uri: str, neo4j_user: str,
                            neo4j_password: str, database: str, iou_thresh: float, overlap_thresh: float,
                            size_thresh: float) -> dict:
    """One timed run of Stage 2's work without writing (reading each time step's storms from Neo4j
    and computing the edges) with n_jobs workers and one chunking method. Returns runtime_sec,
    total_pairs, total_chunks, total_edges and throughput_pairs_per_sec."""
    _, pair_list = build_time_pairs(start, end, step)

    if n_jobs is None or n_jobs <= 1:
        pair_chunks = [pair_list]
    else:
        pair_chunks = make_pair_chunks(pair_list, n_jobs, method, medium_pairs_per_task)

    worker_settings = dict(
        neo4j_uri=neo4j_uri, neo4j_user=neo4j_user, neo4j_password=neo4j_password, database=database,
        iou_thresh=iou_thresh, overlap_thresh=overlap_thresh, size_thresh=size_thresh,
    )

    start_time = time.perf_counter()

    if n_jobs is None or n_jobs <= 1:
        results = [
            count_edges_in_pair_chunk(chunk, weights_flat, **worker_settings)
            for chunk in pair_chunks
        ]
    else:
        results = Parallel(
            n_jobs=n_jobs,
            backend="loky",
            verbose=0,
        )(
            delayed(count_edges_in_pair_chunk)(chunk, weights_flat, **worker_settings)
            for chunk in pair_chunks
        )

    elapsed = time.perf_counter() - start_time

    total_edges = sum(r["n_edges"] for r in results)
    total_pairs = len(pair_list)
    total_chunks = len(pair_chunks)

    return {
        "runtime_sec": elapsed,
        "total_pairs": total_pairs,
        "total_chunks": total_chunks,
        "total_edges": total_edges,
        "throughput_pairs_per_sec": total_pairs / elapsed if elapsed > 0 else np.nan,
    }


def run_stage2_parallelization_experiment(*, neo4j_uri: str, neo4j_user: str, neo4j_password: str,
                                          database: str, const_path: str, grid_size: float, step: timedelta,
                                          iou_thresh: float, overlap_thresh: float, size_thresh: float,
                                          workloads: dict[str, dict], methods: list[str],
                                          n_jobs_values: list[int], n_repeats: int,
                                          medium_pairs_per_task: int,
                                          figure_dir: str | None = None,
                                          figure_names: list[str] | None = None,
                                          results_dir: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Figure 6: as run_stage1_parallelization_experiment, for Stage 2 (time-step pairs instead of
    time steps; nodes are read from `database`, nothing is written; figures also saved in
    figure_dir, if given; only those named in figure_names, if given; tables saved in results_dir
    as stage2_runs.csv and stage2_summary.csv, if given). Returns (actual_run_df,
    analysis_run_df, summary_df, best_df)."""
    print("\n============================================================")
    print("Stage 2 parallelization strategy experiment")
    print("============================================================")
    print(f"Methods: {methods}")
    print(f"n_jobs values: {n_jobs_values}")
    print(f"Medium chunk size: {medium_pairs_per_task} pairs per task")
    print(f"Number of repeats: {n_repeats}")
    print("Neo4j writing is excluded from timing.")
    print("============================================================\n")

    print("Loading analytic (spherical) cell area weights once outside timed runs...")
    weights_flat, nlat, nlon = build_cell_area_weights(const_path, grid_size)
    print(f"Loaded weights: nlat={nlat}, nlon={nlon}, total_cells={weights_flat.size}\n")

    run_settings = dict(
        step=step, medium_pairs_per_task=medium_pairs_per_task,
        neo4j_uri=neo4j_uri, neo4j_user=neo4j_user, neo4j_password=neo4j_password, database=database,
        iou_thresh=iou_thresh, overlap_thresh=overlap_thresh, size_thresh=size_thresh,
    )

    actual_run_rows = []

    for workload_name, cfg in workloads.items():
        start = cfg["start"]
        end = cfg["end"]

        _, pair_list = build_time_pairs(start, end, step)
        n_pairs = len(pair_list)

        print("\n------------------------------------------------------------")
        print(f"Workload: {workload_name}")
        print(f"Start: {start.strftime(TIME_FMT)}")
        print(f"End:   {end.strftime(TIME_FMT)}")
        print(f"Total Stage 2 units: {n_pairs} time-step pairs")
        print("------------------------------------------------------------")

        # Sequential baseline
        print("\nSequential baseline: n_jobs = 1")
        for repeat in range(1, n_repeats + 1):
            result = run_stage2_compute_only(
                start=start,
                end=end,
                n_jobs=1,
                method="sequential_baseline",
                weights_flat=weights_flat,
                **run_settings,
            )

            print(
                f"  repeat {repeat}/{n_repeats} | "
                f"chunks={result['total_chunks']} | "
                f"edges={result['total_edges']} | "
                f"runtime={result['runtime_sec']:.3f} s | "
                f"throughput={result['throughput_pairs_per_sec']:.3f} pairs/s"
            )

            actual_run_rows.append({
                "workload": workload_name,
                "method": "sequential_baseline",
                "n_jobs": 1,
                "repeat": repeat,
                **result,
            })

        # Parallel methods
        for method in methods:
            for n_jobs in [p for p in n_jobs_values if p > 1]:
                print(f"\nMethod: {method} | n_jobs = {n_jobs}")

                for repeat in range(1, n_repeats + 1):
                    result = run_stage2_compute_only(
                        start=start,
                        end=end,
                        n_jobs=n_jobs,
                        method=method,
                        weights_flat=weights_flat,
                        **run_settings,
                    )

                    print(
                        f"  repeat {repeat}/{n_repeats} | "
                        f"chunks={result['total_chunks']} | "
                        f"edges={result['total_edges']} | "
                        f"runtime={result['runtime_sec']:.3f} s | "
                        f"throughput={result['throughput_pairs_per_sec']:.3f} pairs/s"
                    )

                    actual_run_rows.append({
                        "workload": workload_name,
                        "method": method,
                        "n_jobs": n_jobs,
                        "repeat": repeat,
                        **result,
                    })

    actual_run_df = pd.DataFrame(actual_run_rows)
    analysis_run_df = build_stage2_analysis_run_table(actual_run_df, methods)
    summary_df = build_stage2_summary_table(analysis_run_df)
    best_df = get_best_methods(summary_df)

    print("\n\n============================================================")
    print("ACTUAL RUNS")
    print("============================================================")
    print(actual_run_df.to_string(index=False))

    print("\n\n============================================================")
    print("ANALYSIS RUN TABLE")
    print("Includes duplicated n_jobs=1 baseline for each method.")
    print("Speedup and efficiency are computed relative to the sequential baseline.")
    print("============================================================")
    print(analysis_run_df.to_string(index=False))

    print("\n\n============================================================")
    print("SUMMARY TABLE")
    print("Mean ± standard error over repeated runs")
    print("============================================================")
    print(summary_df.to_string(index=False))

    print("\n\n============================================================")
    print("BEST METHOD BY WORKLOAD AND n_jobs")
    print("Lower mean runtime is better.")
    print("============================================================")
    print(best_df.to_string(index=False))

    save_tables(results_dir, {"stage2_runs": actual_run_df, "stage2_summary": summary_df})
    plot_stage2_results(summary_df, methods, n_jobs_values, save_dir=figure_dir, save_names=figure_names)

    return actual_run_df, analysis_run_df, summary_df, best_df


def build_stage2_analysis_run_table(actual_run_df: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    """As build_stage1_analysis_run_table, for the Stage 2 runs."""
    rows = []

    baseline_df = actual_run_df[
        actual_run_df["method"] == "sequential_baseline"
    ].copy()

    parallel_df = actual_run_df[
        actual_run_df["method"] != "sequential_baseline"
    ].copy()

    # Duplicate baseline for each method so plots start at n_jobs=1 consistently
    for _, row in baseline_df.iterrows():
        for method in methods:
            out = row.to_dict()
            out["method"] = method
            out["speedup"] = 1.0
            out["efficiency"] = 1.0
            rows.append(out)

    baseline_lookup = baseline_df[
        ["workload", "repeat", "runtime_sec"]
    ].rename(columns={"runtime_sec": "baseline_runtime_sec"})

    merged = parallel_df.merge(
        baseline_lookup,
        on=["workload", "repeat"],
        how="left",
    )

    for _, row in merged.iterrows():
        out = row.to_dict()
        speedup = row["baseline_runtime_sec"] / row["runtime_sec"]
        efficiency = speedup / row["n_jobs"]

        out["speedup"] = float(speedup)
        out["efficiency"] = float(efficiency)
        rows.append(out)

    analysis_run_df = pd.DataFrame(rows)

    ordered_cols = [
        "workload",
        "method",
        "n_jobs",
        "repeat",
        "runtime_sec",
        "throughput_pairs_per_sec",
        "speedup",
        "efficiency",
        "total_pairs",
        "total_chunks",
        "total_edges",
    ]

    return analysis_run_df[ordered_cols]


def build_stage2_summary_table(analysis_run_df: pd.DataFrame) -> pd.DataFrame:
    """As build_stage1_summary_table, for the Stage 2 runs (pairs and edges instead of time steps and storms)."""
    rows = []
    group_cols = ["workload", "method", "n_jobs"]

    for keys, grp in analysis_run_df.groupby(group_cols):
        workload, method, n_jobs = keys

        rows.append({
            "workload": workload,
            "method": method,
            "n_jobs": n_jobs,
            "mean_runtime_sec": float(np.mean(grp["runtime_sec"])),
            "stderr_runtime_sec": standard_error(grp["runtime_sec"]),
            "mean_throughput_pairs_per_sec": float(np.mean(grp["throughput_pairs_per_sec"])),
            "stderr_throughput_pairs_per_sec": standard_error(grp["throughput_pairs_per_sec"]),
            "mean_speedup": float(np.mean(grp["speedup"])),
            "stderr_speedup": standard_error(grp["speedup"]),
            "mean_efficiency": float(np.mean(grp["efficiency"])),
            "stderr_efficiency": standard_error(grp["efficiency"]),
            "total_pairs": int(grp["total_pairs"].iloc[0]),
            "mean_chunks": float(np.mean(grp["total_chunks"])),
            "mean_edges": float(np.mean(grp["total_edges"])),
        })

    summary_df = pd.DataFrame(rows)

    method_order = {
        FINE_GRAINED: 0,
        MEDIUM_GRAINED: 1,
        COARSE_GRAINED: 2,
    }

    summary_df["method_order"] = summary_df["method"].map(method_order)
    summary_df = summary_df.sort_values(
        ["workload", "method_order", "n_jobs"]
    ).drop(columns=["method_order"])

    return summary_df


def plot_stage2_results(summary_df: pd.DataFrame, methods: list[str], n_jobs_values: list[int],
                        save_dir: str | None = None, save_names: list[str] | None = None) -> None:
    """As plot_stage1_results, for Stage 2 (the speedup plot is Figure 6); saved as
    stage2_<metric>_<workload>."""
    metric_specs = [
        {
            "name": "runtime",
            "mean": "mean_runtime_sec",
            "stderr": "stderr_runtime_sec",
            "ylabel": "Mean runtime (seconds)",
            "title": "Stage 2 runtime vs number of workers",
        },
        {
            "name": "speedup",
            "mean": "mean_speedup",
            "stderr": "stderr_speedup",
            "ylabel": "Mean speedup",
            "title": "Event Association and Classification speedup vs number of workers",
        },
        {
            "name": "efficiency",
            "mean": "mean_efficiency",
            "stderr": "stderr_efficiency",
            "ylabel": "Mean efficiency",
            "title": "Stage 2 efficiency vs number of workers",
        },
        {
            "name": "throughput",
            "mean": "mean_throughput_pairs_per_sec",
            "stderr": "stderr_throughput_pairs_per_sec",
            "ylabel": "Mean throughput (pairs/second)",
            "title": "Stage 2 throughput vs number of workers",
        },
    ]

    workloads = list(summary_df["workload"].unique())

    for workload in workloads:
        workload_df = summary_df[summary_df["workload"] == workload]

        for spec in metric_specs:
            plt.figure(figsize=(7, 5))

            for method in methods:
                sub = workload_df[
                    workload_df["method"] == method
                ].sort_values("n_jobs")

                plt.errorbar(
                    sub["n_jobs"],
                    sub[spec["mean"]],
                    yerr=sub[spec["stderr"]],
                    marker="o",
                    capsize=4,
                    label=method,
                )

            plt.xlabel("Number of workers")
            plt.ylabel(spec["ylabel"])
            # plt.title(f"{spec['title']} ({workload})")
            if spec["mean"] == "mean_speedup":
                plt.title(spec["title"])
            else:
                plt.title(f"{spec['title']} ({workload})")
            plt.xticks(n_jobs_values)
            plt.grid(True)
            plt.legend()
            show_and_save(f"stage2_{spec['name']}_{workload}", save_dir, save_names)


# ==========================================================
# STAGE 3 (Figure 7) -- 3A serial lineage assignment, 3B parallel ages
# ==========================================================

def make_root_chunks(payloads: list, strategy: str, n_jobs: int, medium_roots_per_task: int = 16) -> list[list]:
    """Splits the lineages into tasks: one lineage per task ("fine"), medium_roots_per_task per task
    ("medium"), or about one task per worker ("coarse")."""
    n = len(payloads)

    if strategy == "fine":
        size = 1

    elif strategy == "medium":
        size = medium_roots_per_task

    elif strategy == "coarse":
        size = max(1, math.ceil(n / n_jobs))

    else:
        raise ValueError(f"unknown strategy: {strategy}")

    return [payloads[i:i + size] for i in range(0, n, size)]


def mean_se(x: np.ndarray, axis: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """
    Mean and standard error across repeats.
    If there is only one repeat, SE is reported as zero.
    """
    m = x.mean(axis=axis)

    if x.shape[axis] <= 1:
        se = np.zeros_like(m)
    else:
        se = x.std(axis=axis, ddof=1) / math.sqrt(x.shape[axis])

    return m, se


def set_mean_metric_ylim(ax: Axes, metric_values: list[tuple[np.ndarray, np.ndarray]], include_one: bool = False,
                         lower_zero: bool = False) -> None:
    """
    Choose a clean y-axis range from mean +/- SE values.
    """
    lows = []
    highs = []

    for m, se in metric_values:
        lows.extend((m - se).tolist())
        highs.extend((m + se).tolist())

    ymin = np.nanmin(lows)
    ymax = np.nanmax(highs)

    if include_one:
        ymin = min(ymin, 1.0)
        ymax = max(ymax, 1.0)

    if lower_zero:
        ymin = min(ymin, 0.0)

    span = ymax - ymin
    pad = 0.08 * span if span > 0 else 0.1 * max(abs(ymax), 1.0)

    ymin = ymin - pad
    ymax = ymax + pad

    if lower_zero:
        ymin = max(0.0, ymin)

    ax.set_ylim(ymin, ymax)


def run_stage3_parallelization_experiment(*, neo4j_uri: str, neo4j_user: str, neo4j_password: str,
                                          database: str, n_repeats_3a: int, n_jobs_values: list[int],
                                          n_repeats: int, strategies: list[str], medium_roots_per_task: int,
                                          results_dir: str | None = None
                                          ) -> tuple[dict[str, dict], dict[str, np.ndarray]]:
    """
    Reads the whole graph once, times 3A (serial lineage assignment), then
    benchmarks 3B (age computation, compute-only, no DB writes) for each
    chunking strategy and number of workers. Returns (summary, runtime).
    With results_dir, the 3A times and the 3B runs and summary are also saved there as
    stage3_lineage_runs.csv, stage3_ages_runs.csv and stage3_ages_summary.csv (save_tables).
    """
    # ======================== RUN STAGE 3A ========================
    neo = Neo4jClient(neo4j_uri, neo4j_user, neo4j_password, database)
    neo.create_indexes("app_id", "Time", "Root_ID")

    t0 = time.time()
    graph = neo.read_graph()
    read_time = time.time() - t0
    neo.close()   # 3B benchmark works purely in memory; no DB needed past here
    print(f"[read] {graph['n_nodes']:,} nodes, {graph['n_edges']:,} edges "
          f"in {read_time:.2f}s (diagnostic, excluded from speedup)")

    a_times = []
    gid = rid = root_start = None
    for _ in range(n_repeats_3a):
        t0 = time.time()
        gid, rid, root_start = assign_lineage(graph)
        a_times.append(time.time() - t0)

    a_times = np.array(a_times)
    a_mean = a_times.mean()
    a_se   = a_times.std(ddof=1) / math.sqrt(n_repeats_3a) if n_repeats_3a > 1 else 0.0
    n_roots = len(set(rid.values()))

    print("=" * 60)
    print("STAGE 3A — serial lineage assignment (NOT parallelizable)")
    print(f"  nodes = {graph['n_nodes']:,}   edges = {graph['n_edges']:,}   roots = {n_roots:,}")
    print(f"  runtime = {a_mean:.2f} s  ± {a_se:.2f} s   (mean of {n_repeats_3a} runs)")
    print("=" * 60)

    # ======================== RUN STAGE 3B BENCHMARK ========================
    payloads = group_by_root(graph, rid)

    total_nodes = graph["n_nodes"]
    total_roots = len(payloads)

    print(f"[3B] total_roots = {total_roots:,}   total_nodes = {total_nodes:,}")

    for st in strategies:
        nchunks_p8 = len(make_root_chunks(payloads, st, 8, medium_roots_per_task))
        print(f"     #chunks ({st:6s}) at p=8: {nchunks_p8:,}")

    runtime = {
        st: np.zeros((n_repeats, len(n_jobs_values)))
        for st in strategies
    }

    for st in strategies:
        for rep in range(n_repeats):
            for pi, p in enumerate(n_jobs_values):
                chunks = make_root_chunks(
                    payloads,
                    st,
                    p,
                    medium_roots_per_task
                )

                t0 = time.time()

                if p == 1:
                    _ = [
                        compute_ages_for_chunk(ch)
                        for ch in chunks
                    ]
                else:
                    _ = Parallel(n_jobs=p, backend="loky")(
                        delayed(compute_ages_for_chunk)(ch)
                        for ch in chunks
                    )

                runtime[st][rep, pi] = time.time() - t0

            print(f"[3B] strategy={st:7s} repeat {rep + 1}/{n_repeats} done")

    # ======================== METRICS ========================
    jobs = np.array(n_jobs_values)

    summary = {}

    for st in strategies:
        rt = runtime[st]

        speedup = rt[:, 0:1] / rt
        efficiency = speedup / jobs[None, :]
        throughput = total_nodes / rt

        summary[st] = {
            "rt": mean_se(rt),
            "sp": mean_se(speedup),
            "ef": mean_se(efficiency),
            "tp": mean_se(throughput),
        }

    # ======================== CONSOLE TABLES ========================
    print("\nStage 3B mean runtime (s):")
    print("  strategy " + "".join(f"  p={p:<9}" for p in n_jobs_values))

    for st in strategies:
        m, se = summary[st]["rt"]
        print(
            f"  {st:8s} "
            + "".join(f"  {m[i]:7.4f}±{se[i]:.4f}" for i in range(len(n_jobs_values)))
        )

    print("\nStage 3B mean speedup:")
    print("  strategy " + "".join(f"  p={p:<9}" for p in n_jobs_values))

    for st in strategies:
        m, se = summary[st]["sp"]
        print(
            f"  {st:8s} "
            + "".join(f"  {m[i]:7.3f}±{se[i]:.3f}" for i in range(len(n_jobs_values)))
        )

    best = min(
        strategies,
        key=lambda s: summary[s]["rt"][0][-1]
    )

    print(
        f"\nBest strategy at p={n_jobs_values[-1]}: '{best}' "
        f"(mean runtime {summary[best]['rt'][0][-1]:.4f}s, "
        f"mean speedup {summary[best]['sp'][0][-1]:.2f}x)"
    )

    print(
        "\nNote: if mean speedup is below 1, parallel overhead is larger than the "
        "compute-only workload for that chunking strategy."
    )

    save_tables(results_dir, {
        "stage3_lineage_runs": pd.DataFrame({"repeat": np.arange(1, n_repeats_3a + 1), "runtime_sec": a_times}),
        "stage3_ages_runs": pd.DataFrame([
            {"strategy": st, "repeat": rep + 1, "n_jobs": p, "runtime_sec": float(runtime[st][rep, pi])}
            for st in strategies for rep in range(n_repeats) for pi, p in enumerate(n_jobs_values)
        ]),
        "stage3_ages_summary": stage3_summary_table(summary, n_jobs_values),
    })

    return summary, runtime


def plot_mean_metric(summary: dict[str, dict], metric_key: str, ylabel: str, title: str, include_one: bool = False,
                     lower_zero: bool = False, *, strategies: list[str], strategy_labels: dict[str, str],
                     n_jobs_values: list[int], save_dir: str | None = None, name: str | None = None,
                     save_names: list[str] | None = None) -> None:
    """One Stage 3B figure: the metric's mean +/- standard error against the number of workers, one
    line per strategy. metric_key: "rt" (runtime), "sp" (speedup), "ef" (efficiency) or "tp"
    (throughput). With save_dir, also saved there as <name>.png and .pdf (with save_names, only
    if name is in it)."""
    fig, ax = plt.subplots(figsize=(6.4, 4.4))

    metric_values = []

    for st in strategies:
        m, se = summary[st][metric_key]
        metric_values.append((m, se))

        ax.errorbar(
            n_jobs_values,
            m,
            yerr=se,
            marker="o",
            linewidth=1.8,
            capsize=4,
            label=strategy_labels[st],
        )

    if include_one:
        ax.axhline(
            1.0,
            color="gray",
            linestyle=":",
            linewidth=1.2,
            alpha=0.8
        )

    set_mean_metric_ylim(
        ax,
        metric_values,
        include_one=include_one,
        lower_zero=lower_zero
    )

    ax.set_xlabel("Number of workers")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xticks(n_jobs_values)
    ax.grid(True, alpha=0.3)
    ax.legend(title="chunking")
    fig.tight_layout()
    show_and_save(name or f"stage3_ages_{metric_key}", save_dir, save_names)


def plot_stage3_results(summary: dict[str, dict], *, strategies: list[str], strategy_labels: dict[str, str],
                        n_jobs_values: list[int], save_dir: str | None = None,
                        save_names: list[str] | None = None) -> None:
    """The four Stage 3B plots: mean runtime, speedup (Figure 7), efficiency, throughput. With
    save_dir, each is also saved there as stage3_ages_<metric>.png and .pdf, or only those
    named in save_names."""
    plot_settings = dict(strategies=strategies, strategy_labels=strategy_labels, n_jobs_values=n_jobs_values,
                         save_dir=save_dir, save_names=save_names)

    plot_mean_metric(
        summary,
        metric_key="rt",
        name="stage3_ages_runtime",
        ylabel="Mean runtime (s)",
        title="Stage 3B — mean runtime vs number of workers",
        include_one=False,
        lower_zero=True,
        **plot_settings,
    )

    plot_mean_metric(
        summary,
        metric_key="sp",
        name="stage3_ages_speedup",
        ylabel="Mean speedup",
        title="Lineage Assignment — Age Computation: Speedup vs. Number of Workers",
        include_one=True,
        lower_zero=False,
        **plot_settings,
    )

    plot_mean_metric(
        summary,
        metric_key="ef",
        name="stage3_ages_efficiency",
        ylabel="Mean efficiency",
        title="Stage 3B — mean efficiency vs number of workers",
        include_one=True,
        lower_zero=False,
        **plot_settings,
    )

    plot_mean_metric(
        summary,
        metric_key="tp",
        name="stage3_ages_throughput",
        ylabel="Mean throughput (node ages / s)",
        title="Stage 3B — mean throughput vs number of workers",
        include_one=False,
        lower_zero=True,
        **plot_settings,
    )


# ==========================================================
# WHOLE-STAGE SCALING (database included)
# ==========================================================
# The benchmarks above time only each stage's parallel part. This one times
# each COMPLETE stage -- the same stage functions the production notebook runs,
# database work included -- for each number of workers. If the whole stage
# stops getting faster while its parallel part keeps speeding up, the
# bottleneck has moved from computing to the database.

# Which part of each stage runs in parallel workers, and which parts are
# database work done by the main process (keys of the dicts the three stage functions return).
PARALLEL_PART = {"Stage 1": "find_storms", "Stage 2": "find_edges", "Stage 3": "compute_3b"}
DATABASE_PARTS = {
    "Stage 1": ["db_setup", "db_write"],
    "Stage 2": ["db_setup", "db_write"],
    "Stage 3": ["db_setup", "db_read", "db_write_labels", "db_write_ages", "db_checks"],
}


def run_whole_stage_scaling_experiment(start: datetime, end: datetime, *, neo4j_uri: str, neo4j_user: str,
                                       neo4j_password: str, database: str, protected_databases: list[str],
                                       n_jobs_values: list[int], n_repeats: int, stage1_settings: dict,
                                       stage2_settings: dict, stage3_settings: dict,
                                       results_dir: str | None = None
                                       ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Runs Stage 1, 2 and 3 end to end (database included) n_repeats times for
    each number of workers, and returns (runs_df, summary_df). With results_dir, both are
    also saved there as whole_stage_runs.csv and whole_stage_summary.csv (save_tables).

    This REWRITES the whole graph in `database`, so it refuses to run on any
    name in protected_databases (the reference graph the other experiments read).
    stage1_settings / stage2_settings / stage3_settings: everything run_object_identification /
    run_event_association / run_lineage_assignment needs besides the database connection and n_jobs.
    """
    if database in protected_databases:
        raise ValueError(
            f"Refusing to run: this test rewrites the whole graph in {database!r}, which is "
            f"protected {sorted(protected_databases)}. Point it at a scratch database."
        )
    if 1 not in n_jobs_values:
        raise ValueError("n_jobs_values must include 1 (the baseline for speedup).")

    conn = dict(neo4j_uri=neo4j_uri, neo4j_user=neo4j_user, neo4j_password=neo4j_password, database=database)

    print("\n============================================================")
    print("Whole-stage scaling experiment (database included)")
    print("============================================================")
    print(f"Database rewritten by this test: {database}")
    print(f"n_jobs values: {n_jobs_values}")
    print(f"Number of repeats: {n_repeats}")
    print(f"Window: {start:%Y-%m-%d %H:%M} -> {end:%Y-%m-%d %H:%M}")
    print("============================================================\n")

    rows = []
    for repeat in range(1, n_repeats + 1):
        for n_jobs in n_jobs_values:
            for stage in ("Stage 1", "Stage 2", "Stage 3"):
                # Each stage prints a long log; keep only the times it returns.
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    if stage == "Stage 1":
                        t = run_object_identification(start, end, **conn, n_jobs=n_jobs, **stage1_settings)
                    elif stage == "Stage 2":
                        t = run_event_association(start, end, **conn, n_jobs=n_jobs, **stage2_settings)
                    else:
                        t = run_lineage_assignment(**conn, n_jobs=n_jobs, **stage3_settings)

                parallel = t[PARALLEL_PART[stage]]
                db = sum(t[k] for k in DATABASE_PARTS[stage])
                rows.append({
                    "repeat": repeat,
                    "n_jobs": n_jobs,
                    "stage": stage,
                    "total_sec": t["total"],
                    "parallel_part_sec": parallel,
                    "database_sec": db,
                    "other_sec": t["total"] - parallel - db,
                })
                print(f"  repeat {repeat}/{n_repeats} | n_jobs={n_jobs} | {stage}: total {t['total']:6.1f} s | "
                      f"parallel part {parallel:6.1f} s | database {db:6.1f} s")

    runs_df = pd.DataFrame(rows)
    summary_df = build_whole_stage_summary(runs_df)

    print("\n\n============================================================")
    print("WHOLE-STAGE SUMMARY")
    print("Mean ± standard error over repeated runs; speedup relative to n_jobs=1")
    print("============================================================")
    print(summary_df.to_string(index=False))

    save_tables(results_dir, {"whole_stage_runs": runs_df, "whole_stage_summary": summary_df})

    return runs_df, summary_df


def build_whole_stage_summary(runs_df: pd.DataFrame) -> pd.DataFrame:
    """Per stage and number of workers: mean and standard error over the repeats of the total,
    parallel-part, database and other time, and of the two speedups (each run relative to the
    one-worker run of the same stage and repeat)."""
    runs = runs_df.copy()

    # Speedup of each run relative to the n_jobs=1 run of the same stage and repeat.
    base = runs[runs["n_jobs"] == 1].set_index(["stage", "repeat"])
    keys = list(zip(runs["stage"], runs["repeat"]))
    runs["speedup_total"] = base.loc[keys, "total_sec"].to_numpy() / runs["total_sec"].to_numpy()
    runs["speedup_parallel_part"] = base.loc[keys, "parallel_part_sec"].to_numpy() / runs["parallel_part_sec"].to_numpy()

    rows = []
    for (stage, n_jobs), grp in runs.groupby(["stage", "n_jobs"]):
        row = {"stage": stage, "n_jobs": n_jobs}
        for col in ("total_sec", "parallel_part_sec", "database_sec", "other_sec",
                    "speedup_total", "speedup_parallel_part"):
            row[f"mean_{col}"] = float(np.mean(grp[col]))
            row[f"stderr_{col}"] = standard_error(grp[col])
        rows.append(row)

    return pd.DataFrame(rows).sort_values(["stage", "n_jobs"])


def plot_whole_stage_results(summary_df: pd.DataFrame, n_jobs_values: list[int], save_dir: str | None = None,
                             save_names: list[str] | None = None) -> None:
    """Per stage: where the time goes (stacked bars), and speedup of the whole stage vs its parallel part.
    With save_dir, also saved there as whole_stage_<stage>_time and whole_stage_<stage>_speedup
    (.png and .pdf), or only those named in save_names."""
    parts = [
        ("mean_parallel_part_sec", "parallel part (workers)"),
        ("mean_database_sec", "database (main process)"),
        ("mean_other_sec", "other (serial work, overhead)"),
    ]

    for stage in ("Stage 1", "Stage 2", "Stage 3"):
        tag = stage.replace(" ", "").lower()          # "stage1", ... (file names)
        sub = summary_df[summary_df["stage"] == stage].sort_values("n_jobs")
        if sub.empty:
            continue

        x = np.arange(len(sub))
        bottom = np.zeros(len(sub))
        plt.figure(figsize=(7, 5))
        for col, label in parts:
            values = sub[col].to_numpy()
            plt.bar(x, values, bottom=bottom, label=label)
            bottom += values
        plt.xticks(x, sub["n_jobs"])
        plt.xlabel("Number of workers")
        plt.ylabel("Mean time (seconds)")
        plt.title(f"{stage}: where the time goes (whole stage, database included)")
        plt.grid(True, axis="y", alpha=0.3)
        plt.legend()
        show_and_save(f"whole_stage_{tag}_time", save_dir, save_names)

        plt.figure(figsize=(7, 5))
        for key, label in (("speedup_total", "whole stage (database included)"),
                           ("speedup_parallel_part", "parallel part only")):
            plt.errorbar(
                sub["n_jobs"],
                sub[f"mean_{key}"],
                yerr=sub[f"stderr_{key}"],
                marker="o",
                capsize=4,
                label=label,
            )
        plt.xlabel("Number of workers")
        plt.ylabel("Mean speedup")
        plt.title(f"{stage}: speedup, whole stage vs parallel part")
        plt.xticks(n_jobs_values)
        plt.grid(True)
        plt.legend()
        show_and_save(f"whole_stage_{tag}_speedup", save_dir, save_names)


# ==========================================================
# RESULT TABLES: saved as CSV, and the figures redrawn from them
# ==========================================================

# Stage 3B metric keys (as in plot_stage3_results) and their column names in stage3_ages_summary.csv
STAGE3_METRICS = {"rt": "runtime_sec", "sp": "speedup", "ef": "efficiency", "tp": "throughput_nodes_per_sec"}


def save_tables(results_dir: str | None, tables: dict[str, pd.DataFrame]) -> None:
    """With results_dir, saves each table as <results_dir>/<name>.csv (the folder is created if
    needed), so the numbers behind the figures are kept and the figures can be redrawn from them
    (redraw_experiment3_figures). Without results_dir, does nothing."""
    if results_dir is None:
        return
    os.makedirs(results_dir, exist_ok=True)
    for name, table in tables.items():
        path = os.path.join(results_dir, f"{name}.csv")
        table.to_csv(path, index=False)
        print(f"Saved: {path}")


def stage3_summary_table(summary: dict[str, dict], n_jobs_values: list[int]) -> pd.DataFrame:
    """The Stage 3B summary (run_stage3_parallelization_experiment) as a table: one row per
    strategy and number of workers, with a mean_<metric> and a stderr_<metric> column per metric."""
    rows = []
    for st, metrics in summary.items():
        for i, p in enumerate(n_jobs_values):
            row = {"strategy": st, "n_jobs": p}
            for key, col in STAGE3_METRICS.items():
                m, se = metrics[key]
                row[f"mean_{col}"] = float(m[i])
                row[f"stderr_{col}"] = float(se[i])
            rows.append(row)
    return pd.DataFrame(rows)


def stage3_summary_from_table(table: pd.DataFrame) -> tuple[dict[str, dict], list[str], list[int]]:
    """Inverse of stage3_summary_table: (summary, strategies, n_jobs_values), as
    plot_stage3_results takes them."""
    strategies = list(pd.unique(table["strategy"]))
    n_jobs_values = sorted(int(p) for p in pd.unique(table["n_jobs"]))
    summary = {}
    for st in strategies:
        sub = table[table["strategy"] == st].sort_values("n_jobs")
        summary[st] = {key: (sub[f"mean_{col}"].to_numpy(), sub[f"stderr_{col}"].to_numpy())
                       for key, col in STAGE3_METRICS.items()}
    return summary, strategies, n_jobs_values


def redraw_experiment3_figures(results_dir: str, *, save_dir: str | None = None,
                               save_names: list[str] | None = None) -> None:
    """Redraws Experiment 3's figures from the CSV tables in results_dir (save_tables), in
    seconds and without rerunning anything -- e.g. after changing a plot's title or font. With
    save_dir, saves them as the experiment does (only those named in save_names, if given).
    Missing tables are skipped with a note."""
    def read(name: str) -> pd.DataFrame | None:
        path = os.path.join(results_dir, f"{name}.csv")
        if not os.path.exists(path):
            print(f"Not found, skipped: {path}")
            return None
        return pd.read_csv(path, float_precision="round_trip")   # numbers exactly as saved

    for name, plot in (("stage1_summary", plot_stage1_results), ("stage2_summary", plot_stage2_results)):
        table = read(name)
        if table is not None:
            methods = [m for m in (FINE_GRAINED, MEDIUM_GRAINED, COARSE_GRAINED) if m in set(table["method"])]
            n_jobs_values = sorted(int(p) for p in pd.unique(table["n_jobs"]))
            plot(table, methods, n_jobs_values, save_dir=save_dir, save_names=save_names)

    table = read("stage3_ages_summary")
    if table is not None:
        summary, strategies, n_jobs_values = stage3_summary_from_table(table)
        plot_stage3_results(summary, strategies=strategies,
                            strategy_labels={st: f"{st}-grained chunking" for st in strategies},
                            n_jobs_values=n_jobs_values, save_dir=save_dir, save_names=save_names)

    table = read("whole_stage_summary")
    if table is not None:
        n_jobs_values = sorted(int(p) for p in pd.unique(table["n_jobs"]))
        plot_whole_stage_results(table, n_jobs_values, save_dir=save_dir, save_names=save_names)
