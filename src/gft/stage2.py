"""Stage 2 -- temporal association and transition classification (IoU / directional overlap on cell membership)."""
from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from gft.area import build_cell_area_weights
from gft.geo_utils import compute_velocity_kph
from gft.graph.schema import TIME_FMT, edges_from_records
from gft.graph.store import clear_window, open_store, resolve_store, using_store

if TYPE_CHECKING:
    from datetime import datetime, timedelta

    from gft.graph.store import GraphStore, StoreSpec

logger = logging.getLogger(__name__)

# Values this close count as equal. On a grid, IoU and overlap often have exact values (one
# cell against two of the same area: IoU 1/2), which the last bit of floating-point rounding
# would otherwise push to either side of a threshold, differently on different machines. So a
# value must exceed a threshold by more than this.
TIE_TOLERANCE = 1e-9


def above(values, threshold: float):
    """values > threshold, by more than TIE_TOLERANCE (an exact tie is not above)."""
    return values > threshold + TIE_TOLERANCE


# -----------------------
# CORE: LABEL MAPS / MATRICES
# -----------------------
def build_label_map(nodes: list[dict], n_total: int) -> np.ndarray:
    """Flat grid of n_total cells where each cell holds the 1-based position (in `nodes`)
    of the storm that contains it, or 0 for no storm. nodes: storm dicts with a "cells"
    list of flat grid indices (row * ncols + col)."""
    label_map = np.zeros(n_total, dtype=np.int32)

    for local_label, node in enumerate(nodes, start=1):
        cells = node["cells"]
        if cells is not None and len(cells):   # a list (Neo4j) or an array (Parquet)
            label_map[np.asarray(cells, dtype=np.int32)] = local_label

    return label_map


def compute_matrices(
    nodes0: list[dict], nodes1: list[dict], weights_flat: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | tuple[None, None, None, None]:
    """Area-weighted overlap between the storms of two consecutive time steps.

    nodes0 / nodes1: parent / child storm dicts (with "cells"); weights_flat: area of
    every grid cell (m^2), flat. Returns (iou, overlap, parent_area, child_area):
    iou[i, j] = A(p_i and c_j) / A(p_i or c_j); overlap[i, j] = A(p_i and c_j) / A(c_j)
    (directional, normalised by the child); and each storm's area. All None if either
    list is empty.
    """
    n0, n1 = len(nodes0), len(nodes1)

    if n0 == 0 or n1 == 0:
        return None, None, None, None

    n_total = weights_flat.size

    pmap = build_label_map(nodes0, n_total)
    cmap = build_label_map(nodes1, n_total)

    p_area = np.bincount(pmap, weights=weights_flat, minlength=n0 + 1)[1:]
    c_area = np.bincount(cmap, weights=weights_flat, minlength=n1 + 1)[1:]

    # Area of each (parent, child) intersection: the cells in both, summed by pair (in cell
    # order, as np.add.at would: the same sums to the last bit, much faster).
    mask = (pmap > 0) & (cmap > 0)
    pi = pmap[mask].astype(np.int64) - 1
    cj = cmap[mask].astype(np.int64) - 1
    inter = np.bincount(pi * n1 + cj, weights=weights_flat[mask], minlength=n0 * n1).reshape(n0, n1)

    union = p_area[:, None] + c_area[None, :] - inter

    iou = np.divide(
        inter,
        union,
        out=np.zeros_like(inter),
        where=(union > 0)
    )

    ov = np.divide(
        inter,
        c_area[None, :],
        out=np.zeros_like(inter),
        where=(c_area[None, :] > 0)
    )

    return iou, ov, p_area, c_area


# -----------------------
# EDGE LOGIC
# -----------------------
def make_edge_record(
    p_node: dict,
    c_node: dict,
    t0_str: str,
    t1_str: str,
    edge_type: str,
    iou_value: float,
    overlap_value: float,
    delta_area: float,
    velocity: float
) -> dict:
    """One EVOLVES_TO edge as Neo4jClient.write_edges expects it: parent and child app_id,
    Cluster_ID and time; IoU; directional overlap; relative area change |Ac - Ap| / Ap
    ("da"); centroid velocity in km/h ("v"); transition type ("type")."""
    return {
        "p_appid": p_node["app_id"],
        "c_appid": c_node["app_id"],
        "p_id": int(p_node["id"]),
        "c_id": int(c_node["id"]),
        "p_t": t0_str,
        "c_t": t1_str,
        "iou": float(iou_value),
        "overlap": float(overlap_value),
        "da": float(delta_area),
        "v": float(velocity),
        "type": edge_type,
    }


def compute_edges(nodes0: list[dict], nodes1: list[dict], t0_str: str, t1_str: str, weights_flat: np.ndarray, *,
                  iou_thresh: float, overlap_thresh: float, size_thresh: float) -> list[dict]:
    """Edges between the storms of two consecutive time steps, each with its transition type.

    1. Persistence: for each child, the parent with the highest IoU, if that IoU > iou_thresh;
       "Varied in Size" if the relative area change > size_thresh, otherwise "Unchanged".
    2. Split: a parent with directional overlap > overlap_thresh into two or more children
       gets a "Split" edge to each of them (replacing a persistence edge).
    3. Merge: a child receiving overlap > overlap_thresh from two or more parents gets a
       "Merged" edge from each (an existing Split edge is kept).
    4. A split child that also receives overlap from another parent: its Split edge becomes
       "Split+Merged" and the other parents' edges are "Merged".
    Every ">" is by more than TIE_TOLERANCE: a value tied with a threshold is not above it.
    nodes0 / nodes1: parent / child storm dicts as Neo4jClient.fetch returns them; t0_str /
    t1_str: the two times as text; weights_flat: cell areas (m^2). Returns edge records
    (make_edge_record).
    """
    n0, n1 = len(nodes0), len(nodes1)

    if n0 == 0 or n1 == 0:
        return []

    iou, ov, p_area, c_area = compute_matrices(nodes0, nodes1, weights_flat)

    if iou is None:
        return []

    edges_map = {}

    p_time = nodes0[0]["time"]
    c_time = nodes1[0]["time"]

    p_cx = np.array([n["cx"] for n in nodes0], dtype=float)
    p_cy = np.array([n["cy"] for n in nodes0], dtype=float)
    c_cx = np.array([n["cx"] for n in nodes1], dtype=float)
    c_cy = np.array([n["cy"] for n in nodes1], dtype=float)

    # ------------------------------------------------------
    # Phase 1: one-to-one continuation-like matching
    # For each CHILD, pick the parent with the highest IoU. If that IoU
    # clears iou_thresh, this is a continuation edge (persistence).
    # For each child, choose parent with max IoU.
    # If max IoU > threshold, create Unchanged / Varied in Size.
    # ------------------------------------------------------
    best_i = np.argmax(iou, axis=0)
    best_iou = iou[best_i, np.arange(n1)]

    for j in range(n1):
        bi = int(best_i[j])
        biou = float(best_iou[j])

        if above(biou, iou_thresh):
            da = abs(c_area[j] - p_area[bi]) / p_area[bi] if p_area[bi] > 0 else 0.0

            v = compute_velocity_kph(
                p_time,
                c_time,
                p_cy[bi],
                p_cx[bi],
                c_cy[j],
                c_cx[j]
            )

            label = "Varied in Size" if above(da, size_thresh) else "Unchanged"

            p_node = nodes0[bi]
            c_node = nodes1[j]
            key = (p_node["app_id"], c_node["app_id"])

            edges_map[key] = make_edge_record(
                p_node=p_node,
                c_node=c_node,
                t0_str=t0_str,
                t1_str=t1_str,
                edge_type=label,
                iou_value=biou,
                overlap_value=ov[bi, j],
                delta_area=da,
                velocity=v
            )

    # ------------------------------------------------------
    # Phase 2: split detection
    # For each PARENT, find all children whose directional overlap clears
    # overlap_thresh. If more than one child qualifies, this parent split.
    # One parent overlaps multiple children above threshold.
    # ------------------------------------------------------
    for i in range(n0):
        kids = np.where(above(ov[i, :], overlap_thresh))[0]

        if len(kids) > 1:
            for j in kids:
                da = abs(c_area[j] - p_area[i]) / p_area[i] if p_area[i] > 0 else 0.0

                v = compute_velocity_kph(
                    p_time,
                    c_time,
                    p_cy[i],
                    p_cx[i],
                    c_cy[j],
                    c_cx[j]
                )

                p_node = nodes0[i]
                c_node = nodes1[j]
                key = (p_node["app_id"], c_node["app_id"])

                edges_map[key] = make_edge_record(
                    p_node=p_node,
                    c_node=c_node,
                    t0_str=t0_str,
                    t1_str=t1_str,
                    edge_type="Split",
                    iou_value=iou[i, j],
                    overlap_value=ov[i, j],
                    delta_area=da,
                    velocity=v
                )

    # ------------------------------------------------------
    # Phase 3: merge detection
    # Symmetric to Phase 2: for each CHILD, if more than one parent's
    # directional overlap clears the threshold, multiple storms merged into it.
    # One child receives overlap from multiple parents above threshold.
    # ------------------------------------------------------
    for j in range(n1):
        parents = np.where(above(ov[:, j], overlap_thresh))[0]

        if len(parents) > 1:
            for i in parents:
                p_node = nodes0[i]
                c_node = nodes1[j]
                key = (p_node["app_id"], c_node["app_id"])

                # Do not overwrite a Split edge here.
                # Split+Merged adjustment happens in Phase 4.
                if key not in edges_map or edges_map[key]["type"] != "Split":
                    da = abs(c_area[j] - p_area[i]) / p_area[i] if p_area[i] > 0 else 0.0

                    v = compute_velocity_kph(
                        p_time,
                        c_time,
                        p_cy[i],
                        p_cx[i],
                        c_cy[j],
                        c_cx[j]
                    )

                    edges_map[key] = make_edge_record(
                        p_node=p_node,
                        c_node=c_node,
                        t0_str=t0_str,
                        t1_str=t1_str,
                        edge_type="Merged",
                        iou_value=iou[i, j],
                        overlap_value=ov[i, j],
                        delta_area=da,
                        velocity=v
                    )

    # ------------------------------------------------------
    # Phase 4: Split -> Split+Merged adjustment
    # A split-child that ALSO receives overlap from another parent is really
    # a split+merge event: relabel its Split edge as Split+Merged. The other
    # parents already have their edges: their overlap into this child clears
    # the threshold, and so does the splitting parent's, so Phase 3 found
    # two or more parents and gave each a Merged edge (or kept its Split edge).
    # ------------------------------------------------------
    p_appid_to_i = {nodes0[i]["app_id"]: i for i in range(n0)}
    c_appid_to_j = {nodes1[j]["app_id"]: j for j in range(n1)}

    for (p_appid, c_appid), e in list(edges_map.items()):
        if e["type"] != "Split":
            continue

        if p_appid not in p_appid_to_i or c_appid not in c_appid_to_j:
            continue

        i = p_appid_to_i[p_appid]
        j = c_appid_to_j[c_appid]

        extra_parent_indices = [
            ii for ii in np.where(above(ov[:, j], overlap_thresh))[0]
            if ii != i
        ]

        if extra_parent_indices:
            edges_map[(p_appid, c_appid)]["type"] = "Split+Merged"

    return list(edges_map.values())


# -----------------------
# PAIR-CHUNK PROCESSING
# -----------------------
def time_step_pairs(times, step: timedelta) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """The pairs of consecutive time steps (of `times`, distinct and sorted) that are exactly
    `step` apart, as text (TIME_FMT), and the consecutive time steps that are not (left
    unlinked: a gap in the data, a time step without any storm, or times off the step)."""
    ordered = sorted({pd.Timestamp(t) for t in times})
    pairs, gaps = [], []
    for a, b in zip(ordered[:-1], ordered[1:]):
        (pairs if b - a == step else gaps).append((a.strftime(TIME_FMT), b.strftime(TIME_FMT)))
    return pairs, gaps


def chunk_list(seq: list, chunk_size: int) -> list[list]:
    """Splits seq into consecutive pieces of chunk_size items (the last one may be shorter)."""
    return [seq[i:i + chunk_size] for i in range(0, len(seq), chunk_size)]


def split_into(seq: list, n_parts: int) -> list[list]:
    """Splits seq into n_parts consecutive pieces whose sizes differ by at most one (the first
    len(seq) % n_parts pieces are one longer, as numpy.array_split does); empty pieces are left
    out. Coarse chunking: one task per worker, as in Stage 1 and Experiment 3."""
    size, extra = divmod(len(seq), n_parts)
    pieces, i = [], 0
    for p in range(n_parts):
        n = size + (1 if p < extra else 0)
        if n:
            pieces.append(seq[i:i + n])
        i += n
    return pieces


# Time steps read together by one query (or one Parquet read) in Stage 2's workers
READ_BATCH = 48


def _read_many(reader):
    """The reader's batched read (time strings -> {time: nodes}), or None if it has only fetch."""
    return getattr(reader, "nodes_at", None) or getattr(reader, "fetch_many", None)


def compute_edges_for_pair_chunk(pair_chunk: list[tuple[str, str]], reader, weights_flat: np.ndarray, *,
                                 iou_thresh: float, overlap_thresh: float, size_thresh: float,
                                 read_batch: int = READ_BATCH) -> list[dict]:
    """
    pair_chunk: list of consecutive (t0_str, t1_str) pairs.

    Reads the storms of the chunk's time steps from `reader` (a graph store, a Neo4jClient, or
    any object with fetch(time_str)), read_batch time steps per read when it can read several
    at once (nodes_at / fetch_many), and returns the edges of all pairs (compute_edges). Each
    time step is read once: the children of one pair are the parents of the next.
    """
    all_edges = []
    read_many = _read_many(reader)
    times = list(dict.fromkeys(t for pair in pair_chunk for t in pair))   # in order, once each
    position = {t: k for k, t in enumerate(times)}
    cache: dict[str, list[dict]] = {}

    def nodes(t: str) -> list[dict]:
        if t not in cache:
            if read_many is None:
                cache[t] = reader.fetch(t)
            else:
                k = position[t]
                cache.update(read_many(times[k:k + max(1, read_batch)]))
        return cache[t]

    for t0_str, t1_str in pair_chunk:
        nodes0 = nodes(t0_str)
        nodes1 = nodes(t1_str)

        if nodes0 and nodes1:
            edges = compute_edges(
                nodes0, nodes1, t0_str, t1_str, weights_flat,
                iou_thresh=iou_thresh, overlap_thresh=overlap_thresh, size_thresh=size_thresh,
            )
            all_edges.extend(edges)

        cache.pop(t0_str, None)   # done with the parents; keep memory to a batch of time steps

    return all_edges


class _TimedReader:
    """Wraps a reader and adds up the seconds spent reading (for Stage 2's time split)."""

    def __init__(self, reader) -> None:
        self.reader = reader
        self.seconds = 0.0
        if _read_many(reader) is None:
            self.nodes_at = None   # only fetch: read one time step at a time

    def _timed(self, method, *args):
        t0 = time.perf_counter()
        try:
            return method(*args)
        finally:
            self.seconds += time.perf_counter() - t0

    def fetch(self, time_str: str) -> list[dict]:
        return self._timed(self.reader.fetch, time_str)

    def nodes_at(self, times: list[str]) -> dict[str, list[dict]]:  # pylint: disable=method-hidden
        return self._timed(_read_many(self.reader), times)


# -----------------------
# RUN STAGE 2 (called from the notebook's Stage 2 cell)
# -----------------------
def process_pair_chunk_joblib(pair_chunk: list[tuple[str, str]], weights_flat: np.ndarray, *,
                              iou_thresh: float, overlap_thresh: float, size_thresh: float,
                              store: StoreSpec | GraphStore | None = None, neo4j_uri: str | None = None,
                              neo4j_user: str | None = None, neo4j_password: str | None = None,
                              database: str | None = None) -> dict:
    """
    Worker-safe function for joblib: the edges of a list of consecutive time-step pairs (one
    worker task, or all pairs when Stage 2 runs on one worker).
    Opens the graph store (`store`, or the Neo4j database of the neo4j_* settings) once,
    processes all pairs in order, then closes it.
    Also reports how long it spent reading nodes vs computing.

    Returns a dict: chunk_start, chunk_end (times as text), n_pairs, edges (edge
    records), read_seconds, compute_seconds.
    """
    spec = resolve_store(store, neo4j_uri=neo4j_uri, neo4j_user=neo4j_user,
                         neo4j_password=neo4j_password, database=database)
    reader = open_store(spec)
    timed = _TimedReader(reader)

    try:
        t0 = time.perf_counter()
        edges = compute_edges_for_pair_chunk(
            pair_chunk, timed, weights_flat,
            iou_thresh=iou_thresh, overlap_thresh=overlap_thresh, size_thresh=size_thresh,
        )
        chunk_seconds = time.perf_counter() - t0

        return {
            "chunk_start": pair_chunk[0][0],
            "chunk_end": pair_chunk[-1][1],
            "n_pairs": len(pair_chunk),
            "edges": edges,
            "read_seconds": timed.seconds,
            "compute_seconds": chunk_seconds - timed.seconds,
        }

    finally:
        if reader is not spec:
            reader.close()


def run_event_association(start: datetime, end: datetime, *, const_path: str, grid_size: float,
                          step: timedelta, iou_thresh: float, overlap_thresh: float, size_thresh: float,
                          n_jobs: int, pairs_per_task: int | None, edge_batch_size: int,
                          clear_scope: str = "all", store: StoreSpec | GraphStore | None = None,
                          neo4j_uri: str | None = None,
                          neo4j_user: str | None = None, neo4j_password: str | None = None,
                          database: str | None = None) -> dict[str, float]:
    """
    Stage 2 end to end: link every pair of consecutive time steps from start
    to end (those of the nodes, exactly `step` apart; others are left unlinked,
    with a warning) with edges (EVOLVES_TO in Neo4j) labeled by transition type,
    replacing the edges already there: all of them (clear_scope "all", with a warning if
    some are outside the window) or those within the window ("window"). Prints the total
    time and how it splits between finding edges and the database work, and returns those
    times (seconds) as a dict. With n_jobs > 1 the pairs are split into worker
    tasks of pairs_per_task pairs, or (None) into one task per worker
    (coarse); with one worker they are processed in order without tasks.
    The graph is in `store` (gft.graph), or else in the Neo4j database the
    neo4j_* settings and `database` name.
    """
    start_time = time.time()
    store = resolve_store(store, neo4j_uri=neo4j_uri, neo4j_user=neo4j_user,
                          neo4j_password=neo4j_password, database=database)

    timings = _associate_and_write_edges(
        start, end, store=store,
        const_path=const_path, grid_size=grid_size, step=step,
        iou_thresh=iou_thresh, overlap_thresh=overlap_thresh, size_thresh=size_thresh,
        n_jobs=n_jobs, pairs_per_task=pairs_per_task, edge_batch_size=edge_batch_size,
        clear_scope=clear_scope,
    )

    elapsed = time.time() - start_time
    minutes = int(elapsed // 60)
    seconds = elapsed % 60

    worker_seconds = timings["worker_read"] + timings["worker_compute"]
    read_pct = 100 * timings["worker_read"] / worker_seconds if worker_seconds > 0 else 0.0

    logger.info("======================================")
    logger.info(f"Stage 2 completed in {minutes}m {seconds:.1f}s")
    logger.info(f"  {timings['db_setup']:7.2f}s  database setup: indexes + clearing old edges")
    logger.info(f"  {timings['find_edges']:7.2f}s  finding edges (n_jobs={n_jobs}): inside the workers "
          f"{read_pct:.0f}% reading nodes, {100 - read_pct:.0f}% computing")
    logger.info(f"  {timings['db_write']:7.2f}s  writing edges")
    logger.info("======================================")

    return {"total": elapsed, **timings}


def _associate_and_write_edges(start: datetime, end: datetime, *, store: StoreSpec | GraphStore,
                               const_path: str, grid_size: float, step: timedelta, iou_thresh: float,
                               overlap_thresh: float, size_thresh: float, n_jobs: int,
                               pairs_per_task: int | None, edge_batch_size: int,
                               clear_scope: str = "all") -> dict[str, float]:
    """The Stage 2 work behind run_event_association (same arguments): creates the Time and node id
    indexes, clears old Stage 2 and stale Stage 3 outputs, finds the edges of every pair of
    consecutive time steps (one worker: in order, in this process; n_jobs > 1: in parallel
    tasks of pairs_per_task pairs, or one task per worker if pairs_per_task is None) and
    writes them in batches of edge_batch_size, each task's edges as soon as it is done (while
    the next tasks are still computing). Returns the time split in seconds: db_setup,
    find_edges (without the writing), db_write, and worker_read / worker_compute (summed over
    workers)."""
    # Cell areas (m^2) from the latitude: the same analytic spherical formula as Stage 1 (src/gft/area.py).
    weights_flat, nlat, nlon = build_cell_area_weights(const_path, grid_size)

    logger.debug(
        f"Loaded analytic (spherical) cell weights for grid: "
        f"nlat={nlat}, nlon={nlon}, total={weights_flat.size}"
    )

    # Settings every worker needs (each worker opens its own store).
    worker_settings = dict(store=store, iou_thresh=iou_thresh, overlap_thresh=overlap_thresh,
                           size_thresh=size_thresh)

    # Time split (seconds). worker_read / worker_compute are summed over all
    # workers (not wall-clock time), so only their ratio is meaningful.
    timings = {"db_setup": 0.0, "find_edges": 0.0, "db_write": 0.0,
               "worker_read": 0.0, "worker_compute": 0.0}

    with using_store(store) as writer:
        t0 = time.time()
        writer.prepare(2)

        # Clear previous Stage 2 edges (all, or the window's: clear_scope) and stale lineage labels.
        clear_window(writer, "edges", start, end, clear_scope)
        timings["db_setup"] = time.time() - t0

        # The time steps with storms (Stage 1's nodes) from start to end; consecutive ones one
        # step apart are linked.
        pair_list, gaps = time_step_pairs(writer.read_nodes(start=start, end=end, columns=["time"])["time"], step)
        if gaps:
            logger.warning(f"{len(gaps)} pair(s) of consecutive time steps are not {step} apart and are not "
                           f"linked (missing data, no storms, or times off the step), e.g. {gaps[:3]}")

        if not pair_list:
            logger.warning("No time-step pairs to process.")
            return timings

        logger.info(f"Total time-step pairs to process: {len(pair_list)}")

        def write(result: dict) -> None:
            t_write = time.time()
            writer.write_edges(edges_from_records(result["edges"]), batch_size=edge_batch_size)
            timings["db_write"] += time.time() - t_write
            timings["worker_read"] += result["read_seconds"]
            timings["worker_compute"] += result["compute_seconds"]

        # One worker: all pairs in time order in this process, without tasks (as in Stage 1).
        if n_jobs is None or n_jobs <= 1:
            logger.info("Running Stage 2 sequentially...")
            t0 = time.time()
            result = process_pair_chunk_joblib(pair_list, weights_flat, **worker_settings)
            timings["find_edges"] = time.time() - t0
            write(result)
            logger.debug(
                f"{result['chunk_start']} -> {result['chunk_end']} | "
                f"pairs={result['n_pairs']} edges={len(result['edges'])}"
            )
        else:
            # Parallel execution: tasks of pairs_per_task pairs, or one task per worker (coarse).
            if pairs_per_task is None:
                pair_chunks = split_into(pair_list, n_jobs)
            else:
                pair_chunks = chunk_list(pair_list, pairs_per_task)
            task_size = "coarse: one per worker" if pairs_per_task is None else f"{pairs_per_task} pairs each"
            logger.info(f"Running in parallel with n_jobs={n_jobs}: {len(pair_chunks)} tasks ({task_size})")

            total_edges_written = 0
            t0 = time.time()
            # Results come back in task order as they finish; each is written while later tasks
            # are still computing.
            results = Parallel(
                n_jobs=n_jobs,
                backend="loky",
                return_as="generator",
                verbose=10 if logger.isEnabledFor(logging.DEBUG) else 0
            )(
                delayed(process_pair_chunk_joblib)(chunk, weights_flat, **worker_settings)
                for chunk in pair_chunks
            )
            for i, result in enumerate(results, start=1):
                write(result)
                total_edges_written += len(result["edges"])
                logger.debug(
                    f"[chunk {i}/{len(pair_chunks)}] "
                    f"{result['chunk_start']} -> {result['chunk_end']} | "
                    f"pairs={result['n_pairs']} edges={len(result['edges'])} "
                    f"total_edges={total_edges_written}"
                )
            # finding edges: the parallel part, without the writing done meanwhile
            timings["find_edges"] = time.time() - t0 - timings["db_write"]

        t0 = time.time()
        writer.flush()
        timings["db_write"] += time.time() - t0

    return timings
