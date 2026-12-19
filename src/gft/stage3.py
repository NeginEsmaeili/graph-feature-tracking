"""Stage 3 -- lineage assignment (Root_ID / Global_ID, oldest-root-wins) and per-lineage ages.

Lineage rule:
  - No parents          -> new root.
  - One parent          -> inherit parent Root_ID.
  - Multiple parents    -> oldest contributing Root_ID wins.
  - Tie on start time   -> lowest numeric Root_ID.
  - Global_ID records the contributing parent labels (names longer than
    GLOBAL_ID_MAX_LENGTH characters are saved shortened; see assign_lineage).

The lineage and age functions are pure in-memory computation on the graph
dict built by Neo4jClient.read_graph() (no Neo4j access); run_lineage_assignment() at
the bottom connects them to the database.
"""
from __future__ import annotations

import logging
import math
import re
import time
from collections import defaultdict
from typing import TYPE_CHECKING

from gft.geo_utils import haversine_km

if TYPE_CHECKING:
    import pandas as pd

    from gft.graph.store import GraphStore, StoreSpec

logger = logging.getLogger(__name__)

# This module is kept light on purpose: compute_ages_for_chunk runs in parallel
# worker processes, and every new worker imports this module first. pandas,
# joblib and the Neo4j client are imported inside the functions that use them
# (all of which run only in the main process), so workers don't spend ~0.4 s
# loading libraries the age computation never uses.


# Global_ID names longer than this are saved shortened (see assign_lineage). A merge joins the
# parents' names, so a name doubles each time branches of a lineage split and merge again; on
# long or busy datasets it would grow too long to store (one week of full-resolution G5NR:
# ~80 million characters for one storm). Normal names are far shorter (the paper's graph:
# 359 of 257,574 storms exceed 1,000 characters).
GLOBAL_ID_MAX_LENGTH = 1000
SHORT_NAME_KEEP = 30        # characters kept at the start of a shortened name

# Distances (km) this close are tied: of children split from one parent (or split parents of
# one child) as near, the westernmost, then southernmost, comes first, however the last bit of
# their distances rounds. Children mirrored about their parent are at exactly the same
# distance, but haversine_km's rounding makes one or the other nearer on different machines.
# 1e-6 km = 1 mm, as TAT-C's tatc.preprocess.lineages.
DISTANCE_TIE_KM = 1e-6


def _root_int(rid: str | int) -> int | float:
    """Leading integer of a Root_ID / Global_ID, for numeric tie-breaks."""
    m = re.match(r"^\s*(\d+)", str(rid))
    return int(m.group(1)) if m else float("inf")


# ============================================================
# STAGE 3A — serial in-memory lineage assignment
#
# Root_ID identifies the lineage FAMILY (never changes once assigned).
# Global_ID identifies the evolving BRANCH identity -- it grows a suffix
# on a split (e.g. "11" -> "11A") and combines with a hyphen on a merge
# (e.g. "11A-22"). Processing must go in chronological order because a
# child's ID depends on its parent's already-assigned ID.
# ============================================================
def assign_lineage(
    graph: dict, *, max_name_length: int | None = GLOBAL_ID_MAX_LENGTH,
    root_labels: dict[str, str] | None = None,
) -> tuple[dict[str, str], dict[str, str], dict[str, pd.Timestamp]]:
    """Stage 3A: the Root_ID and Global_ID of every storm, assigned in time order (graph["order"]).

    graph: the dict Neo4jClient.read_graph returns (time, cx, cy, parents, children, order).
    By the types of a storm's incoming edges:
      - no parent: a new lineage (the next number, as text) for both IDs;
      - one parent with a persistence edge: the parent's Root_ID and Global_ID;
      - one Split parent: the parent's Root_ID, and its Global_ID plus a suffix A, B, ...
        by distance from the parent (nearest first; distances within DISTANCE_TIE_KM, 1 mm,
        are tied, and go by longitude, then latitude);
      - several parents, none split (merge): the parents' Global_IDs joined with "-" (in
        text order); the Root_ID of the lineage that started earliest (tie: lowest number);
      - several parents, at least one split (split+merge): Root_ID chosen as for a merge;
        the closest split parent of that lineage (ties as for a split) gives the suffixed Global_ID, and the
        other parents' Global_IDs are appended after "-".
    max_name_length: a Global_ID that would be longer is saved shortened, as its first
    SHORT_NAME_KEEP characters + "...[n]" (n: a new number for each different long name, in
    time order); names built from it start from the short form, so no name is longer than
    the limit. Names up to the limit and all Root_IDs are exactly as without a limit.
    None: no limit (the full names, e.g. to rebuild them for a figure). At least 50.
    root_labels: {app_id: Root_ID} used for storms without a parent instead of the next
    number -- to rebuild the labels of part of a graph from its stored Root_IDs (for example
    one lineage for a figure; the part must include every ancestor of the storms labelled).
    Returns (global_id, root_id, root_start): dicts by app_id, and the start time of each
    Root_ID.
    """
    import pandas as pd

    if max_name_length is not None and max_name_length < 50:
        raise ValueError(f"max_name_length must be at least 50 (got {max_name_length})")

    time_ = graph["time"]; cx = graph["cx"]; cy = graph["cy"]
    parents = graph["parents"]; children = graph["children"]; order = graph["order"]

    gid, rid, root_start = {}, {}, {}
    counter = 1
    shortened = {}      # long name -> its short form (the same long name always gets the same one)

    def fit(name):
        # names longer than max_name_length: first SHORT_NAME_KEEP characters + "...[n]"
        if max_name_length is None or len(name) <= max_name_length:
            return name
        if name not in shortened:
            shortened[name] = f"{name[:SHORT_NAME_KEEP]}...[{len(shortened) + 1}]"
        return shortened[name]

    def nearest_first(origin, others):
        # others by distance from origin, nearest first; distances within DISTANCE_TIE_KM of the
        # first of a tie are tied, and go by longitude, then latitude; unknown places last
        inf = float("inf")
        ocx, ocy = cx.get(origin), cy.get(origin)
        places = []
        for k in others:
            kcx, kcy = cx.get(k), cy.get(k)
            if None in (ocx, ocy, kcx, kcy):
                places.append((inf, inf, inf))
            else:
                places.append((haversine_km(ocy, ocx, kcy, kcx), kcx, kcy))
        keys, tie, first = {}, 0, None
        for i in sorted(range(len(others)), key=lambda i: places[i][0]):
            distance, kcx, kcy = places[i]
            if first is None or distance - first > DISTANCE_TIE_KM:
                tie, first = tie + 1, distance
            keys[i] = (tie, kcx, kcy)
        return [others[i] for i in sorted(keys, key=keys.get)]

    # Split suffix: children ordered by distance from the parent (nearest_first).
    # Each parent's order is computed once (its children and their centroids do not change).
    suffix_position = {}     # parent -> {child: position in the order (its first, if listed twice)}

    def split_suffix(parent_pid, child_cid):
        if parent_pid not in suffix_position:
            position = {}
            for i, k in enumerate(nearest_first(parent_pid, children.get(parent_pid, []))):
                position.setdefault(k, i)
            suffix_position[parent_pid] = position
        idx = suffix_position[parent_pid].get(child_cid)
        if idx is None:
            return "A"
        return chr(65 + idx) if idx < 26 else f"_{idx + 1}"

    def oldest_root(pinfo):
        cand = {}
        for p in pinfo:
            r = p["rid"]
            if r is None:
                continue
            st = root_start.get(r)
            if st is None or pd.isna(st):
                st = time_.get(p["pid"])
            if r not in cand or st < cand[r]:
                cand[r] = st
        if not cand:
            return None
        return min(cand.keys(), key=lambda r: (cand[r], _root_int(r)))

    def new_root(aid, node_t):
        # the next number, or the stored Root_ID when root_labels is given
        nonlocal counter
        if root_labels is None:
            lbl = str(counter); counter += 1
        else:
            lbl = str(root_labels[aid])
        gid[aid] = lbl; rid[aid] = lbl; root_start[lbl] = node_t

    n_done = 0
    for aid in order:
        plist = [(pid, et) for (pid, et) in parents.get(aid, []) if pid in gid]
        node_t = time_[aid]

        # CASE 0 — no parents -> new root
        if not plist:
            new_root(aid, node_t)
            n_done += 1
            continue

        pinfo = []
        for (pid, etype) in sorted(plist, key=lambda x: str(x[0])):
            pinfo.append({"pid": pid, "gid": gid[pid], "rid": rid[pid], "type": etype or ""})
        parent_labels = [p["gid"] for p in pinfo]
        parent_types  = [p["type"] for p in pinfo]

        # CASE A — continuation (one parent, not split/merge)
        if (len(pinfo) == 1
                and not parent_types[0].startswith("Split")
                and parent_types[0] != "Merged"):
            gid[aid] = pinfo[0]["gid"]; rid[aid] = pinfo[0]["rid"]
            n_done += 1
            continue

        # CASE B — pure split (one split parent)
        if len(pinfo) == 1 and parent_types[0].startswith("Split"):
            suf = split_suffix(pinfo[0]["pid"], aid)
            gid[aid] = fit(f"{pinfo[0]['gid']}{suf}"); rid[aid] = pinfo[0]["rid"]
            n_done += 1
            continue

        split_parents = [p for p in pinfo if p["type"].startswith("Split")]

        # CASE C — pure merge (multiple parents, none split)
        # Combine every contributing parent's Global_ID with hyphens; the
        # merged object inherits whichever parent's ROOT started earliest
        # (ties broken by lowest Root_ID number) -- see oldest_root() above.
        if len(pinfo) > 1 and not split_parents:
            uniq = sorted(set(parent_labels))
            gid[aid] = fit("-".join(uniq))
            sel = oldest_root(pinfo)
            rid[aid] = sel if sel is not None else str(_root_int(uniq[0]))
            n_done += 1
            continue

        # CASE D — split + merge (multiple parents, >=1 split)
        # Same oldest-root rule as Case C picks the inherited root; among
        # that root's split parents, the geographically closest one to this
        # child becomes the "primary" branch (gets the split suffix), and
        # every other contributing parent is appended after a hyphen --
        # e.g. "11C-544" in Figure 2 (branch C of 11, merged with storm 544).
        if split_parents:
            sel = oldest_root(pinfo)
            cand = [p for p in split_parents
                    if sel is not None and str(p["rid"]) == str(sel)]
            if not cand:
                cand = split_parents
            nearest = nearest_first(aid, [p["pid"] for p in cand])[0]
            best = next(p for p in cand if p["pid"] == nearest)
            suf = split_suffix(best["pid"], aid)
            left = f"{best['gid']}{suf}"
            merged = sorted({p["gid"] for p in pinfo if p["pid"] != best["pid"]})
            gid[aid] = fit(f"{left}-{'-'.join(merged)}" if merged else left)
            rid[aid] = sel if sel is not None else best["rid"]
            n_done += 1
            continue

        # Fallback (should not be reached)
        uniq = sorted({p["gid"] for p in pinfo if p["gid"]})
        if uniq:
            gid[aid] = fit("-".join(uniq))
            sel = oldest_root(pinfo)
            rid[aid] = sel if sel is not None else str(_root_int(uniq[0]))
        else:
            new_root(aid, node_t)
        n_done += 1

    logger.debug(f"[3A] assigned {n_done:,} nodes")
    return gid, rid, root_start


# ============================================================
# STAGE 3B — coarse-parallel age computation
# ============================================================
def group_by_root(graph: dict, rid: dict[str, str]) -> list[tuple[str, list[tuple[str, int]]]]:
    """rid -> [(app_id, t_ns), ...]. Times as int64 ns => light, fast workers."""
    import pandas as pd

    time_ = graph["time"]
    groups = defaultdict(list)
    for aid, r in rid.items():
        t = time_.get(aid)
        if t is None or pd.isna(t):
            continue
        groups[r].append((aid, t.value))   # nanoseconds since epoch
    return list(groups.items())

def compute_ages_for_chunk(chunk: list[tuple[str, list[tuple[str, int]]]]) -> list[tuple[str, float, float]]:
    """Pure compute, no I/O. chunk: list of (rid, [(app_id, t_ns), ...]).

    Returns (app_id, absolute age, relative age) for every storm: absolute age = minutes
    since the lineage's first storm; relative age = absolute age / lineage duration
    (0 for a lineage with a single time step)."""
    out = []
    for _rid, nodes in chunk:
        ns = [t for _, t in nodes]
        tmin = min(ns); tmax = max(ns)
        dur = tmax - tmin                       # ns
        for aid, t in nodes:
            d = t - tmin
            abs_age = d / 6.0e10                 # ns -> minutes
            rel_age = (d / dur) if dur > 0 else 0.0
            out.append((aid, abs_age, rel_age))
    return out

def make_coarse_chunks(payloads: list, n_jobs: int) -> list[list]:
    """Splits payloads into consecutive pieces of ceil(len / n_jobs) items: about one task per worker."""
    n = len(payloads)
    size = max(1, math.ceil(n / n_jobs))
    return [payloads[i:i + size] for i in range(0, n, size)]


# ============================================================
# RUN STAGE 3 (called from the notebook's Stage 3 cell)
# ============================================================
def fmt(sec: float) -> str:
    """A duration in seconds as "Hh Mm S.SSs"."""
    h = int(sec // 3600); m = int((sec % 3600) // 60); s = sec % 60
    return f"{h}h {m}m {s:.2f}s"

def run_lineage_assignment(*, n_jobs: int, batch_size: int, clear_existing: bool,
                           store: StoreSpec | GraphStore | None = None, neo4j_uri: str | None = None,
                           neo4j_user: str | None = None, neo4j_password: str | None = None,
                           database: str | None = None) -> dict[str, float]:
    """
    Stage 3 end to end: read the whole graph once, assign lineages (3A,
    serial) and ages (3B: in this process with one worker, coarse-grained
    parallel with n_jobs > 1), write both onto the nodes in one pass, and
    print a summary. Stage 2 edges are not changed. The graph is in `store`
    (gft.graph), or else in the Neo4j database the neo4j_* settings and
    `database` name.
    Global_IDs longer than GLOBAL_ID_MAX_LENGTH are saved shortened (see
    assign_lineage); the full names can be rebuilt from the graph
    (src/gft/plotting.py: LineagePlotterEnhanced.full_names; the lineage figure lists
    them below it). Returns the time (seconds) of each part as a dict.
    """
    from joblib import Parallel, delayed

    from gft.graph.schema import lineage_table
    from gft.graph.store import open_store, resolve_store

    t_all = time.time()
    spec = resolve_store(store, neo4j_uri=neo4j_uri, neo4j_user=neo4j_user,
                         neo4j_password=neo4j_password, database=database)
    neo = open_store(spec)
    t0 = time.time()
    neo.prepare(3)

    if clear_existing:
        neo.clear_lineage()
        logger.info("✓ Cleared previous Stage 3 properties (edges preserved).")
    t_db_setup = time.time() - t0

    # ---- read whole graph once ----
    t0 = time.time()
    graph = neo.read_graph()
    t_db_read = time.time() - t0
    logger.info(f"[read] {graph['n_nodes']:,} nodes, {graph['n_edges']:,} edges "
          f"in {t_db_read:.2f}s")

    # ---- Stage 3A (serial) ----
    t0 = time.time()
    gid, rid, root_start = assign_lineage(graph)
    t_3a = time.time() - t0
    n_roots = len(set(rid.values()))
    logger.info(f"[3A] lineage assigned: {n_roots:,} roots in {fmt(t_3a)}")
    n_short = sum("...[" in g for g in gid.values())
    if n_short:
        logger.info(f"[3A] {n_short:,} storms have a Global_ID longer than {GLOBAL_ID_MAX_LENGTH:,} "
              f"characters: saved shortened (first {SHORT_NAME_KEEP} characters + ...[n])")

    # ---- Stage 3B: one worker in this process, or coarse parallel chunks ----
    payloads = group_by_root(graph, rid)
    if n_jobs is None or n_jobs <= 1:
        logger.info(f"[3B] {len(payloads):,} roots, one worker (no parallel tasks)")
        t0 = time.time()
        age_results = compute_ages_for_chunk(payloads)
    else:
        chunks = make_coarse_chunks(payloads, n_jobs)
        logger.info(f"[3B] {len(payloads):,} roots -> {len(chunks)} coarse chunks "
              f"(coarse, n_jobs={n_jobs})")
        t0 = time.time()
        results = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(compute_ages_for_chunk)(ch) for ch in chunks
        )
        age_results = [x for sub in results for x in sub]
    t_3b = time.time() - t0
    logger.info(f"[3B] ages computed in {t_3b:.2f}s")

    # ---- labels and ages, written in one pass ----
    t0 = time.time()
    neo.write_lineage(lineage_table(gid, rid, age_results), batch_size=batch_size)
    neo.flush()
    t_db_write = time.time() - t0
    logger.info(f"[write] labels and ages written in {t_db_write:.2f}s")

    # ---- verification summary ----
    t0 = time.time()
    labeled, edge_types, aged = neo.summary()
    t_db_checks = time.time() - t0

    if neo is not spec:
        neo.close()

    t_db = t_db_setup + t_db_read + t_db_write + t_db_checks
    total = time.time() - t_all

    logger.info("=" * 55)
    logger.info("STAGE 3 SUMMARY")
    logger.info(f"  nodes labeled (Root_ID set): {labeled:,} / {graph['n_nodes']:,}")
    logger.info(f"  distinct roots:              {n_roots:,}")
    logger.info(f"  nodes with ages written:     {aged:,} / {graph['n_nodes']:,}")
    logger.info("  edge type counts:")
    for et in edge_types:
        logger.info(f"    {str(et['t']):16s} {et['c']:,}")
    logger.info(f"  Stage 3A (serial): {fmt(t_3a)}")
    logger.info(f"  Stage 3B (ages, n_jobs={n_jobs}): {t_3b:.2f}s")
    logger.info(f"  Database (setup, read, writes, checks): {t_db:.2f}s")
    logger.info(f"  Total Stage 3:     {fmt(total)}")
    logger.info("=" * 55)

    return {"total": total, "db_setup": t_db_setup, "db_read": t_db_read, "compute_3a": t_3a,
            "compute_3b": t_3b, "db_write": t_db_write, "db_checks": t_db_checks}
