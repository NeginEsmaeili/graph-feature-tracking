"""Stage 2 -- temporal association and edge labels (src/gft/stage2.py).

Storms at two consecutive times are given as sets of grid-cell indices with known
cell areas, so IoU and directional overlap can be worked out by hand:
  IoU(p, c) = A(p and c) / A(p or c)        Overlap(p -> c) = A(p and c) / A(c)
Rules: for each child, the parent with the highest IoU gets a persistence edge if that
IoU > 0.50; a parent with overlap > 0.07 into two or more children is a Split; a child
receiving overlap > 0.07 from two or more parents is Merged; an edge that is both is
Split+Merged; split/merge take precedence over persistence.
Persistence edges are stored as "Unchanged", or "Varied in Size" when the relative
area change |Ac - Ap| / Ap exceeds size_thresh (0.20).
"""
import math
from collections import Counter
from datetime import datetime, timedelta

import numpy as np
import pytest

import gft.stage2
from gft.stage2 import (build_label_map, chunk_list, compute_edges, compute_edges_for_pair_chunk,
                        compute_matrices, make_edge_record, process_pair_chunk_joblib, split_into)

T0 = datetime(2005, 7, 18, 12, 0)
T1 = T0 + timedelta(hours=1)
RULES = dict(iou_thresh=0.50, overlap_thresh=0.07, size_thresh=0.20)


def storm(name, cells, t, cx=0.0, cy=0.0, sid=1):
    return {"app_id": name, "id": sid, "cells": list(cells), "time": t, "cx": cx, "cy": cy}


def edges(parents, children, weights):
    out = compute_edges(parents, children, "t0", "t1", np.asarray(weights, dtype=float), **RULES)
    return {(e["p_appid"], e["c_appid"]): e for e in out}


def test_iou_and_overlap_use_cell_areas():
    w = [1, 1, 1, 1, 2]                                     # cell 4 counts double
    iou, ov, pa, ca = compute_matrices([storm("p", [0, 1, 2, 3], T0)], [storm("c", [2, 3, 4], T1)], np.array(w, float))
    assert pa[0] == 4 and ca[0] == 4                        # 1+1+1+1 and 1+1+2
    assert iou[0, 0] == pytest.approx(2 / 6)                # shared 2, union 4 + 4 - 2
    assert ov[0, 0] == pytest.approx(2 / 4)                 # shared 2 of the child's 4


def test_no_storms_gives_no_edges():
    assert compute_edges([], [storm("c", [0], T1)], "t0", "t1", np.ones(5), **RULES) == []


def test_high_iou_same_size_is_persistence_unchanged():
    e = edges([storm("p", range(0, 10), T0)], [storm("c", range(2, 12), T1)], np.ones(20))
    assert list(e) == [("p", "c")]
    assert e[("p", "c")]["type"] == "Unchanged"
    assert e[("p", "c")]["iou"] == pytest.approx(8 / 12)
    assert e[("p", "c")]["da"] == pytest.approx(0.0)


def test_high_iou_with_area_change_above_20_percent_is_varied_in_size():
    e = edges([storm("p", range(0, 10), T0)], [storm("c", range(0, 13), T1)], np.ones(20))
    assert e[("p", "c")]["type"] == "Varied in Size"
    assert e[("p", "c")]["da"] == pytest.approx(0.3)        # |13 - 10| / 10


def test_area_change_of_exactly_20_percent_is_unchanged():
    e = edges([storm("p", range(0, 10), T0)], [storm("c", range(0, 12), T1)], np.ones(20))
    assert e[("p", "c")]["type"] == "Unchanged"             # 0.20 is not > 0.20


def test_iou_of_exactly_0_5_makes_no_persistence_edge():
    # Child = half of the parent: IoU = 0.5 (not > 0.5); one child only, so no split either.
    assert edges([storm("p", range(0, 4), T0)], [storm("c", range(0, 2), T1)], np.ones(10)) == {}


def test_iou_rounded_just_above_0_5_is_still_a_tie():
    # Child = one of the parent's two cells, of equal area in exact arithmetic: IoU is 1/2, but
    # the areas as rounded (1.1 + 2.2 and 3.3) give 0.5000000000000001. Not a persistence edge,
    # on any machine.
    w = np.array([1.1 + 2.2, 3.3, 1.0])
    iou, _, _, _ = compute_matrices([storm("p", [0, 1], T0)], [storm("c", [0], T1)], w)
    assert iou[0, 0] > 0.5 and iou[0, 0] - 0.5 < 1e-15
    assert edges([storm("p", [0, 1], T0)], [storm("c", [0], T1)], w) == {}


def test_iou_clearly_above_0_5_is_persistence():
    e = edges([storm("p", [0, 1], T0)], [storm("c", [0], T1)], np.array([0.5 + 1e-6, 0.5, 1.0]))
    assert e[("p", "c")]["type"] == "Varied in Size"


def test_values_must_exceed_a_threshold_by_more_than_the_tolerance():
    from gft.stage2 import TIE_TOLERANCE, above
    assert not above(0.5000000000000001, 0.5) and not above(0.49999999999999994, 0.5)
    assert not above(0.07 + TIE_TOLERANCE, 0.07) and above(0.07 + 2 * TIE_TOLERANCE, 0.07)
    assert above(np.array([0.2, 0.2000001]), 0.2).tolist() == [False, True]


def test_parent_into_two_children_is_a_split():
    e = edges([storm("p", range(0, 20), T0)],
              [storm("a", range(0, 10), T1, sid=1), storm("b", range(10, 20), T1, sid=2)], np.ones(20))
    assert {k: v["type"] for k, v in e.items()} == {("p", "a"): "Split", ("p", "b"): "Split"}


def test_split_takes_precedence_over_persistence():
    # Child a alone would be a persistence edge (IoU 14/20 = 0.7), but p also overlaps b.
    e = edges([storm("p", range(0, 20), T0)],
              [storm("a", range(0, 14), T1, sid=1), storm("b", range(14, 20), T1, sid=2)], np.ones(20))
    assert e[("p", "a")]["type"] == "Split" and e[("p", "b")]["type"] == "Split"


def test_two_parents_into_one_child_is_a_merge():
    e = edges([storm("p", range(0, 10), T0, sid=1), storm("q", range(10, 20), T0, sid=2)],
              [storm("c", range(0, 20), T1)], np.ones(20))
    assert {k: v["type"] for k, v in e.items()} == {("p", "c"): "Merged", ("q", "c"): "Merged"}


def test_split_child_that_also_receives_a_merge_is_split_plus_merged():
    # p splits into a and b; q also overlaps b.
    e = edges([storm("p", range(0, 20), T0, sid=1), storm("q", range(20, 30), T0, sid=2)],
              [storm("a", range(0, 10), T1, sid=1), storm("b", range(10, 30), T1, sid=2)], np.ones(30))
    assert {k: v["type"] for k, v in e.items()} == {
        ("p", "a"): "Split", ("p", "b"): "Split+Merged", ("q", "b"): "Merged"}


def overlap_case(weight_of_shared_cell):
    # Parent p = cells 0-8 (area 1 each) + cell 9; child a = cells 0-2 (overlap 1.0);
    # child b = cells 9-12 with total area exactly 100, so overlap(p -> b) = weight_of_shared_cell / 100.
    w = np.ones(13)
    w[9] = weight_of_shared_cell
    w[10], w[11], w[12] = 100 - weight_of_shared_cell - 62, 31, 31
    return edges([storm("p", range(0, 10), T0)],
                 [storm("a", range(0, 3), T1, sid=1), storm("b", range(9, 13), T1, sid=2)], w)


def test_overlap_of_exactly_0_07_does_not_count():
    assert overlap_case(7.0) == {}                          # only a clears 0.07, so no split


def test_overlap_just_above_0_07_makes_a_split():
    e = overlap_case(7.5)
    assert {k: v["type"] for k, v in e.items()} == {("p", "a"): "Split", ("p", "b"): "Split"}
    assert e[("p", "b")]["overlap"] == pytest.approx(0.075)


# The same rules on many random cases: random storms on 30 grid cells with random whole-number
# cell areas, so every area, IoU and overlap is exact and can land exactly on a threshold. The
# expected labels are worked out from the paper's rule with Python sets, not with the code's matrices.
def random_pair(seed, n_cells=30):
    """Parents, children and cell areas. Each cell belongs to one storm or none; about 70% of the
    cells keep their storm in the next hour, so all five labels occur."""
    rng = np.random.default_rng(seed)
    w = rng.integers(1, 6, n_cells).astype(float)
    before = rng.integers(0, 5, n_cells)                     # storms 1-4; 0 = no storm
    after = np.where(rng.random(n_cells) < 0.7, before, rng.integers(0, 5, n_cells))
    parents = [storm(f"p{k}", np.flatnonzero(before == k), T0, sid=k) for k in range(1, 5) if (before == k).any()]
    children = [storm(f"c{k}", np.flatnonzero(after == k), T1, sid=k) for k in range(1, 5) if (after == k).any()]
    return parents, children, w


def rule_labels(parents, children, w):
    """The paper's rule for each parent-child pair, from the two time steps only: Split if p's overlap
    exceeds 0.07 for two or more children (c among them); Merged if two or more parents (p among
    them) exceed 0.07 for c; both: Split+Merged; otherwise a persistence edge if p is c's best-IoU
    parent with IoU > 0.50 (Varied in Size if the area changes by more than 20%)."""
    area = lambda cells: sum(w[i] for i in cells)
    P = {p["app_id"]: set(p["cells"]) for p in parents}
    C = {c["app_id"]: set(c["cells"]) for c in children}
    ov = {(p, c): area(P[p] & C[c]) / area(C[c]) for p in P for c in C}
    iou = {(p, c): area(P[p] & C[c]) / area(P[p] | C[c]) for p in P for c in C}
    n_children = {p: sum(ov[p, c] > 0.07 for c in C) for p in P}
    n_parents = {c: sum(ov[p, c] > 0.07 for p in P) for c in C}
    labels = {}
    for c in C:
        best = max(P, key=lambda p: iou[p, c])               # ties: the first parent, as in the code
        for p in P:
            split = ov[p, c] > 0.07 and n_children[p] >= 2
            merge = ov[p, c] > 0.07 and n_parents[c] >= 2
            if split and merge:
                labels[p, c] = "Split+Merged"
            elif split:
                labels[p, c] = "Split"
            elif merge:
                labels[p, c] = "Merged"
            elif p == best and iou[p, c] > 0.50:
                da = abs(area(C[c]) - area(P[p])) / area(P[p])
                labels[p, c] = "Varied in Size" if da > 0.20 else "Unchanged"
    return labels


def test_labels_follow_the_papers_rule_on_random_storms():
    seen = set()
    for seed in range(300):
        parents, children, w = random_pair(seed)
        found = {k: e["type"] for k, e in edges(parents, children, w).items()}
        assert found == rule_labels(parents, children, w), f"seed {seed}"
        seen |= set(found.values())
    assert seen == {"Unchanged", "Varied in Size", "Split", "Merged", "Split+Merged"}   # every label was tested


def test_labels_match_counting_each_storms_edges():
    # The edge-counting reading: one edge out of p and one into c -> persistence; several out of p
    # -> Split; several into c -> Merged; both -> Split+Merged. It holds because every edge has
    # overlap > 0.07 (an IoU above 0.50 always means an overlap above 0.50).
    for seed in range(300):
        parents, children, w = random_pair(seed)
        found = edges(parents, children, w)
        n_out = Counter(p for p, c in found)
        n_in = Counter(c for p, c in found)
        for (p, c), e in found.items():
            if n_out[p] > 1 and n_in[c] > 1:
                expected = "Split+Merged"
            elif n_out[p] > 1:
                expected = "Split"
            elif n_in[c] > 1:
                expected = "Merged"
            else:
                expected = "Varied in Size" if e["da"] > 0.20 else "Unchanged"
            assert e["type"] == expected, f"seed {seed}, edge {p} -> {c}"


def test_edge_velocity_is_centroid_distance_per_hour():
    e = edges([storm("p", range(0, 10), T0, cx=0.0, cy=0.0)], [storm("c", range(1, 11), T1, cx=0.0, cy=1.0)], np.ones(20))
    assert e[("p", "c")]["v"] == pytest.approx(6371.0 * math.pi / 180)    # 1 degree of latitude in 1 hour


def test_chunk_list():
    assert chunk_list(list(range(5)), 2) == [[0, 1], [2, 3], [4]]


def test_split_into_one_piece_per_worker():
    # Coarse chunks: sizes differ by at most one, the longer pieces first (as numpy.array_split);
    # more workers than items: no empty pieces.
    assert split_into(list(range(10)), 4) == [[0, 1, 2], [3, 4, 5], [6, 7], [8, 9]]
    assert split_into(list(range(8)), 4) == [[0, 1], [2, 3], [4, 5], [6, 7]]
    assert split_into(list(range(3)), 4) == [[0], [1], [2]]
    pairs = [(f"t{i}", f"t{i + 1}") for i in range(1780)]       # the 3-month window, 4 workers
    assert [len(p) for p in split_into(pairs, 4)] == [445, 445, 445, 445]
    assert [x for piece in split_into(pairs, 8) for x in piece] == pairs
    for n in range(30):                                          # same sizes as Experiment 3's coarse
        for workers in range(1, 9):
            assert [len(p) for p in split_into(list(range(n)), workers)] == \
                [len(c) for c in np.array_split(np.arange(n), workers) if len(c)]


# ---- Building blocks: label maps, edge records, worker tasks ----

def test_label_map_marks_each_storms_cells_by_its_position():
    nodes = [storm("a", [0, 1], T0, sid=1), storm("b", [4], T0, sid=2), storm("c", [], T0, sid=3)]
    assert build_label_map(nodes, 6).tolist() == [1, 1, 0, 0, 2, 0]


def test_label_map_without_storms_is_all_zero():
    assert build_label_map([], 4).tolist() == [0, 0, 0, 0]


def test_edge_record_fields():
    rec = make_edge_record(storm("p", [0], T0, sid=7), storm("c", [0], T1, sid=9), "t0", "t1", "Split",
                           np.float64(0.25), np.float64(0.5), np.float64(0.1), np.float64(3.0))
    assert rec == {"p_appid": "p", "c_appid": "c", "p_id": 7, "c_id": 9, "p_t": "t0", "c_t": "t1",
                   "iou": 0.25, "overlap": 0.5, "da": 0.1, "v": 3.0, "type": "Split"}
    assert all(type(rec[k]) is float for k in ("iou", "overlap", "da", "v"))


class FakeReader:
    """Stands in for a graph store that reads one time step at a time: the storms of each time
    step, and the times that were read."""
    def __init__(self, frames):
        self.frames, self.reads = frames, []

    def fetch(self, t):
        self.reads.append(t)
        return self.frames.get(t, [])

    def open(self):          # a spec that opens as itself
        return self

    def close(self):
        pass


class FakeBatchReader(FakeReader):
    """Stands in for a graph store that reads several time steps at once (nodes_at)."""
    def nodes_at(self, times):
        self.reads.append(tuple(times))
        return {t: self.frames.get(t, []) for t in times}


FRAMES = {"t0": [storm("a", range(0, 10), T0)], "t1": [storm("b", range(1, 11), T1)],
          "t2": [storm("c", range(2, 12), T1 + timedelta(hours=1))]}


def test_pair_chunk_reads_each_time_step_once_and_joins_the_pairs():
    reader, w = FakeReader(FRAMES), np.ones(20)
    out = compute_edges_for_pair_chunk([("t0", "t1"), ("t1", "t2")], reader, w, **RULES)
    assert reader.reads == ["t0", "t1", "t2"]                    # t1 is read once, then reused
    expected = (compute_edges(FRAMES["t0"], FRAMES["t1"], "t0", "t1", w, **RULES)
                + compute_edges(FRAMES["t1"], FRAMES["t2"], "t1", "t2", w, **RULES))
    assert out == expected and [(e["p_appid"], e["c_appid"]) for e in out] == [("a", "b"), ("b", "c")]


def test_pair_chunk_reads_time_steps_in_batches():
    w = np.ones(20)
    pairs = [("t0", "t1"), ("t1", "t2")]
    expected = compute_edges_for_pair_chunk(pairs, FakeReader(FRAMES), w, **RULES)
    reader = FakeBatchReader(FRAMES)
    assert compute_edges_for_pair_chunk(pairs, reader, w, **RULES) == expected
    assert reader.reads == [("t0", "t1", "t2")]                  # one read for the whole chunk
    reader = FakeBatchReader(FRAMES)
    assert compute_edges_for_pair_chunk(pairs, reader, w, read_batch=2, **RULES) == expected
    assert reader.reads == [("t0", "t1"), ("t2",)]


def test_worker_task_needs_a_store_or_the_neo4j_settings():
    with pytest.raises(ValueError, match="missing"):
        process_pair_chunk_joblib([("t0", "t1")], np.ones(20), neo4j_uri="x", **RULES)


def test_worker_task_returns_its_edges_and_time_split():
    res = process_pair_chunk_joblib([("t0", "t1")], np.ones(20), store=FakeReader(FRAMES), **RULES)
    assert (res["chunk_start"], res["chunk_end"], res["n_pairs"]) == ("t0", "t1", 1)
    assert [(e["p_appid"], e["c_appid"]) for e in res["edges"]] == [("a", "b")]
    assert res["read_seconds"] >= 0 and res["compute_seconds"] >= 0


def test_time_step_pairs_link_only_steps_one_step_apart():
    from gft.stage2 import time_step_pairs
    t = [T0 + timedelta(hours=h) for h in (0, 1, 2, 4, 5)] + [T0 + timedelta(hours=1)]   # 3 missing; 1 twice
    pairs, gaps = time_step_pairs(t, timedelta(hours=1))
    assert pairs == [("2005-07-18 12:00", "2005-07-18 13:00"), ("2005-07-18 13:00", "2005-07-18 14:00"),
                     ("2005-07-18 16:00", "2005-07-18 17:00")]
    assert gaps == [("2005-07-18 14:00", "2005-07-18 16:00")]


def test_time_step_pairs_off_the_step_are_not_linked():
    from gft.stage2 import time_step_pairs
    pairs, gaps = time_step_pairs([T0, T0 + timedelta(minutes=30)], timedelta(hours=1))
    assert pairs == [] and len(gaps) == 1
