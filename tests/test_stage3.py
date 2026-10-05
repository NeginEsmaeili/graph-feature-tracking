"""Stage 3 -- lineage assignment and ages (src/stage3.py).

Small made-up temporal graphs whose lineage labels follow from the rules:
each storm with no parent starts a new lineage (Root_ID = Global_ID = next number, in
time order); a persistence child inherits both IDs; split children keep the Root_ID
and get the parent's Global_ID plus a suffix A, B, C... ordered by distance from the
parent (nearest first); a merged child joins the parents' Global_IDs with "-" and takes
the Root_ID of the lineage that started earliest (tie: lowest Root_ID); a split+merge
child extends its split parent's Global_ID with the suffix and appends the other
parents' Global_IDs. Ages: absolute age = minutes since the lineage's first storm;
relative age = absolute age / lineage duration.
"""
from collections import defaultdict
from datetime import datetime, timedelta

import pandas as pd
import pytest

from src.stage3 import _root_int, assign_lineage, compute_ages_for_chunk, group_by_root, make_coarse_chunks

T0 = datetime(2005, 7, 18, 20, 30)


def graph(nodes, edges):
    """nodes: {name: (hours after T0, lon, lat)}, in cluster order; edges: [(parent, child, edge type)].
    Same structure Neo4jClient.read_graph returns."""
    time_ = {n: pd.Timestamp(T0 + timedelta(hours=h), tz="UTC") for n, (h, _, _) in nodes.items()}
    cx = {n: float(lon) for n, (_, lon, _) in nodes.items()}
    cy = {n: float(lat) for n, (_, _, lat) in nodes.items()}
    cluster_id = {n: i for i, n in enumerate(nodes)}
    parents, children = defaultdict(list), defaultdict(list)
    for p, c, t in edges:
        parents[c].append((p, t))
        children[p].append(c)
    order = sorted(time_, key=lambda a: (time_[a], cluster_id[a], a))
    return {"time": time_, "cx": cx, "cy": cy, "cluster_id": cluster_id,
            "parents": parents, "children": children, "order": order}


def labels(nodes, edges):
    gid, rid, _ = assign_lineage(graph(nodes, edges))
    return gid, rid


def test_storm_without_parents_starts_a_lineage():
    gid, rid = labels({"a": (0, 0, 0)}, [])
    assert gid == {"a": "1"} and rid == {"a": "1"}


def test_new_lineages_are_numbered_in_time_then_cluster_order():
    gid, rid = labels({"b": (1, 0, 0), "a": (0, 0, 0), "c": (1, 5, 5)}, [])
    assert rid == {"a": "1", "b": "2", "c": "3"}


def test_persistence_keeps_both_ids():
    gid, rid = labels({"a": (0, 0, 0), "b": (1, 0, 0), "c": (2, 0, 0)},
                      [("a", "b", "Unchanged"), ("b", "c", "Varied in Size")])
    assert set(gid.values()) == {"1"} and set(rid.values()) == {"1"}


def test_split_suffixes_go_by_distance_nearest_first():
    # "far" comes first in cluster order, but "near" is closer to the parent.
    gid, rid = labels({"p": (0, 0, 0), "far": (1, 0, 2.0), "near": (1, 0, 0.5)},
                      [("p", "far", "Split"), ("p", "near", "Split")])
    assert gid["near"] == "1A" and gid["far"] == "1B"
    assert rid["near"] == rid["far"] == "1"


def test_split_suffix_tie_on_distance_goes_by_longitude():
    # Equal distance (1 degree east and west): the code breaks the tie by longitude, then latitude.
    gid, _ = labels({"p": (0, 0, 0), "east": (1, 1, 0), "west": (1, -1, 0)},
                    [("p", "east", "Split"), ("p", "west", "Split")])
    assert gid["west"] == "1A" and gid["east"] == "1B"


def test_merge_takes_the_lineage_that_started_earliest():
    gid, rid = labels({"x": (0, 0, 0), "y": (1, 3, 0), "m": (2, 1, 0)},
                      [("x", "m", "Merged"), ("y", "m", "Merged")])
    assert gid["m"] == "1-2"
    assert rid["m"] == "1"


def test_merge_tie_on_start_time_takes_the_lowest_root_id():
    # Ten storms start together (roots 1-10); storms with roots 2 and 10 merge.
    nodes = {f"s{i}": (0, i, 0) for i in range(1, 11)}
    nodes["m"] = (1, 5, 0)
    gid, rid = labels(nodes, [("s2", "m", "Merged"), ("s10", "m", "Merged")])
    assert rid["m"] == "2"              # lowest Root_ID as a number
    assert gid["m"] == "10-2"           # Global_IDs joined in text order (the paper does not specify an order)


def test_paper_figure_2_pattern():
    # The split / merge / split+merge sequence of the paper's Figure 2 (Root 11 there,
    # with "432" merging in); here the two lineages are numbered 1 and 2.
    nodes = {
        "a": (0, 0.0, 0.0),            # lineage 1 starts
        "b": (1, 0.0, 0.0),
        "e": (1, 5.0, 0.0),            # lineage 2 starts (later)
        "c": (2, 0.0, 0.5),            # nearer split child of b
        "x": (2, 1.0, 1.0),            # farther split child of b, also merged with e
        "f": (3, 0.0, 0.6),            # c splits into f (nearest), g, h (farthest);
        "g": (3, 0.0, 1.0),            # h also receives x
        "h": (3, 0.0, 2.0),
        "f2": (4, 0.0, 0.6),
    }
    edges = [
        ("a", "b", "Unchanged"),
        ("b", "c", "Split"), ("b", "x", "Split+Merged"), ("e", "x", "Merged"),
        ("c", "f", "Split"), ("c", "g", "Split"), ("c", "h", "Split+Merged"), ("x", "h", "Merged"),
        ("f", "f2", "Unchanged"),
    ]
    gid, rid = labels(nodes, edges)
    assert gid == {"a": "1", "b": "1", "e": "2", "c": "1A", "x": "1B-2",
                   "f": "1AA", "g": "1AB", "h": "1AC-1B-2", "f2": "1AA"}
    assert rid == {"a": "1", "b": "1", "e": "2", "c": "1", "x": "1",
                   "f": "1", "g": "1", "h": "1", "f2": "1"}


def test_root_number_of_a_label():
    assert _root_int("11AC-11B-432") == 11
    assert _root_int("432") == 432
    assert _root_int("no number") == float("inf")


def test_ages_within_a_lineage():
    ns = lambda minutes: (pd.Timestamp(T0, tz="UTC") + pd.Timedelta(minutes=minutes)).value
    out = compute_ages_for_chunk([("1", [("a", ns(0)), ("b", ns(60)), ("c", ns(600))])])
    ages = {aid: (absolute, relative) for aid, absolute, relative in out}
    assert ages["a"] == pytest.approx((0.0, 0.0))
    assert ages["b"] == pytest.approx((60.0, 0.1))
    assert ages["c"] == pytest.approx((600.0, 1.0))


def test_single_storm_lineage_has_age_zero():
    t = pd.Timestamp(T0, tz="UTC").value
    assert compute_ages_for_chunk([("7", [("z", t)])]) == [("z", 0.0, 0.0)]


def test_group_by_root_collects_each_lineage():
    g = graph({"a": (0, 0, 0), "b": (1, 0, 0), "c": (0, 9, 9)}, [])
    groups = dict(group_by_root(g, {"a": "1", "b": "1", "c": "2"}))
    assert sorted(aid for aid, _ in groups["1"]) == ["a", "b"]
    assert [aid for aid, _ in groups["2"]] == ["c"]


def test_coarse_chunks_cover_everything_once():
    assert make_coarse_chunks(list(range(10)), 4) == [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9]]
