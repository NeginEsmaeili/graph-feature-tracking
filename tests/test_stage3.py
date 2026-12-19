"""Stage 3 -- lineage assignment and ages (src/gft/stage3.py).

Small made-up temporal graphs whose lineage labels follow from the rules:
each storm with no parent starts a new lineage (Root_ID = Global_ID = next number, in
time order); a persistence child inherits both IDs; split children keep the Root_ID
and get the parent's Global_ID plus a suffix A, B, C... ordered by distance from the
parent (nearest first); a merged child joins the parents' Global_IDs with "-" and takes
the Root_ID of the lineage that started earliest (tie: lowest Root_ID); a split+merge
child extends its split parent's Global_ID with the suffix and appends the other
parents' Global_IDs. A Global_ID longer than the length limit is saved as its first 30
characters + "...[n]"; names within the limit and all Root_IDs do not change.
Ages: absolute age = minutes since the lineage's first storm;
relative age = absolute age / lineage duration.
"""
from collections import defaultdict
from datetime import datetime, timedelta

import pandas as pd
import pytest

from gft.stage3 import _root_int, assign_lineage, compute_ages_for_chunk, group_by_root, make_coarse_chunks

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


def test_split_suffix_distances_within_a_millimeter_are_tied():
    # East is nearer by about 0.1 micrometer (as rounding can make one of mirrored children):
    # still a tie, so west comes first. Nearer by about 11 mm, east comes first.
    edges = [("p", "east", "Split"), ("p", "west", "Split")]
    gid, _ = labels({"p": (0, 0, 0), "east": (1, 1 - 1e-12, 0), "west": (1, -1, 0)}, edges)
    assert gid["west"] == "1A" and gid["east"] == "1B"
    gid, _ = labels({"p": (0, 0, 0), "east": (1, 1 - 1e-7, 0), "west": (1, -1, 0)}, edges)
    assert gid["east"] == "1A" and gid["west"] == "1B"


def test_split_merge_tie_on_distance_takes_the_westernmost_split_parent():
    # Two split parents of lineage 1, as near the child (the east one by 0.1 micrometer):
    # the westernmost gives the suffixed name, the other is appended.
    nodes = {"r": (0, 0, 0), "pe": (1, 1 - 1e-12, 0), "pw": (1, -1, 0), "q": (1, 0, 5), "c": (2, 0, 0)}
    edges = [("r", "pe", "Split"), ("r", "pw", "Split"), ("r", "q", "Split"),
             ("pe", "c", "Split/Merged"), ("pw", "c", "Split/Merged"),
             ("pe", "x", "Split"), ("pw", "y", "Split")]
    nodes.update({"x": (2, 5, 0), "y": (2, -5, 0)})
    gid, rid = labels(nodes, edges)
    assert gid["pw"] == "1A" and gid["pe"] == "1B"
    assert gid["c"].startswith("1AA-") and gid["c"].endswith("1B") and rid["c"] == "1"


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


# The split / merge / split+merge sequence of the paper's Figure 2 (Root 11 there,
# with "432" merging in); here the two lineages are numbered 1 and 2.
FIG2_NODES = {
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
FIG2_EDGES = [
    ("a", "b", "Unchanged"),
    ("b", "c", "Split"), ("b", "x", "Split+Merged"), ("e", "x", "Merged"),
    ("c", "f", "Split"), ("c", "g", "Split"), ("c", "h", "Split+Merged"), ("x", "h", "Merged"),
    ("f", "f2", "Unchanged"),
]


def test_paper_figure_2_pattern():
    gid, rid = labels(FIG2_NODES, FIG2_EDGES)
    assert gid == {"a": "1", "b": "1", "e": "2", "c": "1A", "x": "1B-2",
                   "f": "1AA", "g": "1AB", "h": "1AC-1B-2", "f2": "1AA"}
    assert rid == {"a": "1", "b": "1", "e": "2", "c": "1", "x": "1",
                   "f": "1", "g": "1", "h": "1", "f2": "1"}


def split_merge_chain(cycles):
    # One storm that splits in two and merges back, `cycles` times: s0 -> a1, b1 -> m1 -> a2, b2 -> m2 ...
    nodes, edges, prev = {"s0": (0, 0.0, 0.0)}, [], "s0"
    for k in range(1, cycles + 1):
        nodes[f"a{k}"] = (2 * k - 1, 0.0, 0.1)      # nearer split child: suffix A
        nodes[f"b{k}"] = (2 * k - 1, 0.0, 0.2)      # farther: suffix B
        nodes[f"m{k}"] = (2 * k, 0.0, 0.0)
        edges += [(prev, f"a{k}", "Split"), (prev, f"b{k}", "Split"),
                  (f"a{k}", f"m{k}", "Merged"), (f"b{k}", f"m{k}", "Merged")]
        prev = f"m{k}"
    return graph(nodes, edges)


def test_split_and_re_merge_doubles_the_name():
    # Why a limit is needed: every split-and-re-merge cycle copies the name into both pieces
    # and joins them back, so the name roughly doubles (5, 13, 29, 61, ... characters).
    gid, _, _ = assign_lineage(split_merge_chain(4), max_name_length=None)
    assert gid["m1"] == "1A-1B"
    assert gid["m2"] == "1A-1BA-1A-1BB"
    assert [len(gid[f"m{k}"]) for k in range(1, 5)] == [5, 13, 29, 61]


def test_long_names_are_shortened_and_never_exceed_the_limit():
    g = split_merge_chain(8)                                  # m8 would have 1,021 characters
    full, rid_full, _ = assign_lineage(g, max_name_length=None)
    gid, rid, _ = assign_lineage(g, max_name_length=50)
    assert rid == rid_full                                    # lineages never change
    assert all(len(name) <= 50 for name in gid.values())
    assert all(gid[s] == full[s] for s in gid if len(full[s]) <= 50)   # short names unchanged
    assert gid["m4"] == full["m4"][:30] + "...[1]"            # first one longer than 50 (61)
    assert gid["a5"] == gid["m4"] + "A"                       # its children build on the short form


def test_each_long_name_gets_its_own_short_name():
    gid, _, _ = assign_lineage(split_merge_chain(8), max_name_length=50)
    shortened = [gid[f"m{k}"] for k in range(4, 9)]
    assert all("...[" in name for name in shortened)
    assert len(set(shortened)) == len(shortened)              # different storms, different names


def test_name_limit_below_50_is_refused():
    with pytest.raises(ValueError):
        assign_lineage(split_merge_chain(1), max_name_length=40)


def figure_2_part(keep):
    # the storms in `keep` (with every ancestor) and only the edges into them -- but each
    # kept storm's complete list of children, since split suffixes need all siblings
    full = graph(FIG2_NODES, FIG2_EDGES)
    part = graph({n: FIG2_NODES[n] for n in keep}, [e for e in FIG2_EDGES if e[1] in keep])
    for p in keep:
        part["children"][p] = list(full["children"].get(p, []))
    part["cx"].update(full["cx"])
    part["cy"].update(full["cy"])
    return part


def test_labels_rebuilt_from_stored_root_ids_match_stage_3():
    # How the full names are rebuilt from the graph (src/gft/plotting.py, full_names): storm "h"
    # and its ancestors only, lineage starts labelled by their stored Root_ID.
    full_gid, full_rid = labels(FIG2_NODES, FIG2_EDGES)
    keep = ["a", "b", "e", "c", "x", "h"]
    gid, rid, _ = assign_lineage(figure_2_part(keep), root_labels={n: full_rid[n] for n in keep})
    assert gid == {n: full_gid[n] for n in keep}
    assert rid == {n: full_rid[n] for n in keep}


def test_stored_root_ids_name_the_lineage_starts():
    # With stored Root_IDs 11 and 432 the same pattern gives the paper's own label.
    keep = ["a", "b", "e", "c", "x", "h"]
    gid, rid, _ = assign_lineage(figure_2_part(keep), root_labels={"a": "11", "e": "432"})
    assert gid["h"] == "11AC-11B-432" and rid["h"] == "11"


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


def test_ages_are_the_same_with_one_worker_or_in_coarse_chunks():
    # One worker computes all lineages at once; with several workers each gets a chunk.
    ns = lambda minutes: (pd.Timestamp(T0, tz="UTC") + pd.Timedelta(minutes=minutes)).value
    payloads = [(str(r), [(f"{r}-{k}", ns(60 * k + r)) for k in range(r % 4 + 1)]) for r in range(1, 12)]
    in_chunks = [x for chunk in make_coarse_chunks(payloads, 4) for x in compute_ages_for_chunk(chunk)]
    assert compute_ages_for_chunk(payloads) == in_chunks
