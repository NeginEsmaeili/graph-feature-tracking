"""Lineage figure (src/gft/plotting.py) -- how names are drawn.

A Global_ID longer than the label limit is drawn as its start and end joined by "…",
exactly as many characters as the limit; shorter names are drawn unchanged.
"""
from datetime import datetime, timedelta

from gft.plotting import LineagePlotterEnhanced, short_label


def test_short_names_are_drawn_unchanged():
    assert short_label("11C-544", 20) == "11C-544"
    assert short_label("x" * 20, 20) == "x" * 20          # exactly at the limit
    assert short_label("x" * 500, None) == "x" * 500      # no limit


def test_long_names_keep_their_start_and_end():
    name = "68569A-68659-68661AA-68569A-68...[5]"         # 36 characters
    label = short_label(name, 20)
    assert label == "68569A-68" + "…" + "A-68...[5]"
    assert len(label) == 20


def test_tiny_limit_still_gives_a_label_of_that_length():
    assert short_label("11AC-11B-432", 1) == "…"
    assert short_label("11AC-11B-432", 3) == "1…2"


def plotter():
    return LineagePlotterEnhanced.__new__(LineagePlotterEnhanced)     # graph and layout need no database


def lineage(nodes, edges):
    """nodes: {name: (hour, Global_ID)}; edges: [(parent, child, type)] -> (node_map, edge_list),
    shaped like fetch_lineage_data's result."""
    t0 = datetime(2005, 7, 18, 12, 0)
    node_map = {n: {"Time": (t0 + timedelta(hours=h)).strftime("%Y-%m-%d %H:%M"), "Global_ID": g,
                    "Root_ID": "1", "app_id": n} for n, (h, g) in nodes.items()}
    return node_map, [(p, c, {"type": t}) for p, c, t in edges]


def test_graph_keeps_storm_and_edge_attributes():
    node_map, edge_list = lineage({"a": (0, "1"), "b": (1, "1")}, [("a", "b", "Unchanged")])
    node_map["b"]["absolute_age_min"] = 60.0                         # the age Stage 3 stored on the storm
    G = plotter().build_graph(node_map, edge_list)
    assert G.nodes["b"]["Global_ID"] == "1" and G.edges["a", "b"]["type"] == "Unchanged"
    assert G.nodes["b"]["absolute_age_min"] == 60.0 and G.nodes["a"]["absolute_age_min"] is None


def test_layout_gives_each_storm_its_own_spot_one_column_per_hour():
    # Figure 2's kind of pattern: 1 splits into 1A and 1B; lineage 2 merges into 1B; 1A splits again.
    nodes = {"a": (0, "1"), "e": (0, "2"), "b": (1, "1A"), "x": (1, "1B-2"), "f": (2, "1AA"), "g": (2, "1AB"),
             "h": (2, "1B-2")}
    edges = [("a", "b", "Split"), ("a", "x", "Split+Merged"), ("e", "x", "Merged"), ("b", "f", "Split"),
             ("b", "g", "Split"), ("x", "h", "Unchanged")]
    p = plotter()
    pos, times = p.compute_layout(p.build_graph(*lineage(nodes, edges)))
    assert len(set(pos.values())) == len(nodes)                       # no two storms on the same spot
    assert len(times) == 3 and pos["a"][0] == pos["e"][0] < pos["b"][0] < pos["f"][0]
