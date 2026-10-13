"""Lineage figure (src/plotting.py) -- how names are drawn.

A Global_ID longer than the label limit is drawn as its start and end joined by "…",
exactly as many characters as the limit; shorter names are drawn unchanged.
"""
from src.plotting import short_label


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
