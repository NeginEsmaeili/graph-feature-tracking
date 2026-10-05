"""Helpers used by the experiments: work splitting and statistics (src/benchmark.py),
storage counting (src/storage.py), query timing (src/query_runtime.py), time parsing
(src/neo4j_client.py) and edge-type grouping in the lineage figure (src/plotting.py)."""
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from src.benchmark import (COARSE_GRAINED, FINE_GRAINED, MEDIUM_GRAINED, build_time_pairs, make_pair_chunks,
                           make_root_chunks, make_time_chunks, mean_se, standard_error)
from src.neo4j_client import parse_time
from src.plotting import get_display_type
from src.query_runtime import median_query_time
from src.storage import folder_size_bytes, humanize_bytes, property_payload


# ---------------- work splitting (Experiment 3) ----------------

def sizes(chunks):
    return [len(c) for c in chunks]


def test_time_chunks_fine_medium_coarse():
    times = list(range(10))
    assert sizes(make_time_chunks(times, 4, FINE_GRAINED, 3)) == [1] * 10          # one task per time step
    assert sizes(make_time_chunks(times, 4, MEDIUM_GRAINED, 3)) == [3, 3, 3, 1]    # fixed-size tasks
    assert sizes(make_time_chunks(times, 4, COARSE_GRAINED, 3)) == [3, 3, 2, 2]    # one task per worker
    assert make_time_chunks(times, 1, FINE_GRAINED, 3) == [times]                  # one worker: one task
    with pytest.raises(ValueError):
        make_time_chunks(times, 4, "other", 3)


def test_every_unit_of_work_is_in_exactly_one_chunk():
    times = list(range(17))
    for method in (FINE_GRAINED, MEDIUM_GRAINED, COARSE_GRAINED):
        assert sorted(int(t) for c in make_time_chunks(times, 4, method, 5) for t in c) == times


def test_time_pairs_are_consecutive_steps():
    start = datetime(2005, 7, 18, 20, 30)
    times, pairs = build_time_pairs(start, start + timedelta(hours=3), timedelta(hours=1))
    assert times == ["2005-07-18 20:30", "2005-07-18 21:30", "2005-07-18 22:30", "2005-07-18 23:30"]
    assert pairs == list(zip(times[:-1], times[1:]))
    assert sizes(make_pair_chunks(pairs, 2, COARSE_GRAINED, 16)) == [2, 1]


def test_root_chunks_fine_medium_coarse():
    roots = list(range(10))
    assert sizes(make_root_chunks(roots, "fine", 4)) == [1] * 10
    assert sizes(make_root_chunks(roots, "medium", 4, medium_roots_per_task=4)) == [4, 4, 2]
    assert sizes(make_root_chunks(roots, "coarse", 4)) == [3, 3, 3, 1]


# ---------------- statistics ----------------

def test_standard_error():
    sd = np.std([1.0, 2.0, 3.0, 4.0], ddof=1)
    assert standard_error([1, 2, 3, 4]) == pytest.approx(sd / 2)                 # sd / sqrt(n)
    assert standard_error([5.0]) == 0.0


def test_mean_and_standard_error_across_repeats():
    m, se = mean_se(np.array([[1.0, 2.0], [3.0, 4.0]]), axis=0)
    assert list(m) == [2.0, 3.0]
    assert list(se) == pytest.approx([1.0, 1.0])                                 # sd sqrt(2) / sqrt(2)
    m1, se1 = mean_se(np.array([[1.0, 2.0]]), axis=0)
    assert list(se1) == [0.0, 0.0]                                               # one repeat: no spread


# ---------------- storage counting (Experiment 1) ----------------

def test_property_payload_counts_json_text_length():
    sizes_by_name, total = property_payload([{"a": 1, "b": "xy"}, {"a": 10}])
    assert sizes_by_name == {"a": 1 + 2, "b": 4}                                 # '1', '10', '"xy"'
    assert total == 7


def test_folder_size(tmp_path):
    (tmp_path / "x.bin").write_bytes(b"0" * 100)
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "y.bin").write_bytes(b"0" * 28)
    assert folder_size_bytes(tmp_path) == 128
    assert folder_size_bytes(tmp_path / "missing") == 0


def test_humanize_bytes():
    assert humanize_bytes(512) == "512.00 B"
    assert humanize_bytes(1536) == "1.50 KB"
    assert humanize_bytes(5 * 1024 ** 2) == "5.00 MB"


# ---------------- query timing (Experiment 2) ----------------

class FakeSession:
    def __init__(self):
        self.calls = 0

    def run(self, cypher, params):
        self.calls += 1
        n = self.calls

        class Result:
            def data(self_inner):
                return [{"call": n}]
        return Result()


def test_query_is_run_the_requested_number_of_times():
    session = FakeSession()
    med, last = median_query_time(session, "RETURN 1", runs=7)
    assert session.calls == 7
    assert last == [{"call": 7}]
    assert med >= 0.0


# ---------------- time parsing and figure labels ----------------

def test_parse_time():
    assert parse_time("2005-07-18 20:30") == pd.Timestamp("2005-07-18 20:30", tz="UTC")
    assert pd.isna(parse_time("not a time"))


def test_persistence_edge_types_share_one_figure_label():
    assert get_display_type("Unchanged") == "Persistence"
    assert get_display_type("Varied in Size") == "Persistence"
    assert get_display_type("Split+Merged") == "Split+Merged"
