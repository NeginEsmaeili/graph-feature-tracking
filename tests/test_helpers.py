"""Helpers used by the experiments: work splitting and statistics (src/gft/benchmark.py),
storage counting and the comparison databases (src/gft/storage.py), query timing (src/gft/query_runtime.py), time parsing
(src/gft/neo4j_client.py) and edge-type grouping in the lineage figure (src/gft/plotting.py)."""
from datetime import datetime, timedelta

import neo4j
import numpy as np
import pandas as pd
import pytest

import gft.stage1
import gft.storage
from gft.benchmark import (COARSE_GRAINED, FINE_GRAINED, MEDIUM_GRAINED, build_stage1_analysis_run_table,
                           build_stage1_summary_table, build_time_pairs, build_whole_stage_summary,
                           get_best_methods, make_pair_chunks, make_root_chunks, make_time_chunks, mean_se,
                           standard_error)
from gft.neo4j_client import parse_time
from gft.plotting import get_display_type
from gft.query_runtime import median_query_time
from gft.storage import (build_storage_comparison_databases, check_comparison_databases, database_store_bytes,
                         folder_size_bytes, humanize_bytes, property_payload, run_storage_experiment)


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


class FakeGraphDatabase:
    """Stands in for neo4j.GraphDatabase and its driver: records each query as (database, query)
    and answers the count queries from counts {database: (nodes, relationships)}."""

    def __init__(self, counts=None):
        self.queries = []
        self.counts = counts or {}

    def driver(self, uri, auth):
        return self

    def session(self, database):
        fake = self

        class Result:
            def consume(self):
                pass

            def single(self):
                nodes, relationships = fake.counts[database]
                return {"n": nodes, "r": relationships}

        class Session:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def run(self, query, **params):
                fake.queries.append((database, query))
                return Result()
        return Session()

    def close(self):
        pass


COMPARISON = dict(neo4j_uri="bolt://x", neo4j_user="u", neo4j_password="p", n_jobs=1, stage1_settings={})


def test_comparison_databases_are_deleted_and_recreated_on_every_run(monkeypatch):
    fake = FakeGraphDatabase()
    monkeypatch.setattr(neo4j, "GraphDatabase", fake)
    monkeypatch.setattr(gft.stage1, "run_object_identification",
                        lambda start, end, database, **kw: fake.queries.append((database, "Stage 1")))
    build_storage_comparison_databases(datetime(2005, 7, 18), datetime(2005, 7, 19), empty_db="empty",
                                       nodes_db="nodes", protected_databases=["full"], **COMPARISON)
    assert fake.queries == [
        ("system", "DROP DATABASE empty IF EXISTS WAIT"), ("system", "CREATE DATABASE empty WAIT"),
        ("system", "DROP DATABASE nodes IF EXISTS WAIT"), ("system", "CREATE DATABASE nodes WAIT"),
        ("nodes", "Stage 1"),                                   # only the nodes-only database is written
        ("empty", "CALL db.checkpoint()"), ("nodes", "CALL db.checkpoint()"),
    ]


def test_comparison_databases_never_touch_the_full_graph(monkeypatch):
    fake = FakeGraphDatabase()
    monkeypatch.setattr(neo4j, "GraphDatabase", fake)
    with pytest.raises(ValueError, match="protected"):
        build_storage_comparison_databases(datetime(2005, 7, 18), datetime(2005, 7, 19), empty_db="empty",
                                           nodes_db="full", protected_databases=["full"], **COMPARISON)
    assert fake.queries == []


def test_storage_split_stops_when_the_databases_cannot_be_compared():
    ok = {"empty": (0, 0), "nodes": (257_574, 0), "full": (257_574, 99_515)}
    check_comparison_databases(ok, db_empty="empty", db_nodes="nodes", db_full="full")      # no error
    for bad in ({"nodes": (0, 0)},              # nodes-only database still empty
                {"nodes": (250_000, 0)},        # built for another time window
                {"nodes": (257_574, 5)},        # holds relationships
                {"empty": (3, 0)}):             # "empty" database is not empty
        with pytest.raises(ValueError, match="cannot split the storage"):
            check_comparison_databases({**ok, **bad}, db_empty="empty", db_nodes="nodes", db_full="full")


def test_storage_experiment_checkpoints_and_checks_before_measuring(monkeypatch, tmp_path):
    fake = FakeGraphDatabase(counts={"empty": (0, 0), "nodes": (0, 0), "full": (257_574, 99_515)})

    class FakeClient:
        def __init__(self, uri, user, password, database):
            self.driver = fake

        def close(self):
            pass
    monkeypatch.setattr(gft.storage, "Neo4jClient", FakeClient)
    raw = tmp_path / "raw.nc4"
    raw.write_bytes(b"0")
    with pytest.raises(ValueError, match="nodes holds 0 nodes"):
        run_storage_experiment(str(raw), neo4j_uri="bolt://x", neo4j_user="u", neo4j_password="p",
                               data_dir=str(tmp_path), db_empty="empty", db_nodes="nodes", db_full="full")
    assert [q for q in fake.queries if "checkpoint" in q[1]] == [
        ("empty", "CALL db.checkpoint()"), ("nodes", "CALL db.checkpoint()"), ("full", "CALL db.checkpoint()")]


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


# ---------------- speedup tables (Experiment 3; the paper's speedup equation) ----------------

def stage1_run(method, n_jobs, repeat, runtime):
    return dict(workload="w", method=method, n_jobs=n_jobs, repeat=repeat, runtime_sec=runtime,
                throughput_steps_per_sec=10 / runtime, total_time_steps=10, total_chunks=n_jobs,
                min_chunk_size=1, max_chunk_size=1, mean_chunk_size=1.0, total_clusters=5)


def test_speedup_is_the_mean_of_each_repeats_own_ratio():
    # Per repeat: the one-worker time / the two-worker time, then the mean over repeats.
    # 10 s -> 5 s (2.0x) and 30 s -> 10 s (3.0x): mean 2.5 (not 40 / 15 = 2.67).
    runs = pd.DataFrame([stage1_run("sequential_baseline", 1, 1, 10.0), stage1_run("sequential_baseline", 1, 2, 30.0),
                         stage1_run(COARSE_GRAINED, 2, 1, 5.0), stage1_run(COARSE_GRAINED, 2, 2, 10.0)])
    summary = build_stage1_summary_table(build_stage1_analysis_run_table(runs, [COARSE_GRAINED]))
    one, two = (summary[(summary["method"] == COARSE_GRAINED) & (summary["n_jobs"] == n)].iloc[0] for n in (1, 2))
    assert two["mean_speedup"] == pytest.approx(2.5) and two["mean_efficiency"] == pytest.approx(1.25)
    assert two["stderr_speedup"] == pytest.approx(standard_error([2.0, 3.0]))
    assert one["mean_speedup"] == 1.0 and one["mean_runtime_sec"] == pytest.approx(20.0)


def test_whole_stage_speedups_are_also_per_repeat():
    rows = [dict(stage="Stage 1", repeat=r, n_jobs=n, total_sec=t, parallel_part_sec=t / 2, database_sec=t / 2,
                 other_sec=0.0)
            for r, (t1, t8) in enumerate([(40.0, 20.0), (60.0, 20.0)], start=1) for n, t in ((1, t1), (8, t8))]
    eight = build_whole_stage_summary(pd.DataFrame(rows)).query("n_jobs == 8").iloc[0]
    assert eight["mean_speedup_total"] == pytest.approx(2.5)          # (2 + 3) / 2
    assert eight["mean_speedup_parallel_part"] == pytest.approx(2.5)
    assert eight["mean_total_sec"] == pytest.approx(20.0)



def test_experiment_3_plots_are_saved_as_png_and_pdf(tmp_path, monkeypatch):
    # With a folder, every plot is also saved there as PNG and PDF, named after what it shows;
    # without one, nothing is written. (plt.show does nothing here: no window.)
    import matplotlib.pyplot as plt
    from gft import benchmark
    plt.switch_backend("Agg")
    monkeypatch.setattr(plt, "show", lambda: None)
    folder = tmp_path / "figures"
    runs = pd.DataFrame([stage1_run("sequential_baseline", 1, 1, 10.0), stage1_run("sequential_baseline", 1, 2, 30.0),
                         stage1_run(COARSE_GRAINED, 2, 1, 5.0), stage1_run(COARSE_GRAINED, 2, 2, 10.0)])
    benchmark.plot_stage1_results(build_stage1_summary_table(build_stage1_analysis_run_table(runs, [COARSE_GRAINED])),
                                  [COARSE_GRAINED], [1, 2], save_dir=str(folder))
    curve = (np.array([1.0, 2.0]), np.array([0.1, 0.1]))
    benchmark.plot_stage3_results({"fine": {k: curve for k in ("rt", "sp", "ef", "tp")}}, strategies=["fine"],
                                  strategy_labels={"fine": "fine-grained chunking"}, n_jobs_values=[1, 2],
                                  save_dir=str(folder))
    rows = [dict(stage="Stage 1", repeat=r, n_jobs=n, total_sec=t, parallel_part_sec=t / 2, database_sec=t / 2,
                 other_sec=0.0)
            for r, (t1, t8) in enumerate([(40.0, 20.0), (60.0, 20.0)], start=1) for n, t in ((1, t1), (8, t8))]
    benchmark.plot_whole_stage_results(build_whole_stage_summary(pd.DataFrame(rows)), [1, 8], save_dir=str(folder))
    metrics = ("runtime", "speedup", "efficiency", "throughput")
    names = ([f"stage1_{m}_w" for m in metrics] + [f"stage3_ages_{m}" for m in metrics]
             + ["whole_stage_stage1_time", "whole_stage_stage1_speedup"])
    expected = sorted(f"{n}.{ext}" for n in names for ext in ("png", "pdf"))
    assert sorted(p.name for p in folder.iterdir()) == expected
    benchmark.plot_whole_stage_results(build_whole_stage_summary(pd.DataFrame(rows)), [1, 8])     # no folder
    assert sorted(p.name for p in folder.iterdir()) == expected
    plt.close("all")


def test_only_the_named_experiment_3_plots_are_saved(tmp_path, monkeypatch):
    # The notebook names the paper's figures (save_names): only those are saved; every plot is still shown.
    import matplotlib.pyplot as plt
    from gft import benchmark
    plt.switch_backend("Agg")
    shown = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(1))
    folder = tmp_path / "figures"
    runs = pd.DataFrame([stage1_run("sequential_baseline", 1, 1, 10.0), stage1_run("sequential_baseline", 1, 2, 30.0),
                         stage1_run(COARSE_GRAINED, 2, 1, 5.0), stage1_run(COARSE_GRAINED, 2, 2, 10.0)])
    benchmark.plot_stage1_results(build_stage1_summary_table(build_stage1_analysis_run_table(runs, [COARSE_GRAINED])),
                                  [COARSE_GRAINED], [1, 2], save_dir=str(folder), save_names=["stage1_speedup_w"])
    curve = (np.array([1.0, 2.0]), np.array([0.1, 0.1]))
    benchmark.plot_stage3_results({"fine": {k: curve for k in ("rt", "sp", "ef", "tp")}}, strategies=["fine"],
                                  strategy_labels={"fine": "fine-grained chunking"}, n_jobs_values=[1, 2],
                                  save_dir=str(folder), save_names=["stage3_ages_speedup"])
    assert sorted(p.name for p in folder.iterdir()) == ["stage1_speedup_w.pdf", "stage1_speedup_w.png",
                                                        "stage3_ages_speedup.pdf", "stage3_ages_speedup.png"]
    assert len(shown) == 8                                                   # 4 Stage 1 + 4 Stage 3 plots
    plt.close("all")


def test_stage3_summary_table_gives_back_the_same_summary():
    from gft import benchmark
    summary = {"fine": {"rt": (np.array([0.2, 0.9]), np.array([0.01, 0.05])),
                        "sp": (np.array([1.0, 0.22]), np.array([0.0, 0.02])),
                        "ef": (np.array([1.0, 0.11]), np.array([0.0, 0.01])),
                        "tp": (np.array([5.0, 1.1]), np.array([0.2, 0.1]))}}
    table = benchmark.stage3_summary_table(summary, [1, 2])
    assert list(table["n_jobs"]) == [1, 2] and table.loc[1, "mean_speedup"] == 0.22
    back, strategies, n_jobs_values = benchmark.stage3_summary_from_table(table)
    assert (strategies, n_jobs_values) == (["fine"], [1, 2])
    for key, (m, se) in summary["fine"].items():
        assert np.array_equal(back["fine"][key][0], m) and np.array_equal(back["fine"][key][1], se)


def test_experiment_3_figures_redrawn_from_the_saved_tables_are_the_same(tmp_path, monkeypatch):
    # The CSV tables give back exactly the figures the experiment drew (same PNG bytes), so a
    # figure can be redrawn without rerunning the experiment; without a folder nothing is saved.
    import matplotlib.pyplot as plt
    from gft import benchmark
    plt.switch_backend("Agg")
    monkeypatch.setattr(plt, "show", lambda: None)
    runs = pd.DataFrame([stage1_run("sequential_baseline", 1, 1, 10.0), stage1_run("sequential_baseline", 1, 2, 30.0),
                         stage1_run(COARSE_GRAINED, 2, 1, 5.0), stage1_run(COARSE_GRAINED, 2, 2, 10.0)])
    stage1 = build_stage1_summary_table(build_stage1_analysis_run_table(runs, [COARSE_GRAINED]))
    stage3 = {"fine": {k: (np.array([1.0, 2.0 / 3.0]), np.array([0.1, 0.1 / 3.0])) for k in ("rt", "sp", "ef", "tp")}}
    rows = [dict(stage="Stage 1", repeat=r, n_jobs=n, total_sec=t, parallel_part_sec=t / 2, database_sec=t / 2,
                 other_sec=0.0)
            for r, (t1, t8) in enumerate([(40.0, 20.0), (60.0, 21.0)], start=1) for n, t in ((1, t1), (8, t8))]
    whole = build_whole_stage_summary(pd.DataFrame(rows))
    names = ["stage1_speedup_w", "stage3_ages_speedup", "whole_stage_stage1_speedup"]
    direct, tables, redrawn = (str(tmp_path / d) for d in ("direct", "tables", "redrawn"))

    benchmark.plot_stage1_results(stage1, [COARSE_GRAINED], [1, 2], save_dir=direct, save_names=names)
    benchmark.plot_stage3_results(stage3, strategies=["fine"], strategy_labels={"fine": "fine-grained chunking"},
                                  n_jobs_values=[1, 2], save_dir=direct, save_names=names)
    benchmark.plot_whole_stage_results(whole, [1, 8], save_dir=direct, save_names=names)
    benchmark.save_tables(tables, {"stage1_summary": stage1, "whole_stage_summary": whole,
                                   "stage3_ages_summary": benchmark.stage3_summary_table(stage3, [1, 2])})
    benchmark.save_tables(None, {"never": stage1})                          # no folder: nothing written
    benchmark.redraw_experiment3_figures(tables, save_dir=redrawn, save_names=names)

    assert sorted(p.name for p in (tmp_path / "tables").iterdir()) == [
        "stage1_summary.csv", "stage3_ages_summary.csv", "whole_stage_summary.csv"]
    for name in names:
        assert (tmp_path / "redrawn" / f"{name}.png").read_bytes() == (tmp_path / "direct" / f"{name}.png").read_bytes()
    plt.close("all")


def test_best_method_is_the_fastest_for_each_number_of_workers():
    summary = pd.DataFrame([dict(workload="w", n_jobs=4, method=FINE_GRAINED, mean_runtime_sec=9.0),
                            dict(workload="w", n_jobs=4, method=COARSE_GRAINED, mean_runtime_sec=5.0),
                            dict(workload="w", n_jobs=8, method=FINE_GRAINED, mean_runtime_sec=3.0),
                            dict(workload="w", n_jobs=8, method=COARSE_GRAINED, mean_runtime_sec=4.0)])
    best = get_best_methods(summary)
    assert best[["n_jobs", "method"]].values.tolist() == [[4, COARSE_GRAINED], [8, FINE_GRAINED]]


def test_store_size_counts_only_that_databases_store_files(tmp_path):
    for folder, size in (("databases/truth", 300), ("databases/other", 50), ("transactions/truth", 1000)):
        (tmp_path / folder).mkdir(parents=True)
        (tmp_path / folder / "file").write_bytes(b"x" * size)
    assert database_store_bytes(str(tmp_path), "truth") == 300
