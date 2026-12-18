"""The graph stores (src/gft/graph): every store keeps the same graph by the same rules.

The contract tests run on the in-memory and Parquet stores, and on Neo4j when a scratch
database is named (GFT_TEST_NEO4J_URI, GFT_TEST_NEO4J_USER, GFT_TEST_NEO4J_PASSWORD and
GFT_TEST_NEO4J_DB; it is cleared by the tests). The pipeline test runs Stages 1-3 on a small
made-up data file, with a split and a merge, on each store, and checks the graph against the
stages' pure functions.
"""
import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from gft import settings
from gft.graph import MemoryStore, Neo4jSpec, ParquetSpec, ParquetStore, compare_tables, copy_graph, graph_dict
from gft.graph.schema import (edges_from_records, lineage_table, node_records, nodes_from_records,
                              edge_records, parse_times)
from gft.plotting import LineagePlotterEnhanced
from gft.stage1 import run_node_generation, run_object_identification
from gft.stage2 import compute_edges, run_event_association
from gft.stage3 import assign_lineage, run_lineage_assignment

T0 = datetime(2005, 7, 18, 12, 0)
T1 = T0 + timedelta(hours=1)


def node(app_id, t, label, cells, lon=10.0, lat=1.0):
    """A Stage 1 storm dict."""
    return {"app_id": app_id, "time": t.strftime("%Y-%m-%d %H:%M"), "cluster_id": label,
            "number_of_cells": len(cells), "centroid_x": lon, "centroid_y": lat,
            "bbox_geometry": "POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))", "Average_Precipitation": 1e-4,
            "Max_Precipitation": 2e-4, "Total_Weighted_Precipitation": 3.0, "area": 1e9 * len(cells),
            "cells": list(cells), "crosses_antimeridian": False}


def edge(p, c, kind="Unchanged", iou=0.8):
    """A Stage 2 edge record from T0 to T1."""
    return {"p_appid": p, "c_appid": c, "p_id": 1, "c_id": 1, "p_t": T0.strftime("%Y-%m-%d %H:%M"),
            "c_t": T1.strftime("%Y-%m-%d %H:%M"), "iou": iou, "overlap": 0.9, "da": 0.1, "v": 12.5,
            "type": kind}


NODES = [node("a", T0, 1, [1, 2, 3], lon=10.0), node("b", T0, 2, [20, 21], lon=12.0),
         node("c", T1, 1, [2, 3, 4], lon=10.5), node("d", T1, 2, [21, 22], lon=12.5)]
EDGES = [edge("a", "c"), edge("b", "d", "Varied in Size", 0.6)]


def neo4j_test_spec():
    names = ("GFT_TEST_NEO4J_URI", "GFT_TEST_NEO4J_USER", "GFT_TEST_NEO4J_PASSWORD", "GFT_TEST_NEO4J_DB")
    values = [os.environ.get(n) for n in names]
    return Neo4jSpec(*values) if all(values) else None


STORES = ["memory", "parquet", pytest.param("neo4j", marks=[
    pytest.mark.neo4j,
    pytest.mark.skipif(neo4j_test_spec() is None, reason="no scratch Neo4j database named (GFT_TEST_NEO4J_*)")])]


@pytest.fixture(params=STORES)
def store(request, tmp_path):
    """An empty store of each kind."""
    if request.param == "memory":
        yield MemoryStore()
    elif request.param == "parquet":
        yield ParquetStore(str(tmp_path / "graph"))
    else:
        s = neo4j_test_spec().open()
        s.clear_nodes()
        yield s
        s.clear_nodes()
        s.close()


def filled(store):
    store.write_nodes(nodes_from_records(NODES), batch_size=2)
    store.write_edges(edges_from_records(EDGES), batch_size=1)
    return store


# ==========================================================
# CONTRACT: every store keeps the same graph by the same rules
# ==========================================================

def test_nodes_round_trip_through_the_store(store):
    nodes = filled(store).read_nodes()
    assert sorted(nodes["node_id"]) == ["a", "b", "c", "d"]
    back = sorted(node_records(nodes), key=lambda r: r["app_id"])
    assert back == sorted(NODES, key=lambda r: r["app_id"])          # every Stage 1 value unchanged


def test_edges_round_trip_through_the_store(store):
    edges = filled(store).read_edges()
    assert sorted(edge_records(edges), key=lambda r: r["p_appid"]) == EDGES


def test_writing_a_node_again_keeps_its_node_id_and_replaces_the_rest(store):
    filled(store)
    again = node("other_id", T0, 1, [1, 2], lon=11.0)
    store.write_nodes(nodes_from_records([again]), batch_size=10)
    nodes = store.read_nodes().set_index("node_id")
    assert len(nodes) == 4 and "other_id" not in nodes.index
    assert nodes.loc["a", "lon"] == 11.0 and list(nodes.loc["a", "cells"]) == [1, 2]


def test_writing_an_edge_again_replaces_its_values(store):
    filled(store)
    store.write_edges(edges_from_records([edge("a", "c", "Split", 0.3)]), batch_size=10)
    edges = store.read_edges().set_index(["parent", "child"])
    assert len(edges) == 2
    assert edges.loc[("a", "c"), "type"] == "Split" and edges.loc[("a", "c"), "iou"] == 0.3


def test_an_edge_without_its_nodes_is_not_written(store):
    filled(store)
    store.write_edges(edges_from_records([edge("a", "missing")]), batch_size=10)
    assert len(store.read_edges()) == 2


def test_stage2_reads_the_nodes_of_each_time_step_in_label_order(store):
    filled(store)
    t0, t1 = T0.strftime("%Y-%m-%d %H:%M"), T1.strftime("%Y-%m-%d %H:%M")
    late = (T1 + timedelta(hours=5)).strftime("%Y-%m-%d %H:%M")
    frames = store.nodes_at([t0, t1, late])
    assert [n["app_id"] for n in frames[t0]] == ["a", "b"] and frames[late] == []
    assert frames[t1] == store.fetch(t1)
    first = frames[t0][0]
    assert first["id"] == 1 and first["time"] == pd.Timestamp(T0, tz="UTC")
    assert (first["cx"], first["cy"]) == (10.0, 1.0) and list(first["cells"]) == [1, 2, 3]


def test_stage3_reads_the_graph_dict(store):
    graph = filled(store).read_graph()
    assert graph["n_nodes"] == 4 and graph["n_edges"] == 2
    assert graph["order"] == ["a", "b", "c", "d"]
    assert graph["parents"]["c"] == [("a", "Unchanged")] and graph["children"]["b"] == ["d"]
    assert graph["time"]["c"] == pd.Timestamp(T1, tz="UTC") and graph["cluster_id"]["d"] == 2


def test_lineage_labels_and_ages_are_written_and_cleared(store):
    filled(store)
    gid, rid, _ = assign_lineage(store.read_graph())
    store.write_lineage(lineage_table(gid, rid, [(a, 60.0 * (a in "cd"), 1.0 * (a in "cd")) for a in gid]),
                        batch_size=3)
    labeled, types, aged = store.summary()
    assert (labeled, aged) == (4, 4) and {t["t"]: t["c"] for t in types} == {"Unchanged": 1, "Varied in Size": 1}
    nodes = store.read_nodes().set_index("node_id")
    assert nodes.loc["c", "lineage"] == nodes.loc["a", "lineage"] and nodes.loc["c", "age_min"] == 60.0

    store.clear_edges()                       # edges gone, lineage labels gone, ages kept
    nodes = store.read_nodes().set_index("node_id")
    assert store.read_edges().empty and nodes["lineage"].isna().all() and nodes["age_min"].notna().all()
    store.clear_lineage()
    assert store.read_nodes()["age_min"].isna().all()


def test_clearing_the_nodes_deletes_the_edges_too(store):
    filled(store).clear_nodes()
    assert store.read_nodes().empty and store.read_edges().empty


def test_clearing_the_nodes_of_a_window_keeps_the_others(store):
    filled(store).clear_nodes(start=T1, end=T1)           # c and d, and the edges into them
    assert sorted(store.read_nodes()["node_id"]) == ["a", "b"] and store.read_edges().empty


def test_clearing_the_edges_of_a_window(store):
    filled(store).clear_edges(start=T0, end=T0)           # no edge has both nodes at T0: all kept
    assert len(store.read_edges()) == 2
    store.clear_edges(start=T0, end=T1)
    assert store.read_edges().empty and len(store.read_nodes()) == 4


def test_clear_window_logs_what_is_outside(store, caplog):
    from gft.graph.store import clear_window
    filled(store)
    with caplog.at_level("INFO", logger="gft.graph.store"):
        clear_window(store, "nodes", T1, T1, "window")
    assert "Keeping 2 nodes outside the window" in caplog.text
    assert sorted(store.read_nodes()["node_id"]) == ["a", "b"]
    with caplog.at_level("INFO", logger="gft.graph.store"):
        clear_window(store, "nodes", T1, T1, "all")
    assert "also 2 outside the window" in caplog.text and store.read_nodes().empty
    with pytest.raises(ValueError, match="clear_scope"):
        clear_window(store, "nodes", T1, T1, "some")


def test_clear_window_without_bounds_clears_everything(store):
    from gft.graph.store import clear_window
    clear_window(store, "nodes", None, None, "all")
    assert store.read_nodes().empty and store.read_edges().empty
    clear_window(store, "edges", None, None, "window")         # nothing left: no error


def test_reading_nodes_and_edges_by_filter(store):
    filled(store)
    gid, rid, _ = assign_lineage(store.read_graph())
    store.write_lineage(lineage_table(gid, rid), batch_size=10)
    t1 = T1.strftime("%Y-%m-%d %H:%M")
    assert sorted(store.read_nodes(start=t1)["node_id"]) == ["c", "d"]
    assert sorted(store.read_nodes(end=T0)["node_id"]) == ["a", "b"]
    assert sorted(store.read_nodes(bbox=(11.0, 13.0, 0.0, 2.0))["node_id"]) == ["b", "d"]
    assert sorted(store.read_nodes(lineage=rid["a"])["node_id"]) == ["a", "c"]
    assert list(store.read_nodes(ids=["d"], columns=["node_id", "lon"]).columns) == ["node_id", "lon"]
    assert store.read_edges(parents=["a"])["child"].tolist() == ["c"]
    assert store.read_edges(children=["d"])["parent"].tolist() == ["b"]
    assert store.read_edges(child_lineage=rid["b"])["child"].tolist() == ["d"]


# ==========================================================
# PARQUET FILES
# ==========================================================

def test_parquet_files_keep_the_graph(tmp_path):
    path = str(tmp_path / "graph")
    store = filled(ParquetSpec(path).open())
    store.close()
    again = ParquetSpec(path).open()
    assert compare_tables(_tables(again), _tables(filled(MemoryStore())))["identical"]


def test_parquet_stage2_reads_only_the_time_steps_it_needs_from_the_file(tmp_path):
    path = str(tmp_path / "graph")
    filled(ParquetSpec(path).open()).close()
    reader = ParquetSpec(path).open()
    frames = reader.nodes_at([T1.strftime("%Y-%m-%d %H:%M")])
    assert not reader._loaded                          # read straight from the file
    assert [n["app_id"] for n in frames[T1.strftime("%Y-%m-%d %H:%M")]] == ["c", "d"]


def _tables(store):
    return store.read_nodes(), store.read_edges()


def test_copying_a_graph_between_stores_keeps_it_identical(tmp_path):
    source = filled(MemoryStore())
    gid, rid, _ = assign_lineage(source.read_graph())
    source.write_lineage(lineage_table(gid, rid, [(a, 1.0, 0.5) for a in gid]), batch_size=10)
    copy_graph(source, ParquetSpec(str(tmp_path / "graph")))
    back = MemoryStore()
    copy_graph(ParquetSpec(str(tmp_path / "graph")), back)
    assert compare_tables(_tables(back), _tables(source))["identical"]
    back.write_lineage(pd.DataFrame({"node_id": ["a"], "age_min": [2.0]}), batch_size=10)
    report = compare_tables(_tables(back), _tables(source))
    assert not report["identical"] and report["nodes"]["differ"] == {"age_min": {"count": 1, "examples": ["a"]}}


# ==========================================================
# THE PIPELINE ON EACH STORE
# ==========================================================

LATS = np.arange(0.0, 6.0, 0.5)              # 12 rows
LONS = np.arange(10.0, 18.0, 0.5)            # 16 columns
COLD, WARM = 100.0, 250.0


def block(rows, cols):
    return [(r, c) for r in rows for c in cols]


# A storm that persists and moves; one that splits in two, which then merge again.
FRAMES_COLD = [
    block(range(1, 4), range(1, 4)) + block(range(6, 9), range(10, 13)),
    block(range(1, 4), range(2, 5)) + block([6], range(9, 12)) + block([8], range(11, 14)),
    block(range(1, 4), range(2, 6)) + block(range(6, 9), range(9, 14)),
    block(range(6, 9), range(9, 14)),
]


@pytest.fixture(scope="module")
def data_file(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "met.nc"
    times = [np.datetime64(T0 + timedelta(hours=k)) for k in range(len(FRAMES_COLD))]
    lwtup = np.full((len(times), LATS.size, LONS.size), WARM)
    for k, cells in enumerate(FRAMES_COLD):
        for r, c in cells:
            lwtup[k, r, c] = COLD
    precip = np.random.default_rng(0).random(lwtup.shape) * 1e-4
    xr.Dataset({"LWTUP": (("time", "lat", "lon"), lwtup), "PRECTOT": (("time", "lat", "lon"), precip)},
               coords={"time": times, "lat": LATS, "lon": LONS}).to_netcdf(path)
    return str(path)


def run_pipeline(store, met_path, n_jobs):
    end = T0 + timedelta(hours=len(FRAMES_COLD) - 1)
    run_object_identification(T0, end, met_path=met_path, const_path=met_path,
                              lwtup_threshold=settings.LWTUP_THRESHOLD, grid_size=0.5, n_jobs=n_jobs,
                              batch_size=3, store=store)
    run_event_association(T0, end, const_path=met_path, grid_size=0.5, step=timedelta(hours=1),
                          iou_thresh=settings.IOU_THRESH, overlap_thresh=settings.OVERLAP_THRESH,
                          size_thresh=settings.SIZE_THRESH, n_jobs=n_jobs, pairs_per_task=None,
                          edge_batch_size=2, store=store)
    run_lineage_assignment(n_jobs=n_jobs, batch_size=3, clear_existing=True, store=store)


def expected_graph(met_path):
    """The graph from the stages' pure functions: storms, edges of consecutive time steps,
    lineages."""
    from gft.area import build_cell_area_weights

    weights, nlat, nlon = build_cell_area_weights(met_path, 0.5)
    start = T0.replace(tzinfo=timezone.utc)            # as run_object_identification passes it
    storms = run_node_generation(start, start + timedelta(hours=3), n_jobs=1, met_path=met_path,
                                 lwtup_threshold=settings.LWTUP_THRESHOLD,
                                 const_area=weights.reshape(nlat, nlon), grid_size=0.5)
    nodes = nodes_from_records(storms)
    frames = []
    for k in range(len(FRAMES_COLD)):
        t = pd.Timestamp(T0 + timedelta(hours=k), tz="UTC")
        rows = nodes[nodes["time"] == t].sort_values("label")
        frames.append([{"id": int(r.label), "app_id": r.node_id, "time": t, "cx": r.lon, "cy": r.lat,
                        "cells": r.cells} for r in rows.itertuples()])
    records = []
    for k in range(len(frames) - 1):
        t0s, t1s = [(T0 + timedelta(hours=k + d)).strftime("%Y-%m-%d %H:%M") for d in (0, 1)]
        records += compute_edges(frames[k], frames[k + 1], t0s, t1s, weights,
                                 iou_thresh=settings.IOU_THRESH, overlap_thresh=settings.OVERLAP_THRESH,
                                 size_thresh=settings.SIZE_THRESH)
    edges = edges_from_records(records)
    gid, rid, _ = assign_lineage(graph_dict(nodes, edges))
    return nodes, edges, gid, rid


@pytest.mark.parametrize("kind,n_jobs", [("memory", 1), ("parquet", 1), ("parquet", 2)])
def test_the_pipeline_builds_the_same_graph_on_every_store(kind, n_jobs, data_file, tmp_path):
    spec = MemoryStore() if kind == "memory" else ParquetSpec(str(tmp_path / "graph"))
    run_pipeline(spec, data_file, n_jobs)
    store = spec.open()
    nodes, edges = store.read_nodes(), store.read_edges()

    exp_nodes, exp_edges, gid, rid = expected_graph(data_file)
    assert sorted(nodes["node_id"]) == sorted(exp_nodes["node_id"])
    key = ["parent", "child"]
    got = edges.sort_values(key).reset_index(drop=True)
    want = exp_edges.sort_values(key).reset_index(drop=True)
    assert compare_tables((nodes.iloc[:0], got), (nodes.iloc[:0], want))["identical"]
    assert set(got["type"]) >= {"Split", "Merged"}             # the made-up data has both
    labels = nodes.set_index("node_id")
    assert labels["branch"].to_dict() == gid and labels["lineage"].to_dict() == rid
    assert labels["age_min"].notna().all()


def test_memory_and_parquet_pipelines_give_identical_graphs(data_file, tmp_path):
    memory = MemoryStore()
    run_pipeline(memory, data_file, 1)
    parquet = ParquetSpec(str(tmp_path / "graph"))
    run_pipeline(parquet, data_file, 2)
    assert compare_tables(_tables(parquet.open()), _tables(memory))["identical"]


# ==========================================================
# THE LINEAGE FIGURE READS ANY STORE
# ==========================================================

def test_the_lineage_figure_reads_its_lineage_from_a_store(data_file):
    store = MemoryStore()
    run_pipeline(store, data_file, 1)
    nodes = store.read_nodes()
    merged = store.read_edges().query("type == 'Merged'")["child"].iloc[0]
    root = nodes.set_index("node_id").loc[merged, "lineage"]

    plotter = LineagePlotterEnhanced(store=store)
    node_map, edge_list = plotter.fetch_lineage_data(root)
    members = nodes[nodes["lineage"] == root].sort_values(["time", "branch"])
    assert list(node_map)[:len(members)] == members["node_id"].tolist()
    assert all(v["Root_ID"] == root or k not in set(members["node_id"]) for k, v in node_map.items())
    assert {(p, c) for p, c, _ in edge_list} <= set(zip(store.read_edges()["parent"], store.read_edges()["child"]))
    times = [node_map[p]["Time"] for p, _, _ in edge_list]
    assert times == sorted(times)

    full = plotter.compute_global_ids(members["node_id"].tolist())
    assert full == members.set_index("node_id")["branch"].to_dict()    # short names: the stored ones
    names = plotter.full_names(root)
    assert names["full_name"].tolist() == names["Global_ID"].tolist()
    plotter.close()


def test_stage3_input_refuses_nodes_without_a_time():
    nodes = nodes_from_records(NODES)
    nodes.loc[1, "time"] = pd.NaT
    with pytest.raises(ValueError, match="no valid time"):
        graph_dict(nodes, edges_from_records(EDGES))


def test_a_node_id_belongs_to_one_node_only(store):
    store.prepare(1)                                        # Neo4j: creates the uniqueness constraint
    filled(store)
    twin = node("a", T1, 3, [30])                           # node_id "a" again, as another node
    with pytest.raises(Exception):                          # ValueError; Neo4j: ConstraintError
        store.write_nodes(nodes_from_records([twin]), batch_size=1)
    assert sorted(store.read_nodes()["node_id"]) == ["a", "b", "c", "d"]
