"""Every notebook runs the pipeline and the experiments with the shared settings in
src/gft/settings.py (time window, thresholds, the pipeline's workers and batch sizes), so a value
changed there reaches every notebook, and the notebooks that rebuild the graph use exactly the
production settings. Reads the notebooks themselves (no stage is run, no database or data file
is touched): their cells are run with the stage and experiment functions replaced by recorders.
"""
import json
from datetime import timezone
from pathlib import Path

import pytest

import gft.benchmark
import gft.stage1
import gft.stage2
import gft.stage3
from gft import settings

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
CONNECTION = {"neo4j_uri", "neo4j_user", "neo4j_password", "database", "store"}

# What the production notebook must take from gft/settings.py, per stage.
SHARED = {
    "run_object_identification": dict(lwtup_threshold=settings.LWTUP_THRESHOLD, grid_size=settings.GRID_SIZE,
                       n_jobs=settings.STAGE1_N_JOBS, batch_size=settings.STAGE1_BATCH_SIZE),
    "run_event_association": dict(grid_size=settings.GRID_SIZE, step=settings.STEP, iou_thresh=settings.IOU_THRESH,
                       overlap_thresh=settings.OVERLAP_THRESH, size_thresh=settings.SIZE_THRESH,
                       n_jobs=settings.STAGE2_N_JOBS, pairs_per_task=settings.STAGE2_PAIRS_PER_TASK,
                       edge_batch_size=settings.STAGE2_EDGE_BATCH_SIZE),
    "run_lineage_assignment": dict(n_jobs=settings.STAGE3_N_JOBS, batch_size=settings.STAGE3_BATCH_SIZE),
}


class Recorded(Exception):
    """Raised by a recorder after it has saved the call, so the rest of that cell is skipped."""


def code_cells(name):
    path = SCRIPTS / name
    return path, ["".join(c["source"]) for c in json.load(open(path))["cells"] if c["cell_type"] == "code"]


def run_cells(path, cells, ns):
    for src in cells:
        try:
            exec(compile(src, str(path), "exec"), ns)
        except Recorded:
            pass


def recorders(monkeypatch, targets):
    """Replaces each (module, function name) by a recorder; returns {name: (args, kwargs)}."""
    calls = {}
    for module, name in targets:
        def record(*args, _name=name, **kwargs):
            calls[_name] = (args, kwargs)
            raise Recorded
        monkeypatch.setattr(module, name, record)
    return calls


@pytest.fixture
def fake_environment(monkeypatch, tmp_path):
    for var, value in {"NEO4J_PASSWORD": "x", "NEO4J_DB": "scratch", "NEO4J_EXPERIMENTS_DB": "reference",
                       "GFT_MET_LOCAL": "met.nc4", "GFT_EXPERIMENTS_MET_LOCAL": "met.nc4",
                       "GFT_CONST_LOCAL": "const.nc4", "GFT_NEO4J_DESKTOP_DATA_DIR": "data",
                       "GFT_FIGURES_DIR": "figures", "GFT_OSSE_OUTPUT_DIR": str(tmp_path)}.items():
        monkeypatch.setenv(var, value)


@pytest.fixture
def production(fake_environment, monkeypatch):
    """Settings the production notebook passes to the three stage functions."""
    calls = recorders(monkeypatch, [(gft.stage1, "run_object_identification"), (gft.stage2, "run_event_association"),
                                    (gft.stage3, "run_lineage_assignment")])
    path, cells = code_cells("GFT Stable pipeline Final.ipynb")
    ns = {"__name__": "__main__"}
    stage_cells = [c for c in cells if any(f"import {name}" in c for name in SHARED)
                   or c.lstrip().startswith("# ===============================\n# CONFIGURATION")]
    run_cells(path, stage_cells, ns)
    assert set(calls) == {"run_object_identification", "run_event_association", "run_lineage_assignment"}
    stage_settings = {k: {p: v for p, v in kw.items() if p not in CONNECTION} for k, (_, kw) in calls.items()}
    return ns["START_TIME"], ns["END_TIME"], stage_settings


def test_production_notebook_uses_the_shared_settings(production):
    start, end, stages = production
    assert (start, end) == (settings.START_TIME, settings.END_TIME)
    for stage, expected in SHARED.items():
        assert {k: stages[stage][k] for k in expected} == expected


def test_reference_check_uses_the_production_settings(production):
    start, end, stages = production
    path, cells = code_cells("GFT Reference Check.ipynb")
    ns = {"__name__": "__main__"}
    run_cells(path, cells[:1], ns)                     # Settings cell only
    assert (ns["START_TIME"], ns["END_TIME"]) == (start, end)
    assert ns["STAGE1_SETTINGS"] == stages["run_object_identification"]
    assert ns["STAGE2_SETTINGS"] == stages["run_event_association"]
    assert ns["STAGE3_SETTINGS"] == stages["run_lineage_assignment"]


def test_storage_nodes_database_uses_the_production_stage1_settings(production):
    start, end, stages = production
    path, cells = code_cells("GFT Experiment 1 and 2.ipynb")
    ns = {"__name__": "__main__"}
    run_cells(path, cells[:1], ns)                     # Settings cell only
    assert (ns["START_TIME"], ns["END_TIME"]) == (start, end)
    assert {**ns["STAGE1_SETTINGS"], "n_jobs": ns["STAGE1_N_JOBS"]} == stages["run_object_identification"]


def test_experiment_3_uses_the_shared_settings(production, monkeypatch):
    _, _, stages = production
    names = ["run_stage1_parallelization_experiment", "run_stage2_parallelization_experiment",
             "run_whole_stage_scaling_experiment"]
    calls = recorders(monkeypatch, [(gft.benchmark, n) for n in names])
    path, cells = code_cells("GFT Experiment 3.ipynb")
    run_cells(path, [c for c in cells if any(n + "(" in c for n in names)], {"__name__": "__main__"})
    assert set(calls) == set(names)

    stage1 = calls["run_stage1_parallelization_experiment"][1]          # Figure 5
    assert (stage1["lwtup_threshold"], stage1["grid_size"]) == (settings.LWTUP_THRESHOLD, settings.GRID_SIZE)
    assert stage1["workloads"]["full_window"] == {"start": settings.START_TIME.replace(tzinfo=timezone.utc),
                                                  "end": settings.END_TIME.replace(tzinfo=timezone.utc)}
    stage2 = calls["run_stage2_parallelization_experiment"][1]          # Figure 6
    rules = ("grid_size", "step", "iou_thresh", "overlap_thresh", "size_thresh")
    assert {k: stage2[k] for k in rules} == {k: SHARED["run_event_association"][k] for k in rules}
    assert stage2["workloads"]["full_window"] == {"start": settings.START_TIME, "end": settings.END_TIME}

    window, whole = calls["run_whole_stage_scaling_experiment"]          # whole-stage test
    assert window == (settings.START_TIME, settings.END_TIME)
    for key, stage in (("stage1_settings", "run_object_identification"), ("stage2_settings", "run_event_association"),
                       ("stage3_settings", "run_lineage_assignment")):
        assert whole[key] == {k: v for k, v in stages[stage].items() if k != "n_jobs"}   # it varies the workers


def test_osse_uses_the_shared_time_window(fake_environment):
    path, cells = code_cells("OSSE.ipynb")
    ns = {"__name__": "__main__"}
    run_cells(path, cells[:1], ns)                     # Settings cell only (no TAT-C needed)
    fmt = "%Y-%m-%d %H:%M"
    assert (ns["START_TIME"], ns["END_TIME"]) == (settings.START_TIME.strftime(fmt), settings.END_TIME.strftime(fmt))


def test_show_lists_every_shared_setting(capsys):
    settings.show()
    out = capsys.readouterr().out
    names = [n for n in vars(settings) if n.isupper()]
    assert len(names) >= 10 and all(f"{n} " in out for n in names)
