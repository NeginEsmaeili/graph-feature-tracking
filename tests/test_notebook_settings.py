"""The notebooks that rebuild the graph outside the production notebook must use the
production settings. Reads the settings from the notebooks themselves (no stage is run,
no database is touched): the production notebook's Configuration and Stage 1-3 cells
are run with run_stage1/2/3 replaced by recorders.
"""
import json
from pathlib import Path

import pytest

import src.stage1
import src.stage2
import src.stage3

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
CONNECTION = {"neo4j_uri", "neo4j_user", "neo4j_password", "database"}


def code_cells(name):
    path = SCRIPTS / name
    return path, ["".join(c["source"]) for c in json.load(open(path))["cells"] if c["cell_type"] == "code"]


def run_cells(path, cells, ns):
    for src in cells:
        exec(compile(src, str(path), "exec"), ns)


@pytest.fixture
def fake_environment(monkeypatch):
    for var, value in {"NEO4J_PASSWORD": "x", "NEO4J_DB": "scratch", "NEO4J_EXPERIMENTS_DB": "reference",
                       "GFT_MET_LOCAL": "met.nc4", "GFT_EXPERIMENTS_MET_LOCAL": "met.nc4",
                       "GFT_CONST_LOCAL": "const.nc4", "GFT_NEO4J_DESKTOP_DATA_DIR": "data",
                       "GFT_FIGURES_DIR": "figures"}.items():
        monkeypatch.setenv(var, value)


@pytest.fixture
def production(fake_environment, monkeypatch):
    """Settings the production notebook passes to run_stage1/2/3."""
    calls = {}
    for module, name in ((src.stage1, "run_stage1"), (src.stage2, "run_stage2"), (src.stage3, "run_stage3")):
        def record(*args, _name=name, **kwargs):
            calls[_name] = (args, kwargs)
        monkeypatch.setattr(module, name, record)
    path, cells = code_cells("GFT Stable pipeline Final.ipynb")
    ns = {"__name__": "__main__"}
    run_cells(path, [c for c in cells if "import run_stage" in c or c.lstrip().startswith("# ===============================\n# CONFIGURATION")], ns)
    assert set(calls) == {"run_stage1", "run_stage2", "run_stage3"}
    stage_settings = {k: {p: v for p, v in kw.items() if p not in CONNECTION} for k, (_, kw) in calls.items()}
    return ns["START_TIME"], ns["END_TIME"], stage_settings


def test_reference_check_uses_the_production_settings(production):
    start, end, stages = production
    path, cells = code_cells("GFT Reference Check.ipynb")
    ns = {"__name__": "__main__"}
    run_cells(path, cells[:1], ns)                     # Settings cell only
    assert (ns["START_TIME"], ns["END_TIME"]) == (start, end)
    assert ns["STAGE1_SETTINGS"] == stages["run_stage1"]
    assert ns["STAGE2_SETTINGS"] == stages["run_stage2"]
    assert ns["STAGE3_SETTINGS"] == stages["run_stage3"]


def test_storage_nodes_database_uses_the_production_stage1_settings(production):
    start, end, stages = production
    path, cells = code_cells("GFT Experiment 1 and 2.ipynb")
    ns = {"__name__": "__main__"}
    run_cells(path, cells[:1], ns)                     # Settings cell only
    assert (ns["START_TIME"], ns["END_TIME"]) == (start, end)
    assert {**ns["STAGE1_SETTINGS"], "n_jobs": ns["STAGE1_N_JOBS"]} == stages["run_stage1"]
