# GFT — Graph Framework for Feature Tracking

Code for the paper *An Adaptable Graph Framework for Feature Identification and Tracking: Applications to Storm Cluster Evolution*.

GFT represents evolving geophysical features as a property graph in Neo4j: **nodes** are feature instances at one time step, **edges** are temporal associations between consecutive time steps, and **lineages** group the nodes that trace one feature through its life, including splits and merges. The graph is built in three independent stages and then reused, without reprocessing the gridded data, for analyses such as a sampling OSSE.

The framework is demonstrated on convective storm clusters in a three-month GEOS-5 Nature Run (G5NR) subset. The storm definition, the association thresholds, the lineage rules and the satellite orbits in the OSSE are **one example instantiation of the framework**, not proposed or optimal algorithms. Runtimes are specific to this Neo4j implementation and the hardware listed below.

## The pipeline

| Stage | Does | Writes to Neo4j | Code |
|---|---|---|---|
| 1 — Object identification | finds cold-cloud storm objects at every time step: cells with LWTUP < σ·(220 K)⁴, grouped by 8-neighbour connectivity (including across the ±180° antimeridian) | `ClusterRaw` nodes with time, cells, centroid, bounding box, area, precipitation | `src/stage1.py` |
| 2 — Event association | links storms at consecutive time steps by area-weighted IoU (> 0.50: persistence) and directional overlap (> 0.07 into or from several storms: split / merge / split+merge) | `EVOLVES_TO` edges with type, IoU, overlap, relative area change, velocity | `src/stage2.py` |
| 3 — Lineage assignment | assigns `Root_ID` (lineage) and `Global_ID` (branch) in time order, then each storm's absolute and relative age in its lineage | lineage IDs and ages on the nodes | `src/stage3.py` |

Stages 1 and 2 are independent across time steps and run in parallel; the lineage IDs of Stage 3 are assigned in time order, and its age step runs in parallel across lineages.

## Repository layout

```
scripts/                          notebooks: settings + calls, run these
  GFT Stable pipeline Final.ipynb   build the graph (Stages 1-3)
  GFT Lineage Figure.ipynb          draw one lineage (Figure 2)
  GFT Reference Check.ipynb         rebuild the graph and compare it with a reference graph
  GFT Experiment 1 and 2.ipynb      graph summary, storage footprint, query runtime
  GFT Experiment 3.ipynb            parallel runtime scaling
  OSSE.ipynb                        sampling OSSE over the Southwest U.S.
src/                              all functions and the shared settings (the notebooks import them)
  settings.py                       shared settings: time window, thresholds, workers
  logs.py                           progress messages (Python logging)
  stage1.py  stage2.py  stage3.py   the three pipeline stages
  neo4j_client.py                   every Neo4j query
  area.py  geo_utils.py             grid-cell areas, great-circle distance and velocity
  plotting.py                       lineage figure
  storage.py  query_runtime.py      Experiments 1 and 2
  benchmark.py                      Experiment 3
  osse.py                           sampling OSSE
  reference_check.py                rebuild-and-compare check
tests/                            unit tests (pytest)
.env.example                      template for your local settings (.env)
pyproject.toml                    package and dependencies
```

## Requirements

- **Python 3.10** (tested with 3.10.17).
- **Neo4j**, tested with Neo4j Desktop 2026.03.1 (Enterprise edition, which allows several databases). Several databases are needed for the Reference Check and for Experiment 1's comparison databases; the pipeline itself needs only one.
- **Input data**: about 1 GB (see *Data*).
- Paper timings were measured on a MacBook Pro, Apple M3 Pro (11 cores: 5 performance, 6 efficiency), 36 GB memory.

## Installation

```bash
git clone https://github.com/NeginEsmaeili/graph-feature-tracking.git
cd graph-feature-tracking
conda create -n gft python=3.10      # or any Python 3.10 environment
conda activate gft
pip install -e ".[dev,osse]"
```

- `dev` adds pytest. `osse` adds TAT-C 3.5.1 (from PyPI), the version the OSSE results are made with; TAT-C 3.5 or later computes each swath footprint on the WGS-84 ellipsoid. Leave out `osse` if you do not run the OSSE.

Versions used for the paper: numpy 1.26.4, pandas 2.2.3, xarray 2025.4.0, scipy 1.15.2, joblib 1.5.0 (loky backend), neo4j driver 5.28.1, geopandas 1.1.3, shapely 2.0.7, networkx 3.4.2, matplotlib 3.10.3.

## Data

Two NetCDF files derived from the GEOS-5 Nature Run (G5NR), on a 0.5° latitude–longitude grid (latitudes −66.5° to 66.5°, longitudes −180° to 179.5°), hourly from 2005-07-18 20:30 to 2005-10-01 00:30 UTC (1,781 time steps):

| File | Contents | Size |
|---|---|---|
| `g5nr_0.5deg_met3_global_66.5_20050718-20051001_3months.nc4` | LWTUP (top-of-atmosphere upwelling longwave radiation) and PRECTOT (total precipitation) | 975 MB |
| `g5nr_0.5deg_const_area_GLOBAL_66.5.nc4` | the grid (latitudes and longitudes); cell areas are computed from the latitude in `src/area.py` | small |


Put the files anywhere and give their absolute paths in `.env`.

## Configuration

The settings the paper reports (the time window, the Stage 1 and Stage 2 thresholds, and the pipeline's workers and batch sizes) are in `src/settings.py`, which every notebook reads: change a value there once. Settings only one notebook uses (Experiment 3's worker counts and repeats, the queries of Experiment 2, the OSSE region and orbit) are in that notebook's Settings cell. The pipeline's progress messages use Python logging: `LOG_LEVEL` in `src/settings.py` is `"INFO"` (the usual progress and summaries); `"DEBUG"` adds one line per worker task, `"WARNING"` shows only warnings.

Your personal settings go in `.env`: copy `.env.example` to `.env` and fill in your values. `.env` is ignored by Git, so passwords and paths never get committed. **Use absolute paths**: the notebooks run from `scripts/`, so a relative path would be looked up there.

| Variable | Meaning |
|---|---|
| `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD` | Neo4j connection |
| `NEO4J_DB` | database the pipeline builds the graph into. The Reference Check and Experiment 3's whole-stage test **rewrite** it, so make it a scratch database once you have a reference graph |
| `NEO4J_EXPERIMENTS_DB` | the reference graph: the full three-month graph that Experiments 1–3 and the OSSE read |
| `GFT_MET_LOCAL` | data file for the pipeline notebook |
| `GFT_EXPERIMENTS_MET_LOCAL` | the three-month data file for the experiments and the Reference Check |
| `GFT_CONST_LOCAL` | grid / constants file |
| `GFT_NEO4J_DESKTOP_DATA_DIR` | Neo4j's data folder; Experiment 1 reads database sizes on disk from it |
| `GFT_FIGURES_DIR` | where the lineage figure is saved |
| `GFT_OSSE_OUTPUT_DIR` | optional; OSSE tables and figures (default: `outputs/osse/` in the repository) |

## How to run

Open the notebooks in `scripts/` with the environment above as kernel and run them in this order. Restart the kernel after changing anything in `src/`.

| # | Notebook | Reads | Writes | Time* | Gives (paper) |
|---|---|---|---|---|---|
| 1 | `GFT Stable pipeline Final.ipynb`: Configuration, Stage 1, Stage 2, Stage 3 | data files | the graph in `NEO4J_DB` | ~1 min (25 + 11 + 26 s) | the graph |
| — | Set `NEO4J_EXPERIMENTS_DB` to the database built in step 1 (and `NEO4J_DB` to a scratch database) | | | | |
| 2 | `GFT Lineage Figure.ipynb` | reference graph | lineage figure in `GFT_FIGURES_DIR` | seconds | Figure 2 |
| 3 | `GFT Reference Check.ipynb` (optional) | data files, reference graph | rebuilds `NEO4J_DB` | ~2 min | IDENTICAL / differences |
| 4 | `GFT Experiment 1 and 2.ipynb` | reference graph, data file, Neo4j data folder | two comparison databases (created once) | a few minutes | whole-graph numbers (Section 4.6), Table 2, Table 3 |
| 5 | `GFT Experiment 3.ipynb` | reference graph, data file | the whole-stage test rewrites `NEO4J_DB` | ~1–1.5 h with 7 repeats (Figures 5 and 6 ~15 min each, whole-stage test ~35 min) | Figures 5, 6, 7 |
| 6 | `OSSE.ipynb`: Step 1, Figure 3, Step 2, Figure 4 | reference graph | tables and figures in `outputs/osse/` | Step 2 ~1.7 h on 8 workers (TAT-C 3.5.1, ~42 s per design), the rest seconds | Section 4.7 numbers, Figure 3, Figure 4 and Section 4.8 |

\* On the hardware above.

Notes:
- **Database safety.** Every notebook only reads `NEO4J_EXPERIMENTS_DB`, except that Experiment 3 creates its lookup indexes if they are missing (indexes change speed, never results). The Reference Check and Experiment 3's whole-stage test refuse to rewrite the reference database.
- **Experiment 1** compares the full graph with an empty database and a nodes-only database (Stage 1 only) to split the size on disk into node and edge storage; its comparison-databases cell creates those two once. Each stage's lookup index counts with the stage that creates it.
- **OSSE.** Step 1 exports the Southwest storms and prints the subset numbers the paper reports; Step 2 runs all 1,152 satellite designs (144 LTANs × 8 true anomalies). The observability ranges in the text are the minimum and maximum over LTANs of `node_fraction_mean` and `lineage_fraction_mean` in `stats_by_ltan_true_anomaly.csv`. All settings (region, orbit, swath, sampling) are in the notebook's Settings cell.
- **Outputs.** The OSSE writes about 1 MB of tables and figures to `outputs/`, which is ignored by Git; `SAVE_DETAILED_TABLES = True` adds four per-design tables (about 10 MB). The other notebooks show their tables and figures in the notebook; the lineage figure is also saved to `GFT_FIGURES_DIR`.
- **Long `Global_ID` names (Stage 3).** A merge joins the parents' `Global_ID`s, so a name doubles each time branches of a lineage split and merge again; on long or busy datasets it would grow too long to store (one week of full-resolution G5NR: ~80 million characters for one storm). Stage 3 therefore saves a name longer than 1,000 characters (`GLOBAL_ID_MAX_LENGTH` in `src/stage3.py`) as its first 30 characters + `...[n]`, where `n` keeps different long names apart. Shorter names and all `Root_ID`s are unchanged (in the paper's graph, 359 of 257,574 storms have a shortened name). The full names can always be rebuilt from the graph: `LineagePlotterEnhanced.full_names(root_id)` lists them for one lineage. The lineage figure draws names longer than 20 characters shortened (start…end) and prints their full names in a table below it (also saved as `<figure name>_full_names.csv`); for a lineage with only short names, like root 11, nothing extra is printed.

## Testing

```bash
pytest
```

92 unit tests, about 2 seconds, no Neo4j, data files or network needed (the OSSE tests are skipped if TAT-C is not installed). They use small made-up inputs whose correct answers follow from the rules above, for example: two cold cells touching only at a corner form one storm; an overlap of exactly 0.07 creates no edge; a copy of Figure 2's split / merge / split+merge pattern gets the expected lineage labels. `tests/test_notebook_settings.py` also checks that every notebook takes its window, thresholds and workers from `src/settings.py`.

Parts that need Neo4j or the data (database queries, whole stage runs) are checked by `GFT Reference Check.ipynb`, which rebuilds the whole graph and compares every node, edge and property with the reference graph.

## Paper ↔ code

Figure, table and section numbers refer to the current manuscript.

| Paper | Notebook | Function(s) |
|---|---|---|
| Figure 2 (example lineage) | Lineage Figure | `plotting.LineagePlotterEnhanced.plot_lineage` |
| Section 4.6 (whole-graph numbers) | Experiment 1 and 2, Graph summary | `storage.graph_summary` |
| Section 4.7 (Southwest subset) and Figure 3 | OSSE, Step 1 and Figure 3 | `osse.export_truth_storms`, `osse.plot_temporal_lineage_age_density_shifted_linear` |
| Section 4.8 and Figure 4 (observability by LTAN) | OSSE, Step 2 and Figure 4 | `osse.run_sampling_sweep`, `osse.plot_node_observability_by_ltan` |
| Table 2 (storage footprint) | Experiment 1 and 2, Experiment 1 | `storage.run_storage_experiment` |
| Section 5.2 (construction time) | pipeline (each stage prints its time); Experiment 3, whole-stage test | `stage1.run_object_identification`, `stage2.run_event_association`, `stage3.run_lineage_assignment` |
| Table 3 (query runtime) | Experiment 1 and 2, Experiment 2 | `query_runtime.run_query_runtime_experiment` |
| Figures 5, 6, 7 (parallel scaling) | Experiment 3 | `benchmark.run_stage{1,2,3}_parallelization_experiment` |

## Citation

**TODO:** citation once published.

## License

**TODO:** license.
