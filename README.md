# GFT — Graph Framework for Feature Tracking

Code for the paper *An Adaptable Graph Framework for Feature Identification and Tracking: Applications to Storm Cluster Evolution*.

GFT represents evolving geophysical features as a property graph in Neo4j: **nodes** are feature instances at one time step, **edges** are temporal associations between consecutive time steps, and **lineages** group the nodes that trace one feature through its life, including splits and merges. The graph is built in three independent stages and then reused, without reprocessing the gridded data, for analyses such as a sampling OSSE.

The framework is demonstrated on convective storm clusters in a three-month GEOS-5 Nature Run (G5NR) subset. The storm definition, the association thresholds, the lineage rules and the satellite orbits in the OSSE are **one example instantiation of the framework**, not proposed or optimal algorithms. Runtimes are specific to this Neo4j implementation and the hardware listed below.

## Graph stores

The stages, the lineage figure and the OSSE read and write the graph through one interface (`gft.graph.GraphStore`), so the graph can be kept in any of three stores:

| Store | Keeps the graph | Needs |
|---|---|---|
| `Neo4jStore` (`Neo4jSpec`) | as a Neo4j property graph: `ClusterRaw` nodes, `EVOLVES_TO` edges (the paper's setup) | a Neo4j server, the `neo4j` extra |
| `ParquetStore` (`ParquetSpec`) | as two Parquet files in one folder: `nodes.parquet` (one row per storm, with its cells) and `edges.parquet` | the `parquet` extra |
| `MemoryStore` | as two pandas tables in the Python session | nothing |

All three follow Neo4j's rules for writing, so the same code builds the same graph in each (`tests/test_graph_store.py` checks this). In the tables the columns have TAT-C-style names (`node_id`, `time`, `label`, `lon`, `lat`, `area_m2`, `lineage`, `branch`, …; `parent`, `child`, `type`, `iou`, …). In Neo4j the properties keep the paper's names (`app_id`, `Time`, `Cluster_ID`, `centroid_x`, `Root_ID`, `Global_ID`, …): `gft.graph.schema` maps one to the other. `gft.graph.copy_graph` copies a whole graph between stores, and `gft.reference_check.compare_stores` compares two. `GFT_GRAPH_STORE` in `.env` picks the store of the pipeline, Lineage Figure and OSSE notebooks. Experiments 1–3 measure Neo4j itself, so they always use it.

```python
from gft.graph import MemoryStore, ParquetSpec
from gft.stage1 import run_object_identification
run_object_identification(start, end, store=ParquetSpec("graph"), met_path=..., const_path=..., ...)
```

## The pipeline

| Stage | Does | Writes to Neo4j | Code |
|---|---|---|---|
| 1 — Object identification | finds cold-cloud storm objects at every time step: cells with LWTUP < σ·(220 K)⁴, grouped by 8-neighbour connectivity (including across the ±180° antimeridian on a grid around the globe), each cell weighted by its exact spherical area | `ClusterRaw` nodes with time, cells, area-weighted centroid, bounding box (of the cells' edges), area, precipitation (area-weighted mean, maximum, and the total: sum of precipitation × area) | `src/gft/stage1.py` |
| 2 — Event association | links storms at consecutive time steps by area-weighted IoU (> 0.50: persistence) and directional overlap (> 0.07 into or from several storms: split / merge / split+merge) | `EVOLVES_TO` edges with type, IoU, overlap, relative area change, velocity | `src/gft/stage2.py` |
| 3 — Lineage assignment | assigns `Root_ID` (lineage) and `Global_ID` (branch) in time order, then each storm's absolute and relative age in its lineage | lineage IDs and ages on the nodes | `src/gft/stage3.py` |

Stages 1 and 2 are independent across time steps and run in parallel; the lineage IDs of Stage 3 are assigned in time order, and its age step runs in parallel across lineages.

A few rules hold in every stage:
- **Thresholds are strict and exact ties fail.** On a grid, IoU and overlap often take exact values (one cell against two of the same area: IoU 1/2). A value must exceed its threshold by more than 1e-9 (`stage2.TIE_TOLERANCE`), so rounding in the last bit cannot decide an edge, and the graph is the same on every machine.
- **Split letters don't depend on rounding either.** Stage 3 orders a split's children by distance from the parent, nearest first (A, B, …); distances within 1 mm (`stage3.DISTANCE_TIE_KM`) are tied, and the westernmost, then southernmost, comes first. Children mirrored about their parent are tied exactly, but the last bit of their distances could make either one nearer. The same rule picks the split parent whose name a split+merge child continues. TAT-C's `tatc.preprocess.lineages` uses the same rule, and names every storm of the graph the same.
- **Stage 2 links the time steps that have storms,** consecutive ones exactly `STEP` apart; it warns about any pair further apart (missing data) and does not link across it.
- **Rebuilding a window.** Stages 1 and 2 replace their old output in the whole graph (`clear_scope="all"`, the default, with a warning if that deletes nodes or edges outside the window) or only within the window (`clear_scope="window"`). Stage 3 always labels the whole graph.
- **`app_id` is unique:** Neo4j has a uniqueness constraint on it, and every store refuses a second node with the same `app_id`.

## Repository layout

```
scripts/                          notebooks: settings + calls, run these
  GFT Data Download.ipynb           make the input data file from NASA's files (once)
  GFT Stable pipeline Final.ipynb   build the graph (Stages 1-3)
  GFT Lineage Figure.ipynb          draw one lineage (Figure 2)
  GFT Reference Check.ipynb         rebuild the graph and compare it with a reference graph
  GFT Experiment 1 and 2.ipynb      graph summary, storage footprint, query runtime
  GFT Experiment 3.ipynb            parallel runtime scaling
  OSSE.ipynb                        sampling OSSE over the Southwest U.S.
src/gft/                          the gft package: all functions and the shared settings (the notebooks import them)
  settings.py                       shared settings: time window, thresholds, workers
  g5nr_data.py                      download and combine the G5NR input data
  logs.py                           progress messages (Python logging)
  stage1.py  stage2.py  stage3.py   the three pipeline stages
  graph/                            the graph independent of where it is kept (see Graph stores)
    schema.py                         node and edge tables, and their Neo4j property names
    store.py                          MemoryStore, ParquetStore, Neo4jStore
    convert.py                        Stage 3's graph dict, networkx, copying and comparing graphs
  neo4j_client.py                   the Neo4j queries (of Neo4jStore and Experiments 1 and 2)
  area.py  geo_utils.py             grid-cell areas, great-circle distance and velocity
  plotting.py                       lineage figure
  storage.py  query_runtime.py      Experiments 1 and 2
  benchmark.py                      Experiment 3
  osse.py                           sampling OSSE
  reference_check.py                rebuild-and-compare check
tests/                            unit tests (pytest)
data/                             the input data file (ignored by Git; see Data)
.env.example                      template for your local settings (.env)
pyproject.toml                    package and dependencies
```

## Requirements

- **Python 3.10** (tested with 3.10.17).
- **Neo4j**, tested with Neo4j Desktop 2026.03.1 (Enterprise edition, which allows several databases). Several databases are needed for the Reference Check and for Experiment 1's comparison databases; the pipeline itself needs only one.
- **Input data**: one file of about 1 GB, made from NASA's public files (see *Data*).
- Paper timings were measured on a MacBook Pro, Apple M3 Pro (11 cores: 5 performance, 6 efficiency), 36 GB memory.

## Installation

```bash
git clone https://github.com/NeginEsmaeili/graph-feature-tracking.git
cd graph-feature-tracking
conda create -n gft python=3.10      # or any Python 3.10 environment
conda activate gft
pip install -e ".[all]"
```

- The package is `gft` (`from gft.stage1 import ...`). It installs TAT-C 3.9.2 (from PyPI), the version the results are made with.
- Extras: `neo4j` (the Neo4j driver, for the graph in Neo4j: the paper's notebooks and Experiments 1–3), `parquet` (pyarrow, for the graph in GeoParquet files), `download` (dask, for the Data Download notebook), `dev` (pytest, and the drivers the tests use); `all` installs them all.

Versions used for the paper: numpy 1.26.4, pandas 2.2.3, xarray 2025.4.0, scipy 1.15.2, joblib 1.5.0 (loky backend), neo4j driver 5.28.1, geopandas 1.1.3, shapely 2.0.7, networkx 3.4.2, matplotlib 3.10.3, netCDF4 1.7.2; the data download was checked with dask 2026.1.2.

## Data

The input is one NetCDF file made from NASA GMAO's public GEOS-5 Nature Run (G5NR): the 0.5° latitude–longitude, 1-hourly, time-averaged single-level product `tavg01hr_2d_met3_Cx` (https://g5nr.nccs.nasa.gov/data/DATA/0.5000_deg/tavg/tavg01hr_2d_met3_Cx), from 2005-07-18 20:30 to 2005-10-01 00:30 UTC (1,781 hourly time steps, stamped hh:30). It keeps two variables, LWTUP (top-of-atmosphere upwelling longwave radiation, W m⁻²) and PRECTOT (total precipitation, kg m⁻² s⁻¹), and the latitudes −66.5° to 66.5° (longitudes −180° to 179.5°):

| File | Contents | Size |
|---|---|---|
| `g5nr_0.5deg_met3_global_66.5_20050718-20051001_3months.nc4` | LWTUP and PRECTOT, 1,781 × 267 × 720 | 975 MB |

To make it, run `scripts/GFT Data Download.ipynb`. Step 1 downloads NASA's 1,781 hourly files into `data/g5nr_hourly/`. A NASA file is about 74 MB (71 variables on the whole globe), so each one is cut right after it arrives to the part above (about 0.6 MB; about 1.1 GB for all hours) and the original is deleted. At the speed we saw (about 3 minutes per file, 4 files at a time) the download takes about a day; files already there are skipped, so it can be stopped and resumed. Step 2 combines the hours into the file above in `data/` (ignored by Git), where the paths in `.env.example` point; the hourly files can be deleted afterwards. Checked against the file used for the paper: the first two hours and the last hour are identical (values, grid and time stamps). The G5NR data are not redistributed here; cite them as NASA GMAO asks.

The cell areas are computed from the grid's latitudes (`src/gft/area.py`). `GFT_CONST_LOCAL` only supplies that grid, so the combined file itself can be used for it: its grid gives the same cell areas as the constants file used for the paper (`g5nr_0.5deg_const_area_GLOBAL_66.5.nc4`).

## Configuration

The settings the paper reports (the time window, the Stage 1 and Stage 2 thresholds, and the pipeline's workers and batch sizes) are in `src/gft/settings.py`, which every notebook reads: change a value there once. Settings only one notebook uses (Experiment 3's worker counts and repeats, the queries of Experiment 2, the OSSE region and orbit) are in that notebook's Settings cell. The pipeline's progress messages use Python logging: `LOG_LEVEL` in `src/gft/settings.py` is `"INFO"` (the usual progress and summaries); `"DEBUG"` adds one line per worker task, `"WARNING"` shows only warnings.

Your personal settings go in `.env`: copy `.env.example` to `.env` and fill in your values. `.env` is ignored by Git, so passwords and paths never get committed. Paths can be absolute, or relative to `scripts/` (the notebooks run from there), like the defaults in `.env.example` (`../data/…`, `../outputs/…`).

| Variable | Meaning |
|---|---|
| `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD` | Neo4j connection |
| `NEO4J_DB` | database the pipeline builds the graph into. The Reference Check and Experiment 3's whole-stage test **rewrite** it, so make it a scratch database once you have a reference graph |
| `NEO4J_EXPERIMENTS_DB` | the reference graph: the full three-month graph that Experiments 1–3 and the OSSE read |
| `GFT_MET_LOCAL` | data file for the pipeline notebook |
| `GFT_EXPERIMENTS_MET_LOCAL` | the three-month data file for the experiments and the Reference Check |
| `GFT_CONST_LOCAL` | grid for the cell areas (latitudes and longitudes), also used by the OSSE to draw the storms' polygons from their cells; the data file itself works |
| `GFT_NEO4J_DESKTOP_DATA_DIR` | Neo4j's data folder; Experiment 1 reads database sizes on disk from it |
| `GFT_FIGURES_DIR` | where the paper's figures are saved: Figure 2 (Lineage Figure notebook), a copy of the OSSE's Figures 3–4 in its `osse/` folder, and Experiment 3's Figures 5–7 in its `experiment3/` folder (default `outputs/figures/`) |
| `GFT_OSSE_OUTPUT_DIR` | optional; OSSE tables and figures (default: `outputs/osse/` in the repository) |
| `GFT_EXPERIMENT3_OUTPUT_DIR` | optional; Experiment 3 result tables (default: `outputs/experiment3/` in the repository) |
| `GFT_GRAPH_STORE` | where the pipeline, Lineage Figure and OSSE notebooks keep the graph: `neo4j` (default), `parquet` or `memory` (see Graph stores) |
| `GFT_PARQUET_DIR` | with `parquet`: the folder the pipeline builds the graph in (default `outputs/graph/`) |
| `GFT_EXPERIMENTS_PARQUET_DIR` | with `parquet`: the folder of the reference graph the Lineage Figure and OSSE read (default `outputs/reference_graph/`; Step 3 of the Reference Check copies `NEO4J_EXPERIMENTS_DB` there) |

## How to run

Open the notebooks in `scripts/` with the environment above as kernel and run them in this order. Restart the kernel after changing anything in `src/`.

| # | Notebook | Reads | Writes | Time* | Gives (paper) |
|---|---|---|---|---|---|
| 0 | `GFT Data Download.ipynb` (once) | NASA's G5NR server | the input data file in `data/` | about a day, mostly downloading | the input data |
| 1 | `GFT Stable pipeline Final.ipynb`: Configuration, Stage 1, Stage 2, Stage 3 | data files | the graph in `NEO4J_DB` | ~1 min (25 + 11 + 26 s with Neo4j; 23 + 5 + 3 s with the Parquet store on another machine) | the graph |
| — | Set `NEO4J_EXPERIMENTS_DB` to the database built in step 1 (and `NEO4J_DB` to a scratch database). For Experiment 1, step 1 must build into a newly created database, and nothing may write into it afterwards (see the Experiment 1 note) | | | | |
| 2 | `GFT Lineage Figure.ipynb` | reference graph | lineage figure in `GFT_FIGURES_DIR` | seconds | Figure 2 |
| 3 | `GFT Reference Check.ipynb` (optional) | data files, reference graph | rebuilds `NEO4J_DB` | ~2 min | IDENTICAL / differences |
| 4 | `GFT Experiment 1 and 2.ipynb` | reference graph, data file, Neo4j data folder | two comparison databases, deleted and recreated every run | a few minutes | whole-graph numbers (Section 4.6), Table 2, Table 3 |
| 5 | `GFT Experiment 3.ipynb` | reference graph, data file | the whole-stage test rewrites `NEO4J_DB`; result tables in `outputs/experiment3/`; Figures 5–7 in `GFT_FIGURES_DIR/experiment3/` | ~1–1.5 h with 7 repeats (Figures 5 and 6 ~15 min each, whole-stage test ~35 min) | Figures 5, 6, 7 |
| 6 | `OSSE.ipynb`: Step 1, Figure 3, Step 2, Figure 4 | reference graph | tables and figures in `outputs/osse/`; Figures 3–4 also in `GFT_FIGURES_DIR/osse/` | Step 2 ~1.5 min on 8 workers (~0.5 s per design), the rest seconds | Section 4.7 numbers, Figure 3, Figure 4 and Section 4.8 |

\* On the hardware above.

Notes:
- **Database safety.** Every notebook only reads `NEO4J_EXPERIMENTS_DB`, except that Experiment 3 creates its lookup indexes if they are missing (indexes change speed, never results) and Experiment 1&2 checkpoints it before measuring its size on disk (no data change). The Reference Check and Experiment 3's whole-stage test refuse to rewrite the reference database.
- **Experiment 1** compares the full graph with an empty database and a nodes-only database (Stage 1 only) to split the size on disk into node and edge storage. Each stage's lookup index counts with the stage that creates it (the `Time` index and `app_id` uniqueness constraint with the nodes, the `Root_ID` index with the edges). With Neo4j on Linux (e.g. in Docker), set `db.store.files.preallocate=false` first: Neo4j otherwise preallocates its store files in large chunks (64 MB here), so they look bigger than their data. All three databases must be fresh, that is built once into a newly created database: deleting data from a Neo4j database, or writing the graph into it again, leaves unused space in its files, so it looks bigger than its graph. So the notebook deletes and recreates the two comparison databases (`storageempty`, `storagenodes`) every time it runs: don't use those names for anything else. The full graph is the one it cannot rebuild: build it with step 1 into a newly created database (to rebuild it, delete and recreate the database first). Before measuring, the notebook checkpoints the three databases, so their files hold all of their data, and stops if the nodes-only database does not hold exactly the full graph's nodes.
- **OSSE.** Step 1 exports the Southwest storms and prints the subset numbers the paper reports; Step 2 runs all 1,152 satellite designs (144 LTANs × 8 true anomalies). Each storm is the polygon of its cells, existing over its node's hour (`NODE_WINDOW_MODE = "centered"`: G5NR's hourly values are means centered on their hh:30 time stamps). For each design, one call to TAT-C's `collect_feature_observations` samples the satellite's rectangular footprint (1450 km across track, as long along track as the ground track advances in `OBS_SAMPLE_STEP_SECONDS`) over the storms while they exist; a storm is observed when more than `MIN_VIEWED_FRACTION` (default 0: any part) of its polygon is viewed. The tables also give each observed storm's `viewed_fraction` and observation time. (Before, a storm was observed when its centroid lay in the swath; with TAT-C 3.5.1 that took ~6 s per design, ~15 min in all.) The observability ranges in the text are the minimum and maximum over LTANs of `node_fraction_mean` and `lineage_fraction_mean` in `stats_by_ltan_true_anomaly.csv`. All settings (region, orbit, swath, sampling) are in the notebook's Settings cell.
- **Outputs.** The OSSE writes about 1 MB of tables and figures to `outputs/osse/`. The files of the latest run are committed there (the TAT-C 3.9.2 rerun, made with the Parquet store; see *Current results*), so after a rerun `git diff --stat outputs/osse` shows what changed (two files always do: the run times in `runtime_by_design_all_ltan_true_anomaly.csv` and the creation date inside the Figure 4 PDF). Apart from these and the Experiment 3 tables below, everything in `outputs/` is ignored by Git, including the four per-design tables that `SAVE_DETAILED_TABLES = True` adds (about 10 MB). Every figure of the paper that the code makes is also saved as a file in `GFT_FIGURES_DIR` (default `outputs/figures/`): Figure 2, Figures 3–4 in `osse/` (a copy of the OSSE's) and Figures 5–7 in `experiment3/`; the notebooks show them too (Experiment 3 shows its other plots without saving them; to save more, add their names to `PAPER_FIGURES` in its cells). Experiment 3 also saves its result tables as small CSV files in `outputs/experiment3/` (every run, and the summaries the figures show); its last cell redraws the figures from them in seconds, without rerunning (for example after changing a plot's title or font). The tables of the paper's run are committed there too, so `git diff outputs/experiment3` compares a rerun with them (run times always differ a little).
- **Long `Global_ID` names (Stage 3).** A merge joins the parents' `Global_ID`s, so a name doubles each time branches of a lineage split and merge again; on long or busy datasets it would grow too long to store (one week of full-resolution G5NR: ~80 million characters for one storm). Stage 3 therefore saves a name longer than 1,000 characters (`GLOBAL_ID_MAX_LENGTH` in `src/gft/stage3.py`) as its first 30 characters + `...[n]`, where `n` keeps different long names apart. Shorter names and all `Root_ID`s are unchanged (in the current reference graph, 358 of 257,574 storms have a shortened name). The full names can always be rebuilt from the graph: `LineagePlotterEnhanced.full_names(root_id)` lists them for one lineage. The lineage figure draws names longer than 20 characters shortened (start…end) and prints their full names in a table below it (also saved as `<figure name>_full_names.csv`); for a lineage with only short names, like root 11, nothing extra is printed.

## Testing

```bash
pytest
```

194 unit tests, about 30 seconds, no Neo4j, data files or network needed. Fifteen more run the graph-store tests on Neo4j when a scratch database is named (`GFT_TEST_NEO4J_URI`, `GFT_TEST_NEO4J_USER`, `GFT_TEST_NEO4J_PASSWORD`, `GFT_TEST_NEO4J_DB`; the tests clear it): `pytest -m neo4j`. They use small made-up inputs whose correct answers follow from the rules above, for example: two cold cells touching only at a corner form one storm; an overlap of exactly 0.07 creates no edge; a copy of Figure 2's split / merge / split+merge pattern gets the expected lineage labels; Stages 1–3 run on a small made-up data file build the same graph in memory and in Parquet files, in one process and on two workers. `tests/test_notebook_settings.py` also checks that every notebook takes its window, thresholds and workers from `src/gft/settings.py`.

Parts that need Neo4j or the data (database queries, whole stage runs) are checked by `GFT Reference Check.ipynb`, which rebuilds the whole graph and compares every node, edge and property with the reference graph.

## Current results

The committed outputs and the pipeline, Lineage Figure and OSSE notebooks come from a rerun with TAT-C 3.9.2 and the bug fixes listed above (area-weighted Stage 1 centroids and precipitation, the precipitation total as the sum of precipitation × area, bounding boxes at the cells' edges, IoU ties fail, split letters with 1 mm distance ties, polygons in the OSSE, centered node hours). It was made with the Parquet store; the same graph built in Neo4j (2026.03.1 Enterprise, in Docker) is IDENTICAL to it, and the Reference Check rebuilds it IDENTICAL. Its main numbers, with the earlier run (the manuscript's) in brackets:

- **Whole graph:** 257,574 storm objects (unchanged), 95,957 edges (99,515), 167,574 lineages (164,016); Unchanged 41,745 (41,949), Varied in Size 24,725 (28,079), Split, Merged and Split+Merged unchanged; 1,090 storms cross the antimeridian (651).
- **Lineage sizes (Section 4.6):** mean 1.54 nodes per lineage (1.57), mean out-degree 0.37 (0.39); single-node lineages 131,638, 78.56% (126,608, 77.19%); 2–5 nodes 32,521, 19.41% (33,883, 20.66%); 6 or more 3,415, 2.04% (3,525, 2.15%); largest lineage 287 nodes (287).
- **Storage (Table 2):** graph database 198.57 MB (190.96), raw-to-graph ratio 4.91 (5.1); nodes 165.80 MB, 83.49% (147.74 MB, 77.37%); edges 31.90 MB, 16.07% (42.34 MB, 22.17%); overhead 0.88 MB; logical payload nodes 79.95 MB (74.76), edges 9.80 MB (10.14). Measured in Docker on Linux with store preallocation off (see Experiment 1); part of the shift from edges to nodes is the `app_id` uniqueness constraint, now created by Stage 1.
- **Southwest subset (Section 4.7):** 533 storm objects (545), 125 edges (142), 413 lineages (407), of which 334 single-node (314) and 79 multi-node (93).
- **Observability (Section 4.8):** mean node fraction by LTAN 3.05–8.72% (2.87–8.74%), lineage fraction 3.90–11.20% (3.78–11.49%); lowest at 12:50 (13:10), highest at 02:50 (03:00).
- **Figure 2:** lineage 11 has the same storms; its branches 11A and 11B are swapped and the merged branch is 11C-550 (11C-544).

The run times (Table 3, Section 5.2, Figures 5–7) have not been remeasured, as they depend on the hardware: the Experiment 1 and 2 and Experiment 3 notebooks and `outputs/experiment3/` still show the earlier run on the paper's hardware.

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
| Figures 5, 6, 7 (parallel scaling) | Experiment 3 (saved as `experiment3/stage1_speedup_full_window`, `stage2_speedup_full_window`, `stage3_ages_speedup`; their numbers in `outputs/experiment3/`) | `benchmark.run_stage{1,2,3}_parallelization_experiment`, `benchmark.redraw_experiment3_figures` |

## Citation

If you use this code, please cite it; GitHub's "Cite this repository" button gives the reference (from `CITATION.cff`). The paper describing it is in preparation:

> Esmaeili, N., and Grogan, P. T. *An Adaptable Graph Framework for Feature Identification and Tracking: Applications to Storm Cluster Evolution.* In preparation.

Its full reference, and the DOI of the archived code, will be added here once the paper is published and the code is released. The sampling OSSE uses TAT-C (version 3.9.2, https://doi.org/10.5281/zenodo.24947823); the G5NR input data are NASA GMAO's (see *Data*).

## License

This code is licensed under the BSD 3-Clause License; see [`LICENSE`](LICENSE). Copyright (c) 2026, Arizona State University.
