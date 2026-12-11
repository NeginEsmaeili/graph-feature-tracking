"""
Shared settings of the pipeline and the experiments: the values the paper reports.

Every notebook in scripts/ reads these, so a value is changed in one place. Personal,
machine-specific settings (the Neo4j password and database names, the data file paths)
are not here: they come from .env (see .env.example). Settings that only one notebook
uses (Experiment 3's worker counts and repeats, Experiment 2's queries, the OSSE region
and orbit) stay in that notebook.
"""
from datetime import datetime, timedelta

# ---- Time window and grid (the 3-month G5NR file) ----
START_TIME = datetime(2005, 7, 18, 20, 30)   # first time step (UTC)
END_TIME = datetime(2005, 10, 1, 0, 30)      # last time step (UTC)
STEP = timedelta(hours=1)                    # time between consecutive time steps
GRID_SIZE = 0.5                              # degrees, the 0.5-degree G5NR grid

# ---- Stage 1: object identification ----
# Cold-cloud threshold: Stefan-Boltzmann law (sigma * T^4) at T = 220 K, about 132.83 W m^-2,
# a proxy for convective cloud-top temperature. Grid cells with outgoing longwave radiation
# (LWTUP) below this are candidate cold-cloud (storm) cells.
LWTUP_THRESHOLD = 5.67037e-8 * 220**4

# ---- Stage 2: association and edge labels ----
# Persistence: for each child, if its best-matching parent's IoU exceeds this, the storm
# persists (it is not a new object).
IOU_THRESH = 0.50
# Split / merge: directional overlap = intersection / child area ("how much of the child
# does this parent account for"). A splitting parent can have a low IoU with each child
# (each child is only a small piece of it) and still a high directional overlap.
OVERLAP_THRESH = 0.07
# A persistence edge is "Varied in Size" instead of "Unchanged" above this relative area
# change |A_child - A_parent| / A_parent.
SIZE_THRESH = 0.20

# ---- How the pipeline runs: speed only, the graph does not depend on these ----
# Chosen from Experiment 3: coarse chunks (one task per worker) were fastest for Stage 2
# (Figure 6), and workers do not speed up the age step (Figure 7).
STAGE1_N_JOBS = 4               # parallel workers
STAGE1_BATCH_SIZE = 1000        # storms per Neo4j write
STAGE2_N_JOBS = 4               # parallel workers
STAGE2_PAIRS_PER_TASK = None    # time-step pairs per worker task; None = coarse: one task per worker
STAGE2_EDGE_BATCH_SIZE = 2000   # edges per Neo4j write
STAGE3_N_JOBS = 1               # workers for the age step (3B); more than 1: coarse parallel chunks
STAGE3_BATCH_SIZE = 5000        # storms per Neo4j write

# ---- Messages while running (src/gft/logs.py) ----
LOG_LEVEL = "INFO"              # "DEBUG": also one line per worker task; "WARNING": only warnings


def show() -> None:
    """Prints every setting above (name and value), so each notebook shows the values it uses."""
    print("Shared settings (src/gft/settings.py):")
    for name, value in globals().items():
        if name.isupper():
            print(f"  {name:<24} {value}")
