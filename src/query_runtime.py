"""Query runtime on the constructed graph (Experiment 2).

Four representative queries over the stored graph, each run n_trials times; the
median time per query is reported. Each query uses a different access pattern
(in brackets: the analysis task's name in the paper):
  Q1  count the storm objects at one time step [global snapshot count]
  Q2  storms (grouped by Global_ID) inside a box during a time window, with their
      first and last time in that window [regional lineage durations]
  Q3  storm objects whose total weighted precipitation exceeds the mean over all
      storm objects [attribute-threshold filtering]
  Q4  storm objects inside a box, with the velocity of their incoming edge(s) and
      their maximum precipitation [regional kinematic retrieval]
"""
from __future__ import annotations

import statistics
import time
from typing import TYPE_CHECKING

import pandas as pd

from src.neo4j_client import Neo4jClient

if TYPE_CHECKING:
    from neo4j import Session

Q1_CYPHER = """
MATCH (n:ClusterRaw {Time: $t})
RETURN count(n) AS cnt
"""

# "Intersects the box" = at least one node (centroid) inside the box during the window.
Q2_CYPHER = """
MATCH (n:ClusterRaw)
WHERE n.Global_ID IS NOT NULL
  AND n.centroid_x >= $lon_min AND n.centroid_x <= $lon_max
  AND n.centroid_y >= $lat_min AND n.centroid_y <= $lat_max
  AND n.Time >= $t0 AND n.Time <= $t1
WITH n.Global_ID AS gid, min(n.Time) AS first_time, max(n.Time) AS last_time, count(n) AS steps
RETURN gid, first_time, last_time, steps
ORDER BY first_time
"""

# Mean over all storm objects (not timed); the timed query is Q3_CYPHER.
Q3_MEAN_CYPHER = """
MATCH (n:ClusterRaw)
WHERE n.Total_Weighted_Precipitation IS NOT NULL
RETURN avg(toFloat(n.Total_Weighted_Precipitation)) AS mean_twp
"""

Q3_CYPHER = """
MATCH (n:ClusterRaw)
WHERE toFloat(n.Total_Weighted_Precipitation) > $mean
RETURN n.Global_ID AS gid, n.Time AS time, toFloat(n.Total_Weighted_Precipitation) AS Total_Weighted_Precipitation
ORDER BY time
"""

# Velocity is an edge property: max over the node's incoming edges (nodes without a parent are not returned).
Q4_CYPHER = """
MATCH (p)-[r:EVOLVES_TO]->(n:ClusterRaw)
WHERE n.Global_ID IS NOT NULL
  AND n.centroid_x >= $lon_min AND n.centroid_x <= $lon_max
  AND n.centroid_y >= $lat_min AND n.centroid_y <= $lat_max
RETURN n.Global_ID AS gid, n.Time AS time,
       max(toFloat(r.velocity_kph)) AS velocity_kph,
       max(toFloat(n.Max_Precipitation)) AS Max_Precipitation
ORDER BY time
"""


def median_query_time(session: Session, cypher: str, params: dict | None = None, *,
                      runs: int) -> tuple[float, list[dict]]:
    """Runs the query `runs` times (fetching all results); returns (median seconds, last result)."""
    times = []
    last_result = None
    for _ in range(runs):
        t0 = time.time()
        res = session.run(cypher, params or {}).data()
        t1 = time.time()
        times.append(t1 - t0)
        last_result = res
    med = statistics.median(times)
    return med, last_result


def run_query_runtime_experiment(*, neo4j_uri: str, neo4j_user: str, neo4j_password: str, database: str,
                                 q1_time: str, q2_start: str, q2_end: str,
                                 region: tuple[float, float, float, float],
                                 n_trials: int) -> tuple[pd.DataFrame, dict]:
    """Times the four queries (median of n_trials runs each). region = (lon_min, lon_max,
    lat_min, lat_max) for Q2 and Q4. Returns (summary_df, results): the summary table and
    each query's result (q1_count, q2, mean_twp, q3, q4). Read-only on the database."""
    lon_min, lon_max, lat_min, lat_max = region
    box = {"lon_min": lon_min, "lon_max": lon_max, "lat_min": lat_min, "lat_max": lat_max}

    neo = Neo4jClient(neo4j_uri, neo4j_user, neo4j_password, database)
    try:
        with neo.driver.session(database=database) as session:

            # ---------- Q1 ----------
            q1_med, q1_res = median_query_time(session, Q1_CYPHER, {"t": q1_time}, runs=n_trials)
            q1_count = int(q1_res[0]["cnt"]) if q1_res and len(q1_res) > 0 else 0

            # ---------- Q2 ----------
            q2_med, q2_res = median_query_time(session, Q2_CYPHER, {**box, "t0": q2_start, "t1": q2_end},
                                               runs=n_trials)
            if q2_res:
                df_q2 = pd.DataFrame(q2_res)
                df_q2["first_time"] = pd.to_datetime(df_q2["first_time"])
                df_q2["last_time"] = pd.to_datetime(df_q2["last_time"])
                df_q2["duration_hours"] = (df_q2["last_time"] - df_q2["first_time"]).dt.total_seconds() / 3600.0
                df_q2 = df_q2[["gid", "first_time", "last_time", "duration_hours", "steps"]].rename(
                    columns={"gid": "Global_ID", "steps": "number_of_steps"}
                )
                df_q2 = df_q2.sort_values("first_time").reset_index(drop=True)
            else:
                df_q2 = pd.DataFrame(columns=["Global_ID", "first_time", "last_time", "duration_hours", "number_of_steps"])

            # ---------- Q3 ----------
            mean_res = session.run(Q3_MEAN_CYPHER).single()
            mean_twp = float(mean_res["mean_twp"]) if mean_res and mean_res.get("mean_twp") is not None else 0.0

            q3_med, q3_res = median_query_time(session, Q3_CYPHER, {"mean": mean_twp}, runs=n_trials)
            if q3_res:
                df_q3 = pd.DataFrame(q3_res)
                df_q3["time"] = pd.to_datetime(df_q3["time"])
                df_q3 = df_q3.rename(columns={"gid": "Global_ID"})
                df_q3 = df_q3[["Global_ID", "time", "Total_Weighted_Precipitation"]]
            else:
                df_q3 = pd.DataFrame(columns=["Global_ID", "time", "Total_Weighted_Precipitation"])

            # ---------- Q4 ----------
            q4_med, q4_res = median_query_time(session, Q4_CYPHER, box, runs=n_trials)
            if q4_res:
                df_q4 = pd.DataFrame(q4_res)
                df_q4["time"] = pd.to_datetime(df_q4["time"])
                df_q4 = df_q4.rename(columns={"gid": "Global_ID", "velocity_kph": "velocity"})
                df_q4 = df_q4[["Global_ID", "time", "velocity", "Max_Precipitation"]]
            else:
                df_q4 = pd.DataFrame(columns=["Global_ID", "time", "velocity", "Max_Precipitation"])
    finally:
        neo.close()

    box_text = f"lon {lon_min} to {lon_max}, lat {lat_min} to {lat_max}"
    questions = [
        f"Q1 — How many storm objects exist globally at time {q1_time}?",
        f"Q2 — Which storms (Global_ID) are in the box ({box_text}) between {q2_start} and {q2_end}, "
        f"and how long is each one there?",
        f"Q3 — Which storm objects have Total_Weighted_Precipitation above the mean over all storm objects "
        f"({mean_twp:.3e}), and at what times?",
        f"Q4 — Which storm objects are in the box ({box_text}) over the whole period, and what are their "
        f"velocities and maximum precipitation?",
    ]
    medians = [q1_med, q2_med, q3_med, q4_med]

    summary_df = pd.DataFrame({
        "Question #": [1, 2, 3, 4],
        "Analysis task": ["Global snapshot count", "Regional lineage durations", "Attribute-threshold filtering",
                          "Regional kinematic retrieval"],
        "Question": questions,
        "Query Time (s) (median)": [f"{round(m, 2):.2f}" for m in medians],
        "Median (ms)": [round(1000 * m, 1) for m in medians],
    })
    results = {"q1_count": q1_count, "q2": df_q2, "mean_twp": mean_twp, "q3": df_q3, "q4": df_q4}
    return summary_df, results
