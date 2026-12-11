"""Graph summary and storage footprint (Experiment 1).

graph_summary()                       whole-graph numbers the paper reports (nodes, edges,
                                      lineages, lineage sizes, degree, time span, size on disk)
build_storage_comparison_databases()  deletes and recreates, on every run, the two databases the
                                      storage breakdown compares the full graph with: an empty
                                      one and a nodes-only one
check_comparison_databases()          stops when the three databases cannot be compared
describe_raw_dataset()                size and contents of the raw gridded input file
run_storage_experiment()              graph vs raw file: database sizes, node/edge split,
                                      property payload and Neo4j file breakdown
plot_storage_comparison()             bar chart of those sizes

Database sizes are the store files in Neo4j Desktop's data folder (databases/<name>),
indexes included. Node storage = nodes-only database - empty database (includes
Stage 1's Time index and app_id uniqueness constraint); edge storage = full graph -
nodes-only database, so everything Stages 2 and 3 add (edges, lineage IDs, ages, the
Root_ID index) is counted under edges. Each stage's lookup index counts with the stage
that creates it.

On Linux (e.g. Neo4j in Docker), Neo4j preallocates its store files in large chunks,
so they look bigger than their data; set db.store.files.preallocate=false (Docker:
NEO4J_db_store_files_preallocate=false) before building the databases. macOS and
Windows don't preallocate.

All three databases must be fresh: built once into a newly created database. Deleting
data from a Neo4j database, or writing the graph into it again, leaves unused space in
its store files, so it looks bigger than its graph. Each database is checkpointed before
it is measured, so its store files hold all of its data.
"""
from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import pandas as pd
import xarray as xr

from gft.neo4j_client import Neo4jClient

if TYPE_CHECKING:
    from datetime import datetime

MB = 1024 ** 2


def humanize_bytes(num: float) -> str:
    """A size in bytes as text with a unit (B, KB, MB, GB, TB; steps of 1024)."""
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if num < 1024:
            return f"{num:.2f} {unit}"
        num /= 1024


def folder_size_bytes(path: str | os.PathLike) -> int:
    """Total size of the files under path (0 if it does not exist)."""
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            fp = os.path.join(root, f)
            if os.path.exists(fp):
                total += os.path.getsize(fp)
    return total


def database_store_bytes(data_dir: str, db_name: str) -> int:
    """Size of a database's store files: databases/<db_name> only, transaction logs not included."""
    return folder_size_bytes(os.path.join(data_dir, "databases", db_name))


def checkpoint(driver, database: str) -> None:
    """Makes Neo4j write everything it still holds in memory for database to its store files
    (CALL db.checkpoint()), so their size on disk counts all of its data. Changes no data."""
    with driver.session(database=database) as s:
        s.run("CALL db.checkpoint()").consume()


def database_counts(driver, database: str) -> tuple[int, int]:
    """(nodes, relationships) in database, whatever their labels and types."""
    with driver.session(database=database) as s:
        nodes = s.run("MATCH (n) RETURN count(n) AS n").single()["n"]
        relationships = s.run("MATCH ()-[r]->() RETURN count(r) AS r").single()["r"]
    return nodes, relationships


# ==========================================================
# GRAPH SUMMARY
# ==========================================================

def graph_summary(*, neo4j_uri: str, neo4j_user: str, neo4j_password: str, database: str,
                  data_dir: str) -> pd.DataFrame:
    """Whole-graph numbers the paper reports, as a (Metric, Value) table: nodes, edges,
    lineages (Root_ID), mean lineage size, mean out-degree, lineage-size distribution,
    largest lineage, time span, and size on disk. Changes no data: it reads the database and
    checkpoints it before measuring its size on disk."""
    neo = Neo4jClient(neo4j_uri, neo4j_user, neo4j_password, database)
    try:
        counts = neo.read_graph_counts()
        sizes = neo.read_lineage_sizes()
        checkpoint(neo.driver, database)
    finally:
        neo.close()

    n_nodes = counts["node_count"]
    n_edges = counts["edge_count"]
    if sizes.sum() != n_nodes:
        raise RuntimeError(
            f"{n_nodes - sizes.sum()} nodes have no Root_ID. Run Stage 3 before the graph summary."
        )

    n_lineages = len(sizes)
    pct = lambda k: f"{k:,} ({100.0 * k / n_lineages:.2f}%)"
    store_bytes = database_store_bytes(data_dir, database)
    tx_bytes = folder_size_bytes(os.path.join(data_dir, "transactions", database))

    rows = [
        ("Nodes (storm objects)", f"{n_nodes:,}"),
        ("Edges (temporal associations)", f"{n_edges:,}"),
        ("Lineages (Root_ID)", f"{n_lineages:,}"),
        ("Mean lineage size (nodes per lineage)", f"{n_nodes / n_lineages:.2f}"),
        ("Mean out-degree (edges per node)", f"{n_edges / n_nodes:.2f}"),
        ("Single-node lineages", pct(int((sizes == 1).sum()))),
        ("Lineages with 2-5 nodes", pct(int(sizes.between(2, 5).sum()))),
        ("Lineages with 6 or more nodes", pct(int((sizes >= 6).sum()))),
        ("Largest lineage (nodes)", f"{int(sizes.max()):,}"),
        ("Time steps", f"{counts['unique_time_steps']:,}"),
        ("First time step", counts["time_min"]),
        ("Last time step", counts["time_max"]),
        ("Store on disk (MB)", f"{store_bytes / MB:.2f}"),
        ("Transaction logs on disk (MB)", f"{tx_bytes / MB:.2f}"),
        ("Total on disk (MB)", f"{(store_bytes + tx_bytes) / MB:.2f}"),
    ]
    return pd.DataFrame(rows, columns=["Metric", "Value"])


# ==========================================================
# COMPARISON DATABASES
# ==========================================================

def build_storage_comparison_databases(start: datetime, end: datetime, *, neo4j_uri: str, neo4j_user: str,
                                       neo4j_password: str, empty_db: str, nodes_db: str,
                                       protected_databases: list[str],
                                       n_jobs: int, stage1_settings: dict) -> None:
    """Deletes (if they exist) and creates again, on every call, the two databases
    run_storage_experiment compares the full graph with: empty_db (a new, empty database) and
    nodes_db (a new database holding only the Stage 1 storm-object nodes from start to end,
    built by run_object_identification with stage1_settings, which also creates Stage 1's Time
    index). They are always rebuilt because a database that has been written before keeps
    unused space in its store files; DROP DATABASE deletes those files. Refuses any name in
    protected_databases. Both databases are checkpointed so their store files on disk hold
    all of their data."""
    from neo4j import GraphDatabase
    from gft.stage1 import run_object_identification

    for name in (empty_db, nodes_db):
        if name in protected_databases:
            raise ValueError(f"Refusing to (re)create {name!r}: it is protected {sorted(protected_databases)}.")
    if empty_db == nodes_db:
        raise ValueError("empty_db and nodes_db must be different databases.")

    driver = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_password))
    try:
        with driver.session(database="system") as s:
            for name in (empty_db, nodes_db):
                s.run(f"DROP DATABASE {name} IF EXISTS WAIT").consume()
                s.run(f"CREATE DATABASE {name} WAIT").consume()
                print(f"{name}: deleted (if it existed) and created again, empty.")

        print(f"{nodes_db}: writing Stage 1 nodes ...")
        run_object_identification(start, end, neo4j_uri=neo4j_uri, neo4j_user=neo4j_user,
                                  neo4j_password=neo4j_password, database=nodes_db, n_jobs=n_jobs,
                                  **stage1_settings)

        for name in (empty_db, nodes_db):
            checkpoint(driver, name)
        print(f"Checkpointed: {empty_db}, {nodes_db}")
    finally:
        driver.close()


def check_comparison_databases(counts: dict[str, tuple[int, int]], *, db_empty: str, db_nodes: str,
                               db_full: str) -> None:
    """Stops when the three databases cannot be compared; counts gives each one's (nodes,
    relationships). db_empty must be empty, and db_nodes must hold exactly as many nodes as
    the full graph (Stages 2 and 3 add no nodes) and no relationships. Otherwise db_nodes is
    still empty, or was built for another time window or with other Stage 1 settings."""
    problems = []
    if counts[db_empty] != (0, 0):
        problems.append(f"{db_empty} must be empty but holds {counts[db_empty][0]:,} nodes and "
                        f"{counts[db_empty][1]:,} relationships")
    nodes, relationships = counts[db_nodes]
    full_nodes = counts[db_full][0]
    if nodes != full_nodes or relationships != 0:
        problems.append(f"{db_nodes} holds {nodes:,} nodes and {relationships:,} relationships, but must hold "
                        f"exactly the full graph's ({db_full}) {full_nodes:,} nodes and no relationships")
    if problems:
        raise ValueError("Experiment 1 cannot split the storage: " + "; ".join(problems) + ". Run the "
                         "comparison-databases cell, which rebuilds both, with the time window and Stage 1 "
                         "settings the full graph was built with.")


# ==========================================================
# STORAGE BREAKDOWN
# ==========================================================

def describe_raw_dataset(raw_path: str) -> None:
    """Prints the raw gridded file's size on disk and its contents (variables, time span, grid extent)."""
    ds = xr.open_dataset(raw_path)
    raw_disk_bytes = os.path.getsize(raw_path)

    print("Raw file:", os.path.basename(raw_path))
    print("Raw file disk size:", humanize_bytes(raw_disk_bytes))
    print(ds)
    print("Variables:", list(ds.data_vars))
    print("time count:", ds.sizes["time"])
    print("time min:", ds.time.min().values)
    print("time max:", ds.time.max().values)
    print("lat min/max:", float(ds.lat.min()), float(ds.lat.max()))
    print("lon min/max:", float(ds.lon.min()), float(ds.lon.max()))
    ds.close()


def property_payload(props_list: list[dict]) -> tuple[dict[str, int], int]:
    """Bytes per property name (length of each value written as JSON), and the total."""
    sizes = {}
    total = 0
    for props in props_list:
        for k, v in props.items():
            size = len(json.dumps(v))
            sizes[k] = sizes.get(k, 0) + size
            total += size
    return sizes, total


def run_storage_experiment(raw_path: str, *, neo4j_uri: str, neo4j_user: str, neo4j_password: str,
                           data_dir: str, db_empty: str, db_nodes: str, db_full: str) -> dict:
    """Storage of the full graph (db_full) against the raw gridded file. Returns a dict of
    tables -- "summary", "node_properties", "edge_properties", "files" -- and "values"
    (the sizes plot_storage_comparison draws). Changes no data: it checkpoints the three
    databases first, so their store files hold all of their data, and stops if they cannot
    be compared (check_comparison_databases)."""
    raw_size_mb = os.path.getsize(raw_path) / MB

    neo = Neo4jClient(neo4j_uri, neo4j_user, neo4j_password, db_full)
    try:
        counts = {}
        for db in (db_empty, db_nodes, db_full):
            checkpoint(neo.driver, db)
            counts[db] = database_counts(neo.driver, db)
    finally:
        neo.close()
    check_comparison_databases(counts, db_empty=db_empty, db_nodes=db_nodes, db_full=db_full)

    empty_mb = database_store_bytes(data_dir, db_empty) / MB
    nodes_mb = database_store_bytes(data_dir, db_nodes) / MB
    full_mb = database_store_bytes(data_dir, db_full) / MB

    print("\n--- SANITY CHECK ---")
    for label, db, mb in (("EMPTY", db_empty, empty_mb), ("NODES", db_nodes, nodes_mb), ("FULL ", db_full, full_mb)):
        print(f"{label} DB ({db}): {mb:.2f} MB, {counts[db][0]:,} nodes, {counts[db][1]:,} relationships")

    # Physical sizes: differences between the three databases
    node_physical_mb = nodes_mb - empty_mb
    edge_physical_mb = full_mb - nodes_mb
    overhead_mb = empty_mb

    raw_to_graph_ratio = raw_size_mb / full_mb

    node_pct_db = (node_physical_mb / full_mb) * 100
    edge_pct_db = (edge_physical_mb / full_mb) * 100
    overhead_pct = (overhead_mb / full_mb) * 100

    # Logical sizes: what the stored property values amount to
    neo = Neo4jClient(neo4j_uri, neo4j_user, neo4j_password, db_full)
    try:
        node_props, edge_props = neo.read_all_properties()
    finally:
        neo.close()
    node_property_sizes, total_node_bytes = property_payload(node_props)
    edge_property_sizes, total_edge_bytes = property_payload(edge_props)

    node_logical_mb = total_node_bytes / MB
    edge_logical_mb = total_edge_bytes / MB

    node_logical_pct_db = (node_logical_mb / full_mb) * 100
    edge_logical_pct_db = (edge_logical_mb / full_mb) * 100

    summary_table = pd.DataFrame([
        ["Raw NetCDF size (MB)", round(raw_size_mb, 2)],
        ["Graph database size (MB)", round(full_mb, 2)],

        ["Node physical size (MB)", round(node_physical_mb, 2)],
        ["Node share of database", f"{round(node_pct_db,2)} %"],

        ["Edge physical size (MB)", round(edge_physical_mb, 2)],
        ["Edge share of database", f"{round(edge_pct_db,2)} %"],

        ["Database overhead (MB)", round(overhead_mb, 2)],
        ["Overhead share of database", f"{round(overhead_pct,2)} %"],

        ["Node logical size (MB)", round(node_logical_mb, 2)],
        ["Node logical size (% of database)", f"{round(node_logical_pct_db,2)} %"],

        ["Edge logical size (MB)", round(edge_logical_mb, 2)],
        ["Edge logical size (% of database)", f"{round(edge_logical_pct_db,2)} %"],

        ["Raw-to-graph storage ratio", round(raw_to_graph_ratio, 2)],

    ], columns=["Metric", "Value"])

    node_prop_df = pd.DataFrame(
        [(k, v) for k, v in node_property_sizes.items()],
        columns=["Node Property", "Size (Bytes)"]
    )
    node_prop_df["Size (MB)"] = node_prop_df["Size (Bytes)"] / MB
    node_prop_df["% of Node Payload"] = (node_prop_df["Size (Bytes)"] / total_node_bytes) * 100
    node_prop_df = node_prop_df.sort_values("Size (Bytes)", ascending=False)

    edge_prop_df = pd.DataFrame(
        [(k, v) for k, v in edge_property_sizes.items()],
        columns=["Edge Property", "Size (Bytes)"]
    )
    edge_prop_df["Size (MB)"] = edge_prop_df["Size (Bytes)"] / MB
    edge_prop_df["% of Edge Payload"] = (edge_prop_df["Size (Bytes)"] / total_edge_bytes) * 100
    edge_prop_df = edge_prop_df.sort_values("Size (Bytes)", ascending=False)

    folder_data = []
    db_path = os.path.join(data_dir, "databases", db_full)
    for root, _, files in os.walk(db_path):
        for f in files:
            fp = os.path.join(root, f)
            folder_data.append((f, os.path.getsize(fp)))

    folder_df = pd.DataFrame(folder_data, columns=["File", "Size (Bytes)"])
    folder_df["Size (MB)"] = folder_df["Size (Bytes)"] / MB
    folder_df["% of DB"] = (folder_df["Size (Bytes)"] / (full_mb * MB)) * 100
    folder_df = folder_df.sort_values("Size (Bytes)", ascending=False)

    return {
        "summary": summary_table,
        "node_properties": node_prop_df,
        "edge_properties": edge_prop_df,
        "files": folder_df,
        "values": {
            "Raw Data": raw_size_mb,
            "Graph DB": full_mb,
            "Nodes": node_physical_mb,
            "Edges": edge_physical_mb,
            "Overhead": overhead_mb,
        },
    }


def plot_storage_comparison(values: dict[str, float]) -> None:
    """Bar chart of the sizes in run_storage_experiment(...)["values"]."""
    labels = list(values)
    sizes = list(values.values())

    plt.figure(figsize=(8, 5))
    plt.bar(labels, sizes)

    plt.ylabel("Size (MB)")
    plt.title("Storage Comparison Between Raw Data and Graph Representation")

    for i, v in enumerate(sizes):
        plt.text(i, v + 0.02 * max(sizes), f"{v:.1f}", ha='center')

    plt.tight_layout()
    plt.show()
