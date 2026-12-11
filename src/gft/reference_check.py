"""Reference check: rebuild the whole graph and compare it with a reference graph.

rebuild_graph()   runs Stages 1-3 (the production stage functions) into a scratch
                  database (dropped and recreated empty first with recreate_database=True,
                  as the Reference Check notebook sets)
compare_graphs()  compares two databases storm by storm and edge by edge, every
                  property (read only)

After a code change, an IDENTICAL result shows the change did not alter the graph.
Readers with Neo4j and the G5NR data can use it to confirm they get the same graph
as the reference.
"""
from __future__ import annotations

import logging
import math
import time
from collections import Counter
from typing import TYPE_CHECKING

from gft.neo4j_client import graph_database
from gft.stage1 import run_object_identification
from gft.stage2 import run_event_association
from gft.stage3 import run_lineage_assignment

if TYPE_CHECKING:
    from datetime import datetime

    from gft.graph.store import GraphStore, StoreSpec

    from neo4j import Driver

logger = logging.getLogger(__name__)


def rebuild_graph(start: datetime, end: datetime, *, neo4j_uri: str, neo4j_user: str, neo4j_password: str,
                  database: str, protected_databases: list[str], recreate_database: bool,
                  stage1_settings: dict, stage2_settings: dict, stage3_settings: dict) -> dict[str, float]:
    """Builds the whole graph from start to end into `database` with Stages 1-3 and returns
    the time of each stage (s). With recreate_database, the database is first dropped and
    created empty, so index creation is tested from scratch too (needs a Neo4j edition with
    multiple databases, e.g. Neo4j Desktop). Refuses any name in protected_databases.
    stage1_settings / stage2_settings / stage3_settings: everything run_object_identification /
    run_event_association / run_lineage_assignment needs besides the connection."""
    if database in protected_databases:
        raise ValueError(f"Refusing to rebuild {database!r}: it is protected {sorted(protected_databases)}. "
                         "Use a scratch database.")
    conn = dict(neo4j_uri=neo4j_uri, neo4j_user=neo4j_user, neo4j_password=neo4j_password, database=database)

    if recreate_database:
        driver = graph_database().driver(neo4j_uri, auth=(neo4j_user, neo4j_password))
        try:
            with driver.session(database="system") as s:
                s.run(f"DROP DATABASE {database} IF EXISTS WAIT").consume()
                s.run(f"CREATE DATABASE {database} WAIT").consume()
        finally:
            driver.close()
        logger.info(f"{database}: recreated empty.")

    times = {}
    for label, run in (("Stage 1", lambda: run_object_identification(start, end, **conn, **stage1_settings)),
                       ("Stage 2", lambda: run_event_association(start, end, **conn, **stage2_settings)),
                       ("Stage 3", lambda: run_lineage_assignment(**conn, **stage3_settings))):
        logger.info(f"\n######## {label} ########")
        t0 = time.time()
        run()
        times[label] = time.time() - t0

    rounded = {k: round(v, 1) for k, v in times.items()}
    logger.info(f"\nRebuild times: {rounded} | total {sum(times.values()):.1f} s")
    return times


def _read_graph_properties(driver: Driver, database: str) -> tuple[dict[str, dict], dict[tuple[str, str], dict]]:
    """{app_id: node properties} and {(parent app_id, child app_id): edge properties}."""
    with driver.session(database=database, default_access_mode="READ") as s:
        nodes = {r["k"]: r["p"] for r in s.run(
            "MATCH (n:ClusterRaw) RETURN n.app_id AS k, properties(n) AS p")}
        edges = {(r["a"], r["b"]): r["p"] for r in s.run(
            "MATCH (p:ClusterRaw)-[e:EVOLVES_TO]->(c:ClusterRaw) "
            "RETURN p.app_id AS a, c.app_id AS b, properties(e) AS p")}
    return nodes, edges


def _same(x: object, y: object) -> bool:
    """Equal, counting two NaN values as equal."""
    return (isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y)) or x == y


def _differences(new: dict, ref: dict) -> tuple[int, int, dict[str, int]]:
    """Keys only in new, keys only in ref, and per property the number of shared keys where it differs."""
    only_new, only_ref = new.keys() - ref.keys(), ref.keys() - new.keys()
    prop = Counter()
    for k in new.keys() & ref.keys():
        for p in new[k].keys() | ref[k].keys():
            if not _same(new[k].get(p), ref[k].get(p)):
                prop[p] += 1
    return len(only_new), len(only_ref), dict(prop)


def compare_graphs(new_db: str, reference_db: str, *, neo4j_uri: str, neo4j_user: str,
                   neo4j_password: str) -> bool:
    """Compares every storm object (by app_id) and every edge (by parent and child app_id),
    with all their properties, between new_db and reference_db. Read only. Prints a report
    and returns True if the two graphs are identical."""
    driver = graph_database().driver(neo4j_uri, auth=(neo4j_user, neo4j_password))
    try:
        new_nodes, new_edges = _read_graph_properties(driver, new_db)
        ref_nodes, ref_edges = _read_graph_properties(driver, reference_db)
    finally:
        driver.close()

    lineages = lambda nodes: len({p.get("Root_ID") for p in nodes.values()} - {None})
    logger.info(f"lineages: {new_db}={lineages(new_nodes)}  {reference_db}={lineages(ref_nodes)}")

    identical = True
    for kind, new, ref in (("nodes", new_nodes, ref_nodes), ("edges", new_edges, ref_edges)):
        only_new, only_ref, prop = _differences(new, ref)
        logger.info(f"{kind}: {new_db}={len(new)}  {reference_db}={len(ref)}  "
              f"only in {new_db}={only_new}  only in {reference_db}={only_ref}")
        logger.info(f"   properties that differ on matching {kind}: {prop if prop else 'none'}")
        identical = identical and not (only_new or only_ref or prop)

    logger.info("\nRESULT: " + (f"{new_db} is IDENTICAL to {reference_db}" if identical
                                else f"{new_db} DIFFERS from {reference_db} -- see above"))
    return identical


def compare_stores(new: StoreSpec | GraphStore, reference: StoreSpec | GraphStore, *,
                   new_name: str = "new", reference_name: str = "reference") -> bool:
    """Compares every node (by node_id) and every edge (by parent and child), with all their
    columns, between two graph stores of any kind (gft.graph: Neo4j, Parquet, in memory); for
    example a Parquet copy of the reference graph with the Neo4j original. Read only. Prints a
    report and returns True if the two graphs are identical."""
    from gft.graph.convert import compare_tables  # pylint: disable=import-outside-toplevel
    from gft.graph.store import using_store  # pylint: disable=import-outside-toplevel

    tables = []
    for spec in (new, reference):
        with using_store(spec) as store:
            tables.append((store.read_nodes(), store.read_edges()))
    report = compare_tables(tables[0], tables[1])

    for kind in ("nodes", "edges"):
        r = report[kind]
        logger.info(f"{kind}: compared {r['n_compared']:,}  only in {new_name}={r['n_only_new']:,}  "
                    f"only in {reference_name}={r['n_only_reference']:,}")
        differ = {c: d["count"] for c, d in r["differ"].items()}
        logger.info(f"   columns that differ on matching {kind}: {differ if differ else 'none'}")
    identical = report["identical"]
    logger.info("\nRESULT: " + (f"{new_name} is IDENTICAL to {reference_name}" if identical
                                else f"{new_name} DIFFERS from {reference_name} -- see above"))
    return identical
