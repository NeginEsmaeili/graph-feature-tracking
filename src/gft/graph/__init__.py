"""The GFT graph independent of where it is kept.

schema   the node and edge tables (TAT-C-style column names) and their Neo4j property names
store    GraphStore, and the stores that keep the graph: MemoryStore, ParquetStore, Neo4jStore
convert  the graph as Stage 3's dict or a networkx DiGraph; copying and comparing whole graphs
"""
from gft.graph.convert import compare_tables, copy_graph, graph_dict, to_networkx
from gft.graph.schema import (EDGE_COLUMNS, EDGE_TYPES, MERGE_TYPES, NODE_COLUMNS, NODE_PROPERTIES,
                              EDGE_PROPERTIES)
from gft.graph.store import (GraphStore, MemoryStore, Neo4jSpec, Neo4jStore, ParquetSpec, ParquetStore,
                             StoreSpec, open_store)

__all__ = [
    "EDGE_COLUMNS", "EDGE_PROPERTIES", "EDGE_TYPES", "MERGE_TYPES", "NODE_COLUMNS", "NODE_PROPERTIES",
    "GraphStore", "MemoryStore", "Neo4jSpec", "Neo4jStore", "ParquetSpec", "ParquetStore", "StoreSpec",
    "compare_tables", "copy_graph", "graph_dict", "open_store", "store_from_settings", "to_networkx",
]


def store_from_settings(kind: str, *, neo4j_uri: str | None = None, neo4j_user: str | None = None,
                        neo4j_password: str | None = None, database: str | None = None,
                        parquet_dir: str | None = None) -> StoreSpec:
    """The store spec a notebook's settings name: kind "neo4j" (with the connection settings),
    "parquet" (with parquet_dir) or "memory" (a new, empty MemoryStore)."""
    kind = kind.lower()
    if kind == "neo4j":
        if not neo4j_password:
            raise ValueError("A Neo4j store needs the password (NEO4J_PASSWORD in .env).")
        return Neo4jSpec(neo4j_uri, neo4j_user, neo4j_password, database)
    if kind == "parquet":
        if not parquet_dir:
            raise ValueError("A Parquet store needs parquet_dir (GFT_PARQUET_DIR).")
        return ParquetSpec(parquet_dir)
    if kind == "memory":
        return MemoryStore()
    raise ValueError(f"Unknown store kind {kind!r}: use 'neo4j', 'parquet' or 'memory'.")
