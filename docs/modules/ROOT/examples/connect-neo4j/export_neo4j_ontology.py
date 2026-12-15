"""Export the ontology from an existing Neo4j memory database."""

import asyncio
import os
from pathlib import Path

from neo4j_agent_memory.stores import Neo4jStore
from export_ontology import export_ontology


async def main() -> None:
    store = Neo4jStore.connect(
        os.environ["NEO4J_URI"],
        (os.environ["NEO4J_USERNAME"], os.environ["NEO4J_PASSWORD"]),
        database=os.environ.get("NEO4J_DATABASE", "neo4j"),
        read_only=True,
    )
    try:
        await export_ontology(store, Path("neo4j-ontology.json"))
    finally:
        await store.close()


asyncio.run(main())
