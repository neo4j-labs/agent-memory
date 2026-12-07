"""Find out whether the database the memory points at has Graph Data Science.

Set NEO4J_URI, NEO4J_USERNAME and NEO4J_PASSWORD, and NEO4J_DATABASE when the database is not `neo4j`.
"""

import asyncio
import os

from neo4j_agent_memory import Memory
from neo4j_agent_memory.stores import Neo4jStore


async def main() -> None:
    memory = Memory(Neo4jStore.connect(
        os.environ["NEO4J_URI"],
        (os.environ["NEO4J_USERNAME"], os.environ["NEO4J_PASSWORD"]),
        database=os.environ.get("NEO4J_DATABASE", "neo4j"),
    ))
    try:
        # tag::check[]
        try:
            await memory.store.read("RETURN gds.version() AS version", {})
            print("Graph Data Science is installed")
        except Exception as error:  # an unknown function: the plugin is not there
            print("no Graph Data Science:", type(error).__name__)
        # end::check[]
    finally:
        await memory.close()


asyncio.run(main())
