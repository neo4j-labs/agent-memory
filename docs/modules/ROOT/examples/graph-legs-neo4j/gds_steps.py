"""Write the trip-planning memory to Neo4j, then run the flush() steps that need Graph Data
Science: communities, salience by PageRank and betweenness.

Needs a Neo4j database with the Graph Data Science plugin: set NEO4J_URI, NEO4J_USERNAME,
NEO4J_PASSWORD and, when it is not `neo4j`, NEO4J_DATABASE. Keep trip_planning.py beside
this file: its build() writes the memory.
"""

import asyncio
import os

from neo4j_agent_memory import Memory, MemoryConfig
from neo4j_agent_memory.stores import Neo4jStore

from trip_planning import build

# tag::config[]
CONFIG = MemoryConfig().with_values({
    "communities.enabled": True,  # Leiden over each user's entities
    "salience.enabled": True,
    "salience.method": "pagerank",  # "degree", the default, needs no GDS
    "betweenness.enabled": True,
})
# end::config[]


async def main() -> None:
    store = Neo4jStore.connect(
        os.environ["NEO4J_URI"],
        (os.environ["NEO4J_USERNAME"], os.environ["NEO4J_PASSWORD"]),
        database=os.environ.get("NEO4J_DATABASE", "neo4j"),
    )
    memory = Memory(store, config=CONFIG)
    await memory.setup()
    await build(memory)

    # tag::flush[]
    result = await memory.flush()
    for report in result.stages:
        print(report.stage, "users:", report.written.get("users_run"), "failed:", report.failed)
    # end::flush[]

    await memory.close()


asyncio.run(main())
