"""Add the PageRank leg, the community leg and the betweenness feature leg to the context,
on the memory gds_steps.py wrote and analysed.

Needs the same Neo4j database as gds_steps.py, and the same variables.
"""

import asyncio
import os

from neo4j_agent_memory import Memory, MemoryConfig, Scope
from neo4j_agent_memory.stores import Neo4jStore


async def main() -> None:
    store = Neo4jStore.connect(
        os.environ["NEO4J_URI"],
        (os.environ["NEO4J_USERNAME"], os.environ["NEO4J_PASSWORD"]),
        database=os.environ.get("NEO4J_DATABASE", "neo4j"),
    )
    # tag::legs[]
    config = MemoryConfig().with_values({
        "context.statements": True,
        "context.pagerank_leg": True,  # needs Graph Data Science, at every context() call
        "context.community_leg": True,  # reads the communities flush() wrote
        "context.betweenness_feature": True,  # reads the scores flush() wrote
        "context.fusion": "rrf",  # a feature leg needs reciprocal rank fusion
    })
    memory = Memory(store, config=config)

    context = await memory.context("Which hotel in Lisbon did we pick, Casa do Rio?", Scope("alice"))
    for report in context.legs:
        if report.leg in ("pagerank", "community", "betweenness"):
            print(report.kind, report.leg, report.status, report.hits, report.reason)
    # end::legs[]

    await memory.close()


asyncio.run(main())
