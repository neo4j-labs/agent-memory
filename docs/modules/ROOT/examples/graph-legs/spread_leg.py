"""Add the spreading-activation leg to the context: statements linked to the entities a
question names and to their neighbours. It runs on Relate and on Neo4j, with no model and
no Graph Data Science.

Run trip_planning.py first: it writes ./memory.rl.
"""

import asyncio

from neo4j_agent_memory import Memory, MemoryConfig, Scope
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    # tag::spread[]
    config = MemoryConfig().with_values({"context.statements": True, "context.spread_leg": True})
    memory = Memory(await RelateStore.open("./memory.rl"), config=config)
    await memory.setup()

    context = await memory.context("Which hotel in Lisbon did we pick, Casa do Rio?", Scope("alice"))
    for report in context.legs:
        if report.leg == "spread":
            print(report.kind, report.leg, report.status, report.hits, report.reason)
    # end::spread[]

    # tag::gate[]
    print()
    context = await memory.context("Which hotel did we pick?", Scope("alice"))
    for report in context.legs:
        if report.leg == "spread":
            print(report.kind, report.leg, report.status, "|", report.reason)
    # end::gate[]

    await memory.close()


asyncio.run(main())
