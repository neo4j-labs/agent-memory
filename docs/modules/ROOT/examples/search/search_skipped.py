"""A query no leg can run: the result has no hits, and says why.

Run trip_planning.py first: it writes ./memory.rl. No model is needed.
"""

import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    await memory.setup()

    # tag::search[]
    result = await memory.search("???", Scope("alice"), kinds=["message"])
    print(result.hits)
    for report in result.skipped():
        print(report.leg, "leg", report.status, "|", report.reason)
    # end::search[]

    await memory.close()


asyncio.run(main())
