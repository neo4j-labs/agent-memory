"""Search preferences of one category, with the long-term namespace's search.

Run trip_planning.py first: it writes ./memory.rl. No model is needed.
"""

import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    await memory.setup()

    # tag::search[]
    result = await memory.long_term.search_preferences(Scope("alice"), "prefers restaurants", category="food")
    for hit in result.hits:
        print(hit.item.category, "|", hit.item.preference)
    # end::search[]

    await memory.close()


asyncio.run(main())
