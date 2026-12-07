"""Search the shared scope: the items stored for no user.

Run trip_planning.py first: it writes ./memory.rl. No model is needed.
"""

import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    await memory.setup()

    # tag::search[]
    result = await memory.search("Lisbon", Scope(""), kinds=["fact"])
    for hit in result.hits:
        print(hit.item.user_id, "|", hit.item.text)
    # end::search[]

    await memory.close()


asyncio.run(main())
