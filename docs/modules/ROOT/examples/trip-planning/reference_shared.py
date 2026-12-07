"""Read the shared scope, Scope(""), on the trip-planning memory.

Run trip_planning.py first: it writes ./memory.rl.
"""

import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    try:
        await memory.setup()
        # tag::shared[]
        for scope in (Scope(""), Scope("alice")):
            result = await memory.search("public transport", scope, kinds=["fact"])
            print(repr(scope.user_id), [hit.item.text for hit in result.hits])
        # end::shared[]
    finally:
        await memory.close()


asyncio.run(main())
