"""Search every default kind of Alice's memory, and print which legs found each hit.

Run trip_planning.py first: it writes ./memory.rl. No model is needed.
"""

import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore

# The field that holds the text of each kind's item.
TEXT = {"message": "content", "fact": "text", "preference": "preference", "entity": "name", "trace": "task"}


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    await memory.setup()

    # tag::search[]
    result = await memory.search("Lisbon budget", Scope("alice"))
    for hit in result.hits:
        print(hit.kind, hit.legs, "|", getattr(hit.item, TEXT[hit.kind]))
    # end::search[]

    await memory.close()


asyncio.run(main())
