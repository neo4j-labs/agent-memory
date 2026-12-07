"""A store that lives only in this process's memory: nothing is written to disk."""

import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    # tag::in-memory[]
    memory = Memory(await RelateStore.open(":memory:"))
    try:
        await memory.setup()
        chat = Scope("alice", conversation_id="trip-planning")
        await memory.remember(chat, [{"role": "user", "content": "I'm planning a trip to Lisbon in May."}])
        hits = await memory.search("Lisbon", Scope("alice"))
        print(len(hits.hits), "hit in a store that is gone when it is closed")
    finally:
        await memory.close()
    # end::in-memory[]


asyncio.run(main())
