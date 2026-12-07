"""A call from code that already runs an event loop, as a notebook cell does."""

import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore
from neo4j_agent_memory.sync import SyncMemory

with SyncMemory(Memory(RelateStore("./loop.rl"))) as memory:
    memory.setup()

    # tag::in-a-loop[]
    async def handler():
        # This works, but blocks this event loop until the result is ready: no other task runs meanwhile.
        memory.remember(Scope("alice", conversation_id="notes"), [{"role": "user", "content": "Pack the adapter."}])
        return memory.search("adapter", Scope("alice"), kinds=["message"])

    found = asyncio.run(handler())
    print(found.hits[0].item.content)
    # end::in-a-loop[]
