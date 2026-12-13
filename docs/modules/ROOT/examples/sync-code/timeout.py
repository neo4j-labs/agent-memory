"""A timeout on every call of the wrapper, shown with a store that answers slowly."""

import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore
from neo4j_agent_memory.sync import SyncMemory


class SlowStore:
    """A Relate store whose reads wait `delay` seconds first: a stand-in for a database under load."""

    def __init__(self, inner):
        self.inner, self.delay = inner, 0.0

    async def read(self, cypher, params):
        await asyncio.sleep(self.delay)
        return await self.inner.read(cypher, params)

    async def write(self, cypher, params):
        return await self.inner.write(cypher, params)

    async def write_batch(self, ops):
        return await self.inner.write_batch(ops)

    async def close(self):
        await self.inner.close()


store = SlowStore(RelateStore("./slow.rl"))
# tag::timeout[]
with SyncMemory(Memory(store), timeout=2.0) as memory:
    memory.setup()
    store.delay = 6.0  # the read takes longer than the timeout
    try:
        memory.search("budget", Scope("alice"))
    except TimeoutError as error:
        print(f"TimeoutError: {error}")

    store.delay = 0.0
    print("next call:", len(memory.search("budget", Scope("alice")).hits), "hits")
# end::timeout[]
