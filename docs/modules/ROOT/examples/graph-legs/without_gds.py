"""What a store without Graph Data Science says to a value that needs it: here embedded Relate.

Run trip_planning.py first: it writes ./memory.rl.
"""

import asyncio

from neo4j_agent_memory import ConfigError, Memory, MemoryConfig, Scope
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    store = await RelateStore.open("./memory.rl")

    # tag::errors[]
    try:
        await Memory(store, config=MemoryConfig().with_values({"communities.enabled": True})).flush()
    except ConfigError as error:
        print("flush():", error)

    try:
        config = MemoryConfig().with_values({"context.pagerank_leg": True})
        await Memory(store, config=config).context("Casa do Rio and Lisbon", Scope("alice"))
    except ConfigError as error:
        print("context():", error)
    # end::errors[]

    await store.close()


asyncio.run(main())
