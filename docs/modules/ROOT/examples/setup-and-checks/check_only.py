"""Check a store without changing it: setup() through a read-only memory, or the setup function."""

import asyncio

from neo4j_agent_memory import Memory, MemoryConfig, setup
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    # tag::read-only[]
    memory = Memory(await RelateStore.open("./memory.rl"), read_only=True)
    try:
        status = await memory.setup()
        print("checked:", status.action, "- version", status.version)
    finally:
        await memory.close()
    # end::read-only[]

    # tag::function[]
    store = await RelateStore.open("./memory.rl")
    try:
        status = await setup(store, MemoryConfig(), read_only=True)
        print("checked:", status.action, "- version", status.version)
    finally:
        await store.close()
    # end::function[]


asyncio.run(main())
