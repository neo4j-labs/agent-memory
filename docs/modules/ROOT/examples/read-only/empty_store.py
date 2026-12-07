"""A read-only memory cannot set up an empty store: creating the schema is a write."""

import asyncio

from neo4j_agent_memory import Memory, ReadOnlyError
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    memory = Memory(await RelateStore.open("./empty.rl"), read_only=True)
    try:
        await memory.setup()
    except ReadOnlyError as error:
        print("setup refused:", error)
    finally:
        await memory.close()


asyncio.run(main())
