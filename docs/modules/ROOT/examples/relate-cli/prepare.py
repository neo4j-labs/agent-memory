"""Create the embedded store and close it before using the CLI."""

import asyncio

from neo4j_agent_memory import Memory, MemoryConfig
from neo4j_agent_memory.stores import RelateStore


async def main():
    config = MemoryConfig().with_values({
        "embedding.model": "text-embedding-3-small",
        "embedding.dimensions": 1536,
    })
    memory = Memory(await RelateStore.open("work.rl"), config=config)
    try:
        await memory.setup()
    finally:
        await memory.close()


asyncio.run(main())
