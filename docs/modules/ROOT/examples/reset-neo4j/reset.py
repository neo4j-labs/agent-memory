"""Run only on a disposable database. Reset deletes its agent memory."""

import asyncio
import os

from neo4j_agent_memory import EmbeddingConfig, Memory, MemoryConfig
from neo4j_agent_memory.stores import Neo4jStore


def open_memory(model: str, dimensions: int) -> Memory:
    store = Neo4jStore.connect(
        os.environ["NEO4J_URI"],
        (os.environ["NEO4J_USERNAME"], os.environ["NEO4J_PASSWORD"]),
        database=os.environ.get("NEO4J_DATABASE", "neo4j"),
    )
    config = MemoryConfig(embedding=EmbeddingConfig(model=model, dimensions=dimensions))
    return Memory(store, config=config)


async def main() -> None:
    async with open_memory("demo", 8) as memory:
        await memory.setup()
        await memory.reset()

    async with open_memory("replacement", 16) as memory:
        await memory.setup()


asyncio.run(main())
