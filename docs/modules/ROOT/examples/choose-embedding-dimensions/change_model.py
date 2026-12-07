"""What setup() says when the configured embedding differs from the one the store was set up with."""

import asyncio

from neo4j_agent_memory import EmbeddingConfig, EmbeddingMismatchError, Memory, MemoryConfig
from neo4j_agent_memory.stores import RelateStore


async def try_setup(embedding: EmbeddingConfig) -> None:
    memory = Memory(await RelateStore.open("./memory.rl"), config=MemoryConfig(embedding=embedding))
    try:
        status = await memory.setup()
        print("accepted:", status.action)
    except EmbeddingMismatchError as error:
        print("refused:", error)
    finally:
        await memory.close()


async def main() -> None:
    # tag::mismatch[]
    await try_setup(EmbeddingConfig(model="text-embedding-3-small", dimensions=1536))  # what the store has
    await try_setup(EmbeddingConfig(model="nomic-embed-text", dimensions=1536))  # another model
    await try_setup(EmbeddingConfig(model="nomic-embed-text", dimensions=768))  # another size
    # end::mismatch[]


asyncio.run(main())
