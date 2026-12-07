"""Set the embedding model and dimensions before the store's first setup()."""

import asyncio

from neo4j_agent_memory import EmbeddingConfig, Memory, MemoryConfig
from neo4j_agent_memory.stores import RelateStore

# tag::config[]
CONFIG = MemoryConfig(embedding=EmbeddingConfig(model="text-embedding-3-small", dimensions=1536))
# end::config[]


async def main() -> None:
    # tag::setup[]
    memory = Memory(await RelateStore.open("./memory.rl"), config=CONFIG)
    try:
        status = await memory.setup()
        print(status.action, "- model:", status.embedding_model, "- dimensions:", status.embedding_dimensions)
    finally:
        await memory.close()
    # end::setup[]


asyncio.run(main())
