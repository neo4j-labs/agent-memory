"""Run the server and a separate curator against one empty Neo4j database."""

import asyncio
import os

from neo4j_agent_memory import EmbeddingConfig, Memory, MemoryConfig
from neo4j_agent_memory.stores import Neo4jStore
from notice import review_notice


def connect() -> Neo4jStore:
    return Neo4jStore.connect(
        os.environ["NEO4J_URI"],
        (os.environ["NEO4J_USERNAME"], os.environ["NEO4J_PASSWORD"]),
        database=os.environ.get("NEO4J_DATABASE", "neo4j"),
    )


async def main() -> None:
    embedding = EmbeddingConfig(model=None, dimensions=1536)
    config = MemoryConfig(embedding=embedding).with_values({"agents.enabled": True})
    worker = config.with_values({"curation.enabled": True})
    async with Memory(connect(), config=config) as server, Memory(connect(), config=worker) as curator:
        await server.setup()
        await curator.setup()
        await review_notice(server, curator)


asyncio.run(main())
