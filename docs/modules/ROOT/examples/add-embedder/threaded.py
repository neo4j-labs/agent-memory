"""Call any embedder on worker threads, so that waiting for it never blocks the event loop."""

import asyncio

from neo4j_agent_memory import Memory, MemoryConfig, Scope
from neo4j_agent_memory.stores import RelateStore

from models import EMBEDDING, embedder


# tag::wrapper[]
class ThreadedEmbedder:
    """Has only embed_query, so the library calls it on a worker thread, one thread per text."""

    def __init__(self, inner):
        self._inner = inner

    def embed_query(self, text: str) -> list[float]:
        return self._inner.embed_query(text)
# end::wrapper[]


async def main() -> None:
    # tag::use[]
    memory = Memory(await RelateStore.open("./threaded.rl"), embedder=ThreadedEmbedder(embedder),
                    config=MemoryConfig(embedding=EMBEDDING))
    # end::use[]
    await memory.setup()
    stored = await memory.remember(Scope("alice", conversation_id="trip-planning"), [
        {"role": "user", "content": "I always take a window seat on flights."},
    ])
    result = await memory.search("seat on a plane", Scope("alice"), kinds=["message"])
    print([(hit.item.id == stored[0].id, hit.legs) for hit in result.hits])
    await memory.close()


asyncio.run(main())
