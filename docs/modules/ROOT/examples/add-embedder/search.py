"""Search a memory by meaning as well as by words, with the embedder from models.py."""

import asyncio

from neo4j_agent_memory import Memory, MemoryConfig, Scope
from neo4j_agent_memory.stores import RelateStore

from models import EMBEDDING, embedder


async def main() -> None:
    # tag::memory[]
    store = await RelateStore.open("./memory.rl")
    memory = Memory(store, embedder=embedder, config=MemoryConfig(embedding=EMBEDDING))
    await memory.setup()
    # end::memory[]

    chat = Scope("alice", conversation_id="trip-planning")
    await memory.remember(chat, [
        {"role": "user", "content": "We would like a hotel near the river, under $200 a night."},
        {"role": "assistant", "content": "I booked Casa do Rio in Cais do Sodré, $180 a night, by the river."},
        {"role": "user", "content": "I always take a window seat on flights."},
    ])

    # tag::search[]
    result = await memory.search("Where are we staying?", Scope("alice"), kinds=["message"], k=2)
    for hit in result.hits:
        print(hit.legs, "|", hit.item.content)
    # end::search[]

    await memory.close()


asyncio.run(main())
