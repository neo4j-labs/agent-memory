"""Search by meaning as well as by words, with the embedder from models.py.

It writes its own store, ./vectors.rl, with embeddings: a store written without an
embedder has none for the vector leg to search.
"""

import asyncio

from neo4j_agent_memory import Memory, MemoryConfig, Scope
from neo4j_agent_memory.stores import RelateStore

from models import EMBEDDING, embedder


async def main() -> None:
    memory = Memory(await RelateStore.open("./vectors.rl"), embedder=embedder,
                    config=MemoryConfig(embedding=EMBEDDING))
    await memory.setup()
    await memory.remember(Scope("alice", conversation_id="trip-planning"), [
        {"role": "user", "content": "Somewhere near the river, under $200 a night."},
        {"role": "assistant", "content": "I booked Casa do Rio in Cais do Sodré, $180 a night, by the river."},
        {"role": "user", "content": "We prefer TAP Air Portugal, and I always take a window seat."},
    ])

    # tag::vector[]
    result = await memory.search("Where are we staying by the river?", Scope("alice"), kinds=["message"], k=3)
    for hit in result.hits:
        scores = {leg: round(score, 2) for leg, score in hit.scores.items()}
        print(scores, "|", hit.item.content)
    # end::vector[]

    # tag::threshold[]
    print()
    result = await memory.search("Where are we staying by the river?", Scope("alice"), kinds=["message"], k=3,
                                 threshold=0.6)
    for hit in result.hits:
        print(hit.legs, "|", hit.item.content)
    for report in result.legs:
        print(report.leg, report.status, report.hits, "thresholded:", report.thresholded)
    # end::threshold[]

    await memory.close()


asyncio.run(main())
