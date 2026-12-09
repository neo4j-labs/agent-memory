"""Switch on the distill stage: a model turns Alice's messages into facts and preferences."""

import asyncio

from neo4j_agent_memory import DistillConfig, Memory, MemoryConfig, Scope
from neo4j_agent_memory.stores import RelateStore

from models import EMBEDDING, embedder, llm


async def main() -> None:
    # tag::memory[]
    config = MemoryConfig(embedding=EMBEDDING, distill=DistillConfig(enabled=True))
    memory = Memory(await RelateStore.open("./memory.rl"), embedder=embedder, llm=llm, config=config)
    await memory.setup()
    # end::memory[]

    # tag::remember[]
    chat = Scope("alice", conversation_id="trip-planning")
    await memory.remember(chat, [
        {"role": "user", "content": "Our budget for Lisbon is $6,200."},
        {"role": "assistant", "content": "Noted: $6,200 for the trip."},
        {"role": "user", "content": "I always take a window seat."},
    ])
    # end::remember[]

    # tag::flush[]
    result = await memory.flush(chat)
    report = result.stage("distill")
    print(report.windows, "window,", report.model_calls, "model call, wrote", report.written)
    # end::flush[]

    # tag::read[]
    found = await memory.long_term.search_facts(Scope("alice"), "budget")
    for hit in found.hits:
        print(hit.item.text)
    # end::read[]

    await memory.close()


asyncio.run(main())
