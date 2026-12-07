"""Run the memory on local models: embeddings and the distill stage through Ollama."""

import asyncio

from neo4j_agent_memory import DistillConfig, Memory, MemoryConfig, Scope
from neo4j_agent_memory.stores import RelateStore

from models import EMBEDDING, embedder, llm


async def main() -> None:
    # tag::dimensions[]
    vector = embedder.embed_query("How long is a vector from this model?")
    assert len(vector) == EMBEDDING.dimensions, f"the model returns {len(vector)} dimensions"
    # end::dimensions[]

    # tag::memory[]
    config = MemoryConfig(embedding=EMBEDDING, distill=DistillConfig(enabled=True))
    memory = Memory(await RelateStore.open("./memory.rl"), embedder=embedder, llm=llm, config=config)
    await memory.setup()
    # end::memory[]

    chat = Scope("alice", conversation_id="trip-planning")
    await memory.remember(chat, [
        {"role": "user", "content": "Our budget for Lisbon is $6,200."},
        {"role": "user", "content": "I always take a window seat."},
    ])
    result = await memory.flush()
    print("distill wrote", result.stage("distill").written)
    found = await memory.search("Where do I like to sit?", Scope("alice"), kinds=["message", "fact", "preference"], k=2)
    for hit in found.hits:
        if hit.kind == "message":
            print(hit.kind, hit.legs, "|", hit.item.content)
        elif hit.kind == "preference":
            print(hit.kind, hit.legs, "|", hit.item.preference)
        else:
            print(hit.kind, hit.legs, "|", hit.item.text)

    await memory.close()


asyncio.run(main())
