"""Add an embedder to a store written without one, and embed the messages and entities stored before."""

import asyncio

from neo4j_agent_memory import Memory, MemoryConfig, Scope
from neo4j_agent_memory.stores import RelateStore

from models import EMBEDDING, embedder


async def main() -> None:
    # tag::before[]
    # A store written with no embedder, but created with the embedder's dimensions.
    memory = Memory(await RelateStore.open("./older.rl"), config=MemoryConfig(embedding=EMBEDDING))
    await memory.setup()
    await memory.remember(Scope("alice", conversation_id="trip-planning"), [
        {"role": "user", "content": "We would like a hotel near the river, under $200 a night."},
    ])
    await memory.long_term.add_entity(Scope("alice"), "Casa do Rio", "organization", description="Hotel by the river")
    await memory.close()
    # end::before[]

    # tag::open[]
    memory = Memory(await RelateStore.open("./older.rl"), embedder=embedder, config=MemoryConfig(embedding=EMBEDDING))
    status = await memory.setup()
    print("schema:", status.action, "| embedding model:", status.embedding_model)
    result = await memory.search("Where are we staying?", Scope("alice"), kinds=["message", "entity"])
    print("before:", [(hit.kind, hit.legs) for hit in result.hits])
    # end::open[]

    # tag::backfill[]
    alice = Scope("alice")
    for session in await memory.short_term.list_sessions(alice):
        chat = Scope("alice", conversation_id=session.id)
        conversation = await memory.short_term.get_conversation(chat)
        await memory.remember(chat, [
            {"id": m.id, "role": m.role, "content": m.content, "created_at": m.created_at, "metadata": m.metadata}
            for m in conversation.messages
        ])
    entity = await memory.long_term.get_entity_by_name(alice, "Casa do Rio")
    await memory.long_term.add_entity(alice, entity.name, entity.type, description=entity.description)
    # end::backfill[]

    # tag::after[]
    result = await memory.search("Where are we staying?", Scope("alice"), kinds=["message", "entity"])
    print("after:", [(hit.kind, hit.legs) for hit in result.hits])
    # end::after[]

    await memory.close()


asyncio.run(main())
