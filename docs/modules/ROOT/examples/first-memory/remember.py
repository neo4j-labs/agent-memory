import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    # tag::open[]
    memory = Memory(await RelateStore.open("./memory.rl"))
    status = await memory.setup()
    print("schema:", status.action)
    # end::open[]

    # tag::remember[]
    chat = Scope(user_id="alice", conversation_id="trip-planning")
    stored = await memory.remember(chat, [
        {"id": "alice-trip-1", "role": "user", "content": "I'm planning a trip to Lisbon in May with my partner Bob."},
        {"id": "alice-trip-2", "role": "assistant", "content": "Lovely. What budget do you have in mind?"},
        {"id": "alice-trip-3", "role": "user", "content": "Our budget is $6,200, and we would like a hotel near the river."},
        {"id": "alice-trip-4", "role": "assistant", "content": "Noted: Lisbon in May for two, $6,200, a hotel by the river."},
    ])
    print("stored", len(stored), "messages in", chat.conversation_id)
    # end::remember[]

    await memory.close()


asyncio.run(main())
