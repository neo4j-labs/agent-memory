import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    status = await memory.setup()
    print("schema:", status.action)

    # tag::remember[]
    chat = Scope("alice", conversation_id="trip-planning")
    stored = await memory.remember(chat, [
        {"id": "kg-1", "role": "user", "content": "I'm planning a trip to Lisbon in May with my partner Bob. Our budget is $6,200."},
        {"id": "kg-2", "role": "assistant", "content": "Lovely. Lisbon in May for two, with a budget of $6,200. Shall I look for flights first?"},
        {"id": "kg-3", "role": "user", "content": "Yes. We prefer TAP Air Portugal, and I always take a window seat."},
        {"id": "kg-4", "role": "assistant", "content": "Noted: TAP Air Portugal, window seats. Do you have a neighbourhood in mind?"},
        {"id": "kg-5", "role": "user", "content": "Somewhere near the river, under $200 a night."},
        {"id": "kg-6", "role": "assistant", "content": "I booked Casa do Rio in Cais do Sodré, $180 a night, by the river."},
    ])
    print("stored", len(stored), "messages in", chat.conversation_id)
    # end::remember[]

    await memory.close()


asyncio.run(main())
