"""Open a Relate store file, use it, close it, and open it again."""

import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    chat = Scope("alice", conversation_id="trip-planning")

    # tag::open[]
    store = await RelateStore.open("./memory.rl")  # created if it does not exist
    memory = Memory(store)
    try:
        status = await memory.setup()
        print("schema:", status.action, "in", store.path)
        await memory.remember(chat, [{"role": "user", "content": "I'm planning a trip to Lisbon in May."}])
    finally:
        await memory.close()  # closes the store and releases the file
    # end::open[]

    # tag::reopen[]
    memory = Memory(await RelateStore.open("./memory.rl"))
    try:
        status = await memory.setup()
        conversation = await memory.short_term.get_conversation(chat)
        print("schema:", status.action, "-", len(conversation.messages), "message in", conversation.id)
    finally:
        await memory.close()
    # end::reopen[]


asyncio.run(main())
