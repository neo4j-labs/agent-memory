"""Store Alice's messages: a batch with remember(), then one more with add_message()."""

import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    await memory.setup()

    # tag::many[]
    chat = Scope("alice", conversation_id="trip-planning")
    stored = await memory.remember(chat, [
        {"role": "user", "content": "I'm planning a trip to Lisbon in May with my partner Bob."},
        {"role": "assistant", "content": "Lovely. What budget do you have in mind?"},
    ])
    for message in stored:
        print(message.index, message.role, message.id)
    # end::many[]

    # tag::one[]
    message = await memory.short_term.add_message(chat, "user", "Our budget is $6,200.")
    print(message.index, message.role, message.content)
    # end::one[]

    # tag::read[]
    conversation = await memory.short_term.get_conversation(chat)
    print(conversation.id, conversation.message_count, "messages")
    # end::read[]

    await memory.close()


asyncio.run(main())
