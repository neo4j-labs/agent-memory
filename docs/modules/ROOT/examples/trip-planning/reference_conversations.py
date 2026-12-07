"""List a user's conversations and read one back, on the trip-planning memory.

Run trip_planning.py first: it writes ./memory.rl.
"""

import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    try:
        await memory.setup()
        # tag::list[]
        for conversation in await memory.short_term.list_sessions(Scope("alice")):
            print(conversation.id, conversation.message_count, "messages")
        # end::list[]
        # tag::get[]
        conversation = await memory.short_term.get_conversation(Scope("alice", conversation_id="restaurants"), limit=2)
        for message in conversation.messages:
            print(message.index, message.role, "|", message.content)
        # end::get[]
    finally:
        await memory.close()


asyncio.run(main())
