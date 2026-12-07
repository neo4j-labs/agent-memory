"""A write to a new store before setup() is refused, and setup() then sets the store up as usual."""

import asyncio

from neo4j_agent_memory import Memory, SchemaError, Scope
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    memory = Memory(await RelateStore.open("./no-setup.rl"))
    try:
        # tag::mistake[]
        chat = Scope("alice", conversation_id="trip-planning")
        message = {"role": "user", "content": "I'm planning a trip to Lisbon."}
        try:
            await memory.remember(chat, [message])  # no setup() yet
        except SchemaError as error:
            print("remember refused:", error)
        print("setup:", (await memory.setup()).action)
        await memory.remember(chat, [message])
        print("remember: stored")
        # end::mistake[]
    finally:
        await memory.close()


asyncio.run(main())
