"""What happens when the model, or your program, makes a mistake with a memory tool.

Run trip_planning.py first: it writes ./memory.rl.
"""

import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore
from neo4j_agent_memory.tools import call_tool


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    try:
        await memory.setup()
        scope = Scope("alice", conversation_id="restaurants")
        # tag::mistakes[]
        # The model's mistake comes back as a result it can read.
        print(await call_tool(memory, scope, "memory_search", {"query": "budget", "user": "bob"}))

        # Your program's mistake raises: a write tool needs a conversation in the scope.
        try:
            await call_tool(memory, Scope("alice"), "memory_remember", {"note": "Bob is allergic to nuts."})
        except ValueError as error:
            print("ValueError:", error)
        # end::mistakes[]
    finally:
        await memory.close()


asyncio.run(main())
