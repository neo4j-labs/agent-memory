"""Bind the memory tools to a scope, and run tool calls as a model returns them.

Run trip_planning.py first: it writes ./memory.rl.
"""

import asyncio
import json

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore
from neo4j_agent_memory.tools import call_tool


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    try:
        await memory.setup()
        # tag::bind[]
        # Your program decides whose memory this is: the signed-in user and the current conversation.
        scope = Scope("alice", conversation_id="restaurants")

        # A tool call as a model returns it: a tool name and its arguments as JSON text.
        name, arguments = "memory_search", json.loads('{"query": "budget"}')

        everywhere = await call_tool(memory, scope, name, arguments)  # read="user", the default
        here = await call_tool(memory, scope, name, arguments, read="conversation")
        # end::bind[]

        # tag::session[]
        from neo4j_agent_memory import Principal, SessionContext
        from neo4j_agent_memory.spaces import grants_user

        context = SessionContext(
            session_id="restaurants", user_id="alice", agent_id="",
            origin=memory.origin, principal=Principal("alice", "human"),
            grants=grants_user("alice"),
        )
        result = await call_tool(memory, context, name, arguments)
        # end::session[]
        assert result == everywhere
        for label, result in (("read='user'", everywhere), ("read='conversation'", here)):
            print(label)
            for hit in result["results"]:
                print("  ", hit["kind"], "|", hit["text"])
    finally:
        await memory.close()


asyncio.run(main())
