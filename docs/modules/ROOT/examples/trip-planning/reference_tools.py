"""Run memory tools the way an agent's model calls them, on the trip-planning memory.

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
        # tag::tools[]
        scope = Scope("alice", conversation_id="trip-planning")  # bound by your program, never by the model
        found = await call_tool(memory, scope, "memory_search", {"query": "budget", "limit": 2})
        for result in found["results"]:
            print(result["kind"], "|", result["text"])
        context = await call_tool(memory, scope, "memory_context", {"question": "Where is Alice staying?"})
        print(context["tokens"], "tokens; first line:", context["context"].splitlines()[0])
        refused = await call_tool(memory, scope, "memory_search", {"query": "budget", "limit": 50})
        print(refused)
        # end::tools[]
    finally:
        await memory.close()


asyncio.run(main())
