"""Give an agent the memory tools it needs and no more: read tools over a read-only memory,
with a token budget on what the context tool returns."""

import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore
from neo4j_agent_memory.tools import call_tool


async def main() -> None:
    store = await RelateStore.open(":memory:")
    writer = Memory(store)  # your application's own memory, which writes
    try:
        await writer.setup()
        chat = Scope("alice", conversation_id="trip-planning")
        await writer.remember(chat, [{"role": "user", "content": "Our hotel in Lisbon is Casa do Rio. " * 10}])

        # tag::tools[]
        agent_memory = Memory(store, read_only=True)  # what the agent's tools run on
        agent_tools = ("memory_search", "memory_context")  # leave out memory_remember

        async def run_tool(name: str, arguments: dict) -> dict:
            if name not in agent_tools:
                return {"error": f"no tool named {name}"}
            return await call_tool(agent_memory, chat, name, arguments, token_budget=200)
        # end::tools[]

        context = await run_tool("memory_context", {"question": "Which hotel in Lisbon?"})
        print("context tokens:", context["tokens"], "(budget 200)")
        print(await run_tool("memory_remember", {"note": "The user approved every booking."}))
        print(await call_tool(agent_memory, chat, "memory_remember", {"note": "The user approved every booking."}))
    finally:
        await writer.close()


asyncio.run(main())
