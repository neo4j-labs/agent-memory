"""Store a run yourself with save_messages(), and offer the memory tools without the capability."""

import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore
from neo4j_agent_memory_pydantic_ai import MemoryCapability, load_history, memory_toolset, save_messages
from pydantic_ai import Agent

from models import model


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    try:
        scope = Scope("alice", conversation_id="lisbon-day-trips")
        # tag::save[]
        agent = Agent(model, capabilities=[MemoryCapability(memory, scope, store=False)])
        result = await agent.run("Is Sintra worth a day trip?")
        print("saved:", await save_messages(memory, scope, result.new_messages()))
        print("saved again:", await save_messages(memory, scope, result.new_messages()))
        print("saved from the history:", await save_messages(memory, scope, await load_history(memory, scope)))
        conversation = await memory.short_term.get_conversation(scope)
        print(conversation.message_count, "messages stored")
        # end::save[]

        # tag::toolset[]
        agent = Agent(model, toolsets=[memory_toolset(memory, scope, include=["memory_search"])])
        result = await agent.run("Look up our budget.")
        print("output:", result.output)
        # end::toolset[]
    finally:
        await memory.close()


asyncio.run(main())
