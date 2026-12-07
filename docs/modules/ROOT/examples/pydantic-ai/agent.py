"""A Pydantic AI agent with memory: the memory gives the run its context, and the run is stored."""

import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore
from neo4j_agent_memory_pydantic_ai import MemoryCapability
from pydantic_ai import Agent

from models import model


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    try:
        await memory.setup()
        # What Alice said in an earlier conversation.
        await memory.remember(Scope("alice", conversation_id="trip-planning"), [
            {"role": "user", "content": "I'm planning a trip to Lisbon in May with my partner Bob."},
            {"role": "user", "content": "Our budget is $6,200 for the whole trip."},
        ])

        # tag::agent[]
        scope = Scope("alice", conversation_id="lisbon-hotels")
        agent = Agent(
            model,
            instructions="You help Alice plan her trips.",
            capabilities=[MemoryCapability(memory, scope)],
        )
        result = await agent.run("Which hotels in Lisbon fit our budget?")
        print(result.output)
        # end::agent[]

        # tag::stored[]
        conversation = await memory.short_term.get_conversation(scope)
        for message in conversation.messages:
            print(f"{message.role}: {message.content}")
        # end::stored[]
    finally:
        await memory.close()


asyncio.run(main())
