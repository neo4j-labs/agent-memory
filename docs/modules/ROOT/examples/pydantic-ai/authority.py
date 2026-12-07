"""Where the memory context reaches the model: in the user's turn by default, or as instructions."""

import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore
from neo4j_agent_memory_pydantic_ai import MemoryCapability
from pydantic_ai import Agent

from models import model


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    try:
        scope = Scope("alice", conversation_id="lisbon-budget")
        # tag::authority[]
        for authority in ("user", "operator"):
            capability = MemoryCapability(memory, scope, tools=(), store=False, trace=False, authority=authority)
            agent = Agent(model, instructions="You help Alice plan her trips.", capabilities=[capability])
            result = await agent.run("What is our budget?")
            request = result.all_messages()[0]
            print(f"--- authority={authority!r}")
            print("instructions:", request.instructions)
            for part in request.parts:
                print(f"{part.part_kind}:", part.content)
        # end::authority[]
    finally:
        await memory.close()


asyncio.run(main())
