"""Continue a stored conversation: load its history and give it to the next run."""

import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore
from neo4j_agent_memory_pydantic_ai import MemoryCapability, load_history
from pydantic_ai import Agent

from models import model


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    try:
        scope = Scope("alice", conversation_id="lisbon-hotels")
        agent = Agent(
            model,
            instructions="You help Alice plan her trips.",
            capabilities=[MemoryCapability(memory, scope)],
        )

        # tag::history[]
        history = await load_history(memory, scope)
        print("loaded:", [type(message).__name__ for message in history])
        result = await agent.run("And for four nights instead of five?", message_history=history)
        print(result.output)
        # end::history[]

        # tag::count[]
        conversation = await memory.short_term.get_conversation(scope)
        print(conversation.message_count, "messages stored")
        # end::count[]
    finally:
        await memory.close()


asyncio.run(main())
