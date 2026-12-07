"""The memory tools, with the scope taken from each run's dependencies."""

import asyncio
from dataclasses import dataclass

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore
from neo4j_agent_memory_pydantic_ai import MemoryCapability
from pydantic_ai import Agent

from models import model


# tag::deps[]
@dataclass
class Deps:
    user_id: str
    conversation_id: str


def scope_of(deps: Deps) -> Scope:
    return Scope(deps.user_id, conversation_id=deps.conversation_id)
# end::deps[]


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    try:
        # tag::agent[]
        agent = Agent(
            model,
            deps_type=Deps,
            instructions="You help Alice plan her trips.",
            capabilities=[MemoryCapability(memory, scope_of)],
        )
        deps = Deps("alice", "lisbon-restaurants")
        # end::agent[]

        # tag::tools[]
        for prompt in ("Remember that Bob is vegetarian.", "Look up Bob's diet."):
            result = await agent.run(prompt, deps=deps)
            for message in result.new_messages():
                for part in message.parts:
                    if part.part_kind == "tool-call":
                        print("call:  ", part.tool_name, part.args_as_dict())
                    elif part.part_kind == "tool-return":
                        print("return:", part.content)
            print("output:", result.output)
        # end::tools[]
    finally:
        await memory.close()


asyncio.run(main())
