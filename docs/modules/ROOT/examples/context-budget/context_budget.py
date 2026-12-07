"""Assemble a context for a question within a token budget, from the trip-planning memory.

Run trip_planning.py first: it writes ./memory.rl. No model is needed.
"""

import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore

QUESTION = "What is our budget, and which hotel by the river did you book?"


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    await memory.setup()

    # tag::budget[]
    context = await memory.context(QUESTION, Scope("alice"), token_budget=80)
    print(context.text)
    print()
    print("sections:", [section.name for section in context.sections])
    print("estimated tokens:", context.tokens, "of", context.token_budget)
    # end::budget[]

    # tag::lines[]
    print()
    for line in context.section("excerpts").lines:
        print(line.kind, line.whole, line.sources)
    # end::lines[]

    await memory.close()


asyncio.run(main())
