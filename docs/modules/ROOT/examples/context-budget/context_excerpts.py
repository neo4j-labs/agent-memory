"""Cut the user's long messages to excerpts, so that more messages fit the budget.

Run trip_planning.py first: it writes ./memory.rl. No model is needed.
"""

import asyncio

from neo4j_agent_memory import Memory, MemoryConfig, Scope
from neo4j_agent_memory.stores import RelateStore

QUESTION = "What is our budget, and which hotel by the river did you book?"


async def main() -> None:
    # tag::config[]
    config = MemoryConfig().with_values({"context.user_excerpt_chars": 40})
    memory = Memory(await RelateStore.open("./memory.rl"), config=config)
    await memory.setup()
    # end::config[]

    # tag::excerpts[]
    context = await memory.context(QUESTION, Scope("alice"), token_budget=80)
    print(context.text)
    print()
    print([line.whole for line in context.section("excerpts").lines])
    # end::excerpts[]

    await memory.close()


asyncio.run(main())
