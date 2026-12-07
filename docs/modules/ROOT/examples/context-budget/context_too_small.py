"""A budget too small for any line: an empty context, and no error.

Run trip_planning.py first: it writes ./memory.rl. No model is needed.
"""

import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore

QUESTION = "What is our budget, and which hotel by the river did you book?"


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    await memory.setup()

    # tag::too-small[]
    context = await memory.context(QUESTION, Scope("alice"), token_budget=10)
    print(repr(context.text), context.sections, context.tokens)
    # end::too-small[]

    await memory.close()


asyncio.run(main())
