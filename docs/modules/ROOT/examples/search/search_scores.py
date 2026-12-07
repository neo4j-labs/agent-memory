"""Print each hit's score from each leg that found it.

Run trip_planning.py first: it writes ./memory.rl. No model is needed.
"""

import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    await memory.setup()

    # tag::search[]
    result = await memory.search("budget", Scope("alice"), kinds=["fact"])
    for hit in result.hits:
        print({leg: round(score, 3) for leg, score in hit.scores.items()}, "|", hit.item.text)
    # end::search[]

    await memory.close()


asyncio.run(main())
