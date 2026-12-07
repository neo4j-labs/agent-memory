"""Search one conversation's messages, and the facts of its user, and print what each leg did.

Run trip_planning.py first: it writes ./memory.rl. No model is needed.
"""

import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore

# The field that holds the text of each kind's item.
TEXT = {"message": "content", "fact": "text", "preference": "preference", "entity": "name", "trace": "task"}


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    await memory.setup()

    # tag::search[]
    in_restaurants = Scope("alice", conversation_id="restaurants")
    result = await memory.search("budget", in_restaurants, kinds=["message", "fact"])
    for hit in result.hits:
        print(hit.kind, "|", getattr(hit.item, TEXT[hit.kind]))
    # end::search[]

    # tag::reports[]
    print()
    for report in result.legs:
        print(report.kind, report.leg, report.status, report.hits, report.reason)
    # end::reports[]

    await memory.close()


asyncio.run(main())
