import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    await memory.setup()

    # tag::search[]
    result = await memory.search("budget", Scope("alice"), kinds=["message"])
    for hit in result.hits:
        print(hit.legs, hit.item.role, "|", hit.item.content)
    # end::search[]

    # tag::legs[]
    for leg in result.skipped():
        print(leg.leg, "leg skipped:", leg.reason)
    # end::legs[]

    await memory.close()


asyncio.run(main())
