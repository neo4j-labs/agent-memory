"""Switch on the Entities section of the context: what the memory holds about the people,
places and things a question names. It needs no model and no Graph Data Science.

Run trip_planning.py first: it writes ./memory.rl.
"""

import asyncio

from neo4j_agent_memory import Memory, MemoryConfig, Scope
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    # tag::config[]
    config = MemoryConfig().with_values({"context.entities": True})
    memory = Memory(await RelateStore.open("./memory.rl"), config=config)
    await memory.setup()
    # end::config[]

    # tag::context[]
    context = await memory.context("Is Casa do Rio in Lisbon?", Scope("alice"))
    print([section.name for section in context.sections])
    print()
    print(context.section("entities").text)
    # end::context[]

    # tag::reports[]
    print()
    for report in context.legs:
        if report.kind == "entity":
            print(report.kind, report.leg, report.status, report.hits)
    # end::reports[]

    # tag::share[]
    print()
    for share in (0.15, 0.5):
        config = MemoryConfig().with_values({"context.entities": True, "context.entities_share": share})
        context = await Memory(memory.store, config=config).context("Is Casa do Rio in Lisbon?", Scope("alice"),
                                                                    token_budget=300)
        print(share, [section.name for section in context.sections])
    # end::share[]

    await memory.close()


asyncio.run(main())
