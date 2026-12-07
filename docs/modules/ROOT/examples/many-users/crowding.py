"""Measure when other users' matches crowd one user's own match out of a fulltext search,
how the leg's report says so, and what search.fulltext_max_fetch does about it."""

import asyncio

from neo4j_agent_memory import Memory, MemoryConfig, Scope, SearchConfig
from neo4j_agent_memory.stores import RelateStore


def fulltext(result):
    leg = next(leg for leg in result.legs if leg.leg == "fulltext")
    crowded = ", crowded" if leg.crowded else ""
    return f"{len(result.hits)} hit(s); fulltext leg {leg.status}, {leg.hits} hit(s){crowded}"


async def main() -> None:
    store = await RelateStore.open(":memory:")
    memory = Memory(store)
    try:
        await memory.setup()
        alice = Scope("alice", conversation_id="trip-planning")
        await memory.remember(alice, [{"role": "user", "content": "Our hotel in Lisbon is Casa do Rio."}])

        # tag::measure[]
        others = 0
        for target in (0, 60, 120):
            while others < target:  # each other user stores one message that matches better
                scope = Scope(f"user-{others}", conversation_id=f"chat-{others}")
                await memory.remember(scope, [{"role": "user", "content": "Lisbon hotel, Lisbon hotel, Lisbon hotel."}])
                others += 1
            result = await memory.search("Lisbon hotel", Scope("alice"), kinds=["message"])
            print(f"{others:>3} other users: {fulltext(result)}")
        # end::measure[]

        # tag::max-fetch[]
        deeper = Memory(store, config=MemoryConfig(search=SearchConfig(fulltext_max_fetch=10_000)))
        result = await deeper.search("Lisbon hotel", Scope("alice"), kinds=["message"])
        print(f"fulltext_max_fetch=10_000: {fulltext(result)}")
        # end::max-fetch[]
    finally:
        await memory.close()


asyncio.run(main())
