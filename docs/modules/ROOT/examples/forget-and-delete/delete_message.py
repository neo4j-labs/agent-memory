"""Delete one message, and check that it is gone."""

import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    try:
        # tag::delete[]
        trip = Scope("alice", conversation_id="trip-planning")
        deleted = await memory.short_term.delete_message(trip, "trip-2")
        print("deleted:", deleted)
        again = await memory.short_term.delete_message(trip, "trip-2")  # nothing left to delete
        print("deleted again:", again)
        # end::delete[]

        # tag::check[]
        conversation = await memory.short_term.get_conversation(trip)
        print("left in trip-planning:", [m.id for m in conversation.messages])
        hits = await memory.search("passport", Scope("alice"), kinds=["message"])
        print("search for 'passport':", len(hits.hits), "hits")
        # end::check[]
    finally:
        await memory.close()


asyncio.run(main())
