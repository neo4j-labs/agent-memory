"""Write Alice's facts and preferences, then find them again."""

import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    await memory.setup()
    alice = Scope("alice")
    trip = Scope("alice", conversation_id="trip-planning")

    # tag::facts[]
    budget = await memory.long_term.add_fact(trip, "Alice", "HAS_BUDGET", "$6,200 for the Lisbon trip")
    print(budget.text, "|", budget.conversation_id)
    # end::facts[]

    # tag::preferences[]
    seats = await memory.long_term.add_preference(alice, "travel", "Prefers window seats", context="Flights")
    await memory.long_term.add_preference(alice, "food", "Vegetarian restaurants")
    print(seats.category, "|", seats.preference, "|", seats.context, "|", seats.conversation_id)
    # end::preferences[]

    # tag::duplicate[]
    await memory.long_term.add_fact(trip, "Alice", "HAS_BUDGET", "$6,200 for the Lisbon trip")
    found = await memory.long_term.search_facts(alice, "budget")
    print(len(found.hits), "facts:", [hit.item.text for hit in found.hits])
    # end::duplicate[]

    # tag::search[]
    found = await memory.long_term.search_preferences(alice, "seats", category="travel")
    print([hit.item.preference for hit in found.hits])
    # end::search[]

    await memory.close()


asyncio.run(main())
