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
    partner = await memory.long_term.add_fact(trip, "Alice", "TRAVELS_WITH", "Bob")
    for fact in (budget, partner):
        print("fact |", fact.text, "| said in", fact.conversation_id)
    # end::facts[]

    # tag::preferences[]
    seat = await memory.long_term.add_preference(alice, "travel", "Prefers window seats", context="Flights")
    airline = await memory.long_term.add_preference(alice, "travel", "Prefers TAP Air Portugal")
    for preference in (seat, airline):
        print("preference |", preference.category, "|", preference.preference)
    # end::preferences[]

    await memory.close()


asyncio.run(main())
