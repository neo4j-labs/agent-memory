"""The running example of the documentation: what a trip-planning assistant remembers
about two users, Alice and her partner Bob, who are planning a trip to Lisbon.

It needs no model and no server: every item is written explicitly, on embedded Relate.
The sample graph that the documentation's live Cypher blocks query is this program's
store, exported at build time.

Run it with `python trip_planning.py`; it writes ./memory.rl.
"""

import asyncio
from datetime import datetime, timedelta, timezone

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore

START = datetime(2026, 4, 2, 9, 0, tzinfo=timezone.utc)


def messages(start, turns):
    """Message mappings, one minute apart from `start`."""
    return [
        {"role": role, "content": content, "created_at": start + timedelta(minutes=i)}
        for i, (role, content) in enumerate(turns)
    ]


async def build(memory: Memory) -> None:
    alice = Scope("alice")
    trip = Scope("alice", conversation_id="trip-planning")
    food = Scope("alice", conversation_id="restaurants")
    bob = Scope("bob")
    day_trip = Scope("bob", conversation_id="day-trip")

    # tag::conversations[]
    await memory.remember(trip, messages(START, [
        ("user", "I'm planning a trip to Lisbon in May with my partner Bob. Our budget is $6,200."),
        ("assistant", "Lovely. Lisbon in May for two, with a budget of $6,200. Shall I look for flights first?"),
        ("user", "Yes. We prefer TAP Air Portugal, and I always take a window seat."),
        ("assistant", "Noted: TAP Air Portugal, window seats. Do you have a neighbourhood in mind?"),
        ("user", "Somewhere near the river, under $200 a night."),
        ("assistant", "I booked Casa do Rio in Cais do Sodré, $180 a night, by the river."),
    ]))
    await memory.remember(food, messages(START + timedelta(days=3), [
        ("user", "Can you suggest restaurants in Lisbon? I'm vegetarian."),
        ("assistant", "Try Ao 26 Vegan Food Project in Chiado, and Prado for seasonal dishes."),
        ("user", "Bob loves custard tarts, so add a bakery in Belém. And good news: our budget is now $7,000."),
    ]))
    await memory.remember(day_trip, messages(START + timedelta(days=6), [
        ("user", "Alice and I will be in Lisbon in May. Can you book Pena Palace in Sintra for 12 May?"),
        ("assistant", "Pena Palace is sold out on 12 May. There are tickets for 13 May: shall I book those?"),
        ("user", "Yes, 13 May. I prefer an aisle seat on the train."),
        ("assistant", "Booked two tickets for Pena Palace on 13 May."),
    ]))
    # end::conversations[]

    # tag::entities[]
    person, place, org = "person", "location", "organization"
    alice_e = await memory.long_term.add_entity(alice, "Alice", person, description="The user")
    bob_e = await memory.long_term.add_entity(alice, "Bob", person, description="Alice's partner")
    lisbon = await memory.long_term.add_entity(alice, "Lisbon", place, description="Capital of Portugal")
    portugal = await memory.long_term.add_entity(alice, "Portugal", place)
    tap = await memory.long_term.add_entity(alice, "TAP Air Portugal", org, description="Portugal's flag carrier")
    hotel = await memory.long_term.add_entity(alice, "Casa do Rio", org, description="Hotel in Cais do Sodré")
    belem = await memory.long_term.add_entity(alice, "Belém", place, description="Riverside district of Lisbon")

    await memory.long_term.add_relationship(alice, alice_e.id, bob_e.id, "KNOWS")
    await memory.long_term.add_relationship(alice, lisbon.id, portugal.id, "LOCATED_IN")
    await memory.long_term.add_relationship(alice, belem.id, lisbon.id, "LOCATED_IN")
    await memory.long_term.add_relationship(alice, hotel.id, lisbon.id, "LOCATED_IN")
    await memory.long_term.add_relationship(alice, tap.id, portugal.id, "SUBSIDIARY_OF")
    await memory.long_term.add_relationship(alice, alice_e.id, lisbon.id, "TRAVELS_TO")  # stored as RELATED_TO
    # end::entities[]

    # tag::bob-entities[]
    # Bob's memory is separate from Alice's: his own entities, even for the same people and places.
    bob_self = await memory.long_term.add_entity(bob, "Bob", person, description="The user")
    bob_alice = await memory.long_term.add_entity(bob, "Alice", person, description="Bob's partner")
    sintra = await memory.long_term.add_entity(bob, "Sintra", place, description="Town in the hills near Lisbon")
    pena = await memory.long_term.add_entity(bob, "Pena Palace", place, description="Palace above Sintra")
    await memory.long_term.add_relationship(bob, bob_self.id, bob_alice.id, "KNOWS")
    await memory.long_term.add_relationship(bob, pena.id, sintra.id, "LOCATED_IN")
    # end::bob-entities[]

    # tag::statements[]
    await memory.long_term.add_fact(trip, "Alice", "HAS_BUDGET", "$6,200 for the Lisbon trip")
    await memory.long_term.add_fact(trip, "Alice", "TRAVELS_WITH", "Bob")
    await memory.long_term.add_fact(food, "Alice", "IS", "vegetarian")
    await memory.long_term.add_preference(alice, "travel", "Prefers window seats", context="Flights")
    await memory.long_term.add_preference(alice, "travel", "Prefers TAP Air Portugal")
    await memory.long_term.add_preference(alice, "food", "Vegetarian restaurants")
    # end::statements[]

    # tag::changed-fact[]
    # The budget changed. Both facts are kept, each with the time it was said, and the earlier
    # one is not marked as replaced: the reconciliation write stage marks replaced statements,
    # and it covers only statements an LLM distilled from messages.
    await memory.long_term.add_fact(food, "Alice", "HAS_BUDGET", "$7,000 for the Lisbon trip")
    # end::changed-fact[]

    # tag::bob-statements[]
    await memory.long_term.add_fact(day_trip, "Bob", "VISITS", "Pena Palace on 13 May")
    await memory.long_term.add_preference(bob, "travel", "Prefers aisle seats", context="Trains")
    # end::bob-statements[]

    # tag::shared[]
    # The shared scope, Scope(""), belongs to no user: only a read with Scope("") sees it.
    await memory.long_term.add_fact(Scope(""), "Lisbon Card", "INCLUDES", "free public transport in Lisbon")
    # end::shared[]

    # tag::trace[]
    trace = await memory.reasoning.start_trace(trip, "Find a hotel in Lisbon near the river under $200 a night")
    step = await memory.reasoning.add_step(trip, trace.id, thought="Search riverside hotels", action="hotel_search")
    await memory.reasoning.record_tool_call(
        trip, step.id, "hotel_search", {"city": "Lisbon", "max_price": 200, "near": "river"},
        result=["Casa do Rio ($180)", "Hotel Avenida ($150)"], duration_ms=140,
    )
    step = await memory.reasoning.add_step(trip, trace.id, thought="Book the one by the river", action="book_hotel")
    await memory.reasoning.record_tool_call(trip, step.id, "book_hotel", {"hotel": "Casa do Rio", "nights": 5},
                                            result={"confirmation": "CR-2817"}, duration_ms=310)
    await memory.reasoning.complete_trace(trip, trace.id, outcome="Booked Casa do Rio", success=True)
    await memory.reasoning.record_decision(
        trip, chosen="Casa do Rio", alternatives=["Hotel Avenida"], reason="it is by the river and under budget",
        entities=[hotel.id], trace_id=trace.id,
    )
    # end::trace[]

    # tag::failed-trace[]
    failed = await memory.reasoning.start_trace(day_trip, "Book two Pena Palace tickets for 12 May")
    step = await memory.reasoning.add_step(day_trip, failed.id, thought="Book the tickets", action="book_tickets",
                                           observation="Sold out on 12 May")
    await memory.reasoning.record_tool_call(
        day_trip, step.id, "book_tickets", {"site": "Pena Palace", "day": "12 May", "tickets": 2},
        status="error", error="Sold out on 12 May", duration_ms=95,
    )
    await memory.reasoning.complete_trace(day_trip, failed.id, outcome="No tickets left on 12 May", success=False)
    await memory.reasoning.record_decision(
        day_trip, chosen="Pena Palace on 13 May", alternatives=["Pena Palace on 12 May"],
        reason="12 May was sold out", entities=[pena.id], trace_id=failed.id,
    )
    # end::failed-trace[]


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    await memory.setup()
    await build(memory)
    for user in ("alice", "bob"):
        sessions = await memory.short_term.list_sessions(Scope(user))
        print(user, sorted(s.id for s in sessions))
    await memory.close()


if __name__ == "__main__":
    asyncio.run(main())
