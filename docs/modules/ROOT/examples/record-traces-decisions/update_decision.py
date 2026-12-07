"""Record a decision with an id of your own, record it again to update it, then change only its outcome."""

import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    await memory.setup()
    trip = Scope("alice", conversation_id="trip-planning")

    # tag::update[]
    hotel = await memory.long_term.add_entity(Scope("alice"), "Casa do Rio", "organization")
    first = await memory.reasoning.record_decision(
        trip, decision_id="alice-hotel", chosen="Casa do Rio", alternatives=["Hotel Avenida"],
        reason="it is by the river and under budget", entities=[hotel.id],
    )
    later = await memory.reasoning.record_decision(
        trip, decision_id="alice-hotel", chosen="Casa do Rio", alternatives=["Hotel Avenida"],
        reason="it is by the river and under budget", entities=[hotel.id], outcome="Stayed five nights",
    )
    print(first.id == later.id, "|", later.outcome)
    forgot = await memory.reasoning.record_decision(trip, decision_id="alice-hotel", chosen="Casa do Rio")
    print(forgot.alternatives, forgot.reason, forgot.outcome)
    # end::update[]

    # tag::outcome[]
    await memory.reasoning.record_decision(
        trip, decision_id="alice-train", chosen="the morning train", alternatives=["the night bus"],
        reason="it arrives before check-in",
    )
    changed = await memory.reasoning.set_decision_outcome(trip, "alice-train", "Arrived at noon")
    print(changed.alternatives, "|", changed.reason, "|", changed.outcome)
    # end::outcome[]

    await memory.close()


asyncio.run(main())
