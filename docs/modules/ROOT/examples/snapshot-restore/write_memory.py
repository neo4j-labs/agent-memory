"""Write a small memory to ./memory.rl to take snapshots of."""

import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    try:
        await memory.setup()
        trip = Scope("alice", conversation_id="trip-planning")
        await memory.remember(trip, [
            {"role": "user", "content": "I'm planning a trip to Lisbon in May with my partner Bob."},
            {"role": "assistant", "content": "Lovely. What budget do you have in mind?"},
        ])
        await memory.long_term.add_fact(trip, "Alice", "HAS_BUDGET", "$6,200 for the Lisbon trip")
        await memory.long_term.add_preference(Scope("alice"), "travel", "Prefers window seats")
        print("wrote alice's memory to ./memory.rl")
    finally:
        await memory.close()


asyncio.run(main())
