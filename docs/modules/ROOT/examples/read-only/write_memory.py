"""Write a small memory to ./memory.rl for a read-only reader to open."""

import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    try:
        await memory.setup()
        trip = Scope("alice", conversation_id="trip-planning")
        await memory.remember(trip, [
            {"role": "user", "content": "I'm planning a trip to Lisbon in May with my partner Bob. Our budget is $6,200."},
            {"role": "assistant", "content": "Lovely. Lisbon in May for two, with a budget of $6,200."},
        ])
        await memory.long_term.add_fact(trip, "Alice", "HAS_BUDGET", "$6,200 for the Lisbon trip")
        print("wrote alice's memory to ./memory.rl")
    finally:
        await memory.close()


asyncio.run(main())
