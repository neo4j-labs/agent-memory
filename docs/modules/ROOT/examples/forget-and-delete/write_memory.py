"""Write Alice's and Bob's memory to ./memory.rl: two conversations for Alice, one for Bob."""

import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    try:
        await memory.setup()
        alice = Scope("alice")
        trip = Scope("alice", conversation_id="trip-planning")
        food = Scope("alice", conversation_id="restaurants")
        day_trip = Scope("bob", conversation_id="day-trip")
        await memory.remember(trip, [
            {"id": "trip-1", "role": "user", "content": "I'm planning a trip to Lisbon in May with my partner Bob."},
            {"id": "trip-2", "role": "user", "content": "My passport number is X1234567."},
            {"id": "trip-3", "role": "assistant", "content": "Noted. Shall I look for flights?"},
        ])
        await memory.remember(food, [
            {"id": "food-1", "role": "user", "content": "Can you suggest restaurants in Lisbon? I'm vegetarian."},
        ])
        await memory.remember(day_trip, [
            {"id": "day-1", "role": "user", "content": "Book Pena Palace in Sintra for 13 May."},
        ])
        await memory.long_term.add_entity(alice, "Lisbon", "location", description="Capital of Portugal")
        await memory.long_term.add_fact(food, "Alice", "IS", "vegetarian")
        await memory.long_term.add_preference(alice, "travel", "Prefers window seats")
        print("wrote the memories of alice and bob to ./memory.rl")
    finally:
        await memory.close()


asyncio.run(main())
