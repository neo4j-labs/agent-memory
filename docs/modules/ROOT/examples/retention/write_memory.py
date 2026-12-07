"""Write Alice's memory to ./memory.rl: two conversations in April and one in July."""

import asyncio
from datetime import datetime, timezone

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore


def said(month: int, day: int, role: str, content: str) -> dict:
    return {"role": role, "content": content, "created_at": datetime(2026, month, day, 9, 0, tzinfo=timezone.utc)}


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    try:
        await memory.setup()
        await memory.remember(Scope("alice", conversation_id="trip-planning"), [
            said(4, 2, "user", "I'm planning a trip to Lisbon in May. Our budget is $6,200."),
            said(4, 2, "assistant", "Lovely. Shall I look for flights first?"),
        ])
        await memory.remember(Scope("alice", conversation_id="restaurants"), [
            said(4, 5, "user", "Can you suggest restaurants in Lisbon? Our budget is now $7,000."),
        ])
        await memory.remember(Scope("alice", conversation_id="packing"), [
            said(7, 2, "user", "What should I pack for Lisbon in July?"),
        ])
        print("wrote alice's memory to ./memory.rl")
    finally:
        await memory.close()


asyncio.run(main())
