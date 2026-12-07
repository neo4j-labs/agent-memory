"""Messages with every field remember() reads: id, role, content, created_at and metadata."""

import asyncio
from datetime import datetime, timezone

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    await memory.setup()
    food = Scope("alice", conversation_id="restaurants")

    # tag::shape[]
    await memory.remember(food, [
        {
            "id": "alice-food-1",
            "role": "user",
            "content": "Can you suggest restaurants in Lisbon? I'm vegetarian.",
            "created_at": datetime(2026, 4, 5, 9, 0, tzinfo=timezone.utc),
            "metadata": {"channel": "web"},
        },
        {
            "id": "alice-food-2",
            "role": "assistant",
            "content": "Try Ao 26 Vegan Food Project in Chiado.",
            "created_at": datetime(2026, 4, 5, 9, 1, tzinfo=timezone.utc),
            "metadata": {"channel": "web", "model": "gpt-4.1-mini"},
        },
    ])
    # end::shape[]

    # tag::late[]
    # Delivered last, said first: it is read back before the others.
    await memory.remember(food, [{
        "id": "alice-food-0",
        "role": "system",
        "content": "The user is planning a trip to Lisbon.",
        "created_at": datetime(2026, 4, 5, 8, 59, tzinfo=timezone.utc),
    }])
    conversation = await memory.short_term.get_conversation(food)
    for m in conversation.messages:
        print(m.created_at.isoformat(), m.index, m.id, m.role, m.metadata)
    # end::late[]

    await memory.close()


asyncio.run(main())
