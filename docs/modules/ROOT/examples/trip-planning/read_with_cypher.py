"""Read the trip-planning memory with Cypher, through the store.

Run trip_planning.py first: it writes ./memory.rl.
"""

import asyncio

from neo4j_agent_memory import Memory
from neo4j_agent_memory.stores import RelateStore

# tag::query[]
CONVERSATION = """
MATCH (c:Conversation {userId: $userId, id: $conversationId})-[:HAS_MESSAGE]->(m:Message)
RETURN m.index AS turn, m.role AS role, m.content AS content
ORDER BY turn
"""
# end::query[]


async def main() -> None:
    # tag::read[]
    store = await RelateStore.open("./memory.rl")
    memory = Memory(store)
    await memory.setup()  # checks the schema; writes nothing to a store that has one

    rows = await store.read(CONVERSATION, {"userId": "alice", "conversationId": "trip-planning"})
    for row in rows:
        print(row["turn"], row["role"], row["content"])

    await memory.close()  # closes the store too
    # end::read[]


asyncio.run(main())
