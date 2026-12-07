"""Run the queries the tutorial pastes into Neo4j Browser, and print what they return."""

import asyncio

from neo4j_agent_memory import Memory

from trip import open_store

MESSAGES = """
// tag::messages[]
MATCH (c:Conversation {userId: 'alice'})-[:HAS_MESSAGE]->(m:Message)
RETURN c.id AS conversation, m.index AS turn, m.role AS role, m.content AS content
ORDER BY turn
// end::messages[]
"""

ENTITIES = """
// tag::entities[]
MATCH (a:Entity {userId: 'alice'})-[r]->(b:Entity)
RETURN a, r, b
// end::entities[]
"""


async def main() -> None:
    store = await open_store()
    memory = Memory(store)
    try:
        await memory.setup()
        for row in await store.read(MESSAGES, {}):
            print(row["conversation"], row["turn"], row["role"], "|", row["content"])
        print()
        for row in sorted(await store.read(ENTITIES, {}), key=lambda row: (row["a"]["name"], row["b"]["name"])):
            print(row["a"]["name"], "->", row["b"]["name"])
    finally:
        await memory.close()


asyncio.run(main())
