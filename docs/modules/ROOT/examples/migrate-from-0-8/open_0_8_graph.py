"""What 1.0 does with a graph that version 0.8 wrote.

The tests have no 0.8 database, so this script first writes, into a Relate file, a graph in the
shape 0.8.0 writes on Neo4j: a few of its constraints and indexes, under 0.8's names, and three
conversations (two users with the same session id, as 0.8 allowed) whose messages carry 0.8's snake_case properties and its message chain. Then it
asks 1.0 to set the store up, and to migrate it.
"""

import asyncio

from neo4j_agent_memory import Memory, MemoryConfig, SchemaError, migrate
from neo4j_agent_memory.stores import RelateStore

# A few of the statements 0.8.0 runs when it connects (neo4j_agent_memory/graph/schema.py).
SCHEMA_0_8 = [
    "CREATE CONSTRAINT conversation_id IF NOT EXISTS FOR (n:Conversation) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT message_id IF NOT EXISTS FOR (n:Message) REQUIRE n.id IS UNIQUE",
    "CREATE INDEX conversation_session_idx IF NOT EXISTS FOR (n:Conversation) ON (n.session_id)",
    "CREATE INDEX message_timestamp_idx IF NOT EXISTS FOR (n:Message) ON (n.timestamp)",
    "CREATE VECTOR INDEX message_embedding_idx IF NOT EXISTS FOR (n:Message) ON (n.embedding) "
    "OPTIONS {indexConfig: {`vector.dimensions`: 1536, `vector.similarity_function`: 'cosine'}}",
]

# Three conversations as 0.8.0's add_message leaves them (neo4j_agent_memory/graph/queries.py).
CONVERSATION_0_8 = """
CREATE (c:Conversation {id: $id, session_id: $session, user_identifier: $user,
                        created_at: datetime($start), updated_at: datetime($start)})
WITH c
UNWIND range(0, size($turns) - 1) AS i
CREATE (c)-[:HAS_MESSAGE]->(:Message {id: $id + '-' + toString(i), role: $turns[i][0], content: $turns[i][1],
                                      timestamp: datetime($start) + duration({minutes: i}), metadata: '{}'})
WITH DISTINCT c
MATCH (c)-[:HAS_MESSAGE]->(m:Message)
WITH c, m ORDER BY m.timestamp
WITH c, collect(m) AS ms
WITH c, ms, head(ms) AS first
CREATE (c)-[:FIRST_MESSAGE]->(first)
WITH ms
UNWIND range(0, size(ms) - 2) AS i
WITH ms[i] AS a, ms[i + 1] AS b
CREATE (a)-[:NEXT_MESSAGE]->(b)
"""

CONVERSATIONS = [
    {"id": "conv-1", "session": "trip-planning", "user": "alice", "start": "2026-04-02T09:00:00Z", "turns": [
        ["user", "I'm planning a trip to Lisbon in May with my partner Bob. Our budget is $6,200."],
        ["assistant", "Lovely. Lisbon in May for two, with a budget of $6,200. Shall I look for flights first?"],
    ]},
    {"id": "conv-2", "session": "day-trip", "user": "bob", "start": "2026-04-08T09:00:00Z", "turns": [
        ["user", "Can you book Pena Palace in Sintra for 12 May?"],
        ["assistant", "Pena Palace is sold out on 12 May. Shall I book 13 May?"],
        ["user", "Yes, 13 May."],
    ]},
    # 0.8 kept sessions per user: Bob's "trip-planning" session is not Alice's.
    {"id": "conv-3", "session": "trip-planning", "user": "bob", "start": "2026-04-09T18:00:00Z", "turns": [
        ["user", "Alice says we fly to Lisbon on 10 May. Can you check the hotel has a gym?"],
    ]},
]


async def main() -> None:
    store = await RelateStore.open("./graph-0-8.rl")
    for statement in SCHEMA_0_8:
        await store.write(statement, {})
    for conversation in CONVERSATIONS:
        await store.write(CONVERSATION_0_8, conversation)

    # tag::refused[]
    memory = Memory(store)
    try:
        try:
            await memory.setup()
        except SchemaError as error:
            print("setup():", type(error).__name__, "-", error)
        try:
            await migrate(memory.store, MemoryConfig())
        except SchemaError as error:
            print("migrate():", type(error).__name__)
        rows = await memory.store.read("MATCH (n) RETURN labels(n)[0] AS label, count(*) AS n ORDER BY label", {})
        print("left as it was:", {row["label"]: row["n"] for row in rows})
    finally:
        await memory.close()
    # end::refused[]


asyncio.run(main())
