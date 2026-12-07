"""Copy the conversations of a 0.8 graph into a new 1.0 store, through 1.0's own calls.

The 0.8 graph is read with a store's `read()` only: no Memory is made on it and setup() is never
called on it, so nothing is written there. Here it is the Relate file open_0_8_graph.py wrote;
with a real 0.8 database, open it with Neo4jStore.connect(...) instead.
"""

import asyncio
import json
from itertools import groupby

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore

# tag::read[]
# Every message of every conversation, as 0.8.0 stores them.
READ_0_8 = """
MATCH (c:Conversation)-[:HAS_MESSAGE]->(m:Message)
RETURN c.user_identifier AS user, c.session_id AS session,
       m.id AS id, m.role AS role, m.content AS content, m.timestamp AS said_at, m.metadata AS metadata
ORDER BY user, session, said_at, id
"""
# end::read[]


# tag::copy[]
async def copy_conversations(source, memory: Memory, default_user: str) -> None:
    rows = await source.read(READ_0_8, {})
    for (user, session), messages in groupby(rows, key=lambda row: (row["user"], row["session"])):
        user = user or default_user
        # In 1.0 a conversation id names one conversation in the whole database, while 0.8's session
        # ids were per user: two users may have used the same one. The user's id keeps them apart.
        scope = Scope(user, conversation_id=f"{user}:{session}")
        await memory.remember(scope, [
            {
                "id": row["id"],  # keeping 0.8's id makes a second run change nothing
                "role": row["role"],
                "content": row["content"],
                "created_at": row["said_at"],  # when it was said, not when it was copied
                "metadata": json.loads(row["metadata"] or "{}"),  # 0.8 stores it as JSON text
            }
            for row in messages
        ])
# end::copy[]


async def main() -> None:
    # tag::run[]
    source = await RelateStore.open("./graph-0-8.rl")  # with 0.8 on Neo4j: Neo4jStore.connect(...)
    memory = Memory(await RelateStore.open("./memory-1-0.rl"))  # a new, empty store
    try:
        await memory.setup()
        for _ in range(2):  # a second run, as after an interruption, adds nothing
            await copy_conversations(source, memory, default_user="shared-0-8")
        for user in ("alice", "bob"):
            for conversation in await memory.short_term.list_sessions(Scope(user)):
                full = await memory.short_term.get_conversation(Scope(user, conversation_id=conversation.id))
                first = full.messages[0]
                print(user, conversation.id, len(full.messages), "message(s), from", first.created_at.isoformat())
    finally:
        await source.close()
        await memory.close()
    # end::run[]


asyncio.run(main())
