"""Connect the memory to Neo4j, with the connection details from the environment.

Set NEO4J_URI, NEO4J_USERNAME and NEO4J_PASSWORD (an Aura instance's credentials file
uses the same names), and NEO4J_DATABASE when the database is not `neo4j`.
"""

import asyncio
import os

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import Neo4jStore


async def main() -> None:
    # tag::connect[]
    store = Neo4jStore.connect(
        os.environ["NEO4J_URI"],
        (os.environ["NEO4J_USERNAME"], os.environ["NEO4J_PASSWORD"]),
        database=os.environ.get("NEO4J_DATABASE", "neo4j"),
    )
    memory = Memory(store)
    status = await memory.setup()
    print("schema:", status.action, "version", status.version)
    # end::connect[]

    chat = Scope("alice", conversation_id="trip-planning")
    await memory.remember(chat, [{"role": "user", "content": "I'm planning a trip to Lisbon in May."}])
    conversation = await memory.short_term.get_conversation(chat)
    print(len(conversation.messages), "message in", conversation.id)

    await memory.close()  # closes the store and its driver


asyncio.run(main())
