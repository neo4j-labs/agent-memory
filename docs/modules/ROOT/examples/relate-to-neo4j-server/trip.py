"""The trip-planning memory: a conversation, the places in it, and a search. Runs on Neo4j.

Set NEO4J_URI, NEO4J_USERNAME and NEO4J_PASSWORD, and NEO4J_DATABASE when the database is not `neo4j`.
"""

import asyncio
import os

from neo4j_agent_memory import Memory, Scope
# tag::imports[]
from neo4j_agent_memory.stores import Neo4jStore
# end::imports[]


# tag::store[]
async def open_store():
    """The store the memory is kept in: the Neo4j database the environment names."""
    return Neo4jStore.connect(
        os.environ["NEO4J_URI"],
        (os.environ["NEO4J_USERNAME"], os.environ["NEO4J_PASSWORD"]),
        database=os.environ.get("NEO4J_DATABASE", "neo4j"),
    )
# end::store[]


# tag::program[]
async def main() -> None:
    memory = Memory(await open_store())
    try:
        status = await memory.setup()
        print("schema:", status.action)

        alice = Scope("alice")
        chat = Scope("alice", conversation_id="trip-planning")
        await memory.remember(chat, [
            {"id": "move-1", "role": "user", "content": "I'm planning a trip to Lisbon in May with my partner Bob."},
            {"id": "move-2", "role": "assistant", "content": "Lovely. Do you have a neighbourhood in mind?"},
            {"id": "move-3", "role": "user", "content": "Somewhere near the river, under $200 a night."},
            {"id": "move-4", "role": "assistant", "content": "I booked Casa do Rio in Cais do Sodré, $180 a night, by the river."},
        ])
        conversation = await memory.short_term.get_conversation(chat)
        print(len(conversation.messages), "messages in", conversation.id)

        me = await memory.long_term.add_entity(alice, "Alice", "person", description="The user")
        lisbon = await memory.long_term.add_entity(alice, "Lisbon", "location", description="Capital of Portugal")
        portugal = await memory.long_term.add_entity(alice, "Portugal", "location")
        hotel = await memory.long_term.add_entity(alice, "Casa do Rio", "organization", description="Hotel in Cais do Sodré")
        await memory.long_term.add_relationship(alice, me.id, lisbon.id, "TRAVELS_TO")
        await memory.long_term.add_relationship(alice, lisbon.id, portugal.id, "LOCATED_IN")
        await memory.long_term.add_relationship(alice, hotel.id, lisbon.id, "LOCATED_IN")
        related = await memory.long_term.get_related_entities(alice, lisbon.id)
        print("next to Lisbon:", sorted(entity.name for entity in related))

        result = await memory.search("river hotel", alice, kinds=["message", "entity"])
        for hit in result.hits:
            print(hit.kind, "|", hit.item.content if hit.kind == "message" else hit.item.name)
    finally:
        await memory.close()
# end::program[]


if __name__ == "__main__":
    asyncio.run(main())
