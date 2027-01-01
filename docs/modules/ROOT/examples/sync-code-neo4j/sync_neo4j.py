"""One wrapper over a Neo4j memory, called from the main thread, from worker threads and from a running event loop."""

import asyncio
import os
from concurrent.futures import ThreadPoolExecutor

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import Neo4jStore
from neo4j_agent_memory.sync import SyncMemory

URI = os.environ["NEO4J_URI"]
AUTH = (os.environ["NEO4J_USERNAME"], os.environ["NEO4J_PASSWORD"])
DATABASE = os.environ.get("NEO4J_DATABASE", "neo4j")

# tag::neo4j[]
with SyncMemory(Memory(Neo4jStore.connect(URI, AUTH, database=DATABASE))) as memory:
    memory.setup()

    def handle(conversation, text):
        memory.remember(Scope("alice", conversation_id=conversation), [{"role": "user", "content": text}])
        return memory.search(text, Scope("alice"), kinds=["message"]).hits[0].item.content

    print("main thread:", handle("restaurants", "Book us a table at Prado on Friday."))

    with ThreadPoolExecutor(max_workers=2) as pool:
        flights = pool.submit(handle, "flights", "Find us flights to Lisbon on 9 May.")
        trains = pool.submit(handle, "trains", "When is the last train back from Sintra?")
        print("worker thread:", flights.result())
        print("worker thread:", trains.result())

    async def handler():
        return handle("notes", "Pack the adapter.")

    print("running loop:", asyncio.run(handler()))

print(memory)
# end::neo4j[]
