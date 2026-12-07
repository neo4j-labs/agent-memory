"""Open a Neo4j memory read-only: the store runs every transaction in read access mode."""

import asyncio
import os

from neo4j.exceptions import ClientError

from neo4j_agent_memory import Memory, ReadOnlyError, Scope
from neo4j_agent_memory.stores import Neo4jStore

URI = os.environ["NEO4J_URI"]
AUTH = (os.environ["NEO4J_USERNAME"], os.environ["NEO4J_PASSWORD"])
DATABASE = os.environ.get("NEO4J_DATABASE", "neo4j")


async def main() -> None:
    writer = Memory(Neo4jStore.connect(URI, AUTH, database=DATABASE))
    try:
        await writer.setup()
        await writer.remember(Scope("alice", conversation_id="trip-planning"),
                              [{"role": "user", "content": "Our budget for Lisbon is $6,200."}])
    finally:
        await writer.close()

    # tag::open[]
    memory = Memory(Neo4jStore.connect(URI, AUTH, database=DATABASE, read_only=True))
    # end::open[]
    try:
        print("read-only:", memory.read_only)
        print("schema:", (await memory.setup()).action)
        print("search:", len((await memory.search("budget", Scope("alice"))).hits), "hits")
        try:
            await memory.store.write("CREATE (:Note {text: 'hello'})", {})
        except ReadOnlyError as error:
            print(f"store.write: refused ({error})")
        try:
            await memory.store.read("CREATE (:Note {text: 'hello'}) RETURN 1 AS x", {})
        except ClientError as error:  # the server's own error
            print(f"store.read: refused by the server ({error.code})")
    finally:
        await memory.close()


asyncio.run(main())
