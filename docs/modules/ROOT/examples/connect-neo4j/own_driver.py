"""Give the memory a Neo4j driver you create, check the connection first, and close the driver yourself.

Set NEO4J_URI, NEO4J_USERNAME and NEO4J_PASSWORD, and NEO4J_DATABASE when the database is not `neo4j`.
"""

import asyncio
import os

from neo4j import AsyncGraphDatabase

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import Neo4jStore


async def main() -> None:
    # tag::driver[]
    driver = AsyncGraphDatabase.driver(
        os.environ["NEO4J_URI"],
        auth=(os.environ["NEO4J_USERNAME"], os.environ["NEO4J_PASSWORD"]),
    )
    await driver.verify_connectivity()  # fails at once on a wrong address or wrong credentials
    store = Neo4jStore(driver, database=os.environ.get("NEO4J_DATABASE", "neo4j"))
    memory = Memory(store)
    # end::driver[]
    try:
        status = await memory.setup()
        print("schema:", status.action, "version", status.version)
        sessions = await memory.short_term.list_sessions(Scope("alice"))
        print("alice's conversations:", sorted(c.id for c in sessions))
        # tag::close[]
        await memory.close()  # closes the store, not a driver you passed in
        await driver.verify_connectivity()
        print("the driver is still open")
        # end::close[]
    finally:
        await driver.close()  # the driver is yours to close


asyncio.run(main())
