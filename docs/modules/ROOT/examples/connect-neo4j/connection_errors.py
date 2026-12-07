"""What a wrong address, a wrong password and a missing database raise.

Set NEO4J_URI, NEO4J_USERNAME and NEO4J_PASSWORD to a server that works: each case changes one of them.
"""

import asyncio
import os

from neo4j import AsyncGraphDatabase

from neo4j_agent_memory import Memory
from neo4j_agent_memory.stores import Neo4jStore

URI = os.environ["NEO4J_URI"]
USER = os.environ["NEO4J_USERNAME"]
PASSWORD = os.environ["NEO4J_PASSWORD"]


async def check(case: str, uri: str, password: str, database: str) -> None:
    driver = AsyncGraphDatabase.driver(uri, auth=(USER, password))
    memory = Memory(Neo4jStore(driver, database=database))
    try:
        await driver.verify_connectivity()
        await memory.setup()
        print(f"{case}: connected")
    except Exception as error:
        code = getattr(error, "code", None)  # the server's error code, when the server answered
        print(f"{case}: {type(error).__module__}.{type(error).__name__}", *([code] if code else []))
    finally:
        await memory.close()
        await driver.close()


async def main() -> None:
    # tag::errors[]
    await check("wrong address", "neo4j://localhost:1", PASSWORD, "neo4j")
    await check("wrong password", URI, "not-the-password", "neo4j")
    await check("missing database", URI, PASSWORD, "no-such-database")
    # end::errors[]


asyncio.run(main())
