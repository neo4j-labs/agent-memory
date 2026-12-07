"""Create the memory's schema in the Neo4j database, with the store trip.py opens."""

import asyncio

from neo4j_agent_memory import Memory

from trip import open_store


async def main() -> None:
    store = await open_store()
    memory = Memory(store)
    try:
        # tag::setup[]
        status = await memory.setup()
        print("schema:", status.action, "| version", status.version, "| vector length", status.embedding_dimensions)
        # end::setup[]

        # tag::indexes[]
        # The indexes setup() created: not the lookup indexes Neo4j keeps itself, nor the one behind each constraint.
        query = ("SHOW INDEXES YIELD type, owningConstraint WHERE type <> 'LOOKUP' AND owningConstraint IS NULL "
                 "RETURN type, count(*) AS n ORDER BY type")
        for row in await store.read(query, {}):
            print(row["n"], row["type"].lower(), "indexes")
        for row in await store.read("SHOW CONSTRAINTS YIELD type RETURN type, count(*) AS n ORDER BY type", {}):
            print(row["n"], row["type"].lower().replace("_", " "), "constraints")
        # end::indexes[]
    finally:
        await memory.close()


asyncio.run(main())
