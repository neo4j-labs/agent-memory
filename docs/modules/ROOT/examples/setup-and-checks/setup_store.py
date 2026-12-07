"""Set up a new store, then run setup() again on the store it created."""

import asyncio

from neo4j_agent_memory import Memory
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    try:
        # tag::setup[]
        first = await memory.setup()  # an empty store: creates the schema
        print(first)
        again = await memory.setup()  # a store already set up: checks it and changes nothing
        print(again)
        # end::setup[]

        # tag::created[]
        indexes = await memory.store.read(
            "SHOW INDEXES YIELD type RETURN type, count(*) AS n ORDER BY type", {}
        )
        print("indexes:", {row["type"]: row["n"] for row in indexes})
        constraints = await memory.store.read("SHOW CONSTRAINTS YIELD name RETURN name ORDER BY name", {})
        print("constraints:", [row["name"] for row in constraints])
        record = await memory.store.read(
            "MATCH (p:PipelineMeta {id: 'schema'}) "
            "RETURN p.schemaVersion AS version, p.schemaDraft AS draft, p.embeddingModel AS model, "
            "p.embeddingDimensions AS dimensions",
            {},
        )
        print("schema record:", record[0])
        # end::created[]
    finally:
        await memory.close()


asyncio.run(main())
