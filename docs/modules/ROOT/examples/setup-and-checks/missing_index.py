"""setup() names an index or constraint the store lacks, and verifies the store once it is back."""

import asyncio

from neo4j_agent_memory import Memory, SchemaError
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    try:
        await memory.store.write("DROP INDEX idx_entity_fulltext", {})  # as an operator might, by hand
        # tag::report[]
        try:
            await memory.setup()
        except SchemaError as error:
            print("setup refused:", error)
        # end::report[]
        # tag::recreate[]
        await memory.store.write(
            "CREATE FULLTEXT INDEX idx_entity_fulltext IF NOT EXISTS FOR (e:Entity) ON EACH [e.name, e.description]", {}
        )
        print("setup:", (await memory.setup()).action)
        # end::recreate[]
    finally:
        await memory.close()


asyncio.run(main())
