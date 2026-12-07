import asyncio

from neo4j_agent_memory import Memory
from neo4j_agent_memory.stores import RelateStore

# tag::query[]
WHAT_IS_STORED = """
MATCH (n {userId: $userId})
RETURN labels(n) AS labels, count(*) AS nodes
ORDER BY nodes DESC, labels
"""
# end::query[]


async def main() -> None:
    store = await RelateStore.open("./memory.rl")
    memory = Memory(store)
    await memory.setup()

    # tag::read[]
    for row in await store.read(WHAT_IS_STORED, {"userId": "alice"}):
        print(row["nodes"], row["labels"])
    # end::read[]

    await memory.close()


asyncio.run(main())
