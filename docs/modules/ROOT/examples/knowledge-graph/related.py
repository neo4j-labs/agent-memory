import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    await memory.setup()
    alice = Scope("alice")

    # tag::related[]
    lisbon = await memory.long_term.get_entity_by_name(alice, "Lisbon")
    for depth in (1, 2):
        related = await memory.long_term.get_related_entities(alice, lisbon.id, depth=depth)
        print(f"within {depth} hop(s) of Lisbon:", sorted(e.name for e in related))
    # end::related[]

    await memory.close()


asyncio.run(main())
