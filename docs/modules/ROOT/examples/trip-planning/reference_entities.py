"""Walk the relationships around an entity, on the trip-planning memory.

Run trip_planning.py first: it writes ./memory.rl.
"""

import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    try:
        await memory.setup()
        # tag::related[]
        alice = Scope("alice")
        lisbon = await memory.long_term.get_entity_by_name(alice, "Lisbon")
        for depth in (1, 2):
            related = await memory.long_term.get_related_entities(alice, lisbon.id, depth=depth)
            print(depth, sorted(entity.name for entity in related))
        located = await memory.long_term.get_related_entities(alice, lisbon.id, relationship_type="LOCATED_IN")
        print("LOCATED_IN", sorted(entity.name for entity in located))
        # end::related[]
    finally:
        await memory.close()


asyncio.run(main())
