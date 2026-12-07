"""Write the people, places and organisations in Alice's memory, and the relationships between them."""

import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    await memory.setup()
    alice = Scope("alice")

    # tag::entities[]
    alice_e = await memory.long_term.add_entity(alice, "Alice", "person", description="The user")
    lisbon = await memory.long_term.add_entity(alice, "Lisbon", "location", description="Capital of Portugal")
    portugal = await memory.long_term.add_entity(alice, "Portugal", "location")
    tap = await memory.long_term.add_entity(alice, "TAP Air Portugal", "organization")
    print(lisbon.key, lisbon.id)
    # end::entities[]

    # tag::same-entity[]
    again = await memory.long_term.add_entity(alice, "lisbon", "Location", description="City on the Tagus")
    print(again.id == lisbon.id, again.name, again.aliases, again.description)
    tap_inc = await memory.long_term.add_entity(alice, "TAP Air Portugal Inc.", "organization")
    print(tap_inc.id == tap.id, tap_inc.aliases)
    # end::same-entity[]

    # tag::relationships[]
    typed = await memory.long_term.add_relationship(alice, lisbon.id, portugal.id, "LOCATED_IN")
    other = await memory.long_term.add_relationship(alice, alice_e.id, lisbon.id, "TRAVELS_TO",
                                                    properties={"month": "May"})
    for r in (typed, other):
        print(r.type, r.predicate, r.name, r.properties.get("month"))
    # end::relationships[]

    # tag::related[]
    related = await memory.long_term.get_related_entities(alice, alice_e.id, depth=2)
    print(sorted(e.name for e in related))
    # end::related[]

    await memory.close()


asyncio.run(main())
