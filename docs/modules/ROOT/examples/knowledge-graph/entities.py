import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    await memory.setup()
    alice = Scope("alice")

    # tag::entities[]
    me = await memory.long_term.add_entity(alice, "Alice", "person", description="The user")
    bob = await memory.long_term.add_entity(alice, "Bob", "person", description="Alice's partner")
    lisbon = await memory.long_term.add_entity(alice, "Lisbon", "location", description="Capital of Portugal")
    portugal = await memory.long_term.add_entity(alice, "Portugal", "location")
    tap = await memory.long_term.add_entity(alice, "TAP Air Portugal", "organization", description="Portugal's flag carrier")
    hotel = await memory.long_term.add_entity(alice, "Casa do Rio", "organization", description="Hotel in Cais do Sodré")
    for entity in (me, bob, lisbon, portugal, tap, hotel):
        print(entity.type, "|", entity.name)
    # end::entities[]

    # tag::relationships[]
    names = {e.id: e.name for e in (me, bob, lisbon, portugal, tap, hotel)}
    for source, target, kind in [
        (me, bob, "KNOWS"),
        (lisbon, portugal, "LOCATED_IN"),
        (hotel, lisbon, "LOCATED_IN"),
        (tap, portugal, "SUBSIDIARY_OF"),
        (me, lisbon, "TRAVELS_TO"),
    ]:
        rel = await memory.long_term.add_relationship(alice, source.id, target.id, kind)
        stored_as = rel.type if rel.predicate is None else f"{rel.type} {{predicate: {rel.predicate!r}}}"
        print(kind, "| stored as", names[rel.source_id], stored_as, names[rel.target_id])
    # end::relationships[]

    await memory.close()


asyncio.run(main())
