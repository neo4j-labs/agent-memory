import asyncio

from neo4j_agent_memory import Entity, Fact, Memory, Message, Preference, Scope
from neo4j_agent_memory.stores import RelateStore


# tag::describe[]
def describe(item) -> str:
    """One line of text for any kind of item a search returns."""
    if isinstance(item, Message):
        return f"{item.role}: {item.content}"
    if isinstance(item, Fact):
        return item.text
    if isinstance(item, Preference):
        return item.preference
    if isinstance(item, Entity):
        return f"{item.name} ({item.type})"
    return repr(item)
# end::describe[]


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    await memory.setup()

    # tag::search[]
    result = await memory.search("Lisbon budget", Scope("alice"))
    for hit in result.hits:
        print(hit.kind, "|", describe(hit.item))
    # end::search[]

    # tag::kinds[]
    print()
    result = await memory.search("TAP Air Portugal", Scope("alice"), kinds=["preference", "entity"])
    for hit in result.hits:
        print(hit.kind, "|", describe(hit.item))
    # end::kinds[]

    await memory.close()


asyncio.run(main())
