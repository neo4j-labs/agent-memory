import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    await memory.setup()

    # tag::context[]
    context = await memory.context("What hotel budget did we agree for Lisbon?", Scope("alice"), token_budget=200)
    print(context.text)
    # end::context[]

    # tag::sections[]
    print()
    print([section.name for section in context.sections], context.tokens, "estimated tokens")
    # end::sections[]

    await memory.close()


asyncio.run(main())
