import asyncio

from neo4j_agent_memory import ContextConfig, Memory, MemoryConfig, Scope
from neo4j_agent_memory.stores import RelateStore

QUESTION = "What is our budget for Lisbon, and how do we fly?"


async def main() -> None:
    store = await RelateStore.open("./memory.rl")

    # tag::default[]
    memory = Memory(store)
    await memory.setup()
    context = await memory.context(QUESTION, Scope("alice"), token_budget=400)
    print("default sections:", [section.name for section in context.sections])
    # end::default[]

    # tag::sections[]
    config = MemoryConfig(context=ContextConfig(instructions=True, statements=True, entities=True))
    memory = Memory(store, config=config)
    context = await memory.context(QUESTION, Scope("alice"), token_budget=400)
    print("sections now:", [section.name for section in context.sections])
    print()
    print(context.text)
    # end::sections[]

    await memory.close()


asyncio.run(main())
