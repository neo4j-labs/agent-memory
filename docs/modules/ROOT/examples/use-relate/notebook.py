"""Run the opening cell twice in one interpreter, as in a notebook."""

import asyncio


async def open_cell() -> None:
    global memory
    # tag::cell[]
    from neo4j_agent_memory import Memory
    from neo4j_agent_memory.stores import RelateStore

    if "memory" in globals():
        await memory.close()
    memory = Memory(await RelateStore.open("./memory.rl"))
    await memory.setup()
    # end::cell[]


async def main() -> None:
    await open_cell()
    await open_cell()
    await memory.close()


asyncio.run(main())
