"""Keep an item out of retention's reach, and remove retention's states altogether."""

import asyncio

from neo4j_agent_memory import Memory, MemoryConfig, Scope
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"), config=MemoryConfig())  # retention off again
    try:
        alice = Scope("alice")
        # tag::reinstate[]
        archived = await memory.retention.archived(alice, states=["archived"])
        kept = await memory.retention.reinstate(alice, [archived[0].id])
        print("kept:", kept, "- now", [item.state for item in await memory.retention.archived(alice, states=["kept"])])
        # end::reinstate[]

        # tag::clear[]
        cleared = await memory.retention.clear(alice)
        print("cleared:", cleared, "- left:", [item.state for item in await memory.retention.archived(
            alice, states=["archived", "demoted", "kept"])])
        # end::clear[]
    finally:
        await memory.close()


asyncio.run(main())
