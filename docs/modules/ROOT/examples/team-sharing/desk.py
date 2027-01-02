import asyncio
from contextlib import asynccontextmanager

from neo4j_agent_memory import Memory, MemoryConfig, Scope
from neo4j_agent_memory.stores import RelateStore


@asynccontextmanager
async def desk():
    config = MemoryConfig().with_values({"agents.enabled": True, "curation.enabled": True})
    async with Memory(await RelateStore.open("desk.rl"), config=config) as memory:
        await memory.setup()
        yield memory


async def main() -> None:
    async with desk() as memory:
        workspace = Scope.workspace()
        await memory.agents.create(workspace, "support", name="Customer support")
        await memory.agents.create(workspace, "billing", name="Billing")
        agents = await memory.agents.list(workspace)
        print("Registered agents", sorted(agent.id for agent in agents))


if __name__ == "__main__":
    asyncio.run(main())
