import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

from neo4j_agent_memory import AgentsConfig, Memory, MemoryConfig, Scope
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    config = MemoryConfig(agents=AgentsConfig(enabled=True))
    with TemporaryDirectory() as folder:
        memory = Memory(await RelateStore.open(Path(folder) / "trips.rl"), config=config)
        try:
            await memory.setup()
            # tag::run[]
            agent = Scope.agent("planner")
            await memory.runs.complete(Scope("alice", "visit", agent_id="planner"), success=True)
            await memory.runs.complete(Scope("bob", "return", agent_id="planner"), success=False)
            await memory.runs.start(Scope("carol", "hotel", agent_id="planner"))
            totals = await memory.runs.stats(agent)
            print(totals.runs, totals.in_progress, totals.success_rate)
            days = await memory.runs.daily(agent, 7, "Europe/Lisbon")
            print(len(days), days[-1].success_rate)
            # end::run[]
        finally:
            await memory.close()


asyncio.run(main())
