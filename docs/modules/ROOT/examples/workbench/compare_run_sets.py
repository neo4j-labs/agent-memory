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
            for trip, success in (("visit", False), ("return", True)):
                await memory.runs.complete(
                    Scope("alice", trip, agent_id="planner"), task="Find a train", success=success,
                )
            before = await memory.run_sets.create(agent, name="Before", conversation_ids=["visit"])
            after = await memory.run_sets.create(
                agent, name="After", conversation_ids=["return"], held_out=True,
            )
            result = await memory.run_sets.compare(agent, before.id, after.id)
            print(result.left.success_rate, result.right.success_rate, result.delta.success_rate)
            path = Path(folder) / "after.jsonl"
            await memory.run_sets.export(Scope.workspace(), after.id, path)
            print(path.read_text().strip())
            # end::run[]
        finally:
            await memory.close()


asyncio.run(main())
