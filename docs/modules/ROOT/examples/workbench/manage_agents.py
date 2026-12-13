"""Register an agent, revise its criteria and retire it."""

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
            # tag::agent[]
            workspace = Scope.workspace()
            await memory.agents.create(
                workspace, "planner", name="Trip planner", expected_tools=["departures"],
                criteria=["Check the timetable"], by="editor",
            )
            await memory.agents.update(
                workspace, "planner", criteria=["Check the timetable", "Name a departure"],
            )
            original = await memory.agents.criteria(workspace, "planner", revision=1)
            print(original.revision, original.criteria)
            # end::agent[]

            # tag::assign[]
            await memory.runs.complete(Scope("alice", "visit"), success=True)
            await memory.runs.assign(workspace, ["visit"], "planner")
            print([run.id for run in (await memory.runs.list(Scope.agent("planner"))).items])
            retired = await memory.agents.delete(workspace, "planner")
            print(retired.status, [run.id for run in (await memory.runs.list(Scope.agent(""))).items])
            # end::assign[]
        finally:
            await memory.close()


asyncio.run(main())
