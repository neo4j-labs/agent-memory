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
            scope = Scope("alice", "visit", agent_id="planner")
            await memory.runs.complete(scope, task="Find a departure", outcome="09:45", success=True)
            await memory.verdicts.request_judge(scope)
            print(await memory.verdicts.state(scope))
            await memory.verdicts.record(
                scope, value="partial", score=0.5, rationale="No arrival time", by="editor",
            )
            verdict = await memory.verdicts.effective(scope)
            print(verdict.source, verdict.value, verdict.score)
            # end::run[]
        finally:
            await memory.close()


asyncio.run(main())
