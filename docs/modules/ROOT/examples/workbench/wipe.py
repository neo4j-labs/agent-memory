"""Inspect a disposable workspace before and after a wipe."""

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
            # tag::wipe[]
            workspace = Scope.workspace()
            await memory.store.write("CREATE (:Customer)-[:PLACED]->(:Order)", {})
            await memory.agents.create(workspace, "planner", name="Planner")
            await memory.runs.start(Scope("alice", "trip", agent_id="planner"))
            before = await memory.counts(workspace)
            removed = await memory.wipe(workspace)
            after = await memory.counts(workspace)
            print(removed == before.nodes - after.nodes)
            print(after.by_label["Agent"], after.by_label.get("Conversation", 0))
            [orders] = await memory.store.read(
                "MATCH (:Customer)-[:PLACED]->(:Order) RETURN count(*) AS total", {})
            print("Orders remaining", orders["total"])
            # end::wipe[]
        finally:
            await memory.close()


asyncio.run(main())
