"""Compare ordinary, agent-wide and workspace searches in a temporary store."""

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
            alice = Scope("alice", agent_id="planner", team_id="travel")
            await memory.long_term.add_fact(alice, "Alice", "visited", "Lisbon")
            await memory.long_term.add_fact(alice, "Alice", "recommends", "Lisbon", level="agent")
            await memory.long_term.add_fact(alice, "Team", "meets_in", "Lisbon", level="team")

            for label, scope in (
                ("Alice", Scope("alice")),
                ("Planner for Alice", alice),
                ("Planner", Scope.agent("planner")),
                ("Workbench", Scope.workspace()),
            ):
                result = await memory.search("Lisbon", scope, kinds=["fact"])
                print(label, sorted(hit.item.text for hit in result.hits))
        finally:
            await memory.close()


asyncio.run(main())
