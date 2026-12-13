"""Let a team writer add a fact and a workbench member erase it."""

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

from neo4j_agent_memory import (
    AgentsConfig, Memory, MemoryConfig, NotFoundError, Principal, SessionContext,
)
from neo4j_agent_memory.spaces import grants_team_writer, grants_workspace
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    config = MemoryConfig(agents=AgentsConfig(enabled=True))
    with TemporaryDirectory() as folder:
        memory = Memory(await RelateStore.open(Path(folder) / "team.rl"), config=config)
        try:
            await memory.setup()
            writer = memory.session(SessionContext(
                "plan", "alice", "", memory.origin, Principal("alice", "human"),
                grants_team_writer("support"), team_id="support",
            ))
            fact = await writer.long_term.add_fact("Desk", "opens at", "eight", level="team")
            reviewer = memory.session(SessionContext(
                "review", "bob", "", memory.origin, Principal("bob", "human"),
                grants_workspace(),
            ))
            await reviewer.forget_memory(fact.identifier, reason="error")
            try:
                await writer.lookup(fact.identifier)
            except NotFoundError:
                print("The team fact is gone.")
            else:
                raise AssertionError("The deleted fact is still readable")
        finally:
            await memory.close()


asyncio.run(main())
