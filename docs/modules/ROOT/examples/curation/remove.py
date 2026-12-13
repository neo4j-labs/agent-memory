"""Withdraw a batch and remove incorrect data in a disposable workspace."""

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from neo4j_agent_memory import AgentsConfig, CurationConfig, Memory, MemoryConfig, NotFoundError, Scope
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    config = MemoryConfig(agents=AgentsConfig(enabled=True), curation=CurationConfig(enabled=True))
    with TemporaryDirectory() as folder:
        memory = Memory(await RelateStore.open(Path(folder) / "museum.rl"), config=config)
        try:
            await memory.setup()
            workspace = Scope.workspace()
            since = datetime.now(timezone.utc)
            guide = Scope("alice", "visit", agent_id="guide")
            other = Scope("bob", "route", agent_id="planner")
            await memory.long_term.add_fact(guide, "Cafe", "closes_at", "noon", level="agent")
            pier = await memory.long_term.add_entity(guide, "East Pier", "Place")
            ferry = await memory.long_term.add_fact(other, "Ferry", "stops_at", "East Pier", level="agent")
            await memory.flush()

            # Simulate a reviewer accepting both entries before finding the errors.
            rows = await memory.review.pending(workspace, kind="promotion")
            for row in rows:
                await memory.review.decide(workspace, row.id, "promote", by="pat")
            print("Shared facts", len((await memory.search("Cafe Ferry", Scope(""), kinds=["fact"])).hits))

            await memory.curation.demote_by_agent(workspace, "guide", since, by="pat")
            print("Shared facts", len((await memory.search("Cafe Ferry", Scope(""), kinds=["fact"])).hits))
            await memory.curation.remove(workspace, [ferry.id], reason="error", by="pat")
            await memory.review.remove_by_agent(workspace, "guide", since, reason="error", by="pat")
            for name, identifier in [("Ferry stop", ferry.identifier), ("Pier", pier.identifier)]:
                try:
                    await memory.lookup(workspace, identifier)
                except NotFoundError:
                    print(name, "removed")
        finally:
            await memory.close()


asyncio.run(main())
