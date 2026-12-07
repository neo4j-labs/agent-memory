"""Keep a snapshot of a Relate store as private as the store, and keep the Neo4j driver's
debug log, which holds query parameters, switched off."""

import asyncio
import logging
import os
import stat

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.snapshot import snapshot_relate
from neo4j_agent_memory.stores import RelateStore


def mode(path: str) -> str:
    return oct(stat.S_IMODE(os.stat(path).st_mode))


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    try:
        await memory.setup()
        await memory.remember(Scope("alice", conversation_id="trip-planning"),
                              [{"role": "user", "content": "Our hotel in Lisbon is Casa do Rio."}])
    finally:
        await memory.close()

    # tag::snapshot[]
    os.makedirs("./backups", mode=0o700, exist_ok=True)
    await snapshot_relate("./memory.rl", "./backups/memory.rl")  # written readable by its owner only
    # end::snapshot[]
    print("store:", mode("./memory.rl"), " backups/:", mode("./backups"), " snapshot:", mode("./backups/memory.rl"))

    # tag::logging[]
    logging.basicConfig(level=logging.DEBUG)  # an application's own debug logging...
    logging.getLogger("neo4j").setLevel(logging.WARNING)  # ...without the driver's, which logs every query's parameters
    # end::logging[]
    print("neo4j driver logs at:", logging.getLevelName(logging.getLogger("neo4j.io").getEffectiveLevel()))


asyncio.run(main())
