"""Snapshot a Relate store by copying its file, and restore the copy as a new store."""

import asyncio

from neo4j_agent_memory import Memory, Scope, SnapshotError
from neo4j_agent_memory.snapshot import restore_relate, snapshot_relate
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    # tag::refused[]
    memory = Memory(await RelateStore.open("./memory.rl"))
    try:
        await snapshot_relate("./memory.rl", "./snapshots/memory.rl")
    except SnapshotError:
        print("refused while the store is open")
    finally:
        await memory.close()
    # end::refused[]

    # tag::snapshot[]
    saved = await snapshot_relate("./memory.rl", "./snapshots/memory.rl")
    print("snapshot:", saved)
    # end::snapshot[]

    # tag::restore[]
    restored = await restore_relate("./snapshots/memory.rl", "./restored.rl")
    memory = Memory(await RelateStore.open(restored))
    try:
        await memory.setup()
        sessions = await memory.short_term.list_sessions(Scope("alice"))
        print("restored:", restored, "-", [(c.id, c.message_count) for c in sessions])
    finally:
        await memory.close()
    # end::restore[]


asyncio.run(main())
