"""Snapshot any store to a JSON-lines file, and restore it into a new, empty store."""

import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.snapshot import restore_graph, snapshot_graph
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    # tag::snapshot[]
    memory = Memory(await RelateStore.open("./memory.rl"))
    try:
        info = await snapshot_graph(memory.store, "./snapshots/memory.jsonl")
        print("snapshot:", info.nodes, "nodes,", info.relationships, "relationships")
    finally:
        await memory.close()
    # end::snapshot[]

    # tag::restore[]
    target = Memory(await RelateStore.open("./from-snapshot.rl"))  # the same embedding settings as the source
    try:
        await target.setup()  # restore_graph needs the schema in place and no data
        info = await restore_graph(target.store, "./snapshots/memory.jsonl")
        print("restored:", info.nodes, "nodes,", info.relationships, "relationships")
        facts = await target.search("budget", Scope("alice"), kinds=["fact"])
        print("alice's facts:", [hit.item.text for hit in facts.hits])
    finally:
        await target.close()
    # end::restore[]


asyncio.run(main())
