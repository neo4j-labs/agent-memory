"""Snapshot a memory held in Neo4j to a file, and restore it into a local Relate store.

Set NEO4J_URI, NEO4J_USERNAME and NEO4J_PASSWORD, and NEO4J_DATABASE when the database is not `neo4j`.
"""

import asyncio
import os

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.snapshot import restore_graph, snapshot_graph
from neo4j_agent_memory.stores import Neo4jStore, RelateStore


async def main() -> None:
    memory = Memory(Neo4jStore.connect(
        os.environ["NEO4J_URI"],
        (os.environ["NEO4J_USERNAME"], os.environ["NEO4J_PASSWORD"]),
        database=os.environ.get("NEO4J_DATABASE", "neo4j"),
    ))
    try:
        await memory.setup()
        trip = Scope("alice", conversation_id="trip-planning")
        await memory.remember(trip, [{"role": "user", "content": "I'm planning a trip to Lisbon in May with my partner Bob."}])
        await memory.long_term.add_fact(trip, "Alice", "HAS_BUDGET", "$6,200 for the Lisbon trip")

        # tag::snapshot[]
        info = await snapshot_graph(memory.store, "./snapshots/neo4j.jsonl")  # no writes while it runs
        print("snapshot of Neo4j:", info.nodes, "nodes,", info.relationships, "relationships")
        # end::snapshot[]
    finally:
        await memory.close()

    # tag::restore[]
    local = Memory(await RelateStore.open("./copy-of-neo4j.rl"))
    try:
        await local.setup()
        info = await restore_graph(local.store, "./snapshots/neo4j.jsonl")
        print("restored into Relate:", info.nodes, "nodes,", info.relationships, "relationships")
    finally:
        await local.close()
    # end::restore[]


asyncio.run(main())
