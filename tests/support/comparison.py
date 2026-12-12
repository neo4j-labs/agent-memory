"""Snapshot one run and provide a clean store on the same backend for its comparison."""

from contextlib import asynccontextmanager

from conftest import wipe_neo4j
from neo4j_agent_memory.stores import Neo4jStore, RelateStore
from support.recording import dump


@asynccontextmanager
async def comparison_store(store, tmp_path, name):
    expected = await dump(store)
    if isinstance(store, Neo4jStore):
        # Neo4j Community has one database. Preserve the snapshot before clearing it.
        await wipe_neo4j(store)
        yield expected, store
    else:
        other = await RelateStore.open(tmp_path / f"{name}.rl")
        try:
            yield expected, other
        finally:
            await other.close()
