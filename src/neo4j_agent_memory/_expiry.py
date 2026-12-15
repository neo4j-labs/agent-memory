"""Expire the cache at setup or first use. Refresh and journal delivery remain available."""

from __future__ import annotations

from typing import TYPE_CHECKING

from neo4j_agent_memory import _slice_batches as batches
from neo4j_agent_memory.errors import LocalStoreError
from neo4j_agent_memory.slices import record

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory


async def check(memory: Memory, *, maintenance: bool = False) -> None:
    """Read the persisted record under the same lock as refresh, never a slice's local file."""
    async with memory._serial("local"):
        source = await record(memory)
        if not source:
            return
        if source.get("applying"):
            if maintenance:
                return
            raise LocalStoreError("a slice refresh is unfinished; pull or apply again")
        if not source.get("expired") and source["expiresAt"] > memory._now():
            return
        if not source.get("expired") and not memory.read_only:
            await _purge(memory, source["id"])
        if not maintenance:
            raise LocalStoreError("the local store expired; pull to refresh")


async def _purge(memory: Memory, key: str) -> None:
    """While expired, retry eviction until the last transaction marks it complete."""
    final = batches.plan([
        ("MATCH (p:PipelineMeta {id:$key, workspaceId:''}) SET p.expired=true", {"key": key}),
    ])[0]
    await memory._prepare_write(final)
    store = memory.store
    await batches.evict(store)
    # Quarantine replaces space. The original owner is still personal.
    await batches.delete(store, "MATCH (n {syncState:'local'}) WHERE n.space STARTS WITH 'user:' "
                                "OR n.priorSpace STARTS WITH 'user:'")
    await batches.delete(store, "MATCH (n {syncState:'local'}) WHERE EXISTS { "
                                "MATCH (j:JournalEntry {id:n.journalId}) WHERE j.state IN ['duplicate','applied'] }")
    await batches.delete(store, "MATCH (n:JournalEntry) WHERE n.state IN ['duplicate','applied']")
    await batches.unowned_history(store)
    await store.write_batch(final)
