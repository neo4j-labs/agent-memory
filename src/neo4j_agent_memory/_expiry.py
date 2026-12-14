"""Expire the cache at setup or first use. Refresh and journal delivery remain available."""

from __future__ import annotations

from typing import TYPE_CHECKING

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.errors import LocalStoreError
from neo4j_agent_memory.slices import record

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory


# History has no independent owner or space. A cache eviction must remove
# earlier content along with the owner, even for an unjournalled local edit.
EVICT_UNOWNED_HISTORY = (
    "MATCH (r:MemoryRevision) WHERE NOT EXISTS { MATCH ()-[:EARLIER_REVISION]->(r) } DETACH DELETE r"
)


async def check(memory: Memory, *, maintenance: bool = False) -> None:
    """Read the persisted record under the same lock as refresh, never a slice's local file."""
    async with memory._serial("local"):
        source = await record(memory)
        if not source or (not source.get("expired") and source["expiresAt"] > memory._now()):
            return
        if not source.get("expired") and not memory.read_only:
            await _purge(memory, source["id"])
        if not maintenance:
            raise LocalStoreError("the local store expired; pull to refresh")


async def _purge(memory: Memory, key: str) -> None:
    """Delete cached copies atomically. No server-side deletion is implied by eviction."""
    ops = [
        (Q.SUMMARY_INVALIDATE_CACHE, {}),
        ("MATCH (n) WHERE n.syncState IN ['pulled','derived'] "
         "AND NOT n:Tombstone AND NOT n:Withdrawal AND NOT n:PipelineMeta DETACH DELETE n", {}),
        # Quarantine replaces space. The original owner is still personal.
        ("MATCH (n {syncState:'local'}) WHERE n.space STARTS WITH 'user:' "
         "OR n.priorSpace STARTS WITH 'user:' DETACH DELETE n", {}),
        ("MATCH (j:JournalEntry) WHERE j.state IN ['duplicate','applied'] "
         "WITH collect(j.id) AS acknowledged MATCH (n {syncState:'local'}) "
         "WHERE n.journalId IN acknowledged DETACH DELETE n", {}),
        ("MATCH (j:JournalEntry) WHERE j.state IN ['duplicate','applied'] DELETE j", {}),
        (EVICT_UNOWNED_HISTORY, {}),
        ("MATCH (p:PipelineMeta {id:$key, workspaceId:''}) SET p.expired=true", {"key": key}),
    ]
    await memory._prepare_write(ops)
    await memory.store.write_batch(ops)
