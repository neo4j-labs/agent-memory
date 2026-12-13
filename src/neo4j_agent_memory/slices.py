"""Export and refresh one agent's cache. An exported file never confers permissions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

from neo4j_agent_memory._slice_format import SliceBudget, SliceInfo, read_info
from neo4j_agent_memory.errors import ConfigError, LocalStoreError
from neo4j_agent_memory.scope import SessionContext

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory
    from neo4j_agent_memory.remote import PullRequest

__all__ = ["SliceBudget", "SliceInfo", "apply", "read_info"]


async def record(memory: Memory) -> dict | None:
    """Return the single local slice record, separate from the store's own origin."""
    rows = await memory.store.read(
        "MATCH (p:PipelineMeta {workspaceId:''}) WHERE p.id STARTS WITH 'slice:' "
        "RETURN properties(p) AS slice LIMIT 2", {})
    if len(rows) > 1:
        raise LocalStoreError("multiple local slice records")
    return rows[0]["slice"] if rows else None


async def pinned(memory: Memory) -> tuple[str, ...]:
    """Ids of pulled nodes referenced by surviving local and quarantined work."""
    rows = await memory.store.read(
        "MATCH (n {syncState:'local'})--(p {syncState:'pulled'}) RETURN DISTINCT p.id AS id", {})
    ids = {r["id"] for r in rows if r["id"]}
    pending = await memory.store.read(
        "MATCH (n {syncState:'local'}) WHERE n.pendingLinks IS NOT NULL RETURN n.pendingLinks AS links", {})
    for row in pending:
        ids.update(link["pid"] for link in json.loads(row["links"]))
    return tuple(sorted(ids))


async def apply(memory: Memory, path: str | Path) -> SliceInfo:
    """Validate a complete slice before replacing the cached graph in one transaction."""
    return await _apply(memory, path, None)


async def _apply(memory: Memory, path: str | Path, request: PullRequest | None) -> SliceInfo:
    if not memory.config.local.enabled:
        raise ConfigError("applying a slice requires local.enabled")
    from neo4j_agent_memory._slice_apply import refresh

    memory._writable()
    async with (memory._serial("local-write"), memory._serial("outbox"),
                memory._flush_lock(), memory._serial("local")):
        return await refresh(memory, Path(path), request)


class SessionSlices:
    """Export with the session's grants and the agent bound by the server."""

    def __init__(self, memory: Memory, context: SessionContext):
        self._m = memory
        self._context = context

    async def export(self, *, users: Sequence[str] = (), budget: SliceBudget | None = None,
                     pinned: Sequence[str] = (), personal_vectors: bool = False, path: str | Path) -> SliceInfo:
        """Export authorized agent, team, workspace and named personal records."""
        from neo4j_agent_memory._slice_export import export

        return await export(self._m, self._context, users=users, budget=budget, pinned=pinned,
                            personal_vectors=personal_vectors, path=Path(path))


class Slices:
    """The server export and local refresh operations exposed by Memory."""

    def __init__(self, memory: Memory):
        self._m = memory

    async def apply(self, path: str | Path) -> SliceInfo:
        return await apply(self._m, path)

    async def pull(self, remote, *, users: Sequence[str] = (), budget: SliceBudget | None = None,
                   personal_vectors: bool = False) -> SliceInfo:
        """Push pending work, then refresh from the remote."""
        from neo4j_agent_memory.outbox import pull

        return await pull(self._m, remote, users=users, budget=budget, personal_vectors=personal_vectors)
