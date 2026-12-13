"""Export and refresh one agent's cache. An exported file never confers permissions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

from neo4j_agent_memory._slice_format import SliceBudget, SliceInfo, read_info
from neo4j_agent_memory.errors import ConfigError, LocalStoreError, ScopeError
from neo4j_agent_memory.scope import Grant, Principal, SessionContext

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
    # A local relationship can join two pulled nodes. Neither endpoint
    # then has a local node from which the first query can discover it.
    links = await memory.store.read(
        "MATCH (j:JournalEntry {op:'long_term.add_relationship'}) "
        "WHERE j.state IN ['pending','rejected','blocked'] RETURN j.args AS args", {})
    if links:
        endpoints = {i for row in links for i in json.loads(row["args"]).get("references", {})}
        local = await memory.store.read(
            "UNWIND $ids AS id MATCH (e:Entity {id:id, syncState:'local'}) RETURN e.id AS id",
            {"ids": sorted(endpoints)})
        ids.update(endpoints - {r["id"] for r in local})
    return tuple(sorted(ids))


async def apply(memory: Memory, path: str | Path, *, pinned: Sequence[str] | None = None) -> SliceInfo:
    """Validate a complete slice before replacing the cached graph in one transaction."""
    return await _apply(memory, path, None, pinned=pinned)


async def _apply(memory: Memory, path: str | Path, request: PullRequest | None, *,
                 pinned: Sequence[str] | None = None) -> SliceInfo:
    if not memory.config.local.enabled:
        raise ConfigError("applying a slice requires local.enabled")
    from neo4j_agent_memory._slice_apply import refresh

    memory._writable()
    async with (memory._serial("local-write"), memory._serial("outbox"),
                memory._flush_lock(), memory._serial("local")):
        return await refresh(memory, Path(path), request, expected_pins=pinned)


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

    async def export(self, agent_id: str, *, principal: Principal, grants: Sequence[Grant],
                     users: Sequence[str] = (), budget: SliceBudget | None = None, pinned: Sequence[str] = (),
                     personal_vectors: bool = False, path: str | Path) -> SliceInfo:
        """Export on behalf of an authenticated agent using the caller's current grants."""
        from neo4j_agent_memory._slice_export import _authorize, _ids
        from neo4j_agent_memory.schema.manager import require_schema_record
        from neo4j_agent_memory.spaces import _allows

        if not isinstance(principal, Principal) or principal.kind != "agent" or principal.id != agent_id:
            raise ScopeError("the authenticated agent must match the requested slice")
        origin = self._m.origin
        context = SessionContext("export", "", agent_id, origin or "uninitialized", principal, tuple(grants))
        named = _ids(users, "users")
        if any(not _allows(context, "write", "user:" + user) for user in named):
            raise ScopeError("requested user is outside the agent's authorized set")
        if not origin:
            # An interrupted upgrade also leaves origin unset. Grant checks
            # still precede even the diagnostic schema read.
            _authorize(context, named)
            await require_schema_record(self._m.store)
            raise LocalStoreError("setup is required before export")
        return await self._m.session(context).slices.export(
            users=named, budget=budget, pinned=pinned, personal_vectors=personal_vectors, path=path)

    async def apply(self, path: str | Path, *, pinned: Sequence[str] | None = None) -> SliceInfo:
        return await apply(self._m, path, pinned=pinned)

    async def pull(self, remote, *, users: Sequence[str] = (), budget: SliceBudget | None = None,
                   personal_vectors: bool = False) -> SliceInfo:
        """Push pending work, then refresh from the remote."""
        from neo4j_agent_memory.outbox import pull

        return await pull(self._m, remote, users=users, budget=budget, personal_vectors=personal_vectors)
