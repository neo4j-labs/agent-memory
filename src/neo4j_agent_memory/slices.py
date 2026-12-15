"""Export and refresh one agent's cache. An exported file never confers permissions."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

from neo4j_agent_memory._slice_format import _object, read_info
from neo4j_agent_memory.outbox import PushReport
from neo4j_agent_memory.errors import ConfigError, LocalStoreError, ScopeError
from neo4j_agent_memory.schema.sync_records import REFRESH_LINK, SLICE
from neo4j_agent_memory.scope import Grant, Principal, SessionContext, _literal_id

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory
    from neo4j_agent_memory.remote import PullRequest

__all__ = ["SliceBudget", "SliceInfo", "apply", "read_info"]


@dataclass(frozen=True, slots=True)
class SliceBudget:
    """Only workspace items and the links between them use this allowance."""

    max_items: int
    max_bytes: int

    def __post_init__(self) -> None:
        if not all(type(v) is int and v >= 0 for v in (self.max_items, self.max_bytes)):
            raise ValueError("slice limits must be non-negative integers")


@dataclass(frozen=True, slots=True)
class SliceInfo:
    """The scope and record counts of one complete slice."""

    slice_id: str
    agent_id: str
    users: tuple[str, ...]
    spaces: tuple[str, ...]
    issued_at: datetime
    expires_at: datetime
    nodes: int
    relationships: int
    withdrawn: tuple[str, ...]
    complete: bool
    origin: str
    tombstones: int
    withdrawals: int
    erasures: int
    push_report: PushReport | None = None


async def record(memory: Memory) -> dict | None:
    """Return the single local slice record, separate from the store's own origin."""
    rows = await memory.store.read(
        f"MATCH (p:PipelineMeta {{workspaceId:''}}) WHERE {SLICE.predicate('p')} "
        "RETURN properties(p) AS slice LIMIT 2", {})
    if len(rows) > 1:
        raise LocalStoreError("multiple local slice records")
    return rows[0]["slice"] if rows else None


REFRESH_LINKS = f"MATCH (n:PipelineMeta {{workspaceId:''}}) WHERE {REFRESH_LINK.predicate('n')}"


async def saved_links(memory: Memory) -> list[dict]:
    """Links staged before a refresh removed their pulled endpoints."""
    rows = await memory.store.read(REFRESH_LINKS + " RETURN n.applying AS link", {})
    return [json.loads(r["link"], object_pairs_hook=_object) for r in rows]


async def pinned(memory: Memory) -> tuple[str, ...]:
    """Ids of pulled nodes referenced by surviving local and quarantined work."""
    rows = await memory.store.read(
        "MATCH (n {syncState:'local'})--(p {syncState:'pulled'}) RETURN DISTINCT p.id AS id", {})
    ids = {r["id"] for r in rows if r["id"]}
    ids.update(link["pid"] for link in await saved_links(memory) if "pid" in link)
    pending = await memory.store.read(
        "MATCH (n {syncState:'local'}) WHERE n.pendingLinks IS NOT NULL RETURN n.pendingLinks AS links", {})
    for row in pending:
        ids.update(link["pid"] for link in json.loads(row["links"]))
    # A local relationship can join two pulled nodes. Neither endpoint
    # then has a local node from which the first query can discover it.
    from neo4j_agent_memory.journal import pending_relationship_endpoints

    endpoints = await pending_relationship_endpoints(memory)
    if endpoints:
        local = await memory.store.read(
            "UNWIND $ids AS id MATCH (e:Entity {id:id, syncState:'local'}) RETURN e.id AS id",
            {"ids": sorted(endpoints)})
        ids.update(endpoints - {r["id"] for r in local})
    return tuple(sorted(ids))


async def apply(memory: Memory, path: str | Path, *, pinned: Sequence[str] | None = None) -> SliceInfo:
    """Validate a complete slice before replacing the cached graph in recoverable batches."""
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
        from neo4j_agent_memory._slice_export import export

        _literal_id(agent_id)
        if not isinstance(principal, Principal) or principal.kind != "agent" or principal.id != agent_id:
            raise ScopeError("the authenticated agent must match the requested slice")
        context = SessionContext("export", "", agent_id, self._m.origin or "uninitialized", principal, tuple(grants))
        return await export(self._m, context, users=users, budget=budget, pinned=pinned,
                            personal_vectors=personal_vectors, path=Path(path), programmatic=True)

    async def apply(self, path: str | Path, *, pinned: Sequence[str] | None = None) -> SliceInfo:
        return await apply(self._m, path, pinned=pinned)

    async def pull(self, remote, *, users: Sequence[str] = (), budget: SliceBudget | None = None,
                   personal_vectors: bool = False) -> SliceInfo:
        """Push pending work, then refresh from the remote."""
        from neo4j_agent_memory.outbox import pull

        return await pull(self._m, remote, users=users, budget=budget, personal_vectors=personal_vectors)
