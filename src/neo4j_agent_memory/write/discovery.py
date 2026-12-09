"""Conversation discovery and cursor reads shared by the stages of one flush pass."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping, Sequence

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.errors import ScopeError
from neo4j_agent_memory.scope import Scope

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory
    from neo4j_agent_memory.write.runner import CursorWrite


def in_flush_scope(row: Mapping[str, Any], scope: Scope | None) -> bool:
    """Whether a conversation, trace or cursor row belongs to `scope` (shared rows have no userId)."""
    if scope is None:
        return True
    if (row.get("userId") or "") != scope.user_id:
        return False
    return scope.conversation_id is None or row.get("conversationId", row.get("id")) == scope.conversation_id


def conversation_rows(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """FLUSH_CONVERSATIONS' rows with one row per conversation id. On Neo4j, concurrent first
    writes from separate writers can leave two Conversation nodes with one id (no uniqueness
    constraint in schema version 1); a second row would start from the cursor the pass read
    before the first row's windows moved it, and process the same windows again in every pass."""
    seen: set[str] = set()
    out = []
    for row in rows:
        if row["id"] not in seen:
            seen.add(row["id"])
            out.append(row)
    return out


class _PassState:
    """One pass's conversation discovery and cursor reads, shared by its stages.

    Cursor writes enter the cache with their store write, so a unit stage sees the cursor its
    upstream stage wrote earlier in this same pass without reading it again.
    """

    def __init__(self, memory: Memory, scope: Scope | None,
                 discovered: Sequence[Mapping[str, Any]] | None = None) -> None:
        self.memory = memory
        self.scope = scope
        self._discovered = list(discovered) if discovered is not None else None
        self._cursors: dict[str, dict[str, Mapping[str, Any]]] = {}

    async def conversations(self) -> list[Mapping[str, Any]]:
        if self._discovered is None:
            if self.scope is None:
                rows = await self.memory._read(Q.FLUSH_CONVERSATIONS, {})
            else:
                rows = await self.memory._read(Q.FLUSH_SCOPED_CONVERSATIONS, self.scope.params())
            self._discovered = conversation_rows(rows)
        return self._discovered

    async def cursors(self, stage: str) -> dict[str, Mapping[str, Any]]:
        if stage not in self._cursors:
            rows = await self.memory._read(Q.STAGE_CURSORS, {"stage": stage})
            rows = [row for row in rows if in_flush_scope(row, self.scope)]
            self._cursors[stage] = {row["conversationId"]: row for row in rows}
        return self._cursors[stage]

    def cursor_written(self, stage: str, cursor: CursorWrite) -> None:
        params = cursor.op[1]
        self._cursors.setdefault(stage, {})[params["cursor"]["conversationId"]] = {
            "id": params["cursorId"], **params["cursor"],
        }


async def discover_scope(memory: Memory, scope: Scope) -> list[Mapping[str, Any]]:
    """The scope's conversations, or ScopeError for a missing or cross-user conversation."""
    rows = conversation_rows(await memory._read(Q.FLUSH_SCOPED_CONVERSATIONS, scope.params()))
    if scope.conversation_id is not None and not rows:
        raise ScopeError(f"no conversation {scope.conversation_id} in this scope")
    return rows
