"""Conversation discovery and cursor reads shared by the stages of one flush pass."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Sequence

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.errors import ScopeError
from neo4j_agent_memory.scope import Scope

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory
    from neo4j_agent_memory.write.runner import CursorWrite


@dataclass(frozen=True, slots=True)
class FlushSelection:
    """The rows and non-shared users selected by one flush (all of them when `scope` is None)."""

    scope: Scope | None = None

    def includes(self, row: Mapping[str, Any]) -> bool:
        """Whether a conversation, trace, cursor or per-user row belongs to this selection."""
        if self.scope is None:
            return True
        if (row.get("userId") or "") != self.scope.user_id:
            return False
        return (self.scope.conversation_id is None
                or row.get("conversationId", row.get("id")) == self.scope.conversation_id)

    def users(self, rows: Iterable[str | Mapping[str, Any] | None]) -> list[str]:
        """The selected, non-shared user ids named by rows or by an iterable of ids, sorted."""
        users = {row if row is None or isinstance(row, str) else row.get("userId") for row in rows}
        if self.scope is not None:
            users &= {self.scope.user_id}
        return sorted(user for user in users if isinstance(user, str) and user)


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

    def __init__(self, memory: Memory, selection: FlushSelection | None = None,
                 discovered: Sequence[Mapping[str, Any]] | None = None) -> None:
        self.memory = memory
        self.selection = selection or FlushSelection()
        self.scope = self.selection.scope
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
            if self.scope is None:
                rows = await self.memory._read(Q.STAGE_CURSORS, {"stage": stage})
            else:
                rows = await self.memory._read(Q.STAGE_CURSORS_IN_SCOPE, {**self.scope.params(), "stage": stage})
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
