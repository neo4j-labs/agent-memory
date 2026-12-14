"""`memory.retention`: what retention archived or demoted, and its undo (moved from
`neo4j_agent_memory.memory`). Nothing of retention is imported until a call runs."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Sequence

from neo4j_agent_memory._local_policy import local_read, local_unsupported
from neo4j_agent_memory.checks import check_count
from neo4j_agent_memory.namespaces._args import _list_arg
from neo4j_agent_memory.scope import Scope

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory


_RETENTION_STATES = ("archived", "demoted", "kept")
_RETENTION_KINDS = ("message", "statement", "observation")


class RetentionMemory:
    """Archived and demoted memory (ADR 0114). Retention is not `forget`: nothing here
    deletes anything. The `retention` step of `flush()` demotes and archives items by policy and
    keeps them in the graph; these calls list what it decided and why, keep items out of the
    policies' reach, give them back, and clear the states. They work whatever the configuration
    says now, so a store written with retention on can be audited with it off. A scope with no
    user (the shared scope, which is never subject) is refused with ValueError. Nothing of
    retention is imported until one of them is called."""

    def __init__(self, memory: Memory) -> None:
        self._m = memory

    @local_read
    async def archived(
        self,
        scope: Scope,
        *,
        states: Sequence[str] = ("archived", "demoted"),
        kinds: Sequence[str] = _RETENTION_KINDS,
        limit: int = 100,
    ) -> list[Any]:
        """The scope user's messages, statements and observations in the given states
        (`"kept"` may be asked for), newest `since` first, then by id, at most `limit` of each
        kind; with a conversation in the scope, only that conversation's. Each is a `Retained`:
        its id and kind, state, reason, policy (`age`, `relevance` or `caller`), when the state
        began (`since`), when it was decided, the touch time that decided it, its recorded
        retrievals and the conversation it belongs to. A read: allowed on a read-only Memory."""
        from neo4j_agent_memory import retention as _retention

        chosen_states = _list_arg(states, "states")
        chosen_kinds = _list_arg(kinds, "kinds")
        for name, values, allowed in (("states", chosen_states, _RETENTION_STATES), ("kinds", chosen_kinds, _RETENTION_KINDS)):
            if not values or not set(values) <= set(allowed):
                raise ValueError(f"{name} must be a non-empty list from {list(allowed)}, got {list(values)!r}")
        check_count(limit, "limit")
        reader = self._m._reader(scope, chosen_kinds)
        return await self._m._read_scope(
            scope, lambda: _retention.archived(reader, scope, states=chosen_states, kinds=chosen_kinds, limit=limit),
            hidden=[],
        )

    @local_unsupported
    async def reinstate(self, scope: Scope, ids: Sequence[str]) -> int:
        """Mark the given items of the scope user `kept`: no policy changes them until
        `release`. Ids that are not the scope user's messages, statements or observations are
        ignored. Returns how many were set. The next flush with the step on computes the user
        again."""
        from neo4j_agent_memory import retention as _retention

        async with self._m._scoped_write(scope) as commit:
            return await _retention.reinstate(self._m, scope, _list_arg(ids, "ids"), commit)

    @local_unsupported
    async def release(self, scope: Scope, ids: Sequence[str]) -> int:
        """Give the given `kept` items of the scope user back to the policies; the next flush
        with the step on decides them. Returns how many were released."""
        from neo4j_agent_memory import retention as _retention

        async with self._m._scoped_write(scope) as commit:
            return await _retention.release(self._m, scope, _list_arg(ids, "ids"), commit)

    @local_unsupported
    async def clear(self, scope: Scope) -> int:
        """Remove every state but `kept` from the scope user's items, for instance after
        switching `retention.enabled` off, when the step no longer runs and leaves its states.
        Returns how many items were cleared."""
        from neo4j_agent_memory import retention as _retention

        async with self._m._scoped_write(scope) as commit:
            return await _retention.clear_states(self._m, scope, commit)
