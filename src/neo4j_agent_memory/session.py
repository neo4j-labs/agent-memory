"""A deliberately limited view of Memory bound to a principal and conversation (ADR 0285)."""

from __future__ import annotations

import inspect
from collections.abc import Mapping, Sequence, Set
from functools import cache
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Callable

from neo4j_agent_memory.scope import Scope, SessionContext, _SessionScope

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory

# Opt in to delegation explicitly. A new operator method must never become reachable
# through a session just because it was added to Memory.
_USER_READS = ("search", "context", "recall_traces")
_VERBS = (*_USER_READS, "remember", "flush", "learn", "recall_procedures", "forget")
_NAMESPACES = {
    "short_term": (
        "add_message", "add_messages", "get_conversation", "list_sessions", "search_messages",
        "delete_message", "clear_session",
    ),
    "long_term": (
        "add_entity", "add_relationship", "get_entity", "get_entity_by_name", "get_related_entities",
        "merge_duplicate_entities", "search_entities", "add_fact", "add_preference", "search_facts",
        "search_preferences",
    ),
    "reasoning": (
        "start_trace", "add_step", "record_tool_call", "complete_trace", "get_trace_with_steps",
        "get_similar_traces", "list_traces", "get_tool_stats", "record_decision", "get_precedents",
        "set_decision_outcome",
    ),
    "retention": ("archived", "reinstate", "release", "clear"),
}
_BOUND = frozenset(("scope", "user_id", "agent_id", "space", "by", "team_id", "session_id"))


def _check_arguments(args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
    for key in kwargs:
        if key in _BOUND:
            raise ValueError(f"{key} cannot be supplied through a session")
    # Scope is never data, even inside a batch, metadata or tool arguments. Check
    # containers without consuming iterators, and tolerate self-referential inputs.
    pending = [*args, *kwargs.values()]
    seen: set[int] = set()
    while pending:
        value = pending.pop()
        if isinstance(value, Scope):
            raise ValueError("a Scope cannot be supplied through a session")
        if isinstance(value, (str, bytes, bytearray)) or id(value) in seen:
            continue
        if isinstance(value, Mapping):
            seen.add(id(value))
            pending.extend(value.keys())
            pending.extend(value.values())
        elif isinstance(value, (Sequence, Set)):
            seen.add(id(value))
            pending.extend(value)


@cache
def _signature(fn: Callable[..., Any]) -> inspect.Signature:
    """Mirror the core signature without the arguments supplied by the session."""
    sig = inspect.signature(fn)
    return sig.replace(parameters=[p for p in sig.parameters.values() if p.name != "self" and p.name not in _BOUND])


def _bind(fn: Callable[..., Any], scope: _SessionScope) -> Callable[..., Any]:
    signature = _signature(fn.__func__)

    async def call(*args: Any, **kwargs: Any) -> Any:
        _check_arguments(args, kwargs)
        supplied = signature.bind(*args, **kwargs).arguments
        if fn.__name__ == "start_trace":
            supplied["session_id"] = scope._session.session_id
        return await fn(scope=scope, **supplied)

    call.__name__ = fn.__name__
    call.__signature__ = signature  # type: ignore[attr-defined]
    return call


class MemorySession:
    """The scoped operations of one memory. The owner retains its store and lifecycle."""

    def __init__(self, memory: Memory, context: SessionContext) -> None:
        self._context = context
        scope = _SessionScope(context.user_id, context.session_id, _session=context)
        for name in _VERBS:
            setattr(self, name, _bind(getattr(memory, name), scope))
        for namespace, names in _NAMESPACES.items():
            target = getattr(memory, namespace)
            setattr(self, namespace, SimpleNamespace(**{n: _bind(getattr(target, n), scope) for n in names}))

        # Only the three reads used by tools and adapters may drop the conversation.
        # In particular, there is no path from here to a whole-user forget or flush.
        user = _SessionScope(context.user_id, _session=context)
        self._user_reads = SimpleNamespace(**{n: _bind(getattr(memory, n), user) for n in _USER_READS})
