"""A deliberately limited view of Memory bound to a principal and conversation (ADR 0285)."""

from __future__ import annotations

import inspect
from collections.abc import Mapping, Sequence, Set
from dataclasses import replace
from functools import cache
from types import MappingProxyType, SimpleNamespace
from typing import TYPE_CHECKING, Any, Callable

from neo4j_agent_memory._relationships import check_relationship_properties
from neo4j_agent_memory.errors import ConfigError, ScopeError, VisibilityError
from neo4j_agent_memory.scope import Scope, SessionContext, _SessionScope, _literal_id
from neo4j_agent_memory.spaces import _allows, _check_agents, check, readable

if TYPE_CHECKING:
    from neo4j_agent_memory.config import MemoryConfig
    from neo4j_agent_memory.memory import Memory

# Opt in to delegation explicitly. A new operator method must never become reachable
# through a session just because it was added to Memory.
_USER_READS = ("search", "context", "recall_traces")
_VERBS = (*_USER_READS, "lookup", "remember", "flush", "learn", "recall_procedures", "forget", "forget_memory", "counts", "wipe")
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


_WORKBENCH = {
    "verdicts": ("record", "request_judge", "list", "effective", "state"),
    "curation": ("promote", "demote", "demote_by_agent", "remove"),
    "review": ("pending", "decide", "decide_many", "history", "counts", "unmerge", "release", "remove_by_agent"),
    "skills": ("distill", "job", "list", "get", "check_drift", "recall", "publish", "unpublish"),
    "ontologies": ("create", "revise", "get", "list", "revisions", "assign", "set_default"),
    "runs": ("start", "complete", "get", "list", "assign", "stats", "daily", "markers", "add_marker",
             "tool_usage", "tool_gaps", "unmet_criteria", "step_vocabulary", "similar", "observations"),
    "run_sets": ("create", "list", "get", "compare", "export"),
    "agents": ("create", "update", "get", "list", "criteria", "delete"),
}
# Every call a session delegates, by namespace; "" holds the session's own methods.
DELEGATED_CALLS: Mapping[str, tuple[str, ...]] = MappingProxyType({"": _VERBS, **_NAMESPACES, **_WORKBENCH})


def _check_arguments(args: tuple[Any, ...], kwargs: dict[str, Any], *, target: bool = False) -> None:
    for key in kwargs:
        if key in _BOUND and not (target and key == "agent_id"):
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
def _signature(fn: Callable[..., Any], target: bool = False) -> inspect.Signature:
    """Mirror the core signature without the arguments supplied by the session."""
    sig = inspect.signature(fn)
    hidden = _BOUND - {"agent_id"} if target else _BOUND
    return sig.replace(parameters=[p for p in sig.parameters.values() if p.name != "self" and p.name not in hidden])


_RUN_READS = frozenset((
    "get_conversation", "list_sessions", "search_messages", "get_trace_with_steps",
    "get_similar_traces", "list_traces", "get_tool_stats", "recall_traces",
))
_READS = _RUN_READS.union((
    "search", "context", "recall_procedures", "get_entity", "get_entity_by_name",
    "get_related_entities", "search_entities", "search_facts", "search_preferences",
    "get_precedents", "archived",
))
_USER_WRITES = frozenset((
    "remember", "flush", "learn", "add_message", "add_messages", "start_trace",
    "complete_trace", "add_step", "record_tool_call", "reinstate", "release", "clear",
))


def _decision_spaces(scope: Scope, *, owner: str | None = None) -> tuple[str, ...]:
    """Where set_decision_outcome may act. Only one target per level, even for a wildcard."""
    targets = ["user:" + scope.user_id] if scope.user_id else []
    if scope.agent_id:
        targets.append("agent:" + scope.agent_id)
    if scope.team_id:
        targets.append("team:" + scope.team_id)
    if isinstance(scope, _SessionScope):
        # Outcome edits take a decision id, so its space is known only after
        # lookup. Do not disclose the existence of an unreadable decision.
        if owner in targets:
            pattern = owner.partition(":")[0] + ":*"
            if any(s.space in (owner, pattern) and s.part is None for s in readable(scope)):
                check(scope, "write", owner)
        targets = [key for key in targets if _allows(scope._session, "write", key)]
    return tuple(targets)


def _authorize_read(scope: _SessionScope, name: str, supplied: dict[str, Any]) -> None:
    spaces = readable(scope)
    if not spaces:
        raise VisibilityError("read permission required on a readable space")
    if scope._agents_enabled:
        # Each read path checks the requested kinds and restricts its queries to
        # these spaces. A scoped read can cross several spaces only in this mode.
        return
    # Existing queries with agents off read a single user (or shared) partition.
    # Only calls that return exclusively run content can accept a partial read.
    if spaces[0].part is None:
        return
    if spaces[0].part == "runs":
        if name in _RUN_READS:
            return
        if name in ("search", "archived") and "kinds" in supplied:
            kinds = tuple(supplied["kinds"])
            allowed = ("message", "trace") if name == "search" else ("message",)
            if kinds and all(kind in allowed for kind in kinds):
                supplied["kinds"] = kinds
                return
    raise VisibilityError("read permission required on user space for this content")


def _authorize(scope: _SessionScope, config: MemoryConfig, name: str, supplied: dict[str, Any]) -> None:
    """Check the destination before dispatch, including any ownership or existence reads."""
    if name in ("counts", "wipe", "forget_memory"):
        # The operation validates its target before any mutation.
        return
    if name == "learn":
        if scope._agents_enabled:
            return  # Memory.learn always directs these callers to skills.distill().
        if not scope.user_id:
            raise VisibilityError("write permission required on a user space")
    if name == "lookup":
        # The lookup itself checks each label and hides a denial as a missing identifier.
        return
    if name in _READS:
        return _authorize_read(scope, name, supplied)
    user = "user:" + scope.user_id if scope.user_id else "org:"
    if name in ("add_fact", "add_preference", "record_decision"):
        key = scope._statement_space(config, supplied.get("level"), preference=name == "add_preference")
        check(scope, "write", key)
        if scope._agents_enabled and name == "record_decision":
            if any(supplied.get(k) for k in ("based_on", "trace_id", "rules", "precedent")):
                if not any(s.space in (user, "user:*") and s.part is None for s in readable(scope)):
                    raise VisibilityError("full user read required to link a decision to personal sources")
            if supplied.get("entities"):
                check(scope, "read", "org:")
    elif name == "merge_duplicate_entities" and not scope._agents_enabled:
        check(scope, "write", user)
    elif name in ("add_entity", "add_relationship"):
        if scope._agents_enabled and not scope.user_id and not scope.agent_id:
            check(scope, "write", "org:")
            if not config.curation.direct_writes:
                raise VisibilityError("workspace writes require curation.direct_writes")
            return
        if scope.agent_id and _allows(scope._session, "write", "agent:" + scope.agent_id):
            return
        check(scope, "write", user)
    elif name == "set_decision_outcome" and scope._agents_enabled:
        if not _decision_spaces(scope):
            raise VisibilityError("write permission required on a user, agent or team space")
    elif name in ("forget", "clear_session", "delete_message"):
        if scope._agents_enabled and not scope.user_id:
            raise VisibilityError("forget permission required on a user space")
        check(scope, "forget", user)
        check(scope, "read", user)
        keys = (user, "user:*") if scope.user_id else (user,)
        if not any(s.space in keys and s.part != "numbers" for s in readable(scope)):
            raise VisibilityError("read permission required on user space for run content")
    elif name in _USER_WRITES or name == "set_decision_outcome":
        if scope._agents_enabled and not scope.user_id:
            raise VisibilityError("write permission required on a user space")
        check(scope, "write", user)
    else:
        raise AssertionError(f"missing session permission rule for {name}")


def _bind(fn: Callable[..., Any], scope: _SessionScope, memory: Memory, *,
          workbench: bool = False) -> Callable[..., Any]:
    target = workbench and "agent_id" in inspect.signature(fn).parameters
    signature = _signature(fn.__func__, target)
    workspace_merge = scope._agents_enabled and fn.__name__ == "merge_duplicate_entities"
    relationship_write = scope._agents_enabled and fn.__name__ == "add_relationship"

    async def call(*args: Any, **kwargs: Any) -> Any:
        _check_arguments(args, kwargs, target=target)
        supplied = signature.bind(*args, **kwargs).arguments
        _literal_id(supplied.get("agent_id"))
        target_scope = scope
        if workspace_merge:
            # Check the same grants as unmerge before even reading agent status.
            from neo4j_agent_memory.namespaces.review import _access

            _access(scope)
        elif relationship_write:
            # Refuse denied writes and reserved fields before the retirement read (ADR 0444).
            _authorize(scope, memory.config, fn.__name__, supplied)
            check_relationship_properties(supplied.get("properties"))
        if scope._agents_enabled:
            retired = await _check_agents(memory.store, scope.agent_id, readable(scope))
            target_scope = replace(scope, _retired=retired)
        if workbench:
            # These calls check against the actual target run or agent inside
            # their namespace, using the same code for program scopes.
            if "changes" in supplied:
                supplied.update(supplied.pop("changes"))
        elif not (workspace_merge or relationship_write):
            _authorize(scope, memory.config, fn.__name__, supplied)
        if fn.__name__ == "start_trace":
            supplied["session_id"] = scope._session.session_id
        # A team writer may have no access to the end user's run. Store
        # the shared statement without creating or attaching that run.
        if (scope._agents_enabled and fn.__name__ in ("add_fact", "add_preference", "record_decision")
                and not _allows(scope._session, "write", "user:" + scope.user_id)):
            target_scope = replace(target_scope, conversation_id=None)
        return await fn(scope=target_scope, **supplied)

    call.__name__ = fn.__name__
    call.__signature__ = signature  # type: ignore[attr-defined]
    return call


def _check_session_identity(memory: Memory, agent_id: str, origin: str) -> None:
    if memory.config.agents.enabled and agent_id in memory._retired_agents:
        raise ScopeError("the agent is retired")
    if origin != memory.origin:
        raise ScopeError("session origin does not match this store")


def _session_scope(memory: Memory, context: SessionContext, conversation: str | None) -> _SessionScope:
    enabled = memory.config.agents.enabled
    _check_session_identity(memory, context.agent_id, context.origin)
    return _SessionScope(
        context.user_id, conversation,
        agent_id=(context.agent_id or None) if enabled else None,
        team_id=context.team_id if enabled else None,
        _session=context, _agents_enabled=enabled,
    )


class MemorySession:
    """The scoped operations of one memory. The owner retains its store and lifecycle."""

    def __init__(self, memory: Memory, scope: _SessionScope) -> None:
        self._context = scope._session
        self._memory = memory
        config = memory.config
        self._scope = scope
        user = replace(scope, conversation_id=None)
        for name in _VERBS:
            bound = user if name == "learn" else scope
            setattr(self, name, _bind(getattr(memory, name), bound, memory))
        for namespace, names in _NAMESPACES.items():
            target = getattr(memory, namespace)
            setattr(self, namespace, SimpleNamespace(**{n: _bind(getattr(target, n), scope, memory) for n in names}))

        for namespace, names in _WORKBENCH.items():
            if not config.agents.enabled and namespace != "review":
                continue
            if namespace == "curation" and not config.curation.enabled:
                continue
            target = getattr(memory, namespace)
            setattr(self, namespace, SimpleNamespace(**{
                n: _bind(getattr(target, n), scope, memory, workbench=True) for n in names
            }))

        # Tools and adapters may also read across conversations. Forget and flush stay bound.
        self._user_reads = SimpleNamespace(**{n: _bind(getattr(memory, n), user, memory) for n in _USER_READS})

    @property
    def slices(self):
        if not self._memory.config.agents.enabled:
            raise ConfigError("slices requires agents.enabled")
        from neo4j_agent_memory.slices import SessionSlices

        return SessionSlices(self._memory, self._context)

    def __getattr__(self, name: str) -> Any:
        if name == "curation":
            raise ConfigError("curation requires curation.enabled")
        if name in _WORKBENCH:
            raise ConfigError(f"{name} requires agents.enabled")
        raise AttributeError(name)
