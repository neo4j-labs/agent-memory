"""Early local write checks. Server-side replay always checks the token again."""

from __future__ import annotations

import asyncio
import inspect
from contextvars import ContextVar
from dataclasses import replace
from functools import wraps
from types import MethodType
from typing import TYPE_CHECKING

from neo4j_agent_memory import keys
from neo4j_agent_memory.errors import LocalStoreError, VisibilityError
from neo4j_agent_memory.scope import _SessionScope
from neo4j_agent_memory.slices import record

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory


_writing = ContextVar("admitted_local_writer", default=None)


_ALLOWED = frozenset((
    "remember", "forget", "forget_memory", "short_term.add_message", "short_term.add_messages",
    "short_term.delete_message", "long_term.add_fact", "long_term.add_preference", "long_term.add_relationship",
    "long_term.add_entity",
    "reasoning.start_trace", "reasoning.add_step", "reasoning.record_tool_call", "reasoning.complete_trace",
    "reasoning.record_decision", "runs.start", "runs.complete",
))
_OPERATIONS = {
    "": ("remember", "forget", "forget_memory", "wipe"),
    "short_term": ("add_message", "add_messages", "delete_message", "clear_session"),
    "long_term": ("add_entity", "add_relationship", "add_fact", "add_preference", "merge_duplicate_entities"),
    "reasoning": ("start_trace", "add_step", "record_tool_call", "complete_trace", "record_decision", "set_decision_outcome"),
    "retention": ("reinstate", "release", "clear"),
    "runs": ("start", "complete", "assign", "add_marker"),
    "agents": ("create", "update", "delete"),
    "skills": ("distill", "publish", "unpublish", "check_drift"),
    "ontologies": ("create", "revise", "assign", "set_default"),
    "verdicts": ("record", "request_judge"),
    "run_sets": ("create",),
    "curation": ("remove", "demote", "demote_by_agent", "promote"),
    "review": ("decide", "decide_many", "release", "unmerge", "remove_by_agent"),
}
_PROTECTED = {
    "runs.start": ("Conversation", "conversation_id"),
    "runs.complete": ("Conversation", "conversation_id"),
    "reasoning.start_trace": ("ReasoningTrace", "trace_id"),
    "reasoning.complete_trace": ("ReasoningTrace", "trace_id"),
    "reasoning.add_step": ("AgentStep", "step_id"),
    "reasoning.record_tool_call": ("ToolCall", "tool_call_id"),
    "reasoning.record_decision": ("Statement", "decision_id"),
    "long_term.add_fact": ("Statement", "statement_id"),
    "long_term.add_preference": ("Statement", "statement_id"),
}


def _outbox(memory: Memory) -> bool:
    return bool(getattr(getattr(memory.config, "outbox", None), "enabled", False))


def mark(memory: Memory, ops, *, derived: bool):
    """Run in the data transaction. Existing records always retain their owner."""
    if not derived and _outbox(memory):
        return ops
    if derived:
        from neo4j_agent_memory._local_stages import WRITES

        ops = [(WRITES.get(query, query), params) for query, params in ops]
    return [*ops, (
        "MATCH (n) WHERE n.syncState IS NULL AND NOT n:PipelineMeta AND NOT n:JournalEntry "
        "AND NOT n:Tombstone AND NOT n:Withdrawal SET n.syncState=$state",
        {"state": "derived" if derived else "local"},
    )]


async def authorize(memory: Memory, operation: str, supplied: dict) -> None:
    if operation not in _ALLOWED:
        raise LocalStoreError(f"{operation} is not available on a local cache")
    scope = supplied["scope"]
    if not scope.user_id or scope._wide or supplied.get("level") in ("workspace", "team"):
        raise LocalStoreError("local writes require an authorized user and agent, at user or agent level")
    if operation == "forget" and scope.conversation_id is None:
        raise LocalStoreError("local forget requires one conversation")
    state = await record(memory)
    if not state or scope.user_id not in state["users"] or scope.agent_id != state["agent"]:
        raise LocalStoreError("the local slice does not cover this user and agent")
    if operation == "long_term.add_entity":
        key = keys.entity_key(scope, supplied["entity_type"], supplied["name"], level="workspace")
        existing = await memory.store.read(
            "MATCH (e:Entity {key:$key}) RETURN e.syncState AS state, e.space AS space", {"key": key})
        if any(e["state"] == "pulled" or e["space"] == "quarantine:" for e in existing):
            raise LocalStoreError("a pulled or quarantined entity may not be changed")
    if operation == "long_term.add_relationship":
        source, target = supplied["source_id"], supplied["target_id"]
        if {"journalId", "syncState", "sliceId", "pulledAt", "priorSpace", "pendingLinks"}.intersection(
                supplied.get("properties") or {}):
            raise LocalStoreError("local relationship metadata is reserved")
        if await memory.store.read(
            "UNWIND $ids AS id MATCH (e:Entity {id:id, space:'quarantine:'}) RETURN e.id AS id LIMIT 1",
            {"ids": [source, target]}):
            raise LocalStoreError("a relationship cannot reference a quarantined entity")
        kind, predicate = keys.relation_type(supplied["relationship_type"], memory.config.long_term.allowed_relations)
        if await memory.store.read(
            "MATCH (s:Entity {id:$source})-[r]->(t:Entity {id:$target}) "
            "WHERE type(r)=$kind AND coalesce(r.predicate,'')=$predicate "
            "AND coalesce(r.syncState,'')<>'local' RETURN r.id AS id LIMIT 1",
            {"source": source, "target": target, "kind": kind, "predicate": predicate or ""}):
            raise LocalStoreError("a pulled relationship may not be changed")
    label, ids = None, []
    if operation in _PROTECTED:
        label, arg = _PROTECTED[operation]
        key = scope.conversation_id if arg == "conversation_id" else supplied.get(arg)
        ids = [key] if key else []
    elif operation in ("remember", "short_term.add_message", "short_term.add_messages"):
        messages = supplied.get("messages", [supplied])
        if any(m.get("role") not in ("user", "assistant", "tool") for m in messages):
            raise LocalStoreError("local messages require role user, assistant or tool")
        label = "Message"
        key = "message_id" if operation == "short_term.add_message" else "id"
        ids = [m[key] for m in messages if m.get(key) is not None]
        if any(not isinstance(i, str) or not i.strip() for i in ids):
            raise LocalStoreError("local message ids must be non-empty strings")
    if ids and await memory.store.read(
            f"UNWIND $ids AS id MATCH (n:{label} {{id:id}}) "
            "WHERE n.syncState='pulled' OR n.space='quarantine:' RETURN n.id AS id LIMIT 1",
            {"ids": ids}):
        raise LocalStoreError("a pulled or quarantined node may not be changed")


async def _limit_session(memory: Memory, scope: _SessionScope, *, agent_metadata: bool = False) -> _SessionScope:
    """A session can outlive a refresh. Intersect its caller grants on every operation."""
    current = await record(memory)
    if (not current or scope.agent_id != current["agent"]
            or (scope.user_id and scope.user_id not in current["users"])
            or (scope.team_id and "team:" + scope.team_id not in current["spaces"])):
        raise LocalStoreError("the local slice does not cover this session")
    grants = tuple(replace(grant, space=space) for grant in scope._session.grants for space in current["spaces"]
                   if grant.space in (space, space.partition(":")[0] + ":*"))
    if agent_metadata:
        # Registry and ontology reads require an agent-wide grant, even for
        # slices with no users. Never forward the wildcard to a personal read.
        grants += tuple(g for g in scope._session.grants if g.space == "user:*")
    if not grants:
        raise VisibilityError("the session has no grants in this slice")
    return replace(scope, _session=replace(scope._session, grants=grants))


async def dispatch(memory: Memory, operation: str, supplied: dict, fn):
    await authorize(memory, operation, supplied)
    if _outbox(memory):
        from neo4j_agent_memory.journal import dispatch as journal

        return await journal(memory, operation, supplied, fn)
    return await fn(**supplied)


def _guard(memory, operation, fn, *, agent_metadata: bool):
    from neo4j_agent_memory._expiry import check

    signature = inspect.signature(fn)

    @wraps(fn.__func__)
    async def guarded(self, *args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        scope = bound.arguments.get("scope")
        if operation is None:
            await check(memory)
            if isinstance(scope, _SessionScope):
                bound.arguments["scope"] = await _limit_session(memory, scope, agent_metadata=agent_metadata)
            return await fn(*bound.args, **bound.kwargs)
        writer = (memory, asyncio.current_task())
        if _writing.get() == writer:  # remember delegates to short_term.add_messages
            return await dispatch(memory, operation, bound.arguments, fn)
        # A refresh must not replace the slice after authorization and before commit.
        async with memory._serial("local-write"):
            await check(memory)
            if isinstance(scope, _SessionScope):
                bound.arguments["scope"] = await _limit_session(memory, scope)
            token = _writing.set(writer)
            try:
                return await dispatch(memory, operation, bound.arguments, fn)
            finally:
                _writing.reset(token)

    return MethodType(guarded, fn.__self__)


def protect(memory: Memory, namespace: str, instance):
    """Keep original signatures and method binding for session and sync clients."""
    for name, method in inspect.getmembers(type(instance), inspect.iscoroutinefunction):
        if name.startswith("_") or name in ("setup", "close"):
            continue
        operation = None
        if name in _OPERATIONS[namespace]:
            operation = f"{namespace}.{name}" if namespace else name
        setattr(instance, name, _guard(memory, operation, getattr(instance, name),
                                       agent_metadata=namespace in ("agents", "ontologies")))
    return instance


def install(memory: Memory) -> None:
    from neo4j_agent_memory.stores.neo4j_store import Neo4jStore

    if isinstance(memory.store, Neo4jStore):
        raise LocalStoreError("local mode requires embedded Relate")
    protect(memory, "", memory)
    for name in ("long_term", "short_term", "reasoning", "retention"):
        protect(memory, name, getattr(memory, name))
