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
from neo4j_agent_memory._local_policy import LocalOperation
from neo4j_agent_memory.errors import LocalStoreError, VisibilityError
from neo4j_agent_memory.scope import _SessionScope
from neo4j_agent_memory.slices import record

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory


_writing = ContextVar("admitted_local_writer", default=None)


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


async def authorize(memory: Memory, operation: LocalOperation, supplied: dict) -> None:
    if operation.mode != "write":
        raise LocalStoreError(f"{operation.name} is not available on a local cache")
    scope = supplied["scope"]
    if not scope.user_id or scope._wide or supplied.get("level") in ("workspace", "team"):
        raise LocalStoreError("local writes require an authorized user and agent, at user or agent level")
    if operation.check == "forget" and scope.conversation_id is None:
        raise LocalStoreError("local forget requires one conversation")
    state = await record(memory)
    if not state or scope.user_id not in state["users"] or scope.agent_id != state["agent"]:
        raise LocalStoreError("the local slice does not cover this user and agent")
    if operation.check == "add_entity":
        key = keys.entity_key(scope, supplied["entity_type"], supplied["name"], level="workspace")
        existing = await memory.store.read(
            "MATCH (e:Entity {key:$key}) RETURN e.syncState AS state, e.space AS space", {"key": key})
        if any(e["state"] == "pulled" or e["space"] == "quarantine:" for e in existing):
            raise LocalStoreError("a pulled or quarantined entity may not be changed")
    if operation.check == "add_relationship":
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
    if operation.message or operation.message_batch:
        messages = supplied["messages"] if operation.message_batch else [supplied]
        if any(m.get("role") not in ("user", "assistant", "tool") for m in messages):
            raise LocalStoreError("local messages require role user, assistant or tool")
        label = "Message"
        key = "id" if operation.message_batch else "message_id"
        ids = [m[key] for m in messages if m.get(key) is not None]
        if any(not isinstance(i, str) or not i.strip() for i in ids):
            raise LocalStoreError("local message ids must be non-empty strings")
    elif operation.target:
        label, arg = operation.target
        key = scope.conversation_id if arg == "conversation_id" else supplied.get(arg)
        ids = [key] if key else []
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


async def dispatch(memory: Memory, operation: LocalOperation, supplied: dict, fn):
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
        if operation.mode in ("read", "maintenance"):
            await check(memory)
            if isinstance(scope, _SessionScope):
                bound.arguments["scope"] = await _limit_session(memory, scope, agent_metadata=agent_metadata)
            return await fn(*bound.args, **bound.kwargs)
        writer = (memory, asyncio.current_task())
        if _writing.get() == writer:
            raise LocalStoreError("a local write cannot start another public write")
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
        policy = getattr(method, "_local_operation", None)
        if policy is None:
            raise LocalStoreError(f"missing local operation policy for {type(instance).__name__}.{name}")
        operation = replace(policy, name=f"{namespace}.{name}" if namespace else name)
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
