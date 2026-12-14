"""Declarations for local admission and the matching journal targets."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
from inspect import signature
from typing import TYPE_CHECKING, Literal, Protocol

from neo4j_agent_memory import keys
from neo4j_agent_memory.errors import LocalStoreError

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory
    from neo4j_agent_memory.scope import Scope

_Node = Literal["Message", "Conversation", "Statement", "ReasoningTrace", "AgentStep", "ToolCall"]
Admission = Callable[..., Awaitable[None]]


class Target(Protocol):
    label: _Node
    parameters: tuple[str, ...]

    def ids(self, scope: Scope, args: dict) -> list[str]: ...


@dataclass(frozen=True)
class ArgumentTarget:
    label: _Node
    parameter: str

    @property
    def parameters(self) -> tuple[str, ...]:
        return (self.parameter,)

    def ids(self, scope: Scope, args: dict) -> list[str]:
        value = args.get(self.parameter)
        return [value] if value else []


@dataclass(frozen=True)
class ConversationTarget:
    label: Literal["Conversation"] = "Conversation"
    parameters: tuple[str, ...] = ()

    def ids(self, scope: Scope, args: dict) -> list[str]:
        return [scope.conversation_id] if scope.conversation_id else []


@dataclass(frozen=True)
class GeneratedFields:
    id: str | None = None
    time: str | None = None

    @property
    def parameters(self) -> tuple[str, ...]:
        return tuple(name for name in (self.id, self.time) if name is not None)

    def apply(self, args: dict, now: datetime) -> None:
        if self.id is not None and args.get(self.id) is None:
            args[self.id] = keys.new_id()
        if self.time is not None and args.get(self.time) is None:
            args[self.time] = now


@dataclass(frozen=True)
class MessageBatch:
    label: Literal["Message"] = "Message"
    parameters: tuple[str, ...] = ("messages",)

    def ids(self, scope: Scope, args: dict) -> list[str]:
        return [row["id"] for row in args["messages"] if row.get("id") is not None]

    async def check(self, memory: Memory, *, messages) -> None:
        for row in messages:
            _message(row.get("role"), row.get("id"))

    def apply(self, args: dict, now: datetime) -> None:
        args["messages"] = [dict(row, id=row.get("id") or keys.new_id(),
                                 created_at=now if row.get("created_at") is None else row["created_at"])
                            for row in args["messages"]]


def _message(role, message_id) -> None:
    if role not in ("user", "assistant", "tool"):
        raise LocalStoreError("local messages require role user, assistant or tool")
    if message_id is not None and (not isinstance(message_id, str) or not message_id.strip()):
        raise LocalStoreError("local message ids must be non-empty strings")


async def check_message(memory: Memory, *, role, message_id=None) -> None:
    _message(role, message_id)


async def check_conversation(memory: Memory, *, scope: Scope) -> None:
    if scope.conversation_id is None:
        raise LocalStoreError("local forget requires one conversation")


async def check_entity(memory: Memory, *, scope: Scope, entity_type: str, name: str) -> None:
    key = keys.entity_key(scope, entity_type, name, level="workspace")
    rows = await memory.store.read(
        "MATCH (e:Entity {key:$key}) RETURN e.syncState AS state, e.space AS space", {"key": key},
    )
    if any(row["state"] == "pulled" or row["space"] == "quarantine:" for row in rows):
        raise LocalStoreError("a pulled or quarantined entity may not be changed")


async def check_relationship(memory: Memory, *, source_id: str, target_id: str,
                             relationship_type: str, properties=None) -> None:
    source, target = source_id, target_id
    if {"journalId", "syncState", "sliceId", "pulledAt", "priorSpace", "pendingLinks"}.intersection(
            properties or {}):
        raise LocalStoreError("local relationship metadata is reserved")
    if await memory.store.read(
        "UNWIND $ids AS id MATCH (e:Entity {id:id, space:'quarantine:'}) RETURN e.id AS id LIMIT 1",
        {"ids": [source, target]},
    ):
        raise LocalStoreError("a relationship cannot reference a quarantined entity")
    kind, predicate = keys.relation_type(relationship_type, memory.config.long_term.allowed_relations)
    if await memory.store.read(
        "MATCH (s:Entity {id:$source})-[r]->(t:Entity {id:$target}) "
        "WHERE type(r)=$kind AND coalesce(r.predicate,'')=$predicate "
        "AND coalesce(r.syncState,'')<>'local' RETURN r.id AS id LIMIT 1",
        {"source": source, "target": target, "kind": kind, "predicate": predicate or ""},
    ):
        raise LocalStoreError("a pulled relationship may not be changed")


@dataclass(frozen=True)
class LocalOperation:
    mode: Literal["read", "maintenance", "write", "unsupported"]
    name: str = ""
    target: Target | None = None
    defaults: GeneratedFields | MessageBatch = GeneratedFields()
    deletes: bool = False
    check: Admission | None = None

    @property
    def check_fields(self) -> tuple[str, ...]:
        return tuple(signature(self.check).parameters)[1:] if self.check is not None else ()


def _declare(policy: LocalOperation):
    def declare(method):
        if policy.mode == "write":
            parameters = {"scope", *policy.defaults.parameters, *policy.check_fields}
            if policy.target is not None:
                parameters.update(policy.target.parameters)
            if unknown := parameters.difference(signature(method).parameters):
                raise TypeError(f"{method.__qualname__} has unknown local parameters: {sorted(unknown)}")
        method._local_operation = policy
        return method
    return declare


local_read = _declare(LocalOperation("read"))
local_maintenance = _declare(LocalOperation("maintenance"))
local_unsupported = _declare(LocalOperation("unsupported"))


def local_write(*, target: Target | None = None, defaults: GeneratedFields = GeneratedFields(),
                deletes: bool = False, check: Admission | None = None):
    return _declare(LocalOperation("write", target=target, defaults=defaults, deletes=deletes, check=check))


_messages = MessageBatch()
local_messages = _declare(LocalOperation("write", target=_messages, defaults=_messages, check=_messages.check))
