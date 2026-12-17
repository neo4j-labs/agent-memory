"""Prepare transaction bookkeeping for direct and derived writes."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import TYPE_CHECKING, Any, Literal, Mapping, Protocol, Sequence

from neo4j_agent_memory.stores.base import GraphStore, GuardRefused, write_guarded

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory

Op = tuple[str, Mapping[str, Any]]
Purpose = Literal["direct", "metadata", "derived"]


class WriteOutcome(Enum):
    COMMITTED = "committed"
    SUPERSEDED = "superseded"
    ERASED = "erased"
    PRECONDITION_FAILED = "precondition_failed"

    def __bool__(self) -> bool:
        return self is WriteOutcome.COMMITTED


@dataclass(frozen=True)
class CommitCondition:
    op: Op
    refused: WriteOutcome


WRITE_GUARD_REASONS = ("erased", "superseded", "changed")


async def commit_guarded(store: GraphStore, ops: Sequence[Op], condition: CommitCondition) -> WriteOutcome:
    """Commit a prepared batch under one condition, without a lease or admission guard."""
    try:
        await write_guarded(store, [condition.op], ops, reasons=WRITE_GUARD_REASONS)
    except GuardRefused:
        return condition.refused
    return WriteOutcome.COMMITTED


RevisionKind = Literal["Entity", "Fact", "Preference", "Decision"]


@dataclass(frozen=True)
class RevisionEffect:
    graph_id: str
    kind: RevisionKind
    identifier: str
    revision: str
    stamp: Mapping[str, Any]
    content: Mapping[str, Any]

    @property
    def label(self) -> Literal["Entity", "Statement"]:
        return "Entity" if self.kind == "Entity" else "Statement"


@dataclass(frozen=True)
class WrittenRecord:
    """Use a uniquely identified domain record as the condition for bookkeeping."""

    label: Literal["AgentStep", "ToolCall", "ReasoningTrace"]
    id: str
    fields: Mapping[Literal["stepId", "traceId", "completedAt", "success", "outcome"], str | datetime | bool | None]

    def apply(self, additions: Sequence[Op]) -> list[Op]:
        guard = f"MATCH (written:{self.label} {{id:$effectRecordId}})"
        values = {"effectRecordId": self.id}
        predicates = []
        for index, (field, value) in enumerate(self.fields.items()):
            key = f"effectField{index}"
            predicates.append(f"(written.{field} = ${key} OR (written.{field} IS NULL AND ${key} IS NULL))")
            values[key] = value
        if predicates:
            guard += " WHERE " + " AND ".join(predicates)
        guarded = []
        for query, params in additions:
            if values.keys() & params.keys():
                raise ValueError("write guard parameter collision")
            guarded.append((guard + " WITH DISTINCT 1 AS matched " + query, {**params, **values}))
        return guarded


@dataclass(frozen=True)
class WriteEffects:
    revision: RevisionEffect | None = None
    success: WrittenRecord | None = None
    marks: Mapping[str, list[str]] = field(default_factory=dict)
    completed_run_start: datetime | None = None

    def on_success(self, additions: Sequence[Op]) -> list[Op]:
        return list(additions) if self.success is None else self.success.apply(additions)


class Commit(Protocol):
    async def __call__(self, ops: Sequence[Op], *, effects: WriteEffects | None = None,
                       condition: CommitCondition | None = None) -> WriteOutcome: ...


async def augment(memory: Memory, ops: Sequence[Op], purpose: Purpose, effects: WriteEffects | None = None) -> Sequence[Op]:
    config = memory.config
    if purpose != "derived":
        if config.outbox.enabled:
            from neo4j_agent_memory.journal import augment as journal

            ops = await journal(memory, ops, effects)
        elif config.agents.enabled:
            from neo4j_agent_memory._replay import augment as receive

            ops = receive(memory, ops, effects)
    if config.local.enabled:
        from neo4j_agent_memory.local import mark

        ops = mark(memory, ops, derived=purpose != "direct")
    return ops
