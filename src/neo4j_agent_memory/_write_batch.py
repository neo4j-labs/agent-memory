"""Prepare transaction bookkeeping for direct and derived writes."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import TYPE_CHECKING, Any, Callable, Literal, Mapping, Protocol, Sequence

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory

Op = tuple[str, Mapping[str, Any]]
Purpose = Literal["direct", "metadata", "derived"]


class WriteOutcome(Enum):
    COMMITTED = "committed"
    SUPERSEDED = "superseded"
    ERASED = "erased"

    def __bool__(self) -> bool:
        return self is WriteOutcome.COMMITTED


RevisionKind = Literal["Entity", "Fact", "Preference", "Decision"]


@dataclass(frozen=True)
class RevisionEffect:
    graph_id: str
    kind: RevisionKind
    identifier: str
    revision: str
    stamp: Mapping[str, Any]
    content: Mapping[str, Any]
    _bind: Callable[[str, str], None] = field(repr=False, compare=False)

    @classmethod
    def from_candidate(cls, kind: RevisionKind, graph_id: str, candidate: dict,
                       content: Mapping[str, Any]) -> RevisionEffect:
        from neo4j_agent_memory.revisions import _CONTENT

        def bind(identifier: str, revision: str) -> None:
            candidate.update(identifier=identifier, rev=revision)

        return cls(graph_id, kind, candidate["identifier"], candidate["rev"], candidate["stamp"],
                   {key: content[key] for key in _CONTENT[kind] if key in content}, bind)

    @property
    def label(self) -> Literal["Entity", "Statement"]:
        return "Entity" if self.kind == "Entity" else "Statement"

    def bind_identity(self, identifier: str, revision: str) -> None:
        self._bind(identifier, revision)

    def content_update(self, old: Mapping[str, Any]) -> dict[str, Any]:
        if self.kind == "Entity":
            aliases = old.get("aliases")
            if self.content["name"] not in (old.get("name"), *(aliases or ())):
                aliases = [*(aliases or ()), self.content["name"]]
            props = {"aliases": aliases}
            if self.content.get("description") is not None:
                props["description"] = self.content["description"]
            return props
        return dict(self.content)

    def changes(self, old: Mapping[str, Any]) -> bool:
        proposed = self.content_update(old)
        if self.kind != "Entity":
            proposed = {key: proposed.get(key) for key in ("text", "chosen", "alternatives", "reason", "outcome", "status")}
        return any(old.get(key) != value for key, value in proposed.items())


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
    async def __call__(self, ops: Sequence[Op], *, effects: WriteEffects | None = None) -> None: ...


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
