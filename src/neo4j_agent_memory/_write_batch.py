"""Prepare transaction bookkeeping for direct and derived writes."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Literal, Mapping, Protocol, Sequence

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


@dataclass(frozen=True)
class WriteEffects:
    revision: tuple[str, dict] | None = None
    success: Op | None = None
    marks: Mapping[str, list[str]] = field(default_factory=dict)
    journal_args: Mapping[str, Any] = field(default_factory=dict)

    def on_success(self, additions: Sequence[Op]) -> list[Op]:
        if self.success is None:
            return list(additions)
        guard, values = self.success
        return [(guard + " WITH 1 AS matched " + query, {**params, **values}) for query, params in additions]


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
