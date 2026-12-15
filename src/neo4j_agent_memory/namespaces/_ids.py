"""The rule of a caller's own id, for the writes that take one: a trace, step, tool call, fact or
preference id (ADR 0239), and what any caller-supplied id must be.

`write_once` owns the protocol. Without an id it mints one and sends the call's plain write.
With one it reads the id first (a `*_HELD` statement): a record of another scope holding it
is refused, and the scope's own record is returned when it holds the caller's values (a replay:
nothing is written) and refused with IdConflictError when it does not. A free id is written with
the create-only form of the write (`queries.TRACE_CREATE` and its kin), so a writer of the same id
outside this Memory cannot overwrite it; the read back after the write then decides between the
caller's record and another writer's (IdConflictError).
"""

from __future__ import annotations

from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any, Awaitable, Callable, Mapping

from neo4j_agent_memory import keys
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.errors import IdConflictError, ScopeError
from neo4j_agent_memory.scope import Scope, _literal_id

Row = dict[str, Any]
Read = Callable[[str, Mapping[str, Any]], Awaitable[list[Row]]]
Serial = Callable[[str], AbstractAsyncContextManager[None]]

# The longest id a caller may give, in characters. Measured on 2026-12-06: Neo4j 2026.10 indexes
# (so lets a uniqueness constraint hold) an id of at most 8,164 bytes of UTF-8, 8,164 ASCII
# characters or 2,041 four-byte ones, and raises its own error above that; embedded Relate 1.2
# took 40,000 characters of every width. 1,024 characters are at most 4,096 bytes, half Neo4j's.
MAX_ID_CHARS = 1024


def id_text(value: str, name: str) -> str:
    """A caller's id that both stores keep and index as given: valid text (no lone surrogate,
    which neither engine stores as given) of at most MAX_ID_CHARS characters."""
    if len(value) > MAX_ID_CHARS:
        raise ValueError(f"{name} is longer than {MAX_ID_CHARS} characters")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError(f"{name} is not valid text: it holds a lone surrogate") from None
    return value


def required_id(value: object, name: str) -> str:
    """An id the caller must give, used exactly as given: a string that is not blank (`id_text`)."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} must not be empty or blank")
    if name == "agent_id":
        _literal_id(value)
    return id_text(value, name)


def caller_id(value: object, name: str) -> str | None:
    """The id a caller gave for what it writes: None, meaning "make one", or a `required_id`."""
    return None if value is None else required_id(value, name)


class IdKind(StrEnum):
    """What a caller's id names, as its refusals say it."""

    TRACE = "trace"
    STEP = "step"
    TOOL_CALL = "tool call"
    FACT = "fact"
    PREFERENCE = "preference"


@dataclass(frozen=True)
class IdRule:
    """One kind of record a caller's id names: the lock its writes hold (facts and preferences
    share one id space), the read that finds the id, and the write without and with a caller's id."""

    kind: IdKind
    lock: str
    held: str
    held_param: str
    write: str
    create: str
    label: str | None = None  # the label the record must carry, where one id space holds several


TRACE = IdRule(IdKind.TRACE, "trace", Q.TRACE_HELD, "traceId", Q.TRACE_WRITE, Q.TRACE_CREATE)
STEP = IdRule(IdKind.STEP, "step", Q.STEP_HELD, "stepId", Q.STEP_WRITE, Q.STEP_CREATE)
TOOL_CALL = IdRule(IdKind.TOOL_CALL, "tool_call", Q.TOOL_CALL_HELD, "toolCallId", Q.TOOL_CALL_WRITE, Q.TOOL_CALL_CREATE)
FACT = IdRule(IdKind.FACT, "statement", Q.STATEMENT_HELD, "id", Q.FACTS_WRITE, Q.FACT_CREATE, "Fact")
PREFERENCE = IdRule(IdKind.PREFERENCE, "statement", Q.STATEMENT_HELD, "id", Q.PREFERENCES_WRITE, Q.PREFERENCE_CREATE,
                    "Preference")


@dataclass(frozen=True)
class Values:
    """What a caller gave for a record, under the stored names: `given` is compared always,
    `times` only where the caller gave one (a time of None is the clock's)."""

    given: Mapping[str, Any]
    times: Mapping[str, datetime | None] = field(default_factory=dict)

    def held_by(self, row: Mapping[str, Any], label: str | None = None) -> bool:
        """Whether the stored `row` holds these values (and, with `label`, carries that label)."""
        compared = {**self.given, **{name: value for name, value in self.times.items() if value is not None}}
        return (label is None or label in row["labels"]) and all(row[n] == v for n, v in compared.items())


def check_held(values: Values, kind: IdKind, record_id: str, row: Mapping[str, Any], label: str | None = None) -> None:
    """IdConflictError when the stored `row` of the caller's `record_id` does not hold `values`."""
    if not values.held_by(row, label):
        raise IdConflictError(f"{kind} {record_id} exists with other values; ids are not reused")


@dataclass(frozen=True)
class RecordIO:
    """What `write_once` needs of a Memory: its read, and its per-key lock."""

    read: Read
    serial: Serial


async def write_once(
    io: RecordIO,
    scope: Scope,
    rule: IdRule,
    record_id: str | None,
    values: Values,
    send: Callable[[str, str], Awaitable[None]],
    read_back: Callable[[str], Awaitable[Row | None]],
    *,
    space: str | None = None,
) -> tuple[str, Row | None]:
    """Write one record under `rule`, with the caller's id `record_id` (from `caller_id`) or a new
    one: `send(statement, id)` writes it with the statement given, and `read_back(id)` reads it in
    the scope. Returns the record's id and its stored row, None when the read back finds nothing
    (the caller raises its own not-found error). The read and the write of an id are serialised
    within this Memory."""
    new_id = record_id if record_id is not None else keys.new_id()
    async with io.serial(f"{rule.lock}:{new_id}"):
        if record_id is not None:
            held = await io.read(rule.held, {rule.held_param: record_id})
            if held:
                row = held[0]
                if space is not None:
                    # A team or an agent has no userId. Neither shares an id space
                    # with the old unowned records or with another agent's binding.
                    foreign = (row["space"] or "org:") != space or row["boundUserId"] not in (None, scope.user_id)
                    if row["space"] is None:
                        foreign = row["owner"] != scope.params()["userId"] or space.startswith(("agent:", "team:"))
                else:
                    foreign = row["owner"] != scope.params()["userId"]
                if foreign:
                    raise ScopeError(f"{rule.kind} {record_id} belongs to another scope")
                check_held(values, rule.kind, record_id, held[0], rule.label)
                return record_id, held[0]
        await send(rule.write if record_id is None else rule.create, new_id)
    row = await read_back(new_id)
    if row is not None and record_id is not None:  # another writer of the id, outside this Memory, may have created it first
        check_held(values, rule.kind, record_id, row, rule.label)
    return new_id, row
