"""Cursor state, writes and failure bookkeeping for the resumable stage runner."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from typing import TYPE_CHECKING, Any, Mapping, NamedTuple, Protocol, Sequence

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory._write_batch import CommitCondition, Op, WriteOutcome
from neo4j_agent_memory.schema.v1 import STAGE_CURSOR_ID_PREFIX
from neo4j_agent_memory.write.failures import ERROR_CHARS
from neo4j_agent_memory.write.windows import ConversationRef, Window, WindowMessage

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory
    from neo4j_agent_memory.write.runner import WindowStage
    from neo4j_agent_memory.write.stage_run import StageRun

SKIPPED_ERROR_CHARS = 200


class CursorQueries(NamedTuple):
    discover: str
    discover_in_scope: str
    claim: str
    claim_read: str
    unit_state: bool = False


_STANDARD_CURSOR = CursorQueries(Q.STAGE_CURSORS, Q.STAGE_CURSORS_IN_SCOPE, Q.FLUSH_CLAIM, Q.FLUSH_CLAIM_READ)
_UNIT_CURSOR = CursorQueries(Q.SUMMARY_CURSORS, Q.SUMMARY_CURSORS_IN_SCOPE, Q.FLUSH_UNIT_CLAIM, Q.FLUSH_UNIT_CLAIM_READ, True)
_CURSOR_QUERIES = {"summarize": _UNIT_CURSOR}


def cursor_queries(stage: str | None) -> CursorQueries:
    return _CURSOR_QUERIES.get(stage, _STANDARD_CURSOR)


def cursor_id(stage: str, conversation_id: str) -> str:
    return f"{STAGE_CURSOR_ID_PREFIX}{stage}:{conversation_id}"


@dataclass(frozen=True, slots=True)
class _Cursor:
    conversation: ConversationRef
    position: tuple[int, str] | None  # (throughIndex, throughId); None: from the start
    through_count: int = 0
    failures: int = 0
    last_error: str | None = None
    skipped: tuple[str, ...] = ()
    unit_state: str | None = None


@dataclass(frozen=True, slots=True)
class UnitState:
    state: str | None = None


@dataclass(frozen=True, slots=True)
class UnitAdvance:
    position: tuple[int, str]
    through_count: int
    state: str | None = None


UnitProgress = UnitState | UnitAdvance


class UnitWriter(Protocol):
    async def __call__(self, ops: Sequence[Op], progress: UnitProgress,
                       condition: CommitCondition | None = None) -> WriteOutcome: ...


def advance_unit(cursor: _Cursor, progress: UnitProgress) -> _Cursor:
    if isinstance(progress, UnitAdvance):
        cursor = replace(cursor, position=progress.position, through_count=progress.through_count)
    return replace(cursor, unit_state=progress.state)


@dataclass(frozen=True, slots=True)
class Unit:
    """A unit stage's selected range and its guarded checkpoint writer."""

    conversation: ConversationRef
    first: WindowMessage
    last: WindowMessage
    through_count: int
    state: str | None
    commit: UnitWriter
    after_count: int

    def describe(self) -> str:
        return f"{self.first.position} to {self.last.position}"


class CursorWrite(NamedTuple):
    """A cursor's write statement, and the time it records (`updatedAt`)."""

    op: tuple[str, dict[str, Any]]
    at: Any


def _cursor_op(memory: Memory, stage: WindowStage, cursor: _Cursor) -> CursorWrite:
    conversation, position = cursor.conversation, cursor.position
    at = memory._now()
    return CursorWrite((
        Q.CURSOR_WRITE,
        {
            "cursorId": cursor_id(stage.name, conversation.id),
            "cursor": {
                "stage": stage.name,
                "conversationId": conversation.id,
                "userId": conversation.user_id,
                "conversationCreatedAt": conversation.created_at,
                "throughIndex": position[0] if position else None,
                "throughId": position[1] if position else None,
                "throughCount": cursor.through_count,
                "prompt": stage.prompt,
                **(stage.audit_for(conversation.id)
                   if memory.config.agents.enabled and hasattr(stage, "audit_for") else {}),
                "failures": cursor.failures,
                "lastError": cursor.last_error,
                "skipped": list(cursor.skipped) or None,
                **({"unitState": cursor.unit_state} if cursor_queries(stage.name).unit_state else {}),
                "updatedAt": at,
            },
        },
    ), at)


def _same_time(a: datetime | None, b: datetime | None) -> bool:
    if a is None or b is None:
        return a is b
    return a == b


async def _start(run: StageRun, row: Mapping[str, Any], cursor: Mapping[str, Any] | None) -> _Cursor | None:
    """Where the stage starts in a conversation this pass, or None when nothing is pending."""
    memory, stage = run.memory, run.stage
    conversation = ConversationRef.from_row(row)
    if cursor is not None and (cursor["userId"] != conversation.user_id
                               or not _same_time(cursor["conversationCreatedAt"], conversation.created_at)):
        # Left by an earlier conversation with the same id, deleted while every stage was off.
        run.notes.append(f"conversation {conversation.id}: a {stage.name} cursor of an earlier conversation with this id was ignored")
        cursor = None
    if cursor is None:
        return _Cursor(conversation, None)
    state = _Cursor(conversation, None, 0, int(cursor["failures"] or 0), cursor["lastError"], tuple(cursor["skipped"] or ()))
    if cursor["throughIndex"] is None:
        return state
    position = (cursor["throughIndex"], cursor["throughId"])
    recorded = int(cursor["throughCount"] or 0)
    if row["lastIndex"] <= position[0] and row["messages"] == recorded:
        return None  # nothing after the cursor, and nothing arrived behind it
    params = {"conversationId": conversation.id, "throughIndex": position[0], "throughId": position[1]}
    through = int((await memory._read(Q.MESSAGES_THROUGH_COUNT, params))[0]["n"])
    if through > recorded:
        run.notes.append(
            f"conversation {conversation.id}: {through - recorded} message(s) arrived behind the {stage.name} cursor; "
            "processed again from the start"
        )
        return replace(state, failures=0, last_error=None)
    return replace(state, position=position, through_count=through)


async def _unit_start(run: StageRun, row: Mapping[str, Any], cursor: Mapping[str, Any] | None,
                      end: tuple[int, str]) -> _Cursor | None:
    """Where a unit stage starts in a conversation this pass, or None when its cursor is
    already at the upstream stage's. The stale-cursor and late-arrival checks are a
    window stage's (`_start`)."""
    memory, stage = run.memory, run.stage
    conversation = ConversationRef.from_row(row)
    if cursor is not None and (cursor["userId"] != conversation.user_id
                               or not _same_time(cursor["conversationCreatedAt"], conversation.created_at)):
        run.notes.append(f"conversation {conversation.id}: a {stage.name} cursor of an earlier conversation with this id was ignored")
        cursor = None
    if cursor is None:
        return _Cursor(conversation, None)
    state = _Cursor(conversation, None, 0, int(cursor["failures"] or 0), cursor["lastError"],
                    tuple(cursor["skipped"] or ()), cursor.get("unitState"))
    if cursor["throughIndex"] is None:
        return state
    position = (cursor["throughIndex"], cursor["throughId"])
    recorded = int(cursor["throughCount"] or 0)
    if position >= end and row["lastIndex"] <= position[0] and row["messages"] == recorded and state.unit_state is None:
        return None
    params = {"conversationId": conversation.id, "throughIndex": position[0], "throughId": position[1]}
    through = int((await memory._read(Q.MESSAGES_THROUGH_COUNT, params))[0]["n"])
    if through > recorded:
        run.notes.append(
            f"conversation {conversation.id}: {through - recorded} message(s) arrived behind the {stage.name} cursor; "
            "processed again from the start"
        )
        return replace(state, failures=0, last_error=None, unit_state=None)
    if position >= end and state.unit_state is None:
        return None
    return replace(state, position=position, through_count=through)


def failed_cursor(state: _Cursor, window: Window | Unit, message: str, failures: int, skip: bool) -> _Cursor:
    """Return the cursor after a failed attempt, advancing it only when the work is skipped."""
    if not skip:
        return replace(state, failures=failures, last_error=message[:ERROR_CHARS])
    skipped = f"{window.describe()}: {message[:SKIPPED_ERROR_CHARS]}"
    return replace(state, position=(window.last.index, window.last.id), through_count=window.through_count,
                   failures=0, last_error=message[:ERROR_CHARS], skipped=(*state.skipped, skipped))
