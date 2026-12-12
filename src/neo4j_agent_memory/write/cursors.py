"""Cursor state, writes and failure bookkeeping for the resumable stage runner."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from typing import TYPE_CHECKING, Any, Mapping, NamedTuple

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.schema.v1 import STAGE_CURSOR_ID_PREFIX
from neo4j_agent_memory.write.failures import ERROR_CHARS, give_up, has_stored_evidence
from neo4j_agent_memory.write.windows import ConversationRef, Window, WindowMessage

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory
    from neo4j_agent_memory.write.discovery import _PassState
    from neo4j_agent_memory.write.runner import StageRun, Unit, WindowStage

SKIPPED_ERROR_CHARS = 200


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
                "failures": cursor.failures,
                "lastError": cursor.last_error,
                "skipped": list(cursor.skipped) or None,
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
    state = _Cursor(conversation, None, 0, int(cursor["failures"] or 0), cursor["lastError"], tuple(cursor["skipped"] or ()))
    if cursor["throughIndex"] is None:
        return state
    position = (cursor["throughIndex"], cursor["throughId"])
    recorded = int(cursor["throughCount"] or 0)
    if position >= end and row["lastIndex"] <= position[0] and row["messages"] == recorded:
        return None
    params = {"conversationId": conversation.id, "throughIndex": position[0], "throughId": position[1]}
    through = int((await memory._read(Q.MESSAGES_THROUGH_COUNT, params))[0]["n"])
    if through > recorded:
        run.notes.append(
            f"conversation {conversation.id}: {through - recorded} message(s) arrived behind the {stage.name} cursor; "
            "processed again from the start"
        )
        return replace(state, failures=0, last_error=None)
    if position >= end:
        return None
    return replace(state, position=position, through_count=through)


async def _record_failure(run: StageRun, window: Window | Unit, state: _Cursor, error: BaseException,
                          failed_call: set[str], blocked: set[str], pass_state: _PassState) -> _Cursor:
    memory, stage = run.memory, run.stage
    message = str(error)
    # A window comes closer to being given up on only when the failure is its own (`write.failures`):
    # with a previous failure, the store's evidence since then is asked for too.
    cursor_key = cursor_id(stage.name, window.conversation.id)
    stored = (lambda source: has_stored_evidence(memory._read, source, cursor_key)) if state.last_error is not None else None
    verdict = await run.evidence.assess(error, stored)
    line = verdict.line(f"conversation {window.conversation.id}, messages {window.describe()}: {message}")
    run.failed.append(line)
    failures, skip = give_up(verdict, state.failures, memory.config.flush.max_failures)
    if skip:
        skipped = f"{window.describe()}: {message[:SKIPPED_ERROR_CHARS]}"
        moved = replace(state, position=(window.last.index, window.last.id), through_count=window.through_count,
                        failures=0, last_error=message[:ERROR_CHARS], skipped=(*state.skipped, skipped))
        run.skipped.append(line)
        blocked.add(window.conversation.id)
    else:
        moved = replace(state, failures=failures, last_error=message[:ERROR_CHARS])
        failed_call.add(window.conversation.id)
    cursor = _cursor_op(memory, stage, moved)
    scope = run.scope(window.conversation)
    if await run.write_for_user(scope.user_id, [cursor.op]):
        pass_state.cursor_written(stage.name, cursor)
    return moved
