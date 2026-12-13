"""Scoped flush discovery and execution, on both stores and through both facades."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from typing import Any

import pytest

from neo4j_agent_memory import (
    FlushResult,
    Memory,
    MemoryConfig,
    ProcessingError,
    ReadOnlyError,
    Scope,
    ScopeError,
)
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.write import analyse, runner
from sync_support import BACKENDS, sync_memory
from support.comparison import equivalent
from support.recording import RecordingStore, assert_scoped_discovery, dump
from write_fakes import ScriptedLLM, distill_reply, ent, extract_reply

T0 = datetime(2026, 12, 9, 9, 0, tzinfo=timezone.utc)
DISTILL = MemoryConfig().with_values({"distill.enabled": True})
EXTRACT_RESOLVE = MemoryConfig().with_values({
    "extract.enabled": True, "resolve.enabled": True, "flush.max_passes": 1,
})
THREE_STAGES = MemoryConfig().with_values({
    "distill.enabled": True, "extract.enabled": True, "resolve.enabled": True,
})
DISTILL_SALIENCE = MemoryConfig().with_values({"distill.enabled": True, "salience.enabled": True})
SUMMARIZE_PERIOD = MemoryConfig().with_values({
    "summarize.enabled": True, "summarize.levels": ("observation", "conversation", "period"),
})


def message(conversation: str, n: int = 0, role: str = "user") -> dict[str, Any]:
    return {"id": f"{conversation}-m{n}", "role": role, "content": f"{conversation} message {n}",
            "created_at": T0}


async def make(store: Any, config: MemoryConfig = DISTILL, llm: Any = None) -> Memory:
    memory = Memory(store, config=config, llm=llm or ScriptedLLM(distill_reply), clock=lambda: T0)
    await memory.setup()
    return memory


async def seed(memory: Memory) -> None:
    for user, conversation in (("alice", "c1"), ("alice", "c2"), ("bob", "c3"), ("", "shared")):
        await memory.remember(Scope(user, conversation_id=conversation), [message(conversation)])


async def fact_conversations(memory: Memory) -> set[str]:
    rows = await memory.store.read("MATCH (s:Statement) RETURN s.conversationId AS conversationId", {})
    return {row["conversationId"] for row in rows}


async def cursors(memory: Memory) -> dict[str, dict[str, Any]]:
    return {row["conversationId"]: row for row in await memory.store.read(Q.STAGE_CURSORS, {"stage": "distill"})}


async def test_async_flush_covers_none_user_conversation_and_shared_scopes(store):
    memory = await make(store)
    await seed(memory)

    await memory.flush(Scope("alice", conversation_id="c1"))
    assert await fact_conversations(memory) == {"c1"}
    assert set(await cursors(memory)) == {"c1"}  # every other user's items and cursors are untouched

    await memory.flush(Scope("alice"))
    assert await fact_conversations(memory) == {"c1", "c2"}
    await memory.flush(Scope(""))
    assert await fact_conversations(memory) == {"c1", "c2", "shared"}
    await memory.flush()
    assert await fact_conversations(memory) == {"c1", "c2", "c3", "shared"}
    before = await dump(store)
    await memory.flush(None)
    assert await dump(store) == before


@pytest.mark.parametrize("kind", BACKENDS)
def test_sync_flush_forwards_every_scope(kind, tmp_path):
    sync = sync_memory(kind, tmp_path, config=DISTILL, llm=ScriptedLLM(distill_reply), clock=lambda: T0)
    try:
        for user, conversation in (("alice", "c1"), ("alice", "c2"), ("bob", "c3"), ("", "shared")):
            sync.remember(Scope(user, conversation_id=conversation), [message(conversation)])

        def conversations() -> set[str]:
            rows = sync._call(sync.memory.store.read, "MATCH (s:Statement) RETURN s.conversationId AS conversationId", {})
            return {row["conversationId"] for row in rows}

        sync.flush(Scope("alice", conversation_id="c1"))
        assert conversations() == {"c1"}
        sync.flush(Scope("alice"))
        assert conversations() == {"c1", "c2"}
        sync.flush(Scope(""))
        assert conversations() == {"c1", "c2", "shared"}
        sync.flush()
        assert conversations() == {"c1", "c2", "c3", "shared"}
        with pytest.raises(TypeError, match="Scope or None"):
            sync.flush("alice")
    finally:
        sync.close()


def user_dump(state: dict[str, Any], user: str) -> dict[str, Any]:
    """One user's part of a whole-store dump, including every relationship that touches it."""
    nodes = [node for node in state["nodes"]
             if (node["props"].get("userId") or "") == user
             and ("PipelineMeta" not in node["labels"] or node["props"].get("stage") or node["props"].get("step"))]
    keys = {(tuple(node["labels"]), node["props"].get("id", node["props"].get("toolName"))) for node in nodes}
    relationships = [rel for rel in state["relationships"]
                     if (tuple(rel["a"]), rel["aid"]) in keys or (tuple(rel["b"]), rel["bid"]) in keys]
    return {"nodes": nodes, "relationships": relationships}


@pytest.mark.w0_exit
@pytest.mark.parametrize("scope_kind", ["user", "conversation"])
async def test_scoped_then_unscoped_equals_unscoped_alone(store, monkeypatch, scope_kind):
    """The selected work is a prefix of the same unscoped flush, including per-user analyses."""
    import neo4j_agent_memory.keys as keys

    counter = iter(range(10_000))
    monkeypatch.setattr(keys, "new_id", lambda: f"fixed-{next(counter):04d}")
    memory = await make(store, DISTILL_SALIENCE)
    await seed(memory)
    # Existing derived items and cursors of unrelated users must survive, not merely stay absent.
    await memory.flush(Scope("bob"))
    await memory.flush(Scope(""))
    before = await dump(store)
    scope = Scope("alice") if scope_kind == "user" else Scope("alice", conversation_id="c1")
    await memory.flush(scope)
    scoped = await dump(store)
    assert user_dump(scoped, "bob") == user_dump(before, "bob")
    assert user_dump(scoped, "") == user_dump(before, "")
    await memory.flush()
    combined = await dump(store)

    await store.write("MATCH (n) DETACH DELETE n", {})
    counter = iter(range(10_000))
    monkeypatch.setattr(keys, "new_id", lambda: f"fixed-{next(counter):04d}")
    plain = await make(store, DISTILL_SALIENCE)
    await seed(plain)
    await plain.flush(Scope("bob"))
    await plain.flush(Scope(""))
    await plain.flush()
    assert equivalent(combined) == equivalent(await dump(store))


async def test_invalid_scopes_and_no_work_calls_touch_no_store(store):
    recording = RecordingStore(store)
    memory = Memory(recording, config=MemoryConfig())
    for invalid in ("alice", 1, object()):
        with pytest.raises(TypeError, match="Scope or None"):
            await memory.flush(invalid)
    assert await memory.flush(Scope("alice", conversation_id="missing")) == FlushResult()
    assert recording.calls == [["read", Q.FORGET_JOB, {"jobId": "forget:alice"}]]
    recording.calls.clear()

    for config in (MemoryConfig(), DISTILL):
        reader = Memory(recording, config=config, read_only=True, llm=ScriptedLLM(distill_reply))
        with pytest.raises(ReadOnlyError):
            await reader.flush(Scope("alice"))
    assert recording.calls == []


async def test_missing_and_cross_user_conversations_raise_scope_error(store):
    memory = await make(store)
    await memory.remember(Scope("alice", conversation_id="c1"), [message("c1")])
    for scope in (Scope("alice", conversation_id="missing"), Scope("bob", conversation_id="c1"),
                  Scope("", conversation_id="c1")):
        with pytest.raises(ScopeError, match="no conversation"):
            await memory.flush(scope)


async def test_unindexed_count_is_limited_to_the_selected_scope(store):
    memory = await make(store)
    await memory.remember(Scope("alice", conversation_id="c1"), [message("c1")])
    for user, conversation in (("alice", "c1"), ("bob", "c2"), ("", "shared")):
        await store.write("CREATE (:Message {id: $id, userId: $userId, conversationId: $conversationId, "
                          "role: 'user', content: 'unindexed'})",
                          {"id": f"unindexed-{conversation}", "userId": user or None, "conversationId": conversation})
    for scope in (Scope("alice"), Scope("alice", conversation_id="c1"), Scope("bob"), Scope("")):
        with pytest.raises(ProcessingError) as caught:
            await memory.flush(scope)
        assert caught.value.result.unindexed == 1
    with pytest.raises(ProcessingError) as caught:
        await memory.flush()
    assert caught.value.result.unindexed == 3


async def test_scoped_and_unscoped_calls_share_the_memory_flush_lock(store, monkeypatch):
    spans: list[tuple[float, float]] = []
    loop = asyncio.get_running_loop()

    async def slow_flush(memory, stages=None, scope=None):
        start = loop.time()
        await asyncio.sleep(0.03)
        spans.append((start, loop.time()))
        return FlushResult()

    monkeypatch.setattr(runner, "flush", slow_flush)
    memory = Memory(store, config=DISTILL)
    await asyncio.gather(memory.flush(Scope("alice")), memory.flush(), memory.flush(Scope("")))
    first, second, third = sorted(spans)
    assert second[0] >= first[1] and third[0] >= second[1]


async def test_discovery_is_shared_and_same_pass_cursor_writes_are_visible(store):
    recording = RecordingStore(store)
    memory = await make(recording, THREE_STAGES)
    recording.calls.clear()
    assert (await memory.flush()).complete
    reads = [call for call in recording.calls if call[0] == "read"]
    assert sum(call[1] == Q.FLUSH_CONVERSATIONS for call in reads) == 1
    cursor_reads = [call for call in reads if call[1] == Q.STAGE_CURSORS]
    assert [call[2]["stage"] for call in cursor_reads] == ["distill", "extract", "resolve"]

    await memory.remember(Scope("alice", conversation_id="c1"), [message("c1", role="assistant")])
    for scope in (Scope("alice"), Scope("alice", conversation_id="c1")):
        recording.calls.clear()
        await memory.flush(scope)
        reads = [call for call in recording.calls if call[0] == "read"]
        assert not any(call[1] in (Q.FLUSH_CONVERSATIONS, Q.STAGE_CURSORS) for call in reads)
        cursor_reads = [call for call in reads if call[1] == Q.STAGE_CURSORS_IN_SCOPE]
        assert [call[2]["stage"] for call in cursor_reads][:3] == ["distill", "extract", "resolve"]
        assert all(call[2]["userId"] == "alice" and call[2]["conversationId"] == scope.conversation_id
                   for call in cursor_reads)

    extraction = await make(recording, EXTRACT_RESOLVE, ScriptedLLM(extract_reply([ent("Grace")])))
    await extraction.remember(Scope("alice", conversation_id="extract"), [message("extract")])
    recording.calls.clear()
    result = await extraction.flush(Scope("alice", conversation_id="extract"))
    assert result.complete
    for stage in ("extract", "resolve"):
        rows = await store.read(Q.STAGE_CURSORS, {"stage": stage})
        assert {row["conversationId"]: row for row in rows}["extract"]["throughId"] == "extract-m0"
    first_pass_cursor_reads = [call for call in recording.calls
                               if call[0] == "read" and call[1] == Q.STAGE_CURSORS_IN_SCOPE]
    assert [call[2]["stage"] for call in first_pass_cursor_reads] == ["extract", "resolve"]
    assert all(call[2]["userId"] == "alice" and call[2]["conversationId"] == "extract"
               for call in first_pass_cursor_reads)


async def test_scoped_summarize_finish_uses_scoped_discovery(store):
    recording = RecordingStore(store)
    memory = await make(recording, SUMMARIZE_PERIOD)
    await store.write("CREATE (:Conversation {id: 'empty', userId: 'alice'})", {})
    for scope in (Scope("alice"), Scope("alice", conversation_id="empty"), Scope("")):
        recording.calls.clear()
        assert (await memory.flush(scope)).complete
        reads = [call for call in recording.calls if call[0] == "read"]
        assert not any(call[1] in (Q.FLUSH_CONVERSATIONS, Q.USER_REFLECTIONS) for call in reads)
        reflections = [call for call in reads if call[1] == Q.USER_REFLECTIONS_IN_SCOPE]
        # Re-read the same user after claiming it. There is no shared-user work.
        assert len(reflections) == (2 if scope.user_id else 1)
        assert all(call[2]["userId"] == scope.params()["userId"] for call in reflections)
        assert all(call[2]["conversationId"] == scope.conversation_id for call in reflections)


async def test_scoped_item_work_leaves_other_users_items_untouched(store):
    config = MemoryConfig().with_values({
        "outcome.enabled": True, "outcome.conversations": True, "outcome.min_messages": 1,
    })
    def answer(text):
        return json.dumps({"verdict": "succeeded", "score": 1.0, "reason": "Done."})

    recording = RecordingStore(store)
    memory = await make(recording, config, ScriptedLLM(answer))
    await memory.remember(Scope("alice", conversation_id="c1"), [message("c1")])
    await memory.remember(Scope("bob", conversation_id="c3"), [message("c3")])
    recording.calls.clear()
    await memory.flush(Scope("alice"))
    rows = await store.read("MATCH (c:Conversation) RETURN c.id AS id, c.judgedVerdict AS verdict ORDER BY id", {})
    assert [(row["id"], row["verdict"]) for row in rows] == [("c1", "succeeded"), ("c3", None)]

    unscoped = {Q.OUTCOME_TRACES, Q.OUTCOME_CONVERSATION_COUNTS, Q.OUTCOME_CONVERSATIONS,
                Q.OUTCOME_CONVERSATIONS_THROUGH}
    scoped = {Q.OUTCOME_TRACES_IN_SCOPE, Q.OUTCOME_CONVERSATION_COUNTS_IN_SCOPE,
              Q.OUTCOME_CONVERSATIONS_IN_SCOPE, Q.OUTCOME_CONVERSATIONS_THROUGH_IN_SCOPE}
    assert_scoped_discovery(recording.calls, unscoped, scoped, "alice")
    assert Q.OUTCOME_CONVERSATION_COUNTS_IN_SCOPE.startswith("MATCH (c:Conversation)")


async def test_scoped_after_pass_discovery_never_reads_store_wide_candidates(store, monkeypatch):
    config = MemoryConfig().with_values({
        "communities.enabled": True, "communities.summaries": True, "retention.enabled": True,
    })
    recording = RecordingStore(store)
    memory = await make(recording, config)

    async def no_gds_preflight(mem, steps):
        return None

    monkeypatch.setattr(analyse, "preflight", no_gds_preflight)
    recording.calls.clear()
    assert (await memory.flush(Scope("alice"))).complete
    unscoped = {Q.COMMUNITY_USER_SIZES, Q.COMMUNITY_RUNS, Q.COMMUNITY_SUMMARY_TARGETS, Q.RETENTION_REFERENCES}
    scoped = {Q.COMMUNITY_USER_SIZES_IN_SCOPE, Q.COMMUNITY_RUNS_IN_SCOPE,
              Q.COMMUNITY_SUMMARY_TARGETS_IN_SCOPE, Q.RETENTION_REFERENCES_IN_SCOPE}
    assert_scoped_discovery(recording.calls, unscoped, scoped, "alice")


def test_flush_selection_owns_scoped_parameters_and_query_choice():
    from neo4j_agent_memory.write.discovery import FlushSelection

    unscoped = FlushSelection()
    scoped = FlushSelection(Scope("alice", conversation_id="c1"))
    assert unscoped.params() == {} and unscoped.params({"stage": "extract"}) == {"stage": "extract"}
    assert unscoped.query("all", "selected") == "all"
    assert scoped.params({"stage": "extract"}) == {
        "userId": "alice", "workspaceId": None, "conversationId": "c1", "stage": "extract"}
    assert scoped.query("all", "selected") == "selected"


async def test_conversation_scope_reports_after_pass_steps_without_running_them(store):
    memory = await make(store, MemoryConfig().with_values({"salience.enabled": True}))
    await seed(memory)
    result = await memory.flush(Scope("alice", conversation_id="c1"))
    report = result.stage("salience")
    assert report is not None and report.windows == 0 and report.model_calls == 0
    assert report.written == {} and len(report.notes) == 1 and "user scope" in report.notes[0]

    shared = await memory.flush(Scope(""))
    assert shared.stage("salience").windows == 0
    assert "users_run" not in shared.stage("salience").written
