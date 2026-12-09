"""Evidence that a stage's model, or its embedder, works, recorded in the store and used across
flushes (`write.failures`, ADR 0235 and the owner's follow-ups of 2026-12-05), on both engines.

One conversation with pending work stands for a scoped flush, which is not built yet; a fresh
answer for another conversation comes from `run_stage` over assistant messages (the targets
whatever their role), which a flush sees as windows needing no call, so no flush below has
evidence of its own unless a test says so.
"""

from __future__ import annotations

from datetime import timedelta

import pytest

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.model_calls import ModelCaller
from neo4j_agent_memory import engine
from neo4j_agent_memory.write import runner
from support.failure_policy import (  # noqa: F401 - no_backoff is an autouse fixture
    NOT_COUNTED,
    T0,
    Clock,
    answer_elsewhere,
    assert_never_counted,
    config,
    cursors,
    evidence,
    failing_flush,
    no_backoff,
    probe,
    refuse,
    said,
    timed,
)
from support.provider_errors import APIStatusError, EmbedderLibraryError, openai_style, status
from write_fakes import FailingLLM, RefusingEmbedder, ScriptedLLM


async def test_evidence_a_mistyped_model_name_writes_no_record_and_skips_nothing(store):
    llm = FailingLLM(error=lambda text: openai_style(APIStatusError(404, "no such model")))
    memory = await timed(store, llm=llm)
    await memory.remember(Scope("u1", conversation_id="c1"), [said("hello", 0)])
    await assert_never_counted(memory, 5)
    assert await evidence(memory) is None and (await cursors(memory))["c1"]["failures"] == 0


async def test_evidence_a_record_under_another_model_name_is_no_evidence(store):
    old = await timed(store, llm=ScriptedLLM(model_name="old-model"))
    await answer_elsewhere(old)
    assert (await evidence(old))["model"] == "old-model"
    llm = FailingLLM(model_name="new-model", error=lambda text: openai_style(APIStatusError(404, "no such model")))
    memory = await timed(store, llm=llm)
    await memory.remember(Scope("u1", conversation_id="c1"), [said("hello", 0)])
    for _ in range(5):
        assert (await failing_flush(memory)).skipped == ()
    assert (await cursors(memory))["c1"]["failures"] == 0


async def test_evidence_a_record_older_than_the_first_failure_is_no_evidence(store):
    """The same model name, misconfigured after it last answered (a 400 on every call)."""
    llm = FailingLLM()
    memory = await timed(store, llm=llm)
    await answer_elsewhere(memory)
    llm.error = lambda text: openai_style(APIStatusError(400, "unsupported parameter: temperature"))
    await memory.remember(Scope("u1", conversation_id="c1"), [said("hello", 0)])
    await assert_never_counted(memory, 5)
    assert (await cursors(memory))["c1"]["failures"] == 0


@pytest.mark.parametrize("error", ["503", "runtime"])
async def test_evidence_an_outage_after_the_record_counts_nothing(store, error):
    errors = {"503": status(503, "unavailable"), "runtime": lambda: RuntimeError("down")}
    llm = FailingLLM()
    memory = await timed(store, llm=llm, cfg=config(max_failures=1))
    await answer_elsewhere(memory)
    llm.error = lambda text: errors[error]()
    await memory.remember(Scope("u1", conversation_id="c1"), [said("hello", 0)])
    for _ in range(4):
        assert (await failing_flush(memory)).skipped == ()
    assert (await cursors(memory))["c1"]["failures"] == 0


@pytest.mark.parametrize("refused_by", ["model", "embedder"])
async def test_evidence_a_refused_window_alone_is_skipped_once_answers_are_recorded_between_its_failures(store, refused_by):
    """A window the model always refuses, or whose text the embedder always refuses, alone in every
    flush: its first failure does not count, each later one does once the stage's model (or its
    embedder) answered a fresh call elsewhere since, so it is skipped at the fourth failing flush."""
    embedder = RefusingEmbedder()
    llm = FailingLLM(error=refuse()) if refused_by == "model" else ScriptedLLM()
    memory = await timed(store, llm=llm, embedder=embedder)
    await memory.remember(Scope("u1", conversation_id="c1"), [said("POISON text", 0)])
    if refused_by == "embedder":
        embedder.refuse = lambda text: ValueError("input rejected") if text.startswith("noted: POISON") else None
    for flush in range(1, 5):
        report = await failing_flush(memory)
        if flush < 4:
            assert report.skipped == () and (await cursors(memory))["c1"]["failures"] == flush - 1
            await answer_elsewhere(memory)  # another scope answered between this failure and the next
    assert len(report.skipped) == 1 and NOT_COUNTED not in report.failed[0]  # the fourth failing flush


async def test_evidence_a_refused_window_alone_with_no_other_work_is_never_skipped(store):
    memory = await timed(store, llm=FailingLLM(error=refuse()))
    await memory.remember(Scope("u1", conversation_id="c1"), [said("POISON text", 0)])
    for _ in range(6):
        assert (await failing_flush(memory)).skipped == ()
    assert await evidence(memory) is None


async def test_evidence_replies_served_from_the_cache_write_or_refresh_no_record(store):
    from neo4j_agent_memory.model_calls import MemoryCache

    memory = await timed(store, llm=ScriptedLLM(), calls=ModelCaller(MemoryCache()))
    await memory.remember(Scope("u1", conversation_id="c1"), [said("hello", 0)])
    assert (await runner.flush(memory, [probe()])).complete
    first = await evidence(memory)
    await engine.reset_stage(memory, "probe", Scope("u1", conversation_id="c1"))
    assert (await runner.flush(memory, [probe()])).complete  # every reply from the cache
    assert await evidence(memory) == first


async def test_evidence_a_window_with_no_target_writes_no_record(store):
    memory = await timed(store, llm=ScriptedLLM())
    await memory.remember(Scope("u1", conversation_id="c1"), [said("an assistant reply", 0, "assistant")])
    assert (await runner.flush(memory, [probe()])).complete
    assert await evidence(memory) is None and await evidence(memory, "evidence:probe:embedder") is None


async def test_evidence_many_answered_windows_write_one_record_per_stage_once(store):
    from support.recording import RecordingStore

    recording = RecordingStore(store)
    memory = await timed(recording, llm=ScriptedLLM())
    for c in range(3):
        await memory.remember(Scope("u1", conversation_id=f"c{c}"), [said(f"note {c}.{i}", i) for i in range(3)])
    assert (await runner.flush(memory, [probe()])).complete
    ids = sorted(op[1]["id"] for call in recording.calls if call[0] == "write_batch" for op in call[1]
                 if op[0] == Q.EVIDENCE_WRITE)
    assert ids == ["evidence:probe", "evidence:probe:embedder"]  # one statement each, once
    record = await evidence(memory)
    assert record["model"] == "fake-model" and record["answeredAt"] == record["updatedAt"]
    assert (await evidence(memory, "evidence:probe:embedder"))["model"] == "test-embedder"


async def test_evidence_an_older_answer_never_replaces_a_newer_one_for_the_same_model(store):
    memory = await timed(store, llm=ScriptedLLM())
    newer, older = T0 + timedelta(hours=2), T0 + timedelta(hours=1)
    for at in (newer, older):
        await store.write(Q.EVIDENCE_WRITE, {"id": "evidence:probe", "at": at, "model": "fake-model"})
    assert (await evidence(memory))["answeredAt"] == newer
    await store.write(Q.EVIDENCE_WRITE, {"id": "evidence:probe", "at": older, "model": "other-model"})
    assert (await evidence(memory))["answeredAt"] == older  # another model's answer is not this one's


async def test_evidence_written_by_one_memory_is_evidence_for_another_over_the_same_store(store):
    clock = Clock()
    failing = Memory(store, config=config(), llm=FailingLLM(error=refuse()), embedder=RefusingEmbedder(), clock=clock)
    working = Memory(store, config=config(), llm=ScriptedLLM(), embedder=RefusingEmbedder(), clock=clock)
    await failing.setup()
    await failing.remember(Scope("u1", conversation_id="c1"), [said("POISON text", 0)])
    await failing_flush(failing)
    await answer_elsewhere(working)
    await failing_flush(failing)
    assert (await cursors(failing))["c1"]["failures"] == 1


async def test_evidence_forgetting_a_user_leaves_the_record(store):
    memory = await timed(store, llm=ScriptedLLM())
    await memory.remember(Scope("u1", conversation_id="c1"), [said("hello", 0)])
    assert (await runner.flush(memory, [probe()])).complete
    record = await evidence(memory)
    await memory.forget(Scope("u1"))
    assert record is not None and await evidence(memory) == record


async def test_evidence_the_embedders_record_under_another_model_is_no_evidence(store):
    embedder = RefusingEmbedder()
    memory = await timed(store, llm=ScriptedLLM(), embedder=embedder)
    await store.write(Q.EVIDENCE_WRITE, {"id": "evidence:probe:embedder", "at": T0 + timedelta(days=1),
                                         "model": "another-embedder"})
    await memory.remember(Scope("u1", conversation_id="c1"), [said("hello", 0)])
    embedder.refuse = lambda text: ValueError("rejected") if text.startswith("noted:") else None
    for _ in range(5):
        assert (await failing_flush(memory)).skipped == ()
    assert (await cursors(memory))["c1"]["failures"] == 0


async def test_evidence_an_embedder_outage_after_its_record_counts_nothing(store):
    embedder = RefusingEmbedder()
    memory = await timed(store, llm=ScriptedLLM(), embedder=embedder, cfg=config(max_failures=1))
    await answer_elsewhere(memory)
    assert await evidence(memory, "evidence:probe:embedder") is not None
    await memory.remember(Scope("u1", conversation_id="c1"), [said("hello", 0)])
    embedder.refuse = lambda text: EmbedderLibraryError("session refused") if text.startswith("noted:") else None
    for _ in range(4):
        assert (await failing_flush(memory)).skipped == ()
    assert (await cursors(memory))["c1"]["failures"] == 0


async def test_a_failing_window_and_the_evidence_records_leave_search_as_it_was(store):
    """The search track's paged fulltext statements and the evidence statements meet in one store: a
    flush with a window that fails, its evidence write, and a search between flushes. The search finds
    what the flush wrote and nothing of the failed window, reads no evidence record, and the evidence
    the flush recorded still counts the window's next failure."""
    memory = await timed(store, llm=FailingLLM(error=refuse()))
    scope = Scope("u1", conversation_id="c1")
    await memory.remember(scope, [said("POISON booking", 0)])
    await memory.remember(Scope("u1", conversation_id="c2"), [said("we booked Lisbon hotels", 0)])
    await failing_flush(memory)
    assert (await evidence(memory))["model"] == "fake-model"
    result = await memory.search("booked", Scope("u1"), kinds=("fact", "message"))
    texts = [getattr(hit.item, "text", None) or getattr(hit.item, "content", None) for hit in result.hits]
    assert "noted: we booked Lisbon hotels" in texts and not any("noted: POISON" in (t or "") for t in texts)
    assert not any("evidence" in json_text for json_text in map(str, result.legs))
    await answer_elsewhere(memory)
    await failing_flush(memory)
    assert (await cursors(memory))["c1"]["failures"] == 2  # counted in the first flush (c2 answered) and by the record
