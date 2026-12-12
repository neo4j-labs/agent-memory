"""Flush ceilings and model timeouts (`flush.max_model_calls`, `flush.max_input_tokens`,
`flush.deadline_seconds`, `flush.call_timeout_seconds`, `embedding.timeout_seconds`). Every
ceiling is off by default; with one set, the flush stops cleanly at it. On both backends. No
model is called; the LLM and embedder are scripted fakes."""

from __future__ import annotations

import asyncio
import json
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any

import pytest

from conftest import DIM, axis, wipe_neo4j
from neo4j_agent_memory import (
    ConfigError,
    EmbeddingConfig,
    Memory,
    MemoryConfig,
    ProcessingError,
    Scope,
)
from neo4j_agent_memory.model_calls import ModelCaller
from neo4j_agent_memory.stores import RelateStore
from neo4j_agent_memory.write import runner
from neo4j_agent_memory.write.probe import ProbeStage
from neo4j_agent_memory.write.windows import WindowSpec
from support.recording import RecordingStore, dump
from write_fakes import ScriptedLLM

T0 = datetime(2026, 11, 26, 9, 0, tzinfo=timezone.utc)
BASE = MemoryConfig(embedding=EmbeddingConfig(model="test-embedder", dimensions=DIM))


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(runner, "RETRY_BACKOFF_SECONDS", 0.0)


def turns(n: int) -> list[dict[str, Any]]:
    return [
        {"id": f"turn-{i:03d}", "role": "user", "content": f"turn message {i} about the trip",
         "created_at": T0}
        for i in range(n)
    ]


async def make(store: Any, values: dict[str, Any], llm: Any = None, **kwargs: Any) -> Memory:
    memory = Memory(store, config=BASE.with_values(values), llm=llm or ScriptedLLM(),
                    clock=lambda: T0, **kwargs)
    await memory.setup()
    return memory


async def with_messages(memory: Memory, n: int = 2) -> None:
    await memory.remember(Scope("u1", conversation_id="c1"), turns(n))


def probe() -> ProbeStage:
    return ProbeStage(windows=WindowSpec(window_size=1, overlap=0))


# --- Configuration: the five keys, their defaults and their checks ---------------------------


def test_the_five_keys_default_to_none():
    config = MemoryConfig()
    assert (config.flush.max_model_calls, config.flush.max_input_tokens,
            config.flush.deadline_seconds, config.flush.call_timeout_seconds,
            config.embedding.timeout_seconds) == (None, None, None, None, None)


@pytest.mark.parametrize("key, bad", [
    ("flush.max_model_calls", 0), ("flush.max_model_calls", 1.5),
    ("flush.max_input_tokens", 0), ("flush.max_input_tokens", "12"),
    ("flush.deadline_seconds", 0), ("flush.deadline_seconds", -1.0),
    ("flush.call_timeout_seconds", 0), ("flush.call_timeout_seconds", True),
    ("embedding.timeout_seconds", 0), ("embedding.timeout_seconds", float("nan")),
])
def test_invalid_values_are_config_errors_naming_the_key(key: str, bad: Any):
    with pytest.raises(ConfigError, match=key.replace(".", r"\.")):
        MemoryConfig(embedding=EmbeddingConfig(model="m", dimensions=DIM)).with_values({key: bad})


# --- The ceilings stop between work units and the next flush resumes -------------------------


@asynccontextmanager
async def other_store(store: Any, tmp_path: Any, name: str):
    """A second store on the same engine, for a whole-store comparison."""
    if isinstance(store, RelateStore):
        other = await RelateStore.open(tmp_path / f"{name}.rl")
        try:
            yield other
        finally:
            await other.close()
        return
    from neo4j_agent_memory.stores import Neo4jStore

    # Community Neo4j has one database: compare against a snapshot, then wipe it
    # for the unbounded run. Relate gets a genuinely separate file above.
    yield store


async def assert_same_as_unbounded(limited: Memory, other: Any) -> None:
    from neo4j_agent_memory.stores import Neo4jStore

    expected = await dump(limited.store)
    if isinstance(other, Neo4jStore) and other is limited.store:
        await wipe_neo4j(other)
    unbounded = await make(other, {})
    await with_messages(unbounded)
    result = await runner.flush(unbounded, [probe()])
    assert result.complete
    assert expected == await dump(other)


async def test_max_model_calls_defers_and_the_next_flush_finishes(store, tmp_path):
    memory = await make(store, {"flush.max_model_calls": 1, "flush.batch_windows": 1})
    await with_messages(memory, 2)
    first = await runner.flush(memory, [probe()])
    report = first.stage("probe")
    assert first.deferred and report is not None and report.windows == 1 and report.model_calls == 1
    assert any("flush.max_model_calls" in note for note in report.notes)
    second = await runner.flush(memory, [probe()])
    assert second.deferred is False and second.complete and second.stage("probe").windows == 1


async def test_max_model_calls_excludes_cache_hits(store):
    from neo4j_agent_memory.model_calls import MemoryCache

    calls = ModelCaller(cache=MemoryCache())
    memory = await make(store, {"flush.max_model_calls": 1, "flush.batch_windows": 1}, calls=calls)
    await with_messages(memory, 2)
    first = await runner.flush(memory, [probe()])
    assert first.deferred  # the first window was sent and cached
    await runner.reset_stage(memory, "probe", Scope("u1"))
    second = await runner.flush(memory, [probe()])
    assert second.complete and not second.deferred  # cached first window, sent second window
    assert len(memory.llm.calls) == 2


async def test_max_input_tokens_counts_the_ledger_with_a_caller(store, tmp_path):
    calls = ModelCaller()
    memory = await make(store, {"flush.max_input_tokens": 100, "flush.batch_windows": 1}, calls=calls)
    await with_messages(memory, 2)
    first = await runner.flush(memory, [probe()])
    report = first.stage("probe")
    assert first.deferred and report is not None and report.windows == 1
    assert any("flush.max_input_tokens" in note for note in report.notes)
    second = await runner.flush(memory, [probe()])
    assert second.complete
    assert calls.ledger.total().input_tokens == 200  # two calls of 100 input tokens, one per window
    async with other_store(store, tmp_path, "tokens-ledger") as other:
        await assert_same_as_unbounded(memory, other)


async def test_max_input_tokens_estimates_the_request_without_a_caller(store, tmp_path):
    memory = await make(store, {"flush.max_input_tokens": 1, "flush.batch_windows": 1})
    await with_messages(memory, 2)
    first = await runner.flush(memory, [probe()])
    report = first.stage("probe")
    assert first.deferred and report is not None and report.windows == 1
    assert any("flush.max_input_tokens" in note for note in report.notes)
    second = await runner.flush(memory, [probe()])
    assert second.complete
    async with other_store(store, tmp_path, "tokens-estimate") as other:
        await assert_same_as_unbounded(memory, other)


async def test_deadline_seconds_stops_between_windows(store, tmp_path):
    llm = ScriptedLLM(delay=lambda text: 0.3)
    memory = await make(store, {"flush.deadline_seconds": 0.2, "flush.batch_windows": 1}, llm=llm)
    await with_messages(memory, 2)
    first = await runner.flush(memory, [probe()])
    report = first.stage("probe")
    assert first.deferred and report is not None and report.windows == 1
    assert any("flush.deadline_seconds" in note for note in report.notes)
    second = await runner.flush(memory, [probe()])
    assert second.complete and second.stage("probe").windows == 1
    async with other_store(store, tmp_path, "deadline") as other:
        await assert_same_as_unbounded(memory, other)


async def test_a_deferred_flush_equals_one_unbounded_flush(store, tmp_path):
    limited = await make(store, {"flush.max_model_calls": 1, "flush.batch_windows": 1})
    await with_messages(limited)
    while (result := await runner.flush(limited, [probe()])).deferred:
        pass
    assert result.complete
    async with other_store(store, tmp_path, "unbounded") as other:
        await assert_same_as_unbounded(limited, other)


async def test_a_failed_window_plus_a_ceiling_is_a_deferred_processing_error(store):
    llm = ScriptedLLM(fail=lambda text: True)
    memory = await make(store, {"flush.max_model_calls": 1, "flush.batch_windows": 1}, llm=llm)
    await with_messages(memory, 2)
    await memory.remember(Scope("u1", conversation_id="c2"),
                          [{"id": "other-000", "role": "user", "content": "another conversation",
                            "created_at": T0}])
    with pytest.raises(ProcessingError) as exc:
        await runner.flush(memory, [probe()])
    assert exc.value.result.deferred is True
    report = exc.value.result.stage("probe")
    assert report is not None and report.failed and any("flush.max_model_calls" in note for note in report.notes)


async def test_the_ceilings_are_checked_before_the_after_pass_steps(store):
    from write_fakes import distill_reply

    llm = ScriptedLLM(by_format={"Distilled": distill_reply})
    memory = await make(store, {"distill.enabled": True, "distill.window_size": 1, "distill.overlap": 0,
                                "flush.max_model_calls": 1, "flush.batch_windows": 1,
                                "salience.enabled": True}, llm=llm)
    await with_messages(memory, 2)
    result = await memory.flush()
    report = result.stage("salience")
    stopped = result.stage("distill")
    assert result.deferred and report is not None and not report.windows
    assert stopped is not None and any("flush.max_model_calls" in note for note in stopped.notes)


async def test_community_summary_batches_defer_and_resume_to_the_unbounded_state(store, tmp_path, monkeypatch):
    from graph_seed import groups
    from neo4j_agent_memory import keys
    from neo4j_agent_memory.write import communities as C

    counter = iter(range(10_000))
    monkeypatch.setattr(keys, "new_id", lambda: f"fixed-{next(counter):04d}")
    batches = [["Ana", "Bruno", "Carla"], ["Dmitri", "Eva", "Femi", "Gus"], ["Hal", "Ivo"]]

    def answer(content: str) -> str:
        first = content.split("\n")[1].removeprefix("- ").split(" (")[0]
        return json.dumps({"title": f"Group: {first}", "summary": "A summary."})

    async def partitioned(memory: Memory) -> None:
        ids = await groups(memory, "u1", batches)
        await C.write_partition(memory, "u1", [[ids[name] for name in batch] for batch in batches])

    limited = await make(store, {"communities.summaries": True, "flush.max_model_calls": 1,
                                 "flush.batch_windows": 1}, ScriptedLLM(by_format={"CommunitySummary": answer}))
    await partitioned(limited)
    first = await limited.flush()
    report = first.stage("community_summaries")
    assert first.deferred and report is not None and report.model_calls == 1
    assert any("flush.max_model_calls" in note for note in report.notes)
    second = await limited.flush()
    assert second.complete and not second.deferred and second.stage("community_summaries").model_calls == 1
    expected = await dump(store)

    async with other_store(store, tmp_path, "community-summaries") as other:
        if other is store:
            await wipe_neo4j(other)
        unbounded = await make(other, {"communities.summaries": True},
                               ScriptedLLM(by_format={"CommunitySummary": answer}))
        counter = iter(range(10_000))
        await partitioned(unbounded)
        assert (await unbounded.flush()).complete
        assert expected == await dump(other)


# --- flush.call_timeout_seconds: a transient failure, retried, never counted -----------------


async def test_a_chat_timeout_is_transient_and_counts_as_a_failed_request(store):
    calls = ModelCaller()
    llm = ScriptedLLM(delay=lambda text: 0.05)
    memory = await make(store, {"flush.call_timeout_seconds": 0.01, "flush.max_failures": 1}, llm=llm,
                        calls=calls)
    await with_messages(memory, 1)
    for _ in range(5):
        with pytest.raises(ProcessingError):
            await runner.flush(memory, [probe()])
    with pytest.raises(ProcessingError) as exc:
        await runner.flush(memory, [probe()])
    report = exc.value.result.stage("probe")
    assert report is not None and not report.skipped and len(llm.calls) == 12  # two tries per flush
    assert any("not counted towards flush.max_failures" in line for line in report.failed)
    assert calls.ledger.total().failed_requests == 12  # every timed-out try, never a counted failure


# --- embedding.timeout_seconds: the stage window alone, the caller directly ------------------


class InstantEmbedder:
    def __init__(self) -> None:
        self.calls = 0

    async def async_embed_query(self, text: str) -> list[float]:
        self.calls += 1
        return axis(len(text) % DIM)


class SlowAsyncEmbedder:
    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        self.calls = 0

    async def async_embed_query(self, text: str) -> list[float]:
        self.calls += 1
        await asyncio.sleep(self.seconds)
        return axis(len(text) % DIM)


class SlowBlockingEmbedder:
    """Only the blocking `embed_query`: it runs on a worker thread."""

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        self.calls = 0

    def embed_query(self, text: str) -> list[float]:
        self.calls += 1
        time.sleep(self.seconds)
        return axis(len(text) % DIM)


@pytest.mark.parametrize("embedder_kind", ["async", "blocking"])
async def test_an_embedding_timeout_inside_a_stage_fails_its_window_only(store, embedder_kind):
    embedder = SlowAsyncEmbedder(0.05) if embedder_kind == "async" else SlowBlockingEmbedder(0.05)
    memory = await make(store, {"embedding.timeout_seconds": 0.01, "flush.max_failures": 1},
                        embedder=InstantEmbedder())
    await with_messages(memory, 1)
    memory.embedder = embedder  # the messages were stored with the instant one
    for _ in range(5):
        with pytest.raises(ProcessingError):
            await runner.flush(memory, [probe()])
    with pytest.raises(ProcessingError) as exc:
        await runner.flush(memory, [probe()])
    report = exc.value.result.stage("probe")
    assert report is not None and not report.skipped
    assert any("not counted towards flush.max_failures" in line for line in report.failed)
    assert embedder.calls == 12  # two tries per flush, six flushes


@pytest.mark.parametrize("embedder_kind", ["async", "blocking"])
async def test_an_embedding_timeout_outside_a_stage_raises_timeout_error(tmp_path, embedder_kind):
    store = await RelateStore.open(tmp_path / f"{embedder_kind}.rl")
    try:
        embedder = SlowAsyncEmbedder(0.05) if embedder_kind == "async" else SlowBlockingEmbedder(0.05)
        memory = Memory(store, embedder, BASE.with_values({"embedding.timeout_seconds": 0.01}))
        await memory.setup()
        with pytest.raises(TimeoutError):
            await memory.remember(Scope("u1", conversation_id="c1"), turns(1))
    finally:
        await store.close()


# --- Off means unchanged ----------------------------------------------------------------------


async def test_with_every_new_value_at_its_default_flush_is_unchanged(store):
    recording = RecordingStore(store)
    memory = await make(recording, {})
    await with_messages(memory, 2)
    before = await runner.flush(memory, [probe()])
    assert before.complete and not before.deferred
