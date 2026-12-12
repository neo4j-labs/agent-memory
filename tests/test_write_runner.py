"""The write path's stage runner: passes, windows, cursors, discovery, failures and repair, proved
end to end through `Memory.flush()` on both backends. Every model is a scripted fake; no real
model is called."""

from __future__ import annotations

import asyncio
import json
import random
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from conftest import DIM, axis, wipe_neo4j
from neo4j_agent_memory import (
    ConfigError,
    EmbeddingConfig,
    FlushResult,
    Memory,
    MemoryConfig,
    ProcessingError,
    ReadOnlyError,
    Scope,
    ScopeError,
    StageReport,
)
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.model_calls import MemoryCache, ModelCaller
from neo4j_agent_memory.stores import Neo4jStore, RelateStore
from neo4j_agent_memory import engine
from neo4j_agent_memory.write import runner
from neo4j_agent_memory.write.probe import ProbeStage
from neo4j_agent_memory.write.windows import WindowSpec
from support.recording import RecordingStore, dump
from write_fakes import ScriptedLLM, probe_notes, targets

T0 = datetime(2026, 11, 26, 9, 0, tzinfo=timezone.utc)
CONFIG = MemoryConfig(embedding=EmbeddingConfig(model="test-embedder", dimensions=DIM))


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(runner, "RETRY_BACKOFF_SECONDS", 0.0)


class Embedder:
    def embed_query(self, text: str) -> list[float]:
        return axis(len(text) % DIM, tilt=0.3)


def probe(**windows: Any) -> ProbeStage:
    return ProbeStage(windows=WindowSpec(**windows)) if windows else ProbeStage()


async def make(store: Any, *, config: MemoryConfig = CONFIG, llm: Any = None, clock: Any = None, **kwargs: Any) -> Memory:
    memory = Memory(store, config=config, llm=llm if llm is not None else ScriptedLLM(), clock=clock or (lambda: T0), **kwargs)
    await memory.setup()
    return memory


def turns(n: int, *, prefix: str = "turn", start: int = 0, roles: tuple[str, ...] = ("user", "assistant")) -> list[dict[str, Any]]:
    return [
        {"id": f"{prefix}-{i:03d}", "role": roles[i % len(roles)], "content": f"{prefix} message {i} about the trip",
         "created_at": T0 + timedelta(minutes=i)}
        for i in range(start, start + n)
    ]


async def facts(memory: Memory) -> list[dict[str, Any]]:
    return await memory.store.read(
        "MATCH (s:Fact) RETURN s.id AS id, s.userId AS userId, s.conversationId AS conversationId, s.text AS text ORDER BY id", {}
    )


async def cursors(memory: Memory, stage: str = "probe") -> dict[str, dict[str, Any]]:
    return {row["conversationId"]: row for row in await memory.store.read(Q.STAGE_CURSORS, {"stage": stage})}


async def without_cursors(store: Any) -> dict[str, Any]:
    state = await dump(store)
    state["nodes"] = [n for n in state["nodes"] if "PipelineMeta" not in n["labels"] or n["props"].get("id") == "schema"]
    return state


# --- Off means unchanged; the constructor; configuration checks ---------------------------


async def test_flush_with_every_stage_off_does_nothing(store):
    recording = RecordingStore(store)
    memory = Memory(recording, config=CONFIG)
    assert await memory.flush() == FlushResult((), 0, 0)
    assert recording.calls == []
    # Also without an LLM, and with the probe passed to nothing: the runner with no stages.
    assert await runner.flush(memory, []) == FlushResult((), 0, 0)
    assert recording.calls == []


def test_llm_is_keyword_only_and_duck_typed(tmp_path):
    store = RelateStore(tmp_path / "s.rl")
    try:
        config = MemoryConfig(search=MemoryConfig().search)
        memory = Memory(store, None, config)  # the third positional argument is still the configuration
        assert memory.config is config and memory.llm is None
        llm = ScriptedLLM()
        assert Memory(store, llm=llm).llm is llm
        with pytest.raises(ConfigError, match="ainvoke"):
            Memory(store, llm=object())
        # A mapping of model names to LLMs (ADR 0075), kept as a read-only copy.
        given = {"fake-model": llm}
        mapped = Memory(store, llm=given)
        assert mapped.llm["fake-model"] is llm
        given["other"] = ScriptedLLM(model_name="other")
        assert list(mapped.llm) == ["fake-model"]
        with pytest.raises(TypeError):
            mapped.llm["other"] = llm  # type: ignore[index]
        with pytest.raises(TypeError):
            Memory(store, None, None, False, llm)  # llm is keyword-only
    finally:
        asyncio.run(store.close())


async def test_flush_on_read_only_raises(store):
    for config in (CONFIG, CONFIG.with_values({"distill.enabled": True})):
        memory = Memory(store, config=config, read_only=True, llm=ScriptedLLM())
        with pytest.raises(ReadOnlyError):
            await memory.flush()
    with pytest.raises(ReadOnlyError):
        await runner.flush(Memory(store, config=CONFIG, read_only=True, llm=ScriptedLLM()), [probe()])


def test_read_only_memory_with_stages_enabled_constructs(tmp_path):
    store = RelateStore(tmp_path / "s.rl")
    try:
        config = CONFIG.with_values({"distill.enabled": True, "extract.enabled": True, "resolve.enabled": True})
        assert Memory(store, config=config, read_only=True).llm is None
    finally:
        asyncio.run(store.close())


async def test_enabled_stage_without_llm_raises_before_any_read(store):
    recording = RecordingStore(store)
    cases = [
        (Memory(recording, config=CONFIG), probe(), "llm="),
        (Memory(recording, config=CONFIG, llm=ScriptedLLM(model_name="other")), ProbeStage(model="fake-model"), "probe.model"),
        (Memory(recording, config=CONFIG, llm=type("Plain", (ScriptedLLM,), {"supports_structured_output": False})()),
         probe(), "structured output"),
        (Memory(recording, config=CONFIG, llm=ScriptedLLM(model_name=None), calls=ModelCaller(MemoryCache())), probe(), "name the model"),
    ]
    for memory, stage, message in cases:
        with pytest.raises(ConfigError, match=message):
            await runner.flush(memory, [stage])
    # Every built stage that calls a model needs one; resolve only with its judge.
    for values in ({"extract.enabled": True}, {"resolve.enabled": True, "resolve.judge": True}):
        with pytest.raises(ConfigError, match="llm="):
            await Memory(recording, config=CONFIG.with_values(values)).flush()
    assert recording.calls == []


# --- Finding, processing and resuming -------------------------------------------------------


async def test_trailing_partial_window_is_flushed_and_flush_twice_changes_nothing(store):
    llm = ScriptedLLM()
    memory = await make(store, llm=llm)
    scope = Scope("u1", conversation_id="c1")
    await memory.remember(scope, turns(5, roles=("user",)))
    result = await runner.flush(memory, [probe()])
    assert len(llm.calls) == 1  # 5 targets, window_size 12: one window, closed by the flush
    assert result.stage("probe") == StageReport("probe", windows=1, model_calls=1, written={"notes": 5})
    assert result.passes == 1 and result.complete
    cursor = (await cursors(memory))["c1"]
    assert (cursor["throughIndex"], cursor["throughId"], cursor["throughCount"]) == (4, "turn-004", 5)
    before = await dump(store)
    again = await runner.flush(memory, [probe()])
    assert again == FlushResult((StageReport("probe"),), 0, 0)
    assert len(llm.calls) == 1 and await dump(store) == before


async def test_new_messages_after_flush_form_new_windows_with_lead_context(store):
    llm = ScriptedLLM()
    memory = await make(store, llm=llm)
    scope = Scope("u1", conversation_id="c1")
    await memory.remember(scope, turns(4))
    await runner.flush(memory, [probe()])
    await memory.remember(scope, turns(2, start=4))
    await runner.flush(memory, [probe()])
    assert len(llm.calls) == 2
    second = llm.windows[1]
    assert second.startswith("[1] CONTEXT 2026-11-26 (Thursday) user: turn message 2 about the trip")
    assert "[2] CONTEXT 2026-11-26 (Thursday) assistant: turn message 3" in second
    assert [n for n, _, _ in targets(second)] == [3]  # turn 4 is the only new user message
    assert "turn message 5" in second  # the assistant reply after it, as in-range context
    assert len(await facts(memory)) == 3  # turns 0, 2 and 4


async def test_non_target_tail_makes_no_call(store):
    llm = ScriptedLLM()
    memory = await make(store, llm=llm)
    scope = Scope("u1", conversation_id="c1")
    await memory.remember(scope, turns(2))
    await runner.flush(memory, [probe()])
    await memory.remember(scope, turns(3, start=2, roles=("assistant",)))
    result = await runner.flush(memory, [probe()])
    assert len(llm.calls) == 1 and result.stage("probe").windows == 0
    assert (await cursors(memory))["c1"]["throughId"] == "turn-004"


async def test_flush_is_scoped_per_user(store):
    memory = await make(store)
    await memory.remember(Scope("alice", conversation_id="ca"), turns(2, prefix="alice"))
    await memory.remember(Scope("bob", conversation_id="cb"), turns(2, prefix="bob"))
    await memory.remember(Scope("", conversation_id="cs"), turns(2, prefix="shared"))
    await runner.flush(memory, [probe()])
    found = {(row["userId"], row["conversationId"]) for row in await facts(memory)}
    assert found == {("alice", "ca"), ("bob", "cb"), (None, "cs")}
    assert {c: row["userId"] for c, row in (await cursors(memory)).items()} == {"ca": "alice", "cb": "bob", "cs": None}
    # Each user's search sees only their own derived statements.
    alice = await memory.long_term.search_facts(Scope("alice"), "alice message")
    assert alice.hits and {h.item.user_id for h in alice.hits} == {"alice"}
    assert not (await memory.long_term.search_facts(Scope("bob"), "alice")).hits


async def test_cursor_advances_with_the_window_in_one_transaction(store):
    class FailingSecondStatement(RecordingStore):
        async def write_batch(self, ops):
            if any(cypher == Q.CURSOR_WRITE for cypher, _ in ops) and len(ops) > 1:
                ops = [ops[0], ("THIS IS NOT CYPHER", {}), *ops[2:]]
            await super().write_batch(ops)

    memory = await make(FailingSecondStatement(store))
    await memory.remember(Scope("u1", conversation_id="c1"), turns(2))
    with pytest.raises(Exception):
        await runner.flush(memory, [probe()])
    assert await facts(memory) == [] and await cursors(memory) == {}


async def test_write_order_is_independent_of_concurrency(store, tmp_path):
    rng = random.Random(7)
    delays: dict[str, float] = {}

    def delay(text: str) -> float:
        return delays.setdefault(text, rng.random() * 0.02)

    async def ingest_and_flush(target: Any, concurrency: int, batch: int) -> dict[str, Any]:
        config = CONFIG.with_values({"flush.concurrency": concurrency, "flush.batch_windows": batch})
        memory = await make(target, config=config, llm=ScriptedLLM(delay=delay))
        for c in ("ca", "cb"):
            await memory.remember(Scope("u1", conversation_id=c), turns(20, prefix=c))
        await runner.flush(memory, [probe(window_size=3)])
        return await dump(target)

    states = []
    for i, (concurrency, batch) in enumerate([(1, 1), (8, 32), (8, 1), (1, 32)]):
        if isinstance(store, Neo4jStore):
            await wipe_neo4j(store)
            states.append(await ingest_and_flush(store, concurrency, batch))
        else:
            other = await RelateStore.open(tmp_path / f"order-{i}.rl")
            try:
                states.append(await ingest_and_flush(other, concurrency, batch))
            finally:
                await other.close()
    assert all(state == states[0] for state in states[1:])
    assert len([n for n in states[0]["nodes"] if "Fact" in n["labels"]]) == 20


# --- Failure, retry and giving up -------------------------------------------------------------


def fails_on(marker: str):
    return lambda text: any(marker in body for _, _, body in targets(text))


async def test_failed_window_blocks_its_conversation_only_then_retry_succeeds(store):
    llm = ScriptedLLM(fail=fails_on("bad message 2"))
    memory = await make(store, llm=llm)
    await memory.remember(Scope("u1", conversation_id="ca"), turns(4, prefix="good"))
    await memory.remember(Scope("u1", conversation_id="cb"), turns(8, prefix="bad"))
    with pytest.raises(ProcessingError) as caught:
        await runner.flush(memory, [probe(window_size=1)])
    result = caught.value.result
    assert result.failed and not result.complete and len(result.stage("probe").failed) == 1
    assert "cb" in result.stage("probe").failed[0] and "scripted failure" in str(caught.value)
    written = {row["conversationId"] for row in await facts(memory)}
    assert written == {"ca", "cb"}  # cb's first window was written before the failing one
    by_conversation = await cursors(memory)
    assert by_conversation["ca"]["throughId"] == "good-003" and by_conversation["ca"]["failures"] == 0
    assert (by_conversation["cb"]["throughId"], by_conversation["cb"]["failures"]) == ("bad-000", 1)
    assert "scripted failure" in by_conversation["cb"]["lastError"]
    calls_before = len(llm.calls)
    # Two tries of the failing window within one call (flush.attempts). Later windows of cb
    # in the same round may have been called, but none of them was written.
    assert sum(any("bad message 2" in body for _, _, body in targets(w)) for w in llm.windows) == 2
    assert [row["text"] for row in await facts(memory) if row["conversationId"] == "cb"] == ["noted: bad message 0 about the"]

    llm.fail = None  # the model recovers
    recovered = await runner.flush(memory, [probe(window_size=1)])
    assert recovered.complete and recovered.stage("probe").windows == 3  # bad 2, 4 and 6
    assert (await cursors(memory))["cb"]["failures"] == 0 and (await cursors(memory))["cb"]["lastError"] is None
    assert len(llm.calls) == calls_before + 3


async def test_attempts_retry_a_window_within_one_flush(store):
    seen: list[str] = []

    def once(text: str) -> bool:
        seen.append(text)
        return len(seen) == 1

    memory = await make(store, llm=ScriptedLLM(fail=once))
    await memory.remember(Scope("u1", conversation_id="c1"), turns(2))
    result = await runner.flush(memory, [probe()])
    assert result.complete and result.stage("probe").model_calls == 2 and len(await facts(memory)) == 1


async def test_window_given_up_after_max_failures(store):
    config = CONFIG.with_values({"flush.max_failures": 2, "flush.attempts": 1})
    llm = ScriptedLLM(fail=fails_on("turn message 0 "))
    memory = await make(store, config=config, llm=llm)
    await memory.remember(Scope("u1", conversation_id="c1"), turns(6))
    # Another conversation gets a message before each flush, so the model answers a call
    # in each: the failures are the window's own and count (test_an_outage_never_skips_a_window).
    other = Scope("u1", conversation_id="c2")
    await memory.remember(other, turns(1, prefix="other", roles=("user",)))
    with pytest.raises(ProcessingError):
        await runner.flush(memory, [probe(window_size=1)])

    def c1_facts(rows):
        return [row for row in rows if row["conversationId"] == "c1"]

    assert (await cursors(memory))["c1"]["failures"] == 1 and c1_facts(await facts(memory)) == []
    await memory.remember(other, turns(1, prefix="other", start=1, roles=("user",)))
    with pytest.raises(ProcessingError) as caught:
        await runner.flush(memory, [probe(window_size=1)])
    report = caught.value.result.stage("probe")
    assert len(report.skipped) == 1 and len(report.failed) == 1 and report.windows == 3  # c1's two, c2's one
    cursor = (await cursors(memory))["c1"]
    assert cursor["failures"] == 0 and len(cursor["skipped"]) == 1
    assert cursor["skipped"][0].startswith("0:turn-000 to 0:turn-000: ")
    assert len(c1_facts(await facts(memory))) == 2  # turns 2 and 4, in the next pass of the same call
    calls = len(llm.calls)
    assert (await runner.flush(memory, [probe(window_size=1)])).complete
    assert len(llm.calls) == calls


async def test_rate_limits_are_retried_by_the_llms_own_handler(store):
    """neo4j-graphrag's RetryRateLimitHandler on the LLM retries a rate-limited call;
    the runner sees one successful call and records no failure."""
    from neo4j_graphrag.exceptions import RateLimitError
    from neo4j_graphrag.llm.base import LLMInterfaceV2
    from neo4j_graphrag.llm.types import LLMResponse, LLMUsage
    from neo4j_graphrag.utils.rate_limit import RetryRateLimitHandler, async_rate_limit_handler

    from write_fakes import rendered

    class RateLimited(LLMInterfaceV2):
        supports_structured_output = True

        def __init__(self) -> None:
            handler = RetryRateLimitHandler(max_attempts=3, min_wait=0, max_wait=0, jitter=False)
            super().__init__("limited-model", {"max_completion_tokens": 200}, rate_limit_handler=handler)
            self.tries = 0

        def invoke(self, input, *, response_format=None, **kwargs):
            raise NotImplementedError

        @async_rate_limit_handler
        async def ainvoke(self, input, *, response_format=None, **kwargs):
            self.tries += 1
            if self.tries == 1:
                raise RateLimitError("429 Too Many Requests")
            return LLMResponse(content=probe_notes(rendered(input)), usage=LLMUsage(request_tokens=10, response_tokens=4))

    llm = RateLimited()
    memory = await make(store, llm=llm)
    await memory.remember(Scope("u1", conversation_id="c1"), turns(2))
    result = await runner.flush(memory, [probe()])
    assert llm.tries == 2 and result.complete and result.stage("probe").model_calls == 1


async def test_an_error_outside_the_model_call_stops_the_flush(store):
    class SpendLimit(Exception):
        pass

    class Refusing(ModelCaller):
        async def call(self, *args, **kwargs):
            raise SpendLimit("the run's spending maximum is reached")

    memory = await make(store, calls=Refusing())
    await memory.remember(Scope("u1", conversation_id="c1"), turns(2))
    with pytest.raises(SpendLimit):
        await runner.flush(memory, [probe()])
    assert await cursors(memory) == {}  # not counted as a window failure


async def test_an_unreadable_reply_is_ledgered_not_cached_and_asked_again(store):
    """A reply that is not valid output is billed, so it is in the ledger, but it is
    never cached: the retry and every later flush ask the model again, and once a
    valid reply comes it is the one the cache keeps."""
    replies = iter(["not json", "{\"notes\": 7}"])

    def answer(text: str) -> str:
        return next(replies, None) or probe_notes(text)

    llm = ScriptedLLM(answer)
    calls = ModelCaller(MemoryCache())
    config = CONFIG.with_values({"flush.attempts": 1})
    memory = await make(store, config=config, llm=llm, calls=calls)
    await memory.remember(Scope("u1", conversation_id="c1"), turns(2))
    with pytest.raises(ProcessingError, match="not a valid ProbeOutput"):
        await runner.flush(memory, [probe()])
    assert (await cursors(memory))["c1"]["failures"] == 1
    # flush.attempts 2: the second unreadable reply, then a good one, within one flush.
    memory.config = CONFIG
    result = await runner.flush(memory, [probe()])
    assert result.complete and len(llm.calls) == 3 and len(await facts(memory)) == 1
    row, = [r for r in calls.ledger.rows() if r.model == "fake-model"]
    assert (row.requests, row.cache_hits, row.input_tokens) == (3, 0, 300)
    # The good reply is cached: processing the conversation again asks nothing.
    await engine.reset_stage(memory, "probe", Scope("u1", conversation_id="c1"))
    assert (await runner.flush(memory, [probe()])).complete and len(llm.calls) == 3


async def test_a_window_whose_replies_stay_unreadable_is_given_up_on(store):
    config = CONFIG.with_values({"flush.max_failures": 2, "flush.attempts": 1})
    llm = ScriptedLLM(lambda text: "not json")
    memory = await make(store, config=config, llm=llm, calls=ModelCaller(MemoryCache()))
    await memory.remember(Scope("u1", conversation_id="c1"), turns(2))
    for _ in range(2):
        with pytest.raises(ProcessingError):
            await runner.flush(memory, [probe()])
    assert len(llm.calls) == 2  # each flush asked again; nothing unreadable was cached
    assert len((await cursors(memory))["c1"]["skipped"]) == 1


async def test_an_outage_never_skips_a_window(store):
    """When the model answers no call of the stage in a flush (an outage, a rejected
    key), failures are recorded and reported but do not count towards giving up."""
    config = CONFIG.with_values({"flush.max_failures": 2, "flush.attempts": 1})
    llm = ScriptedLLM(fail=lambda text: True)
    memory = await make(store, config=config, llm=llm)
    await memory.remember(Scope("u1", conversation_id="c1"), turns(4))
    for _ in range(3):
        with pytest.raises(ProcessingError) as caught:
            await runner.flush(memory, [probe(window_size=1)])
        assert "not counted towards flush.max_failures" in caught.value.result.stage("probe").failed[0]
    cursor = (await cursors(memory))["c1"]
    assert cursor["skipped"] is None and cursor["throughIndex"] is None and "scripted failure" in cursor["lastError"]
    llm.fail = None  # the model is back: nothing was lost
    assert (await runner.flush(memory, [probe(window_size=1)])).complete
    assert len(await facts(memory)) == 2


async def test_later_windows_of_a_failed_window_send_no_calls(store):
    """Once a window has failed every try, the later windows of its conversation in
    the same round, whose results would be thrown away, are not sent."""
    config = CONFIG.with_values({"flush.concurrency": 1, "flush.attempts": 1})
    llm = ScriptedLLM(fail=fails_on("bad message 0 "))
    memory = await make(store, config=config, llm=llm)
    await memory.remember(Scope("u1", conversation_id="ca"), turns(8, prefix="bad"))
    await memory.remember(Scope("u1", conversation_id="cb"), turns(4, prefix="good"))
    with pytest.raises(ProcessingError) as caught:
        await runner.flush(memory, [probe(window_size=1)])
    # ca's first window failed; its three later windows were not sent; cb's two were.
    assert len(llm.calls) == 3 and caught.value.result.stage("probe").model_calls == 3
    assert {row["conversationId"] for row in await facts(memory)} == {"cb"}
    llm.fail = None
    assert (await runner.flush(memory, [probe(window_size=1)])).complete
    assert len(llm.calls) == 7


# --- What the cursors are kept honest against ---------------------------------------------------


async def test_stale_cursor_is_ignored(store):
    llm = ScriptedLLM()
    memory = await make(store, llm=llm)
    await memory.remember(Scope("u1", conversation_id="c1"), turns(2))
    stale = {"stage": "probe", "conversationId": "c1", "userId": "u1", "conversationCreatedAt": T0 - timedelta(days=9),
             "throughIndex": 1, "throughId": "turn-001", "throughCount": 2, "failures": 0}
    await store.write(Q.CURSOR_WRITE, {"cursorId": "stage:probe:c1", "cursor": stale})
    result = await runner.flush(memory, [probe()])
    assert len(llm.calls) == 1 and len(await facts(memory)) == 1
    assert any("earlier conversation" in note for note in result.stage("probe").notes)
    assert (await cursors(memory))["c1"]["conversationCreatedAt"] == T0


async def test_unindexed_messages_fail_the_flush(store):
    memory = await make(store)
    await memory.remember(Scope("u1", conversation_id="c1"), turns(2))
    await store.write(
        "MATCH (c:Conversation {id: 'c1'}) CREATE (m:Message {id: 'nams-1', conversationId: 'c1', userId: 'u1', "
        "role: 'user', content: 'written by NAMS', createdAt: $t}) CREATE (c)-[:HAS_MESSAGE]->(m)",
        {"t": T0},
    )
    with pytest.raises(ProcessingError, match="backfill Message.index") as caught:
        await runner.flush(memory, [probe()])
    assert caught.value.result.unindexed == 1 and not caught.value.result.complete
    assert not caught.value.result.failed
    assert len(await facts(memory)) == 1  # every other window was written
    recording = RecordingStore(store)
    assert await Memory(recording, config=CONFIG).flush() == FlushResult((), 0, 0)
    assert recording.calls == []


async def test_message_behind_the_cursor_is_processed(store):
    llm = ScriptedLLM()
    memory = await make(store, llm=llm)
    await memory.remember(Scope("u1", conversation_id="c1"), turns(4))
    await runner.flush(memory, [probe()])
    # What two concurrent Neo4j writers can produce: a message at an index the cursor has passed.
    await store.write(
        "MATCH (c:Conversation {id: 'c1'}) CREATE (m:Message {id: '!late', conversationId: 'c1', userId: 'u1', "
        "role: 'user', content: 'a late arrival', index: 1, createdAt: $t}) CREATE (c)-[:HAS_MESSAGE]->(m)",
        {"t": T0},
    )
    result = await runner.flush(memory, [probe()])
    assert len(llm.calls) == 2 and "a late arrival" in llm.windows[1]
    assert any("arrived behind the probe cursor" in note for note in result.stage("probe").notes)
    assert (await cursors(memory))["c1"]["throughCount"] == 5
    assert (await runner.flush(memory, [probe()])).stage("probe").model_calls == 0


async def test_removed_message_does_not_trigger_a_rerun(store):
    llm = ScriptedLLM()
    memory = await make(store, llm=llm)
    scope = Scope("u1", conversation_id="c1")
    await memory.remember(scope, turns(4))
    await runner.flush(memory, [probe()])
    assert await memory.short_term.delete_message(scope, "turn-001")
    result = await runner.flush(memory, [probe()])
    assert len(llm.calls) == 1 and result.stage("probe").notes == ()


async def test_reset_stage_reprocesses(store):
    llm = ScriptedLLM()
    memory = await make(store, llm=llm)
    for c in ("ca", "cb"):
        await memory.remember(Scope("u1", conversation_id=c), turns(2, prefix=c))
    await runner.flush(memory, [probe()])
    before = {row["id"]: row for row in await facts(memory)}
    assert await engine.reset_stage(memory, "probe", Scope("u1", conversation_id="ca")) == 1
    llm.answer = lambda text: probe_notes(text, prefix="again")
    await runner.flush(memory, [probe()])
    assert len(llm.calls) == 3 and "ca message 0" in llm.windows[2]
    after = {row["id"]: row for row in await facts(memory)}
    assert set(after) == set(before)  # the same ids: replaced, not added to
    assert {row["conversationId"]: row["text"].split(":")[0] for row in after.values()} == {"ca": "again", "cb": "noted"}
    assert await engine.reset_stage(memory, "probe", Scope("u1")) == 2
    assert await engine.reset_stage(memory, "probe", Scope("u1")) == 0


async def test_forget_removes_cursors_whatever_the_switches(store):
    memory = await make(store)
    for c in ("c1", "c2"):
        await memory.remember(Scope("u1", conversation_id=c), turns(2, prefix=c))
    await runner.flush(memory, [probe()])
    assert set(await cursors(memory)) == {"c1", "c2"}

    # Every stage off: the same fixed list, and the conversation's cursors go (ADR 0100). Its one
    # read asks whether the store holds anything of the conversation (the review of 2026-11-27); the
    # a new Memory then reads the schema record once before its first write.
    recording = RecordingStore(store)
    await Memory(recording, config=CONFIG).forget(Scope("u1", conversation_id="c1"))
    assert [call[0] for call in recording.calls] == ["read", "read", "read", "read", "write_batch"]
    assert recording.calls[0][1] == Q.FORGET_JOB
    assert recording.calls[1][1] == Q.FORGET_CONVERSATION_FOUND
    assert recording.calls[2][1] == Q.META_READ
    assert recording.calls[3][1] == Q.FORGET_JOB
    assert [cypher for cypher, _ in recording.calls[4][1]] == list(Q.forget_statements(Scope("u1", conversation_id="c1")))
    assert set(await cursors(memory)) == {"c2"}

    on = CONFIG.with_values({"distill.enabled": True})
    await memory.remember(Scope("u1", conversation_id="c3"), turns(2, prefix="c3"))
    await runner.flush(memory, [probe()])
    recording = RecordingStore(store)
    await Memory(recording, config=on).forget(Scope("u1", conversation_id="c3"))
    # The same list with a stage on, in one batch, after the job lookup and the same reads.
    assert [call[0] for call in recording.calls] == ["read", "read", "read", "read", "write_batch"]
    assert recording.calls[3][1] == Q.FORGET_JOB
    assert [cypher for cypher, _ in recording.calls[4][1]] == list(Q.forget_statements(Scope("u1", conversation_id="c3")))
    assert set(await cursors(memory)) == {"c2"}
    recording = RecordingStore(store)
    await Memory(recording, config=on).forget(Scope("u1"))
    assert recording.calls[0][1] == Q.META_READ
    assert recording.calls[1] == ["write_batch", [[Q.FORGET_JOB_START, {"jobId": "forget:u1"}]]]
    assert recording.calls[-1] == ["write_batch", [[Q.FORGET_JOB_DELETE, {"jobId": "forget:u1"}]]]
    assert await cursors(memory) == {}


async def test_a_conversation_remembered_again_after_forget_is_processed_again(store):
    """forget() removes the conversation's cursors while a stage is enabled, so the same id
    remembered again is processed from its first message. With a fixed clock the new
    conversation has the old one's createdAt, so without that removal the old cursor
    would still apply (runner specification 4.3) and the messages would be skipped."""
    on = CONFIG.with_values({"distill.enabled": True})
    llm = ScriptedLLM()
    memory = await make(store, config=on, llm=llm)  # the clock is fixed at T0
    scope = Scope("u1", conversation_id="c1")
    await memory.remember(scope, turns(2))
    await runner.flush(memory, [probe()])
    assert len(llm.calls) == 1 and set(await cursors(memory)) == {"c1"}
    await memory.forget(scope)
    assert await cursors(memory) == {} and await facts(memory) == []
    await memory.remember(scope, turns(2))
    result = await runner.flush(memory, [probe()])
    assert len(llm.calls) == 2 and result.stage("probe").windows == 1
    assert {row["conversationId"] for row in await facts(memory)} == {"c1"}


async def test_concurrent_flush_calls_serialise(store, monkeypatch):
    spans: list[tuple[float, float]] = []
    loop = asyncio.get_running_loop()

    async def slow_flush(memory, stages=None):
        start = loop.time()
        await asyncio.sleep(0.05)
        spans.append((start, loop.time()))
        return FlushResult((), 0, 0)

    monkeypatch.setattr(runner, "flush", slow_flush)
    memory = await make(store, config=CONFIG.with_values({"distill.enabled": True}))
    await asyncio.gather(memory.flush(), memory.flush(), memory.forget(Scope("u1", conversation_id="c1")))
    first, second = sorted(spans)
    assert second[0] >= first[1]


def test_the_flush_lock_works_from_more_than_one_event_loop(tmp_path, monkeypatch):
    """An asyncio.Lock binds to the loop that first waits on it; a Memory used from a
    second asyncio.run must still serialise its flush calls there, not raise."""

    async def slow_flush(memory, stages=None):
        await asyncio.sleep(0.01)
        return FlushResult((), 0, 0)

    monkeypatch.setattr(runner, "flush", slow_flush)
    store = RelateStore(tmp_path / "s.rl")
    try:
        memory = Memory(store, config=CONFIG.with_values({"distill.enabled": True}), llm=ScriptedLLM())

        async def contend() -> None:
            await asyncio.gather(memory.flush(), memory.flush())

        asyncio.run(contend())
        asyncio.run(contend())  # contention on a second loop
    finally:
        asyncio.run(store.close())


# --- Model calls: the ledger and the cache -------------------------------------------------------


async def test_model_calls_are_ledgered_by_stage_and_model(store, tmp_path):
    cache = MemoryCache()

    async def run_on(target: Any) -> list[Any]:
        calls = ModelCaller(cache)
        memory = Memory(target, Embedder(), CONFIG, llm=ScriptedLLM(), calls=calls, clock=lambda: T0)
        await memory.setup()
        await memory.remember(Scope("u1", conversation_id="c1"), turns(6))
        await runner.flush(memory, [probe(window_size=2)])
        return calls.ledger.rows()

    first = {(r.stage, r.model): r for r in await run_on(store)}
    assert first[("probe", "fake-model")].requests == 2 and first[("probe", "fake-model")].input_tokens == 200
    assert first[("probe", "test-embedder")].requests == 3
    assert first[("ingest", "test-embedder")].requests == 6
    other = await RelateStore.open(tmp_path / "again.rl")
    try:
        second = {(r.stage, r.model): r for r in await run_on(other)}
    finally:
        await other.close()
    assert second[("probe", "fake-model")].requests == 0 and second[("probe", "fake-model")].cache_hits == 2
    assert second[("probe", "test-embedder")].requests == 0


async def test_cache_request_carries_the_llm_params(store):
    requests: list[tuple[str, str, dict]] = []

    class Recording(ModelCaller):
        async def call(self, kind, model, request, run, **kwargs):
            requests.append((kind, model, dict(request)))
            return await super().call(kind, model, request, run, **kwargs)

    llm = ScriptedLLM(model_params={"max_completion_tokens": 900, "temperature": 0, "response_format": "ignored",
                                    "client": object()})
    memory = await make(store, llm=llm, calls=Recording(MemoryCache()))
    await memory.remember(Scope("u1", conversation_id="c1"), turns(2))
    await runner.flush(memory, [probe()])
    (kind, model, request), = [r for r in requests if r[0] == "chat"]
    assert (kind, model) == ("chat", "fake-model")
    assert request["max_completion_tokens"] == 900 and request["temperature"] == 0 and "client" not in request
    assert request["response_format"]["title"] == "ProbeOutput"
    assert [m["role"] for m in request["messages"]] == ["system", "user"]
    json.dumps(request)  # a cache key: serialisable


# --- The single-stage entry, and snapshots --------------------------------------------------------


async def test_run_stage_writes_like_flush_without_cursors(store):
    llm = ScriptedLLM()
    memory = await make(store, llm=llm)
    scope = Scope("u1", conversation_id="c1")
    await memory.remember(scope, turns(4, roles=("user",)))
    report = await runner.run_stage(memory, probe(), scope, ["turn-000", "turn-001", "turn-002", "turn-003"])
    assert report.windows == 1 and report.written == {"notes": 4}
    assert await cursors(memory) == {}
    written = await without_cursors(store)
    await runner.flush(memory, [probe()])
    assert llm.windows[0] == llm.windows[1]  # the same window, so the same ids and text
    assert await without_cursors(store) == written
    with pytest.raises(ScopeError):
        await runner.run_stage(memory, probe(), Scope("u2", conversation_id="c1"), ["turn-000"])
    with pytest.raises(ScopeError):
        await runner.run_stage(memory, probe(), Scope("u1"), ["turn-000"])


async def test_run_stage_after_whole_user_forget_writes_and_reports_success(store):
    memory = await make(store)
    scope = Scope("u1", conversation_id="c1")
    await memory.remember(scope, turns(1, roles=("user",)))

    await memory.forget(Scope("u1"))

    await memory.remember(scope, turns(1, roles=("user",)))
    report = await runner.run_stage(memory, probe(), scope, ["turn-000"])

    assert report.windows == 1 and report.written == {"notes": 1} and report.dropped == {}
    assert [row["text"] for row in await facts(memory)] == ["noted: turn message 0 about the"]


async def test_graph_snapshot_keeps_cursors(neo4j_store, tmp_path):
    from neo4j_agent_memory.snapshot import restore_graph, snapshot_graph

    llm = ScriptedLLM()
    memory = await make(neo4j_store, llm=llm)
    await memory.remember(Scope("u1", conversation_id="c1"), turns(3))
    plain = tmp_path / "plain.jsonl"
    await snapshot_graph(neo4j_store, plain)
    assert not any('"cursor"' in line for line in plain.read_text().splitlines())
    await runner.flush(memory, [probe()])
    path = tmp_path / "with-cursors.jsonl"
    await snapshot_graph(neo4j_store, path)
    assert sum('"cursor"' in line for line in path.read_text().splitlines()) == 1
    await wipe_neo4j(neo4j_store)
    restored = await make(neo4j_store, llm=llm)
    await restore_graph(neo4j_store, path)
    assert (await cursors(restored))["c1"]["throughId"] == "turn-002"
    assert (await runner.flush(restored, [probe()])).stage("probe").model_calls == 0
    assert len(llm.calls) == 1
