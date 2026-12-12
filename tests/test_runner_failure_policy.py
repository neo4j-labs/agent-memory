"""The runner's failure policy (`write.failures`, ADR 0235): which failed windows count towards
`flush.max_failures`, on both engines.

A failure counts only with evidence that the model works: the reply was unreadable, or the
model answered another call of the stage in the same flush. A rate limit, an outage or a timeout
never counts. An embedding failure inside a stage is a call error too, isolated to its window, and
counts only when another embedding of the stage succeeded in the same flush. The three cases the
decision was taken on are tested here with scripted models: a mistyped model name, a provider
outage, and one window the provider always refuses. Evidence carried across flushes in the store is
tested in `test_runner_evidence.py`, and how an error is classified in `test_failure_kind.py`. No
provider is called: every model error is a fake shaped like the one a provider SDK raises through
neo4j-graphrag (`support.provider_errors`).
"""

from __future__ import annotations

import pytest

from neo4j_agent_memory import Scope
from neo4j_agent_memory.model_calls import ModelCaller
from neo4j_agent_memory.write.flush_budget import _Sent
from neo4j_agent_memory.write import runner
from support.failure_policy import (  # noqa: F401 - no_backoff is an autouse fixture
    CONFIG,
    NEVER_COUNTED,
    NOT_COUNTED,
    config,
    cursors,
    failing_flush,
    make,
    no_backoff,
    probe,
    said,
    written,
)
from support.provider_errors import (
    TOO_LONG,
    APIStatusError,
    APITimeoutError,
    EmbedderLibraryError,
    RateLimitedLLM,
    openai_style,
    status,
)
from write_fakes import FailingLLM, RefusingEmbedder, ScriptedLLM, by_marker


async def test_a_mistyped_model_name_never_counts_or_skips_anything(store):
    """Case 1: every call is refused the same way (HTTP 404). Nothing is counted or skipped,
    however many flushes run, even while windows that need no call (one with no target) and
    windows another stage answered are written; once the name is fixed, nothing was lost."""
    llm = FailingLLM(error=lambda text: openai_style(APIStatusError(404, "The model `gpt-4.1-minii` does not exist")))
    memory = await make(store, llm=llm, cfg=config(max_failures=2))
    await memory.remember(Scope("u1", conversation_id="c1"), [said("we booked Lisbon", 0)])
    await memory.remember(Scope("u2", conversation_id="c2"), [said("I prefer window seats", 0)])
    for flush in range(6):
        # A window with no target (an assistant reply alone) is written each time: it is no
        # evidence that the model works.
        await memory.remember(Scope("u3", conversation_id="c3"), [said(f"reply {flush}", flush, "assistant")])
        report = await failing_flush(memory)
        assert len(report.failed) == 2 and report.skipped == ()
        assert all(f"{NOT_COUNTED}: the model answered no call" in line for line in report.failed)
    state = await cursors(memory)
    assert {c: (state[c]["failures"], state[c]["skipped"], state[c]["throughIndex"]) for c in ("c1", "c2")} == {
        "c1": (0, None, None), "c2": (0, None, None)}
    assert "404" in state["c1"]["lastError"] and await written(memory) == []
    llm.error = None  # the configuration is fixed
    assert (await runner.flush(memory, [probe()])).complete
    assert await written(memory) == ["c1: noted: we booked Lisbon", "c2: noted: I prefer window seats"]


@pytest.mark.parametrize("outage", ["503", "timeout"])
async def test_an_outage_counts_nothing_even_while_other_calls_answer_and_work_resumes_after_it(store, outage):
    """Case 2: a partial outage, in which some calls answer and the rest get a 503 or time out.
    Under the earlier rule the answered calls made those failures count, and windows were skipped;
    now none counts, whatever other work answers, and the windows are processed once it is over."""
    errors = {"503": status(503, "Service unavailable"), "timeout": lambda: openai_style(APITimeoutError("Request timed out."))}
    llm = FailingLLM(error=by_marker({"about Lisbon": errors[outage]}))
    memory = await make(store, llm=llm, cfg=config(max_failures=2))
    await memory.remember(Scope("u1", conversation_id="c1"), [said("a question about Lisbon", 0)])
    other = Scope("u2", conversation_id="c2")
    for flush in range(4):
        await memory.remember(other, [said(f"other news {flush}", flush)])  # answered in every flush
        report = await failing_flush(memory)
        assert len(report.failed) == 1 and report.skipped == () and report.windows == 1
        assert NEVER_COUNTED in report.failed[0] and NOT_COUNTED not in report.failed[0]
    state = (await cursors(memory))["c1"]
    assert (state["failures"], state["skipped"], state["throughIndex"]) == (0, None, None)
    llm.error = None  # the outage is over
    assert (await runner.flush(memory, [probe()])).complete
    assert "c1: noted: a question about Lisbon" in await written(memory)


async def test_a_rate_limit_after_the_llms_own_retries_counts_nothing(store):
    """neo4j-graphrag's rate-limit handler gives up after its retries; that failure is transient."""
    llm = RateLimitedLLM(error=by_marker({"Lisbon": status(429, "Rate limit reached")}))
    memory = await make(store, llm=llm, cfg=config(max_failures=1))
    await memory.remember(Scope("u1", conversation_id="c1"), [said("Lisbon in June", 0)])
    await memory.remember(Scope("u2", conversation_id="c2"), [said("Porto in May", 0)])
    report = await failing_flush(memory)
    assert report.skipped == () and f"{NEVER_COUNTED}: a rate limit" in report.failed[0]
    assert (await cursors(memory))["c1"]["failures"] == 0


async def test_a_window_the_provider_always_refuses_is_skipped_once_other_windows_succeed(store):
    """Case 3: one window's content is refused (HTTP 400) at every call while other windows of the
    stage are answered in the same flush. It counts, is skipped after `flush.max_failures`
    flushes, and the other conversations are unaffected."""
    llm = FailingLLM(error=by_marker({"POISON": status(400, "flagged by the content policy")}))
    memory = await make(store, llm=llm)  # flush.max_failures is 3
    await memory.remember(Scope("u1", conversation_id="c1"), [said("POISON text", 0), said("after it", 1)])
    others = [Scope("u2", conversation_id="c2"), Scope("u3", conversation_id="c3")]
    for flush in range(3):
        for scope in others:
            await memory.remember(scope, [said(f"news {flush} from {scope.conversation_id}", flush)])
        report = await failing_flush(memory)
        assert len(report.failed) == 1 and NOT_COUNTED not in report.failed[0]
        if flush < 2:
            assert report.skipped == () and (await cursors(memory))["c1"]["failures"] == flush + 1
    assert len(report.skipped) == 1 and report.skipped[0] == report.failed[0]
    state = await cursors(memory)
    assert state["c1"]["skipped"][0].startswith("0:") and "400" in state["c1"]["skipped"][0]
    # The window after it was processed in the same flush, and the others in every flush.
    facts = await written(memory)
    assert "c1: noted: after it" in facts and not any("POISON" in fact for fact in facts)
    assert len([f for f in facts if f.startswith(("c2", "c3"))]) == 6
    calls = len(llm.calls)
    assert (await runner.flush(memory, [probe()])).complete and len(llm.calls) == calls


async def test_max_failures_one_skips_a_refused_window_at_once_and_never_on_an_outage_or_a_misconfiguration(store):
    """With `flush.max_failures` 1, one counted failure skips a window: a refused window with
    other work answering goes at its first flush; an outage and a mistyped model skip nothing."""
    llm = FailingLLM(error=by_marker({"POISON": status(400, "flagged"), "OUTAGE": status(503, "unavailable")}))
    memory = await make(store, llm=llm, cfg=config(max_failures=1))
    await memory.remember(Scope("u1", conversation_id="c1"), [said("POISON text", 0)])
    await memory.remember(Scope("u2", conversation_id="c2"), [said("OUTAGE text", 0)])
    await memory.remember(Scope("u3", conversation_id="c3"), [said("fine text", 0)])
    report = await failing_flush(memory)
    assert [line.split(",")[0] for line in report.skipped] == ["conversation c1"]
    assert (await cursors(memory))["c2"]["skipped"] is None
    # Now every call is refused as for a mistyped model name: nothing more is skipped.
    llm.error = lambda text: openai_style(APIStatusError(404, "no such model"))
    await memory.remember(Scope("u3", conversation_id="c3"), [said("more", 1)])
    for _ in range(3):
        report = await failing_flush(memory)
        assert report.skipped == () and all(NOT_COUNTED in line for line in report.failed)
    state = await cursors(memory)
    assert (state["c2"]["skipped"], state["c3"]["skipped"]) == (None, None)


async def test_an_embedder_outage_with_no_http_status_fails_windows_and_counts_nothing(store):
    """An embedder that raises an error of its own library (no status) on every call: each window
    fails as a call error, `flush()` raises ProcessingError after the rest, and nothing counts,
    though the model answered every chat call; once the embedder is back, nothing was lost."""
    embedder = RefusingEmbedder()
    memory = await make(store, llm=ScriptedLLM(), embedder=embedder, cfg=config(max_failures=1))
    await memory.remember(Scope("u1", conversation_id="c1"), [said("hello", 0)])
    await memory.remember(Scope("u2", conversation_id="c2"), [said("hi there", 0)])
    embedder.refuse = lambda text: EmbedderLibraryError("the embedding service refused the session")
    for _ in range(3):
        report = await failing_flush(memory)
        assert len(report.failed) == 2 and report.skipped == ()
        assert all("EmbedderLibraryError" in line and f"{NOT_COUNTED}: no other embedding succeeded" in line
                   for line in report.failed)
    assert all(state["failures"] == 0 and state["skipped"] is None for state in (await cursors(memory)).values())
    embedder.refuse = None
    assert (await runner.flush(memory, [probe()])).complete
    assert await written(memory) == ["c1: noted: hello", "c2: noted: hi there"]


async def test_one_text_the_embedder_refuses_fails_only_its_window(store):
    """The embedder refuses one statement's text while others embed: that window fails alone, the
    others of the same round are written, and it is skipped after `flush.max_failures` flushes."""
    embedder = RefusingEmbedder(refuse=lambda text: ValueError("input rejected") if "noted: POISON" in text else None)
    memory = await make(store, llm=ScriptedLLM(), embedder=embedder, cfg=config(max_failures=2))
    await memory.remember(Scope("u1", conversation_id="c1"), [said("POISON text", 0), said("then this", 1)])
    await memory.remember(Scope("u2", conversation_id="c2"), [said("hello", 0)])
    report = await failing_flush(memory)
    assert len(report.failed) == 1 and report.failed[0].startswith("conversation c1")
    assert "ValueError: input rejected" in report.failed[0]
    assert NOT_COUNTED not in report.failed[0] and report.skipped == ()
    assert await written(memory) == ["c2: noted: hello"]
    await memory.remember(Scope("u2", conversation_id="c2"), [said("more news", 1)])
    report = await failing_flush(memory)
    assert len(report.skipped) == 1
    assert await written(memory) == ["c1: noted: then this", "c2: noted: hello", "c2: noted: more news"]


async def test_a_store_error_while_embedding_still_stops_the_flush(store):
    """Only the embedder's own exceptions become call errors: an error the call wrapper raises (a
    spending limit, say) stops the flush as before."""

    class SpendLimit(Exception):
        pass

    class Refusing(ModelCaller):
        async def call(self, kind, model, request, run, *, stage, usage=None):
            if kind == "embedding" and stage == "probe":
                raise SpendLimit("the run's spending maximum is reached")
            return await super().call(kind, model, request, run, stage=stage, usage=usage)

    memory = await make(store, llm=ScriptedLLM(), calls=Refusing())
    await memory.remember(Scope("u1", conversation_id="c1"), [said("hello", 0)])
    with pytest.raises(SpendLimit):
        await runner.flush(memory, [probe()])
    assert await cursors(memory) == {}


async def test_failed_calls_are_in_the_ledger_with_no_usage(store):
    """A failed chat call and a failed embedding are ledgered as failed requests, with no tokens,
    cost or text."""
    llm = FailingLLM(error=by_marker({"down": status(503)}))
    embedder = RefusingEmbedder(refuse=lambda text: ValueError("rejected") if "noted: refused" in text else None)
    calls = ModelCaller()
    memory = await make(store, llm=llm, embedder=embedder, calls=calls, cfg=CONFIG.with_values({"flush.attempts": 2}))
    await memory.remember(Scope("u1", conversation_id="c1"), [said("down now", 0)])
    await memory.remember(Scope("u2", conversation_id="c2"), [said("refused text", 0)])
    await memory.remember(Scope("u3", conversation_id="c3"), [said("fine", 0)])
    await failing_flush(memory)
    rows = {(row.stage, row.model): row for row in calls.ledger.rows()}
    chat = rows[("probe", "fake-model")]
    assert (chat.requests, chat.failed_requests) == (3, 2)  # c2's two tries and c3's one; c1's two tries failed
    assert chat.input_tokens == 300  # the answered calls only
    embedding = rows[("probe", "test-embedder")]
    assert (embedding.requests, embedding.failed_requests) == (1, 2)  # c3's statement; c2's two tries
    assert calls.ledger.total().failed_requests == 4


async def test_a_call_never_sent_is_not_in_the_ledger(store):
    """A window after a failed one of its conversation sends no call (its result would be thrown
    away); that call reached no model, so it is no failed request."""
    llm = FailingLLM(error=by_marker({"first": status(503)}))
    calls = ModelCaller()
    memory = await make(store, llm=llm, calls=calls, cfg=config(concurrency=1))
    await memory.remember(Scope("u1", conversation_id="c1"), [said("first", 0), said("second", 1)])
    await failing_flush(memory)
    assert len(llm.calls) == 1
    chat = {(row.stage, row.model): row for row in calls.ledger.rows()}[("probe", "fake-model")]
    assert (chat.requests, chat.failed_requests) == (0, 1)


async def test_a_full_outage_keeps_the_text_callers_match(store):
    """When no call of the stage answers, a transient failure's line keeps the note it always had
    (`not counted towards flush.max_failures: the model answered no call`), which a caller can
    match to stop calling flush(); with other calls answered it says it is never counted."""
    llm = FailingLLM(error=by_marker({"down": status(503)}))
    memory = await make(store, llm=llm)
    await memory.remember(Scope("u1", conversation_id="c1"), [said("down now", 0)])
    report = await failing_flush(memory)
    assert report.failed[0].endswith(f"({NOT_COUNTED}: the model answered no call)")
    await memory.remember(Scope("u2", conversation_id="c2"), [said("fine", 0)])
    report = await failing_flush(memory)
    assert report.failed[0].endswith(f"({NEVER_COUNTED}: the provider is unavailable)")


async def test_a_window_too_long_for_the_model_counts_though_graphrag_called_it_a_rate_limit(store):
    """neo4j-graphrag's handler takes a 400 counting 142942 tokens for a rate limit and retries it; the
    real status decides, so the window the model can never take counts and is given up on."""
    llm = RateLimitedLLM(error=by_marker({"enormous": status(400, TOO_LONG)}))
    memory = await make(store, llm=llm, cfg=config(max_failures=1))
    await memory.remember(Scope("u1", conversation_id="c1"), [said("an enormous paste", 0)])
    await memory.remember(Scope("u2", conversation_id="c2"), [said("short", 0)])
    report = await failing_flush(memory)
    assert len(report.skipped) == 1 and "counted towards" not in report.failed[0]


async def test_a_wrong_length_embedding_stops_the_flush_as_a_configuration_error(store):
    """A vector of the wrong length means embedding.dimensions does not match the embedder: it stops
    the flush at once, as it always has, instead of failing windows whose calls are re-sent."""
    from neo4j_agent_memory import EmbeddingLengthError

    class Short(RefusingEmbedder):
        def embed_query(self, text: str) -> list[float]:
            return [1.0, 0.0] if text.startswith("noted:") else super().embed_query(text)

    llm = ScriptedLLM()
    memory = await make(store, llm=llm, embedder=Short())
    await memory.remember(Scope("u1", conversation_id="c1"), [said("hello", 0)])
    with pytest.raises(EmbeddingLengthError):
        await runner.flush(memory, [probe()])
    assert await cursors(memory) == {} and len(llm.calls) == 1


async def test_a_cached_reply_that_no_longer_validates_is_no_evidence():
    """An OutputError for a cached reply reached no model: it does not count as an answered call."""
    from types import SimpleNamespace

    from neo4j_agent_memory.write.failures import Evidence
    from neo4j_agent_memory.write.llm import CachedOutputError, OutputError

    run = SimpleNamespace(model_calls=0, evidence=Evidence("probe", "m", None))

    async def raising(error):
        raise error

    for error, answered in ((CachedOutputError("probe: not valid"), 0), (OutputError("probe: not valid"), 1)):
        with pytest.raises(OutputError):
            await runner.StageRun._counted(run, raising(error), _Sent())
        assert run.evidence.chat.count == answered  # the run's `answered`


async def test_a_call_cancelled_while_it_waits_for_its_turn_is_no_call_made(store):
    """A stage's call queued behind `flush.concurrency`'s semaphore and cancelled there never reached
    the model: it is neither in the stage's `model_calls` nor a failed request in the ledger, by the
    one rule both follow (the call is sent once it passes the semaphore)."""
    import asyncio

    from neo4j_agent_memory.write.probe import ProbeOutput

    calls = ModelCaller()
    memory = await make(store, llm=ScriptedLLM(), calls=calls)
    semaphore = asyncio.Semaphore(1)
    run = runner.StageRun(memory, probe(), semaphore)
    await semaphore.acquire()  # another call holds the only turn
    task = asyncio.create_task(run.call([{"role": "user", "content": "Messages:\n\nhello"}], ProbeOutput))
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert run.model_calls == 0 and [r for r in calls.ledger.rows() if r.stage == "probe"] == []
