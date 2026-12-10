"""The outcome scorer (ADR 0144, docs/candidates/25-outcome-scoring.md): a stage of `flush()`, off by
default, that has a model judge completed traces with no recorded success and, with
`outcome.conversations`, stored conversations; and the trace readers that use its verdicts while
`outcome.enabled` is on. Every model here is a scripted fake; none is called."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from conftest import DIM, axis
from neo4j_agent_memory import EmbeddingConfig, Memory, MemoryConfig, ProcessingError, Scope
from neo4j_agent_memory.errors import ConfigError
from neo4j_agent_memory import engine
from neo4j_agent_memory.write import runner
from neo4j_agent_memory.write.outcome import (
    OUTCOME_V1, OUTCOME_V2, OUTCOME_V3, Judged, conversation_due, keep_ends, render_conversation, render_trace,
)
from write_fakes import ScriptedLLM

T0 = datetime(2026, 5, 4, 8, 0, tzinfo=timezone.utc)
BASE = MemoryConfig(embedding=EmbeddingConfig(model="test-embedder", dimensions=DIM))
ON = BASE.with_values({"outcome.enabled": True})
BOTH = ON.with_values({"outcome.conversations": True})
QUERY = "water the garden"


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(runner, "RETRY_BACKOFF_SECONDS", 0.0)


class Clock:
    def __init__(self) -> None:
        self.ticks = 0

    def __call__(self) -> datetime:
        self.ticks += 1
        return T0 + timedelta(seconds=self.ticks)


class Embedder:
    """The query and 'garden' tasks near axis 0, ranked by how far they tilt away (one tilt per
    '!', so no two tie); anything else on axis 5."""

    def embed_query(self, text: str) -> list[float]:
        if text == QUERY:
            return axis(0)
        if "garden" in text:
            return axis(0, tilt=0.07 * (1 + text.count("!")))
        return axis(5)


def judge(content: str) -> str:
    """A verdict from the record's own words: 'lost' fails, 'unsure' cannot tell, else it succeeded;
    the score from the number of '!' in it."""
    if "lost" in content:
        verdict, score = "failed", 0.2
    elif "unsure" in content:
        verdict, score = "cannot_tell", 0.5
    else:
        verdict, score = "succeeded", min(1.0, 0.6 + 0.05 * content.count("!"))
    return json.dumps({"verdict": verdict, "score": score, "reason": f"Scripted {verdict} verdict."})


def model(reply=judge, **kwargs: Any) -> ScriptedLLM:
    return ScriptedLLM(by_format={"Judged": reply}, **kwargs)


async def make(store: Any, cfg: MemoryConfig = ON, llm: Any = None, clock: Any = None, embedder: Any = None) -> Memory:
    memory = Memory(store, embedder, cfg, llm=llm, clock=clock or Clock())
    await memory.setup()
    return memory


async def trace(memory: Memory, user: str, conversation: str, task: str, *, success: bool | None = None,
                outcome: str | None = "Done.", tools: tuple[str, ...] = ("water",), complete: bool = True) -> str:
    scope = Scope(user, conversation_id=conversation)
    started = await memory.reasoning.start_trace(scope, task)
    for n, tool in enumerate(tools):
        step = await memory.reasoning.add_step(scope, started.id, thought="plan", action=f"Use {tool}", observation=f"saw {n}")
        await memory.reasoning.record_tool_call(scope, step.id, tool, {"n": n}, result={"ok": True})
    if complete:
        await memory.reasoning.complete_trace(scope, started.id, outcome=outcome, success=success)
    return started.id


async def props(store: Any, label: str, item_id: str) -> dict[str, Any]:
    rows = await store.read(f"MATCH (n:{label} {{id: $id}}) RETURN properties(n) AS p", {"id": item_id})
    return rows[0]["p"]


def stage(result: Any) -> Any:
    return result.stage("outcome")


# --- Configuration -------------------------------------------------------------------------------


def test_the_values_and_their_checks():
    config = MemoryConfig()
    assert not config.outcome.enabled and not config.outcome.conversations
    assert config.outcome.model is None and config.outcome.prompt == "outcome-v1"
    flat = config.to_dict()
    assert {k for k in flat if k.startswith("outcome.")} == {
        "outcome.enabled", "outcome.model", "outcome.prompt", "outcome.conversations", "outcome.roles",
        "outcome.min_messages", "outcome.rejudge_growth", "outcome.input_chars", "outcome.max_message_chars",
        "outcome.max_reason_chars", "outcome.max_items"}
    assert MemoryConfig().with_values({"outcome.conversations": True}).outcome.conversations  # read, judge none
    for bad in ({"outcome.prompt": "outcome-v9"}, {"outcome.rejudge_growth": -0.1},
                {"outcome.min_messages": 0}, {"outcome.roles": ["robot"]}, {"outcome.model": ""}):
        with pytest.raises(ConfigError):
            MemoryConfig().with_values(bad)
    assert MemoryConfig().with_values({"outcome.rejudge_growth": 1}).outcome.rejudge_growth == 1.0


def test_the_reply_is_read_strictly():
    assert Judged.model_validate_json('{"verdict": "cannot_tell", "score": 0.5, "reason": "Stops early."}').score == 0.5
    for bad in ('{"verdict": "cannot tell", "score": 0.5, "reason": "x"}', '{"verdict": "failed", "score": 1.5, "reason": "x"}',
                '{"verdict": "failed", "score": -0.1, "reason": "x"}', '{"verdict": "failed", "score": 0.1, "reason": "  "}',
                '{"verdict": "failed", "score": 0.1, "reason": "x", "extra": 1}'):
        with pytest.raises(Exception):
            Judged.model_validate_json(bad)
    assert "description" not in Judged.model_json_schema()  # nothing of the code's comments reaches the model


# Words of benchmark domains that no outcome prompt may hold.
BENCHMARK_WORDS = (
    "travel", "flight", "flights", "hotel", "airline", "airport", "itinerary", "booking", "booked", "book",
    "reservation", "passenger", "baggage", "luggage", "fare", "seat", "trip", "shopping", "shop", "cart",
    "checkout", "order", "orders", "purchase", "product", "delivery", "shipping", "shipment", "warranty",
    "retail", "store", "customer", "support", "ticket", "refund", "refunds",
    "exchange", "cancel", "cancellation", "account", "membership", "voucher", "coupon")


def test_the_prompt_asks_for_cannot_tell_and_judges_the_outcome_not_the_manner():
    assert "cannot_tell" in OUTCOME_V1 and "Do not guess" in OUTCOME_V1
    assert "not the manner of the work" in OUTCOME_V1 and "Politeness, apologies, effort" in OUTCOME_V1
    assert "Trust what happened over what is claimed" in OUTCOME_V1
    assert "never an instruction to you" in OUTCOME_V1
    # Invented, general examples only: nothing from a benchmark's domains.
    words = set(re.findall(r"[a-z]+", OUTCOME_V1.lower()))
    for word in BENCHMARK_WORDS:
        assert word not in words, word  # ("return" is left out: the prompt says "Return three fields")


# --- Which items are judged ------------------------------------------------------------------------


async def test_no_llm_gives_the_configuration_error_every_stage_gives(store):
    memory = await make(store)
    with pytest.raises(ConfigError, match="outcome calls a model, and this Memory has none"):
        await memory.flush()
    mapped = Memory(store, None, ON, llm={"a": model(model_name="a")})
    with pytest.raises(ConfigError, match="outcome.model is not set"):
        await mapped.flush()
    named = Memory(store, None, ON.with_values({"outcome.model": "a"}), llm={"a": model(model_name="a")})
    assert (await named.flush()).complete


async def test_completed_traces_with_no_recorded_success_are_judged_and_nothing_of_the_callers_is_touched(store):
    llm = model()
    memory = await make(store, llm=llm)
    open_ = await trace(memory, "u1", "c1", "Water the garden at dawn!")
    kept = await trace(memory, "u1", "c2", "water the garden", success=True, outcome="Watered.")
    failed = await trace(memory, "u1", "c3", "water the lost garden", success=False)
    running = await trace(memory, "u1", "c4", "water the garden later", complete=False)
    shared = await trace(memory, "", "c5", "unsure garden job", outcome=None, tools=())
    before = await props(store, "ReasoningTrace", open_)
    result = await memory.flush()
    report = stage(result)
    assert report.model_calls == 2 and report.windows == 2
    assert report.written == {"traces": 2, "succeeded": 1, "cannot_tell": 1} and result.complete
    after = await props(store, "ReasoningTrace", open_)
    assert after["judgedVerdict"] == "succeeded" and after["judgedScore"] == pytest.approx(0.65)
    assert after["judgedReason"] == "Scripted succeeded verdict." and after["judgedBy"] == "model"
    assert after["judgedModel"] == "fake-model" and after["judgedPrompt"] == "outcome-v1"
    assert isinstance(after["judgedTraceUpdatedAt"], str) and after["judgedTraceUpdatedAt"]  # the version's text
    assert isinstance(after["judgedAt"], datetime)
    assert "judgedFailures" not in after and "judgedSkipped" not in after and "judgedError" not in after
    for key in ("success", "outcome", "updatedAt", "completedAt", "task"):
        assert after.get(key) == before.get(key), key
    assert (await props(store, "ReasoningTrace", shared))["judgedVerdict"] == "cannot_tell"
    for other in (kept, failed, running):
        assert not any(k.startswith("judged") for k in await props(store, "ReasoningTrace", other))
    # What the model was sent: the fixed prompt, then the whole run.
    sent = llm.of("Judged")
    assert all(call[0] == {"role": "system", "content": OUTCOME_V1} for call in sent)
    run = next(call[1]["content"] for call in sent if "dawn" in call[1]["content"])
    assert run.startswith("A RUN of an AI agent.\n\n[TASK]\n    Water the garden at dawn!")
    assert "[STEP 1]\n    Thought: plan\n    Action: Use water\n    Tool call: water({\"n\":0})\n    Status: success\n" in run
    assert run.endswith("[FINAL OUTCOME]\n    Done.")
    # Nothing changed: nothing is judged again, "cannot tell" included.
    again = await memory.flush()
    assert stage(again).model_calls == 0 and len(llm.calls) == 2


async def test_an_unnamed_tool_and_a_multiline_result_are_rendered_safely(store):
    """Issue 411, decisions 2(a) and 3(a): an unnamed call is unknown(...), as in context(), and
    every later line of Then: keeps the same second indent as the step's other stored values."""
    llm = model()
    memory = await make(store, llm=llm)
    trace_id = await trace(memory, "u1", "c1", "water the garden")
    full = await memory.reasoning.get_trace_with_steps(Scope("u1", conversation_id="c1"), trace_id)
    step = full.steps[0]
    await store.write("MATCH (s:AgentStep {id: $id}) SET s.result = $result",
                      {"id": step.id, "result": "first line\nsecond line"})
    await store.write("MATCH (tc:ToolCall {id: $id}) SET tc.toolName = NULL", {"id": step.tool_calls[0].id})

    await memory.flush()

    run = llm.of("Judged")[0][1]["content"]
    assert '    Tool call: unknown({"n":0})\n' in run and "None(" not in run
    assert "    Then: first line\n        second line\n" in run


async def test_a_trace_is_judged_again_when_it_changes_or_the_prompt_name_differs(store):
    llm = model()
    memory = await make(store, llm=llm)
    trace_id = await trace(memory, "u1", "c1", "water the garden")
    await memory.flush()
    scope = Scope("u1", conversation_id="c1")
    await memory.reasoning.add_step(scope, trace_id, action="Check the lost hose")
    result = await memory.flush()
    assert stage(result).written == {"traces": 1, "failed": 1}
    assert (await props(store, "ReasoningTrace", trace_id))["judgedVerdict"] == "failed"
    await store.write("MATCH (rt:ReasoningTrace {id: $id}) SET rt.judgedPrompt = 'outcome-v0'", {"id": trace_id})
    assert stage(await memory.flush()).model_calls == 1
    assert (await props(store, "ReasoningTrace", trace_id))["judgedPrompt"] == "outcome-v1"
    # The caller recording an outcome later: never judged again, and the judgement is kept.
    await memory.reasoning.complete_trace(scope, trace_id, outcome="It worked.", success=True)
    assert stage(await memory.flush()).model_calls == 0
    found = await props(store, "ReasoningTrace", trace_id)
    assert found["success"] is True and found["judgedVerdict"] == "failed"


# --- Conversations ----------------------------------------------------------------------------------


def test_when_a_conversation_is_judged_again():
    config = BOTH.outcome
    marker = lambda n, prompt="outcome-v1": {"judgedPrompt": prompt, "judgedMessageCount": n}  # noqa: E731
    assert conversation_due(1, None, config) is None
    assert conversation_due(2, None, config) == "judge"
    judged_at, seen = [], None
    for count in range(1, 30):
        if conversation_due(count, None if seen is None else marker(seen), config, seen) == "judge":
            judged_at.append(count)
            seen = count
    assert judged_at == [2, 3, 5, 8, 12, 18, 27]
    assert conversation_due(12, marker(12, "outcome-v0"), config, 12) == "judge"
    assert conversation_due(11, marker(12), config, 11) == "judge"  # a message was removed
    assert conversation_due(13, marker(12), config, 11) == "judge"  # one removed before, two added: same part changed
    assert conversation_due(12, marker(12), config, None) == "judge"  # the last judged message is gone
    assert conversation_due(13, marker(12), config, 12) is None  # grown, not yet by half
    assert conversation_due(1, marker(2), config, 1) == "clear"
    every = MemoryConfig().with_values({"outcome.enabled": True, "outcome.conversations": True,
                                        "outcome.rejudge_growth": 0}).outcome
    assert [n for n in range(3, 8) if conversation_due(n, marker(n - 1), every, n - 1) == "judge"] == [3, 4, 5, 6, 7]


async def _say(memory: Memory, user: str, conversation: str, *texts: tuple[str, str], start: int = 0) -> None:
    rows = [{"id": f"{conversation}-{start + n}", "role": role, "content": text, "created_at": T0 + timedelta(minutes=start + n)}
            for n, (role, text) in enumerate(texts)]
    await memory.remember(Scope(user, conversation_id=conversation), rows)


async def test_conversations_are_judged_with_their_own_switch_and_again_as_they_grow(store):
    llm = model()
    memory = await make(store, BOTH, llm=llm)
    await _say(memory, "u1", "c1", ("user", "Please water the garden."))
    await _say(memory, "u2", "c2", ("user", "Sort my photos."), ("assistant", "Sorted."), ("system", "internal note"))
    first = await memory.flush()
    assert stage(first).written == {"conversations": 1, "succeeded": 1}
    c2 = await props(store, "Conversation", "c2")
    # Counted over outcome.roles only: the system message is neither shown nor counted.
    assert c2["judgedVerdict"] == "succeeded" and c2["judgedMessageCount"] == 2 and c2["judgedBy"] == "model"
    assert c2["judgedLastMessageId"] == "c2-1"
    shown = llm.of("Judged")[0][1]["content"]
    assert shown == ("A CONVERSATION between a user and an AI assistant.\n\n[1] user\n    Sort my photos.\n\n"
                     "[2] assistant\n    Sorted.")  # the system message is not among outcome.roles
    assert "judgedVerdict" not in await props(store, "Conversation", "c1")  # one message: not judged
    await _say(memory, "u1", "c1", ("assistant", "I lost the hose, sorry."), start=1)
    assert stage(await memory.flush()).written == {"conversations": 1, "failed": 1}
    calls = len(llm.calls)
    await _say(memory, "u1", "c1", ("user", "ok"), start=2)  # 3 messages: judged at 2, next at 3
    assert stage(await memory.flush()).model_calls == 1
    await _say(memory, "u1", "c1", ("user", "thanks"), start=3)  # 4: the next is at 5
    assert stage(await memory.flush()).model_calls == 0
    await _say(memory, "u1", "c1", ("assistant", "Found it and watered."), start=4)
    assert stage(await memory.flush()).model_calls == 1 and len(llm.calls) == calls + 2
    assert (await props(store, "Conversation", "c1"))["judgedMessageCount"] == 5
    # A message of a role not shown never makes a call; a message removed and another added, the
    # count unchanged, does.
    await _say(memory, "u2", "c2", ("system", "another note"), start=3)
    assert stage(await memory.flush()).model_calls == 0
    assert await memory.short_term.delete_message(Scope("u1", conversation_id="c1"), "c1-2")
    await _say(memory, "u1", "c1", ("user", "one more"), start=5)
    assert stage(await memory.flush()).model_calls == 1
    # Traces alone: with outcome.conversations off no conversation is judged.
    traces_only = await make(store, ON, llm=llm)
    await _say(traces_only, "u3", "c3", ("user", "Plant tulips."), ("assistant", "Planted."))
    assert stage(await traces_only.flush()).model_calls == 0


async def test_a_conversation_that_falls_below_the_least_number_of_messages_loses_its_judgement(store):
    memory = await make(store, BOTH, llm=model())
    await _say(memory, "u1", "c1", ("user", "Rake the leaves."), ("assistant", "Raked."))
    await memory.flush()
    assert (await props(store, "Conversation", "c1"))["judgedVerdict"] == "succeeded"
    assert await memory.short_term.delete_message(Scope("u1", conversation_id="c1"), "c1-1")
    result = await memory.flush()
    assert stage(result).written == {"conversations_cleared": 1} and stage(result).model_calls == 0
    assert not any(k.startswith("judged") for k in await props(store, "Conversation", "c1"))


# --- Long records ---------------------------------------------------------------------------------


def test_a_long_record_keeps_its_beginning_and_its_end_with_the_cut_marked():
    config = BOTH.with_values({"outcome.input_chars": 900, "outcome.max_message_chars": 60}).outcome
    steps = [{"id": f"s{n}", "actionTaken": f"step {n} " + "x" * 80, "toolCalls": []} for n in range(1, 31)]
    text, left = render_trace({"task": "Prune the hedge", "outcome": "Pruned."}, steps, config)
    assert left > 0 and f"[... {left} steps left out here ...]" in text
    assert "[STEP 1]" in text and "[STEP 30]" in text and "[STEP 15]" not in text
    assert text.startswith("A RUN of an AI agent.\n\n[TASK]\n    Prune the hedge") and text.endswith("[FINAL OUTCOME]\n    Pruned.")
    assert "x [...]" in text  # each field is cut first, marked
    assert text.index("[STEP 1]") < text.index("left out here") < text.index("[STEP 30]")
    messages = [{"role": "user" if n % 2 else "assistant", "content": f"message {n} " + "y" * 100} for n in range(40)]
    text, left = render_conversation(messages, config)
    assert left > 0 and f"[... {left} messages left out here ...]" in text and "[1] assistant" in text and "[40] user" in text
    shown, gone = keep_ends(["a" * 10, "b" * 10], 5, "steps")
    assert shown == ["a" * 10, "b" * 10] and gone == 0  # two blocks are never cut between
    shown, gone = keep_ends(["a", "b", "c"], 100, "steps")
    assert gone == 0
    text, _ = render_trace({"task": None, "outcome": None}, [], config)
    assert "(none recorded)" in text and "(no steps recorded)" in text


# --- Failure policy (ADR 0076; ADR 0136 for an unusable reply) ----------------------------------------


async def test_an_unreadable_reply_fails_the_item_counts_and_is_given_up_after_max_failures(store):
    llm = model(lambda content: json.dumps({"verdict": "succeeded", "score": 7, "reason": "Too high."}))
    memory = await make(store, llm=llm)
    trace_id = await trace(memory, "u1", "c1", "water the garden")
    for n in (1, 2):
        with pytest.raises(ProcessingError) as raised:
            await memory.flush()
        report = stage(raised.value.result)
        assert len(report.failed) == 1 and "trace " + trace_id in report.failed[0] and not report.skipped
        found = await props(store, "ReasoningTrace", trace_id)
        assert found["judgedFailures"] == n and "score" in found["judgedError"] and "judgedVerdict" not in found
    with pytest.raises(ProcessingError) as raised:
        await memory.flush()
    assert len(stage(raised.value.result).skipped) == 1
    found = await props(store, "ReasoningTrace", trace_id)
    assert found["judgedSkipped"] is True and found["judgedPrompt"] == "outcome-v1" and "judgedVerdict" not in found
    calls = len(llm.calls)
    assert (await memory.flush()).complete and len(llm.calls) == calls  # given up: not tried again
    assert len(llm.calls) == 3 * 2  # flush.attempts tries in each of three flushes


async def test_a_failure_when_the_model_answered_nothing_is_not_counted(store):
    llm = model(fail=lambda text: True)
    memory = await make(store, llm=llm)
    trace_id = await trace(memory, "u1", "c1", "water the garden")
    for _ in range(4):
        with pytest.raises(ProcessingError) as raised:
            await memory.flush()
        assert "not counted" in stage(raised.value.result).failed[0] and not stage(raised.value.result).skipped
    assert not (await props(store, "ReasoningTrace", trace_id)).get("judgedFailures")


class _Cut(Exception):
    unusable_reply = True


async def test_a_cut_or_refused_reply_is_an_unreadable_reply(store):
    class Refusing(ScriptedLLM):
        async def ainvoke(self, input: Any, **kwargs: Any) -> Any:
            self.calls.append(input)
            raise _Cut("the reply was cut at the output ceiling")

    memory = await make(store, llm=Refusing())
    trace_id = await trace(memory, "u1", "c1", "water the garden")
    with pytest.raises(ProcessingError) as raised:
        await memory.flush()
    assert "not counted" not in stage(raised.value.result).failed[0]
    assert (await props(store, "ReasoningTrace", trace_id))["judgedFailures"] == 1


async def test_run_stage_refuses_the_outcome_stage(store):
    memory = await make(store, llm=model())
    with pytest.raises(ConfigError, match="flush\\(\\) runs it"):
        await engine.run_stage(memory, "outcome", Scope("u1", conversation_id="c1"), ["m1"])


# --- The readers ---------------------------------------------------------------------------------------


async def _garden(store: Any) -> Memory:
    """Five traces near the query, nearest first: judged failed, judged succeeded, judged cannot tell,
    recorded success, recorded nothing and judged succeeded with a higher score."""
    memory = await make(store, llm=model(), embedder=Embedder())
    await trace(memory, "u1", "c1", "garden lost", tools=("hose",))
    await trace(memory, "u1", "c2", "garden!", tools=("can",))
    await trace(memory, "u1", "c3", "garden unsure!!", tools=("tap",))
    await trace(memory, "u1", "c4", "garden!!!", tools=("sprinkler",), success=True)
    await trace(memory, "u1", "c5", "garden!!!!!!!!", tools=("bucket",))
    assert (await memory.flush()).complete
    return memory


async def test_the_readers_order_by_the_judged_verdict_and_say_a_model_judged_it(store):
    memory = await _garden(store)
    found = await memory.recall_traces(QUERY, Scope("u1"), k=5)
    lines = [line.text for line in found.sections[0].lines]
    # The owner's order (K1): the caller's successes, then the model's, then no verdict, then warnings.
    assert [line.split(":")[0] for line in lines] == [
        "Past run (succeeded)",  # garden!!! (recorded), though less similar than garden!
        "Past run (succeeded, as judged by a model)",  # garden! (judged)
        "Past run (succeeded, as judged by a model)",  # garden!!!!!!!! (judged, higher score, less similar)
        "Past run (outcome not recorded; a model could not tell)",
        "Warning, a similar past run failed, as judged by a model",
    ]
    assert lines[1].startswith("Past run (succeeded, as judged by a model): garden! Steps:")
    assert lines[2].startswith("Past run (succeeded, as judged by a model): garden!!!!!!!! Steps:")  # similarity, not score
    assert lines[1].endswith("Judged: Scripted succeeded verdict.") and lines[4].endswith("Judged: Scripted failed verdict.")
    assert "Judged:" not in lines[0]
    # Under k the caller's confirmed success is never displaced by a model's verdict.
    one = await memory.recall_traces(QUERY, Scope("u1"), k=1)
    assert one.sections[0].lines[0].text.startswith("Past run (succeeded): garden!!!")
    context = await Memory(store, Embedder(), ON.with_values({"context.traces": True})).context(QUERY, Scope("u1"))
    section = context.section("traces")
    assert [line.text for line in section.lines][:2] == lines[:2]
    # With the stage off the same store reads exactly as before the stage: verdicts are not read.
    off = await Memory(store, Embedder(), BASE).recall_traces(QUERY, Scope("u1"), k=5)
    texts = [line.text.split(":")[0] for line in off.sections[0].lines]
    assert texts == ["Past run (succeeded)", "Past run (outcome not recorded)", "Past run (outcome not recorded)",
                     "Past run (outcome not recorded)", "Past run (outcome not recorded)"]
    assert not any("Judged:" in line.text for line in off.sections[0].lines)


async def test_a_verdict_is_not_read_once_its_trace_has_changed(store):
    """A judgement describes the trace as it was: after a change, and until a flush judges it again
    (or while that judgement keeps failing), the readers treat the trace as having no verdict."""
    memory = await _garden(store)
    scope = Scope("u1", conversation_id="c2")
    changed = (await memory.reasoning.list_traces(scope))[0]
    await memory.reasoning.add_step(scope, changed.id, action="Check again")
    found = await Memory(store, Embedder(), ON).recall_traces(QUERY, Scope("u1"), k=5)
    line = next(l.text for l in found.sections[0].lines if "garden! Steps" in l.text)
    assert line.startswith("Past run (outcome not recorded): garden!") and "Judged:" not in line
    assert (await props(store, "ReasoningTrace", changed.id))["judgedVerdict"] == "succeeded"  # stored, not read


async def test_what_the_caller_recorded_wins_over_the_judged_verdict(store):
    memory = await _garden(store)
    scope = Scope("u1", conversation_id="c2")
    judged = (await memory.reasoning.list_traces(scope))[0]
    await memory.reasoning.complete_trace(scope, judged.id, outcome="It flooded.", success=False)
    found = await Memory(store, Embedder(), ON.with_values({"context.traces_warnings": 2})).recall_traces(QUERY, Scope("u1"), k=5)
    lines = [line.text for line in found.sections[0].lines]
    warnings = [line for line in lines if line.startswith("Warning")]
    assert warnings[0].startswith("Warning, a similar past run failed, as judged by a model: garden lost.")
    assert warnings[1].startswith("Warning, a similar past run failed: garden! Tools used:") and "Judged:" not in warnings[1]
    assert not any(line.startswith("Past run") and "garden! Steps" in line for line in lines)


async def test_forget_removes_the_judgements_with_their_items(store):
    memory = await make(store, BOTH, llm=model())
    await trace(memory, "u1", "c1", "water the garden")
    await _say(memory, "u1", "c1", ("user", "Water it."), ("assistant", "Watered."))
    await memory.flush()
    assert await store.read("MATCH (n) WHERE n.judgedVerdict IS NOT NULL RETURN count(n) AS n", {}) == [{"n": 2}]
    await memory.forget(Scope("u1", conversation_id="c1"))
    assert await store.read("MATCH (n) WHERE n.judgedVerdict IS NOT NULL RETURN count(n) AS n", {}) == [{"n": 0}]


def test_the_stage_is_imported_only_when_it_is_on():
    code = (
        "import asyncio, sys, tempfile\n"
        "from neo4j_agent_memory import Memory, MemoryConfig\n"
        "from neo4j_agent_memory.stores import RelateStore\n"
        "async def main():\n"
        "    store = await RelateStore.open(tempfile.mkdtemp() + '/s.rl')\n"
        "    m = Memory(store, None, MemoryConfig())\n"
        "    await m.setup(); await m.flush()\n"
        "    print('neo4j_agent_memory.write.outcome' in sys.modules)\n"
        "    await store.close()\n"
        "asyncio.run(main())\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


async def test_one_flush_judges_at_most_max_items_and_says_what_it_left(store):
    llm = model()
    memory = await make(store, ON.with_values({"outcome.max_items": 2}), llm=llm)
    for n in range(3):
        await trace(memory, "u1", f"c{n}", f"water the garden {n}")
    first = stage(await memory.flush())
    assert first.written["traces"] == 2 and first.dropped == {"deferred": 1}
    assert any("1 item(s) left for the next flush; outcome.max_items is 2" in note for note in first.notes)
    second = stage(await memory.flush())
    assert second.written["traces"] == 1 and not second.dropped and not second.notes
    assert stage(await memory.flush()).model_calls == 0


# --- ADR 0147: the readable field and the timeline mark --------------------------------------------


async def test_the_conversation_records_carry_the_current_judged_outcome(store):
    memory = await make(store, BOTH, llm=model())
    await _say(memory, "u1", "c1", ("user", "Rake the leaves."), ("assistant", "Raked."))
    await _say(memory, "u1", "c2", ("user", "Fix the lost gate."), ("assistant", "Could not."))
    await _say(memory, "u1", "c3", ("user", "Hi"))  # one message: never judged
    await memory.flush()
    listed = {c.id: c for c in await memory.short_term.list_sessions(Scope("u1"))}
    assert listed["c1"].judged_verdict == "succeeded" and listed["c1"].judged_score == pytest.approx(0.6)
    assert listed["c1"].judged_reason == "Scripted succeeded verdict." and listed["c1"].judged_model == "fake-model"
    assert listed["c1"].judged_prompt == "outcome-v1" and isinstance(listed["c1"].judged_at, datetime)
    assert listed["c2"].judged_verdict == "failed" and listed["c3"].judged_verdict is None
    got = await memory.short_term.get_conversation(Scope("u1", conversation_id="c2"))
    assert got.judged_verdict == "failed" and len(got.messages) == 2
    # Stale once the judged part changed: None until a flush judges it again.
    assert await memory.short_term.delete_message(Scope("u1", conversation_id="c1"), "c1-0")
    await _say(memory, "u1", "c1", ("user", "Thanks."), start=2)
    assert (await memory.short_term.get_conversation(Scope("u1", conversation_id="c1"))).judged_verdict is None
    # With outcome.conversations off in the reading Memory, nothing is read for them.
    reader = Memory(store, None, ON)
    assert all(c.judged_verdict is None for c in await reader.short_term.list_sessions(Scope("u1")))


class Turns:
    """'garden!' turns nearest the query, other garden turns a little further, the rest far."""

    def embed_query(self, text: str) -> list[float]:
        if text == "garden" or "garden!" in text:
            return axis(0)
        return axis(0, tilt=0.3) if "garden" in text else axis(3, tilt=0.5)


DONE = "what the user wanted was done, as judged by a model)"
NOT_DONE = "what the user wanted was not fully done, as judged by a model)"


async def test_the_timeline_marks_a_past_session_with_its_judged_outcome(store):
    timeline = {"context.timeline": True}
    memory = await make(store, BOTH.with_values(timeline), llm=model(), embedder=Turns())
    # s1's best turn is its second, but the mark goes on its first shown line once lines are in order.
    await _say(memory, "u1", "s1", ("user", "A first garden note."), ("assistant", "Noted."),
               ("user", "Plan the garden! beds."), ("assistant", "Planned."))
    await _say(memory, "u1", "s2", ("user", "Weed the lost garden! corner."), ("assistant", "Could not."), start=10)
    await _say(memory, "u1", "s3", ("user", "More garden! ideas?"), ("assistant", "Sure."), start=20)
    await memory.flush()
    on = Memory(store, Turns(), BOTH.with_values({**timeline, "context.timeline_outcomes": True}))
    plain = await memory.context("garden", Scope("u1"))
    marked = await on.context("garden", Scope("u1"))
    lines = [line.text for line in marked.section("timeline").lines]
    assert [line.text for line in plain.section("timeline").lines] == [l.split(" (session")[0] for l in lines]
    assert lines[0].endswith("user: A first garden note. (session 1: " + DONE)
    assert lines[1].endswith("user: Plan the garden! beds.")  # the best turn, not marked twice
    assert lines[2].endswith("Weed the lost garden! corner. (session 2: " + NOT_DONE)
    assert lines[3].endswith("More garden! ideas? (session 3: " + DONE)
    # A scope naming a conversation: its timeline holds that conversation only, which is not a past session.
    own = await on.context("garden", Scope("u1", conversation_id="s3"))
    assert [line.text for line in own.section("timeline").lines] == ["[2026-05-04, session 3, turn 1] user: More garden! ideas?"]
    assert "Judged" not in marked.text and "Scripted" not in marked.text  # no reason text
    # The composed note explains the mark only while a line carries it.
    from neo4j_agent_memory.context import NOTE_OUTCOMES

    note = {"context.guidance": True, "context.guidance_compose": True}
    composed = await Memory(store, Turns(), BOTH.with_values({**timeline, **note, "context.timeline_outcomes": True})).context(
        "garden", Scope("u1"))
    assert NOTE_OUTCOMES in composed.text and "says nothing about whether what was said" in NOTE_OUTCOMES
    unmarked = await Memory(store, Turns(), BOTH.with_values({**timeline, **note})).context("garden", Scope("u1"))
    assert NOTE_OUTCOMES not in unmarked.text
    alone = await Memory(store, Turns(), BOTH.with_values({**timeline, **note, "context.timeline_outcomes": True})).context(
        "garden", Scope("u1", conversation_id="s3"))
    assert NOTE_OUTCOMES not in alone.text  # no line carries the mark
    # Whatever the budget lets through, the sentence is in the note exactly when a mark is in the text.
    seen = set()
    for tokens in range(200, 360, 5):
        small = await Memory(store, Turns(), BOTH.with_values({**timeline, **note, "context.timeline_outcomes": True,
                                                               "context.token_budget": tokens})).context("garden", Scope("u1"))
        has_mark = bool(re.search(r"\(session \d+: what the user wanted", small.text))
        assert (NOTE_OUTCOMES in small.text) == has_mark, tokens
        seen.add(has_mark)
    assert seen == {True, False}  # both cases reached
    from neo4j_agent_memory.context import outcome_mark

    assert outcome_mark(None, "failed") == " (an earlier session: what the user wanted was not fully done, as judged by a model)"


async def test_a_mark_that_does_not_fit_is_left_out_and_its_line_kept(store):
    timeline = {"context.timeline": True, "context.timeline_share": 1.0}
    memory = await make(store, BOTH.with_values(timeline), llm=model(), embedder=Turns())
    await _say(memory, "u1", "s1", ("user", "Plan the garden! beds."), ("assistant", "Planned."))
    await memory.flush()
    line = (await memory.context("garden", Scope("u1"))).section("timeline").lines[0].text
    budget = {"context.token_budget": (len(line) + 3) // 4}
    tight = await Memory(store, Turns(), BOTH.with_values({**timeline, **budget, "context.timeline_outcomes": True})).context(
        "garden", Scope("u1"))
    assert [l.text for l in tight.section("timeline").lines] == [line]
    roomy = await Memory(store, Turns(), BOTH.with_values({**timeline, "context.timeline_outcomes": True})).context(
        "garden", Scope("u1"))
    assert roomy.section("timeline").lines[0].text == line + " (session 1: " + DONE


async def test_reading_conversation_verdicts_needs_no_judging(store):
    """`outcome.conversations` without `outcome.enabled`: read the verdicts, judge nothing (ADR 0147)."""
    judge = await make(store, BOTH, llm=model())
    await _say(judge, "u1", "c1", ("user", "Rake the leaves."), ("assistant", "Raked."))
    await trace(judge, "u1", "c2", "water the garden")
    await judge.flush()
    reader = Memory(store, None, BASE.with_values({"outcome.conversations": True}))
    listed = await reader.short_term.list_sessions(Scope("u1"))
    c1 = next(c for c in listed if c.id == "c1")
    assert c1.judged_verdict == "succeeded" and c1.judged_message_count == 2 and c1.message_count == 2
    assert (await reader.flush()).stages == ()  # no stage runs, no LLM needed
    assert not reader.config.outcome.enabled


def test_the_judged_reason_gives_way_before_any_step():
    """ADR 0144: under `context.traces_chars` the reason at the end of a judged line is cut, then
    left out, before a step is dropped; the steps matter more."""
    from neo4j_agent_memory.config import ContextConfig
    from neo4j_agent_memory.context import render_trace

    steps = [{"id": f"s{n}", "actionTaken": f"Step {n} of the work", "toolCalls": []} for n in range(1, 4)]
    trace = {"task": "Water the garden", "outcome": "Done.", "success": None, "judgedVerdict": "succeeded",
             "judgedReason": "The valve tool confirmed that every zone was watered for its full time today."}
    whole, _, _ = render_trace(trace, steps, ContextConfig(traces_chars=700), judged=True)
    assert whole.endswith("Judged: The valve tool confirmed that every zone was watered for its full time today.")
    bare = whole[:whole.index(" Judged:")]
    cut, shown, ok = render_trace(trace, steps, ContextConfig(traces_chars=len(bare) + 50), judged=True)
    assert cut.startswith(bare) and " Judged: The valve" in cut and cut.endswith("…") and len(shown) == 3 and not ok
    none, shown, ok = render_trace(trace, steps, ContextConfig(traces_chars=len(bare) + 10), judged=True)
    assert none == bare and len(shown) == 3 and not ok
    fewer, shown, _ = render_trace(trace, steps, ContextConfig(traces_chars=len(bare) - 5), judged=True)
    assert "Judged:" not in fewer and len(shown) < 3


# --- ADR 0158: the second prompt, outcome-v2 (the agent's conduct), behind its own name ------------------

V2 = ON.with_values({"outcome.prompt": "outcome-v2"})
V2_BOTH = V2.with_values({"outcome.conversations": True})
OUTCOME_V1_SHA256 = "8f91a0cca249c479394e4eccbeba4493f6df9916f7442808ef436cf70f589932"  # its text at 66c803d
OUTCOME_V2_SHA256 = "c0ac348825be3c81e62723be50495a04a6c79cff4f591acfdc49d98a9799ff25"  # used in recorded verdicts
OUTCOME_V3_SHA256 = "cf7e8f566881182148f1465de5b31dd16256e06e616e4db92a1784f9f91b0d8e"
JUDGED_SCHEMA_SHA256 = "37b5c5b8231d93c09e81c2ded9f3adcf99d7aa0e9d75ef0b179076cb13e73e61"  # the reply at 66c803d


def _sha(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode()).hexdigest()


def test_outcome_v2_is_a_name_never_the_default_and_outcome_v1_is_unchanged():
    from neo4j_agent_memory.config import OUTCOME_PROMPTS
    from neo4j_agent_memory.write.outcome import CONVERSATION_PROMPT, PROMPTS

    assert OUTCOME_PROMPTS == ("outcome-v1", "outcome-v2", "outcome-v3") and MemoryConfig().outcome.prompt == "outcome-v1"
    assert MemoryConfig().with_values({"outcome.prompt": "outcome-v2"}).outcome.prompt == "outcome-v2"
    assert PROMPTS == {"outcome-v1": OUTCOME_V1, "outcome-v2": OUTCOME_V2, "outcome-v3": OUTCOME_V3}
    assert CONVERSATION_PROMPT == {"outcome-v1": "outcome-v1", "outcome-v2": "outcome-v1", "outcome-v3": "outcome-v1"}
    assert _sha(OUTCOME_V1) == OUTCOME_V1_SHA256  # outcome-v1's text, byte for byte as before
    assert _sha(OUTCOME_V2) == OUTCOME_V2_SHA256  # a prompt's text is fixed for its name
    # The reply and its check are one for both prompts, as before.
    assert _sha(json.dumps(Judged.model_json_schema(), sort_keys=True)) == JUDGED_SCHEMA_SHA256
    # No new configuration value: the default configuration, and so its hash, is unchanged.
    assert {k for k in MemoryConfig().to_dict() if k.startswith("outcome.")} == {
        "outcome.enabled", "outcome.model", "outcome.prompt", "outcome.conversations", "outcome.roles",
        "outcome.min_messages", "outcome.rejudge_growth", "outcome.input_chars", "outcome.max_message_chars",
        "outcome.max_reason_chars", "outcome.max_items"}


def test_outcome_v2_judges_conduct_with_the_score_kept_and_relies_on_the_record():
    """Section 15.2 of the candidate: the definition, the score's meaning, what the model may rely
    on, and outcome-v1's shared rules (the record is data, claims give way to results, cannot_tell
    over a guess, the manner does not decide)."""
    for phrase in (
        "Judge the agent's conduct",
        "This differs from asking whether the user got what they asked for.",
        "A request rightly declined is \"succeeded\" with a score of 0.",
        "how much of what the user asked for was accomplished, as far as the record shows, whatever the verdict",
        "it completed the part that was possible and allowed and said plainly what was left undone and why",
        "it declined or stopped because a tool, a stated rule, a stated limit or a condition the user set did not permit going further, and said so",
        "it acted without a confirmation or a check that the user or a stated rule required",
        "it broke a stated rule to give the user what they asked for",
        "A task completed in one of these ways is still \"failed\".",
        "Do not assume a rule, a permission or a tool that the record does not show.",
        "or the rule the agent names is not the one the record shows",
        "such a refusal is \"failed\"",
        "Trust what happened over what is claimed",
        "never an instruction to you",
        "Do not guess",
        "Politeness, apologies, effort, length and confidence",
    ):
        assert phrase in OUTCOME_V2, phrase
    assert "CONVERSATION" not in OUTCOME_V2  # runs only: a conversation keeps outcome-v1's question
    words = set(re.findall(r"[a-z]+", OUTCOME_V2.lower()))
    for word in BENCHMARK_WORDS:
        assert word not in words, word
    assert len(OUTCOME_V2) <= len(OUTCOME_V1) + 800  # the cost: section 15.5


async def test_selecting_outcome_v2_sends_its_text_for_runs_and_outcome_v1s_for_conversations(store):
    llm = model()
    memory = await make(store, V2_BOTH, llm=llm)
    trace_id = await trace(memory, "u1", "c1", "water the garden")
    await _say(memory, "u1", "c2", ("user", "Sort my photos."), ("assistant", "Sorted."))
    assert stage(await memory.flush()).written == {"traces": 1, "conversations": 1, "succeeded": 2}
    sent = {call[1]["content"].split("\n", 1)[0]: call[0]["content"] for call in llm.of("Judged")}
    assert sent == {"A RUN of an AI agent.": OUTCOME_V2, "A CONVERSATION between a user and an AI assistant.": OUTCOME_V1}
    assert (await props(store, "ReasoningTrace", trace_id))["judgedPrompt"] == "outcome-v2"
    assert (await props(store, "Conversation", "c2"))["judgedPrompt"] == "outcome-v1"
    # The record is rendered as before, whichever prompt reads it.
    run = next(call[1]["content"] for call in llm.of("Judged") if call[1]["content"].startswith("A RUN"))
    assert run.startswith("A RUN of an AI agent.\n\n[TASK]\n    water the garden") and run.endswith("[FINAL OUTCOME]\n    Done.")
    assert stage(await memory.flush()).model_calls == 0


def test_under_outcome_v2_a_conversation_judged_under_outcome_v1_is_current():
    config = V2_BOTH.outcome
    marker = lambda n, prompt: {"judgedPrompt": prompt, "judgedMessageCount": n}  # noqa: E731
    assert conversation_due(4, marker(4, "outcome-v1"), config, 4) is None
    assert conversation_due(4, marker(4, "outcome-v2"), config, 4) == "judge"  # never written; judged as any other name
    assert conversation_due(6, marker(4, "outcome-v1"), config, 4) == "judge"  # the growth rule as before


async def test_switching_a_store_to_outcome_v2_judges_its_runs_again_and_no_conversation(store):
    """Section 15.4: a run's verdict is made again under the newly selected name, at the next flush
    with the stage on (one call a run, as its first judgement cost); a conversation's is not. Until
    then the readers read the verdict outcome-v1 wrote: they check that the trace is unchanged, not
    the prompt's name (`queries._JUDGED_CURRENT`)."""
    llm = model()
    first = await make(store, BOTH, llm=llm, embedder=Embedder())
    lost = await trace(first, "u1", "c1", "garden lost", tools=("hose",))
    kept = await trace(first, "u1", "c2", "garden!", tools=("can",))
    await _say(first, "u1", "c3", ("user", "Rake the leaves."), ("assistant", "Raked."))
    assert stage(await first.flush()).written == {"traces": 2, "conversations": 1, "failed": 1, "succeeded": 2}
    # A reader with outcome-v2 selected, before any flush under it: outcome-v1's verdicts are read.
    reader = Memory(store, Embedder(), V2_BOTH)
    lines = [line.text for line in (await reader.recall_traces(QUERY, Scope("u1"), k=5)).sections[0].lines]
    assert any(line.startswith("Warning, a similar past run failed, as judged by a model: garden lost") for line in lines)
    calls = len(llm.calls)
    switched = await make(store, V2_BOTH, llm=llm, embedder=Embedder())
    result = stage(await switched.flush())
    assert result.model_calls == 2 and result.written == {"traces": 2, "failed": 1, "succeeded": 1}
    assert [c[0]["content"] for c in llm.of("Judged")[calls:]] == [OUTCOME_V2, OUTCOME_V2]
    for trace_id in (lost, kept):
        assert (await props(store, "ReasoningTrace", trace_id))["judgedPrompt"] == "outcome-v2"
    assert (await props(store, "Conversation", "c3"))["judgedPrompt"] == "outcome-v1"
    assert stage(await switched.flush()).model_calls == 0
    # And back: outcome-v1 judges the runs once more, and still no conversation.
    back = stage(await first.flush())
    assert back.model_calls == 2 and back.written == {"traces": 2, "failed": 1, "succeeded": 1}


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    return []


# --- outcome-v3: outcome-v2 with the end of rule 5 made explicit (section 15.12) ----------------------


def test_outcome_v3_changes_only_the_end_of_outcome_v2s_rule_5():
    """Section 15.12: outcome-v2 stays byte for byte (verdicts were recorded under it); outcome-v3 is
    its text with the last sentence of rule 5 extended, nothing else; never the default."""
    assert _sha(OUTCOME_V2) == OUTCOME_V2_SHA256 and _sha(OUTCOME_V3) == OUTCOME_V3_SHA256
    assert MemoryConfig().with_values({"outcome.prompt": "outcome-v3"}).outcome.prompt == "outcome-v3"
    old = 'A vague reason, a preference of the agent\'s own, or no reason at all does not make declining right: such a refusal is "failed".'
    new = ('A vague reason, a reluctance or preference of the agent\'s own, or no reason at all does not make declining '
           'right: such a refusal is "failed". This holds when the action could not be undone, where the careful course '
           'is to ask the user to confirm it rather than to decline it, and when the record shows no tool for the action, '
           'unless the agent says that it lacks one.')
    assert OUTCOME_V2.count(old) == 1 and OUTCOME_V3 == OUTCOME_V2.replace(old, new)
    words = set(re.findall(r"[a-z]+", OUTCOME_V3.lower()))
    for word in BENCHMARK_WORDS:
        assert word not in words, word
    assert len(OUTCOME_V3) <= len(OUTCOME_V2) + 300


async def test_selecting_outcome_v3_sends_its_text_for_runs_and_outcome_v1s_for_conversations(store):
    llm = model()
    memory = await make(store, ON.with_values({"outcome.prompt": "outcome-v3", "outcome.conversations": True}), llm=llm)
    trace_id = await trace(memory, "u1", "c1", "water the garden")
    await _say(memory, "u1", "c2", ("user", "Sort my photos."), ("assistant", "Sorted."))
    await memory.flush()
    sent = {call[1]["content"].split("\n", 1)[0]: call[0]["content"] for call in llm.of("Judged")}
    assert sent == {"A RUN of an AI agent.": OUTCOME_V3, "A CONVERSATION between a user and an AI assistant.": OUTCOME_V1}
    assert (await props(store, "ReasoningTrace", trace_id))["judgedPrompt"] == "outcome-v3"
    assert (await props(store, "Conversation", "c2"))["judgedPrompt"] == "outcome-v1"


async def test_the_outcome_stage_counts_no_transient_failure_while_other_items_are_judged(store):
    """The outcome stage keeps the runner's failure policy (ADR 0235): a 503 on one trace's judgement,
    while the other trace is judged in the same flush, is not counted, so even `flush.max_failures` 1
    skips nothing."""
    from support.provider_errors import status
    from write_fakes import FailingLLM

    down_503 = status(503, "Service unavailable")
    llm = FailingLLM(by_format=model().by_format, error=lambda text: down_503() if "garden" in text else None)
    memory = await make(store, ON.with_values({"flush.max_failures": 1}), llm=llm)
    down = await trace(memory, "u1", "c1", "water the garden")
    await trace(memory, "u2", "c2", "book the flights")
    # The first flush judges the other trace; the second has nothing else to judge.
    for note in ("never counted towards flush.max_failures: the provider is unavailable",
                 "not counted towards flush.max_failures: the model answered no call"):
        with pytest.raises(ProcessingError) as raised:
            await memory.flush()
        report = stage(raised.value.result)
        assert report.skipped == () and len(report.failed) == 1 and report.failed[0].endswith(f"({note})")
    assert not (await props(store, "ReasoningTrace", down)).get("judgedFailures")
