"""With the outcome stage off (`outcome.enabled` and `outcome.conversations` false, the defaults;
ADR 0144), `flush()`, `context()`, `recall_traces` and every statement and model request they send
are byte-identical to what they are with the stage unavailable, also on a store holding judgements
an earlier flush with the stage on wrote.

The recording in `fixtures/outcome_off_unchanged.json` was made by `record()` below:
`NAM_RECORD_OUTCOME_FIXTURE=1 uv run pytest tests/test_outcome_off_unchanged.py` rewrites the
entry of each backend it runs on. The judgements are written straight into the store below the
recording (`_judge_by_hand`), with the property names the stage writes, so the stage-off reader
reads past them too. Do not rewrite the recording to make this test pass: a difference is a change
in what the library does with the stage off. Every model is a scripted fake; none is called.

The statements a later change replaced are expected in their current form through the one
translation table, `tests/support/recording_compatibility.py`; every result must still be what
was recorded."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from conftest import DIM, axis
from neo4j_agent_memory import EmbeddingConfig, Memory, MemoryConfig, Scope
from neo4j_agent_memory.write import runner
from support.recording import RecordingStore, plain
from write_fakes import ScriptedLLM, distill_reply, targets
from support.recording_flush import before_leases, stage_claims
from support.recording_compatibility import assert_as_recorded, expected_recording

pytestmark = pytest.mark.w0_exit

FIXTURE = Path(__file__).parent / "fixtures" / "outcome_off_unchanged.json"
T0 = datetime(2026, 3, 2, 9, 0, tzinfo=timezone.utc)
QUERY = "renew my parking permit"
MODEL = "fake-model"
BASE = MemoryConfig(embedding=EmbeddingConfig(model="fixed-embedder", dimensions=DIM))
STAGES = BASE.with_values({"distill.enabled": True, "distill.model": MODEL, "summarize.enabled": True,
                           "summarize.model": MODEL, "flush.concurrency": 1})
TRACES_ON = BASE.with_values({"context.traces": True})
READS = {"on": {}, "omit": {"context.traces_failed": "omit"}, "warnings-2": {"context.traces_warnings": 2},
         "no-dedupe": {"context.traces_dedupe": False},
         # ADR 0147: the session timeline, whose outcome mark is off by default.
         "timeline": {"context.timeline": True, "context.session_labels": True}}
RECALLS = {"k3": (3, None), "k1": (1, None), "short": (2, 160)}
SCOPES = {"u1": Scope("u1"), "u1-c1": Scope("u1", conversation_id="c1"), "shared": Scope("")}


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(runner, "RETRY_BACKOFF_SECONDS", 0.0)


class Embedder:
    """The query and 'permit' tasks near axis 0, ranked by how far they tilt away (one tilt per
    '!'); anything else on axis 4."""

    def embed_query(self, text: str) -> list[float]:
        if text == QUERY:
            return axis(0)
        if "permit" in text:
            return axis(0, tilt=0.07 * (1 + text.count("!")))
        return axis(4)


def summary(content: str) -> str:
    if content.startswith("Messages:"):
        found = targets(content)
        return json.dumps({"summary": f"Talked about {found[0][2]} to {found[-1][2]}." if found else ""})
    return json.dumps({"summary": "A conversation about a permit."})


def llm() -> ScriptedLLM:
    return ScriptedLLM(model_name=MODEL, by_format={
        "Distilled": lambda content: distill_reply(content.split("\n\n", 1)[1]),
        "Summary": summary,
    })


CONVERSATIONS = {
    ("u1", "c1"): [("user", "Please renew my parking permit for the north lot."),
                   ("assistant", "I have renewed it until the end of June."),
                   ("user", "Thanks, that is all I needed.")],
    ("u1", "c2"): [("user", "Can you renew the permit for my second car too?"),
                   ("assistant", "The renewal form is not available today, sorry.")],
    ("", "c9"): [("user", "Where is the shared permit office?")],
}


async def _trace(memory: Memory, user: str, conversation: str, task: str, tools: list[str], *,
                 success: bool | None, outcome: str | None = "Renewed.", complete: bool = True) -> None:
    scope = Scope(user, conversation_id=conversation)
    trace = await memory.reasoning.start_trace(scope, task)
    for n, tool in enumerate(tools):
        step = await memory.reasoning.add_step(scope, trace.id, thought="consider", action=f"Called {tool} ({n})",
                                               observation="looked")
        status = "error" if tool.startswith("x") else "success"
        await memory.reasoning.record_tool_call(scope, step.id, tool, {"lot": "north", "n": n},
                                                result={"ok": status == "success"}, status=status,
                                                error="denied" if status == "error" else None)
    if complete:
        await memory.reasoning.complete_trace(scope, trace.id, outcome=outcome, success=success)


async def _judge_by_hand(backend: Any) -> None:
    """Judgements as the stage writes them (ADR 0144), on every trace and conversation, written
    straight into the store, so the code with the stage off is shown to read past them."""
    verdicts = ["succeeded", "failed", "cannot_tell"]
    traces = await backend.read("MATCH (rt:ReasoningTrace) RETURN rt.id AS id, rt.updatedAt AS updatedAt ORDER BY id", {})
    for n, row in enumerate(traces):
        await backend.write(
            "MATCH (rt:ReasoningTrace {id: $id}) SET rt.judgedVerdict = $verdict, rt.judgedScore = $score, "
            "rt.judgedReason = $reason, rt.judgedBy = 'model', rt.judgedModel = 'fake-model', "
            "rt.judgedPrompt = 'outcome-v1', rt.judgedAt = $at, rt.judgedTraceUpdatedAt = $updatedAt",
            {"id": row["id"], "verdict": verdicts[n % 3], "score": 0.1 + 0.2 * (n % 4),
             "reason": f"Judged by hand, case {n}.", "at": T0, "updatedAt": row["updatedAt"]})
    await backend.write(
        "MATCH (c:Conversation) SET c.judgedVerdict = 'failed', c.judgedScore = 0.2, "
        "c.judgedReason = 'Judged by hand.', c.judgedBy = 'model', c.judgedModel = 'fake-model', "
        "c.judgedPrompt = 'outcome-v1', c.judgedAt = $at, c.judgedMessageCount = 1", {"at": T0})
    # As current judgements (the judged part as it stands), so a reader that read them would show them.
    for row in await backend.read("MATCH (c:Conversation)-[:HAS_MESSAGE]->(m:Message) WITH c, m ORDER BY m.index DESC "
                                  "WITH c, collect(m) AS ms RETURN c.id AS id, ms[0].id AS last, size(ms) AS n", {}):
        await backend.write("MATCH (c:Conversation {id: $id}) SET c.judgedLastMessageId = $last, c.judgedMessageCount = $n",
                            {"id": row["id"], "last": row["last"], "n": row["n"]})


def _context(context: Any) -> dict[str, Any]:
    return {
        "text": context.text,
        "sections": [[s.name, [[l.text, list(l.sources), l.kind, l.whole] for l in s.lines]] for s in context.sections],
        "legs": [[l.kind, l.leg, l.status, l.hits, l.reason] for l in context.legs],
        "tokens": context.tokens,
    }


def _requests(model: ScriptedLLM) -> list[Any]:
    sent = [{"format": getattr(f, "__name__", None), "messages": call} for call, f in zip(model.calls, model.formats)]
    return sorted(sent, key=lambda r: json.dumps(r, sort_keys=True))


async def record(backend: Any, monkeypatch: Any) -> dict[str, Any]:
    import neo4j_agent_memory.keys as keys_module

    counter = iter(range(10000))
    monkeypatch.setattr(keys_module, "new_origin", lambda: "store:recorded")
    monkeypatch.setattr(keys_module, "new_id", lambda: f"fixed-{next(counter):04d}")
    ticks = iter(range(100000))

    def clock() -> datetime:
        return T0 + timedelta(seconds=next(ticks))

    store = RecordingStore(backend)
    plain_writer = Memory(store, Embedder(), BASE, clock=clock)
    await plain_writer.setup()
    minute = 0
    for (user, conversation), messages in CONVERSATIONS.items():
        rows = []
        for role, text in messages:
            rows.append({"id": f"{conversation}-m{minute}", "role": role, "content": text,
                         "created_at": T0 + timedelta(minutes=minute)})
            minute += 1
        await plain_writer.remember(Scope(user, conversation_id=conversation), rows)
    await _trace(plain_writer, "u1", "c1", "permit", ["find_permit", "renew_permit"], success=None)
    await _trace(plain_writer, "u1", "c2", "permit!!", ["find_permit", "xrenew_permit"], success=False,
                 outcome="Could not renew.")
    await _trace(plain_writer, "u1", "c3", "permit!", ["lookup"], success=True)
    await _trace(plain_writer, "u1", "c4", "permit!!!", ["find_permit"], success=None, outcome=None)
    await _trace(plain_writer, "u1", "c5", "permit!!!!", ["xpay"], success=None, outcome="Payment refused.")
    await _trace(plain_writer, "u1", "c6", "permit!!!!!", ["find_permit"], success=None, complete=False)
    await _trace(plain_writer, "", "c9", "permit!!", ["shared_tool"], success=None)
    out: dict[str, Any] = {}

    # flush() with every stage off: nothing is read or written.
    store.calls.clear()
    result = await plain_writer.flush()
    out["flush-off"] = plain({"calls": store.calls, "stages": [r.stage for r in result.stages], "passes": result.passes})

    # flush() with two stages on that call a model: every statement and model request.
    model = llm()
    writer = Memory(store, Embedder(), STAGES, llm=model, clock=clock)
    store.calls.clear()
    writer._forget.now = lambda: T0  # lease checks must not advance the recording's ticking data clock
    first = await writer.flush()
    store.calls[:] = before_leases(store.calls, stage_claims("distill summarize summarize", "c1 c2 c9"))
    out["flush-stages"] = plain({
        "calls": store.calls, "requests": _requests(model),
        "reports": [[r.stage, r.windows, r.model_calls, r.written, r.dropped, list(r.failed), list(r.notes)]
                    for r in first.stages],
    })

    await _judge_by_hand(backend)  # below the recording: never in `calls`

    store.calls.clear()
    again = await writer.flush()
    store.calls[:] = before_leases(store.calls, stage_claims("summarize", "c1 c2 c9"))
    out["flush-again"] = plain({"calls": store.calls, "requests": len(model.calls),
                                "reports": [[r.stage, r.windows, r.model_calls, r.written] for r in again.stages]})

    for name, values in READS.items():
        reader = Memory(store, Embedder(), TRACES_ON.with_values(values), clock=clock)
        for label, scope in SCOPES.items():
            store.calls.clear()
            context = await reader.context(QUERY, scope)
            out[f"context/{name}/{label}"] = plain({"calls": store.calls, **_context(context)})
    reader = Memory(store, Embedder(), BASE, clock=clock, read_only=True)
    for name, (k, chars) in RECALLS.items():
        for label, scope in SCOPES.items():
            store.calls.clear()
            context = await reader.recall_traces(QUERY, scope, k=k, char_budget=chars)
            out[f"recall/{name}/{label}"] = plain({"calls": store.calls, **_context(context)})
    for name, values in READS.items():
        reader = Memory(store, Embedder(), BASE.with_values(values), clock=clock, read_only=True)
        store.calls.clear()
        context = await reader.recall_traces(QUERY, Scope("u1"))
        out[f"recall-config/{name}"] = plain({"calls": store.calls, **_context(context)})
    listed = await plain_writer.reasoning.list_traces(Scope("u1"))
    out["list_traces"] = plain([[t.id, t.task, t.outcome, t.success] for t in listed])
    store.calls.clear()
    sessions = await plain_writer.short_term.list_sessions(Scope("u1"))
    got = await plain_writer.short_term.get_conversation(Scope("u1", conversation_id="c1"))
    out["list_sessions"] = plain([[c.id, c.message_count, c.title] for c in sessions])
    out["conversation-reads"] = plain({"calls": store.calls, "get": [got.id, got.message_count, len(got.messages)]})
    return out


def _without_summary_progress(recording):
    """Compare domain writes and the other stages across the summary batching change."""
    from neo4j_agent_memory import queries as Q

    summary_reads = {
        Q.LAST_MESSAGE, Q.FORGET_JOB, Q.PENDING_MESSAGES, Q.PENDING_MESSAGES_THROUGH,
        Q.MESSAGES_THROUGH_COUNT, Q.CONVERSATION_OBSERVATIONS, Q.OBSERVATIONS_FOR_BATCH,
        Q.OBSERVATION_SWEEP_PAGE, Q.CONVERSATION_LIVE_REFLECTIONS, Q.REFLECTION_OBSERVATIONS_PAGE,
    }
    projected = dict(recording)
    for section in ("flush-stages", "flush-again"):
        calls = []
        summarizing = False
        for call in recording[section]["calls"]:
            if call[0] == "read":
                query, params = call[1:]
                if query == Q.FLUSH_CONVERSATIONS:
                    summarizing = False
                if query in (Q.STAGE_CURSORS, Q.SUMMARY_CURSORS) and params["stage"] == "summarize":
                    summarizing = True
                    continue
                if summarizing and query in summary_reads:
                    continue
            elif call[0] == "write_batch":
                checked = []
                for query, params in call[1]:
                    if query == Q.EVIDENCE_WRITE and params["id"].startswith("evidence:summarize"):
                        continue
                    if summarizing and query == Q.CURSOR_WRITE and params["cursor"]["stage"] == "summarize":
                        continue
                    if summarizing and query == Q.OBSERVATION_SWEEP_MARK:
                        continue
                    if summarizing and query == Q.OBSERVATION_WRITE:
                        params = {key: value for key, value in params.items() if key != "now"}
                    checked.append([query, params])
                if not checked:
                    continue
                call = ["write_batch", checked]
            calls.append(call)
        projected[section] = {**recording[section], "calls": calls}
    return projected


async def test_with_the_outcome_stage_off_everything_is_byte_identical_to_the_recording(store, monkeypatch):
    recording = await record(store, monkeypatch)
    backend = type(store).__name__
    expected = expected_recording("outcome_off", FIXTURE, recording, "NAM_RECORD_OUTCOME_FIXTURE", backend)
    assert_as_recorded(_without_summary_progress(recording), _without_summary_progress(expected))
    # The script exercises what it claims: model calls were made, and every kind of trace line shown.
    assert expected["flush-stages"]["requests"]
    texts = " ".join(json.dumps(v["sections"]) for k, v in expected.items() if k.startswith("context/on/"))
    assert "Past run (succeeded)" in texts and "Past run (outcome not recorded)" in texts and "Warning," in texts
