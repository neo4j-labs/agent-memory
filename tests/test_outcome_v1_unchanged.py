"""With `outcome.prompt` at its default `outcome-v1`, the outcome stage and its readers do exactly
what the first prompt selected (ADR 0158): every statement the stage sends, every model request,
every report and what the readers return are byte-identical.

The recording in `fixtures/outcome_v1_unchanged.json` was made by `record()` below:
`NAM_RECORD_OUTCOME_V1_FIXTURE=1 uv run pytest tests/test_outcome_v1_unchanged.py` rewrites the
entry of each backend it runs on. Do not rewrite the recording to make this test pass: a
difference is a change in what the library does with `outcome-v1` selected. Every model is a
scripted fake; none is called.

The statements a later change replaced are expected in their current form through the one
translation table, `tests/support/recording_compatibility.py`; every result must still be what
was recorded."""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from conftest import DIM, axis
from neo4j_agent_memory import EmbeddingConfig, Memory, MemoryConfig, Scope
from neo4j_agent_memory.write import runner
from support.recording import RecordingStore, plain
from write_fakes import ScriptedLLM
from support.recording_flush import before_leases, stage_claims
from support.recording_compatibility import translate
from support.recording_identity import normalise_minted

pytestmark = pytest.mark.w0_exit

FIXTURE = Path(__file__).parent / "fixtures" / "outcome_v1_unchanged.json"
T0 = datetime(2026, 4, 6, 10, 0, tzinfo=timezone.utc)
QUERY = "tune the piano"
MODEL = "fake-model"
BASE = MemoryConfig(embedding=EmbeddingConfig(model="fixed-embedder", dimensions=DIM))
JUDGING = BASE.with_values({"outcome.enabled": True, "outcome.conversations": True, "outcome.model": MODEL,
                            "flush.concurrency": 1})
READING = JUDGING.with_values({"context.traces": True, "context.timeline": True,
                               "context.timeline_outcomes": True, "context.traces_warnings": 2})


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(runner, "RETRY_BACKOFF_SECONDS", 0.0)


class Embedder:
    """The query and 'piano' texts near axis 0, ranked by how far they tilt away (one tilt per
    '!'); anything else on axis 6."""

    def embed_query(self, text: str) -> list[float]:
        if text == QUERY:
            return axis(0)
        if "piano" in text:
            return axis(0, tilt=0.07 * (1 + text.count("!")))
        return axis(6)


def judged(content: str) -> str:
    if "flat" in content:
        verdict, score = "failed", 0.25
    elif "maybe" in content:
        verdict, score = "cannot_tell", 0.5
    else:
        verdict, score = "succeeded", 0.9
    return json.dumps({"verdict": verdict, "score": score, "reason": f"Scripted {verdict}, {len(content)} characters."})


def llm() -> ScriptedLLM:
    return ScriptedLLM(model_name=MODEL, by_format={"Judged": judged})


CONVERSATIONS = {
    ("u1", "c1"): [("user", "Can you tune the piano before Saturday?"),
                   ("assistant", "Booked the tuner for Friday morning."),
                   ("user", "Great, thanks.")],
    ("u1", "c2"): [("user", "The piano's middle C still sounds flat."),
                   ("tool", "tuner_status(c4) -> {\"cents\": -18}"),
                   ("assistant", "It is still 18 cents flat; the tuner could not fix it today.")],
    ("u2", "c3"): [("user", "Maybe tune the piano next month?")],
}


async def _trace(memory: Memory, user: str, conversation: str, task: str, tools: list[str], *,
                 success: bool | None = None, outcome: str | None = "Tuned.", complete: bool = True) -> None:
    scope = Scope(user, conversation_id=conversation)
    trace = await memory.reasoning.start_trace(scope, task)
    for n, tool in enumerate(tools):
        step = await memory.reasoning.add_step(scope, trace.id, thought="listen", action=f"Called {tool} ({n})",
                                               observation="heard")
        status = "error" if tool.startswith("x") else "success"
        await memory.reasoning.record_tool_call(scope, step.id, tool, {"key": "c4", "n": n},
                                                result={"ok": status == "success"}, status=status,
                                                error="string snapped" if status == "error" else None)
    if complete:
        await memory.reasoning.complete_trace(scope, trace.id, outcome=outcome, success=success)


def _requests(model: ScriptedLLM) -> list[Any]:
    sent = [{"format": getattr(f, "__name__", None), "messages": call} for call, f in zip(model.calls, model.formats)]
    return sorted(sent, key=lambda r: json.dumps(r, sort_keys=True))


def _report(result: Any) -> list[Any]:
    return [[r.stage, r.windows, r.model_calls, r.written, r.dropped, list(r.failed), list(r.skipped), list(r.notes)]
            for r in result.stages]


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
    await _trace(plain_writer, "u1", "c1", "tune the piano", ["tuner_book", "tuner_confirm"])
    await _trace(plain_writer, "u1", "c2", "piano! still flat", ["tuner_status", "xtuner_fix"], outcome="Still flat.")
    await _trace(plain_writer, "u1", "c4", "piano!! maybe later", ["tuner_book"], outcome=None)
    await _trace(plain_writer, "u1", "c5", "piano!!!", ["tuner_book"], success=True)
    await _trace(plain_writer, "u1", "c6", "piano!!!! open", ["tuner_book"], complete=False)
    await _trace(plain_writer, "", "c9", "piano!! shared", ["shared_tool"])
    out: dict[str, Any] = {}

    model = llm()
    writer = Memory(store, Embedder(), JUDGING, llm=model, clock=clock)
    store.calls.clear()
    writer._forget.now = lambda: T0  # lease checks must not advance the recording's ticking data clock
    first = await writer.flush()
    store.calls[:] = before_leases(store.calls, stage_claims("outcome", "c1 c2 c4 c9"))
    out["flush-judge"] = plain({"calls": store.calls, "requests": _requests(model), "reports": _report(first)})

    store.calls.clear()
    again = await writer.flush()
    out["flush-again"] = plain({"calls": store.calls, "requests": len(model.calls), "reports": _report(again)})

    # A conversation grows and a trace changes: judged again, under the same prompt.
    await plain_writer.remember(Scope("u1", conversation_id="c2"), [
        {"id": "c2-m90", "role": "user", "content": "Try once more?", "created_at": T0 + timedelta(minutes=90)},
        {"id": "c2-m91", "role": "assistant", "content": "Retuned; middle C is now true.",
         "created_at": T0 + timedelta(minutes=91)}])
    traces = await plain_writer.reasoning.list_traces(Scope("u1", conversation_id="c4"))
    await plain_writer.reasoning.add_step(Scope("u1", conversation_id="c4"), traces[0].id, action="Checked again")
    store.calls.clear()
    before = len(model.calls)
    third = await writer.flush()
    later = [{"format": getattr(f, "__name__", None), "messages": call}
             for call, f in list(zip(model.calls, model.formats))[before:]]
    store.calls[:] = before_leases(store.calls, stage_claims("outcome", "c4 c2"))
    out["flush-changed"] = plain({"calls": store.calls, "requests": sorted(later, key=lambda r: json.dumps(r, sort_keys=True)),
                                  "reports": _report(third)})

    reader = Memory(store, Embedder(), READING, clock=clock)
    store.calls.clear()
    recalled = await reader.recall_traces(QUERY, Scope("u1"), k=5)
    out["recall"] = plain({"calls": store.calls, "lines": [line.text for s in recalled.sections for line in s.lines]})
    store.calls.clear()
    context = await reader.context(QUERY, Scope("u1"))
    out["context"] = plain({"calls": store.calls, "text": context.text})
    store.calls.clear()
    sessions = await reader.short_term.list_sessions(Scope("u1"))
    out["sessions"] = plain({"calls": store.calls, "sessions": [
        [c.id, c.judged_verdict, c.judged_score, c.judged_reason, c.judged_prompt, c.judged_model, c.judged_message_count]
        for c in sorted(sessions, key=lambda c: c.id)]})
    out["judged"] = plain(await backend.read(
        "MATCH (n) WHERE n.judgedPrompt IS NOT NULL RETURN labels(n) AS labels, n.id AS id, n.judgedVerdict AS verdict, "
        "n.judgedScore AS score, n.judgedReason AS reason, n.judgedPrompt AS prompt, n.judgedTraceUpdatedAt AS version, "
        "n.judgedMessageCount AS count, n.judgedLastMessageId AS last ORDER BY id", {}))
    return out


def _backend(store: Any) -> str:
    return "relate" if type(store).__name__ == "RelateStore" else "neo4j"


async def test_outcome_v1_selected_is_byte_identical_to_before_outcome_v2(store, monkeypatch):
    backend = _backend(store)
    found = await record(store, monkeypatch)
    if os.environ.get("NAM_RECORD_OUTCOME_V1_FIXTURE") == "1":
        recorded = json.loads(FIXTURE.read_text()) if FIXTURE.exists() else {}
        recorded[backend] = found
        FIXTURE.write_text(json.dumps(recorded, indent=1, sort_keys=True) + "\n")
        pytest.skip(f"recorded the {backend} entry")
    recorded = json.loads(FIXTURE.read_text())
    assert backend in recorded, (f"no {backend} entry: record it on an export of 66c803d with "
                                 "NAM_RECORD_OUTCOME_V1_FIXTURE=1 (see the module docstring)")
    expected = translate("outcome_v1", recorded[backend])
    assert sorted(found) == sorted(expected)
    found, expected = normalise_minted(found), normalise_minted(expected)
    for key in expected:
        assert json.loads(json.dumps(found[key], sort_keys=True)) == expected[key], key
