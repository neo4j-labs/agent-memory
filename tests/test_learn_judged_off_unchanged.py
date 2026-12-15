"""With `learn.judged_outcomes` off (the default), `learn()` sends the same statements with the same
parameters, the same model requests and the same writes, stores the same digests and returns the
same report as with the value unavailable, also on a store holding judged verdicts of every kind.

The recording in `fixtures/learn_judged_off_unchanged.json` was made by `record()` below:
`NAM_RECORD_LEARN_JUDGED_FIXTURE=1 uv run pytest
tests/test_learn_judged_off_unchanged.py` rewrites the entry of each backend it runs on. The store
holds traces with recorded successes and failures and, for traces with `success` None, current
verdicts of all three kinds, a stale verdict, a verdict on a trace whose `success` was recorded
afterwards (once through `complete_trace`, once by hand with the judged marker still current), a
given-up item and a trace never judged; the judgements are written straight into the store below
the recording (`_judge_by_hand`), with the property names the outcome stage writes. Two stores are
recorded: `all` (every kind of verdict) and `no-failed` (no current judged failure on a trace with
`success` None). Do not rewrite the recording to make this test pass: a difference is a change in
what `learn()` does with the switch off. Every model is a scripted fake.

The statements a later change replaced are expected in their current form through the one
translation table, `tests/support/recording_compatibility.py`. The three families without
a successful trace no longer produce skills under #501. Only those changes are translated
in `tests/support/recording_learn.py`."""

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
from write_fakes import LearnLLM
from support.recording_compatibility import assert_as_recorded, translate
from support.recording_identity import normalise_minted
from support.recording_learn import require_success

pytestmark = pytest.mark.w0_exit

FIXTURE = Path(__file__).parent / "fixtures" / "learn_judged_off_unchanged.json"
T0 = datetime(2026, 4, 1, 9, 0, tzinfo=timezone.utc)
MODEL = "fake-model"
POLICY = "Changes are free up to 24 hours before departure; later changes cost 50 EUR."
BASE = MemoryConfig(embedding=EmbeddingConfig(model="fixed-embedder", dimensions=DIM))
# Row 9's values (sb-learn-procedures), with the model the fake answers as.
LEARN_CONFIG = {"learn.enabled": True, "learn.model": MODEL, "procedures.recall": True, "procedures.char_budget": 650,
        "flush.concurrency": 1}
CONFIGS = {
    "learn": {},
    "rules": {"learn.rules": True, "learn.prompt": "skills-v2"},
    "decisions": {"learn.decisions": True},
    "grounding": {"learn.grounding": True},
    "skip": {"learn.failed": "skip"},
}
SCOPES = {"u1": Scope("u1"), "shared": Scope("")}
VARIANTS = ("all", "no-failed")


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(runner, "RETRY_BACKOFF_SECONDS", 0.0)


class Embedder:
    """Booking tasks near axis 0 (one tilt per '!'), fares on axis 2, refunds on axis 4, the rest on axis 6."""

    def embed_query(self, text: str) -> list[float]:
        for word, i in (("booking", 0), ("fare", 2), ("refund", 4)):
            if word in text:
                return axis(i, tilt=0.05 * (1 + text.count("!")))
        return axis(6, tilt=0.1)


BOOK = ["find_booking", "change_booking"]

# (key, user, conversation, task, tools, success at completion, what the judge said, with a policy text).
# The judged column: None (never judged), (verdict, how), where how is "current", "stale" (the trace
# completed again after the judgement), "recorded-later" (complete_trace with success True after it),
# "recorded-by-hand" (success set by hand, the marker left current) or "given-up" (judgedSkipped).
TRACES: list[tuple[str, str, str, str, list[str], bool | None, Any, bool]] = [
    ("ok", "u1", "c1", "change my booking", BOOK, True, ("failed", "current"), True),
    ("bad", "u1", "c2", "change my booking!", [*BOOK, "xchange_booking"], False, ("succeeded", "current"), True),
    ("jfail", "u1", "c3", "change my booking!!", BOOK, None, ("failed", "current"), False),
    ("jok", "u1", "c4", "change my booking!!!", BOOK, None, ("succeeded", "current"), False),
    ("jtell", "u1", "c5", "change my booking!!!!", BOOK, None, ("cannot_tell", "current"), False),
    ("stale", "u1", "c6", "change my booking!!!!!", ["find_booking", "xcancel"], None, ("failed", "stale"), False),
    ("later", "u1", "c7", "move my booking", BOOK, None, ("failed", "recorded-later"), False),
    ("byhand", "u1", "c8", "move my booking!", BOOK, None, ("failed", "recorded-by-hand"), False),
    ("gaveup", "u1", "c9", "fare for my trip", ["lookup_fare"], None, (None, "given-up"), False),
    ("never", "u1", "c10", "fare for my trip!", ["lookup_fare"], None, None, False),
    ("lone", "u1", "c11", "refund my ticket", ["refund_ticket"], None, ("failed", "current"), False),
    ("other", "u2", "c12", "change my booking", BOOK, None, ("failed", "current"), False),
    ("shared-a", "", "c13", "change my booking", BOOK, None, ("failed", "current"), False),
    ("shared-b", "", "c14", "change my booking!", BOOK, True, None, False),
]
# In the `no-failed` store, a current judged failure on a trace with success None is a success or
# "cannot tell" instead; failures stay where they cannot count (recorded outcome, stale, other user).
NO_FAILED = {"jfail": "succeeded", "lone": "cannot_tell", "other": "succeeded", "shared-a": "cannot_tell"}


async def _trace(memory: Memory, user: str, conversation: str, task: str, tools: list[str], success: bool | None,
                 policy: bool) -> str:
    scope = Scope(user, conversation_id=conversation)
    if policy:
        await memory.remember(scope, [{"role": "system", "content": POLICY}])
    trace = await memory.reasoning.start_trace(scope, task)
    for n, tool in enumerate(tools):
        step = await memory.reasoning.add_step(scope, trace.id, thought="consider", action=f"Called {tool}",
                                               observation="looked")
        status = "error" if tool.startswith("x") else "success"
        await memory.reasoning.record_tool_call(scope, step.id, tool, {"ref": conversation, "n": n},
                                                result={"ok": status == "success", "policy": POLICY if n == 0 else None},
                                                status=status, error="denied" if status == "error" else None)
    await memory.reasoning.complete_trace(scope, trace.id, outcome=f"Ended {conversation}.", success=success)
    return trace.id


async def _judge_by_hand(backend: Any, writer: Memory, ids: dict[str, str], variant: str) -> None:
    """Judgements as the outcome stage writes them (ADR 0144 decision 3), straight into the store.
    The marker is the engine's own text of the trace's time, as the stage writes it, so a verdict
    marked current is current for `_JUDGED_CURRENT`."""
    for n, (key, user, conversation, _task, _tools, _success, judged, _policy) in enumerate(TRACES):
        if judged is None:
            continue
        verdict, how = judged
        if variant == "no-failed" and key in NO_FAILED:
            verdict = NO_FAILED[key]
        version = (await backend.read(
            "MATCH (rt:ReasoningTrace {id: $id}) RETURN toString(coalesce(rt.updatedAt, rt.completedAt)) AS v",
            {"id": ids[key]}))[0]["v"]
        if how == "given-up":
            await backend.write(
                "MATCH (rt:ReasoningTrace {id: $id}) SET rt.judgedSkipped = true, rt.judgedPrompt = 'outcome-v1', "
                "rt.judgedModel = 'fake-model', rt.judgedAt = $at, rt.judgedError = 'unreadable reply', "
                "rt.judgedTraceUpdatedAt = $version", {"id": ids[key], "at": T0, "version": version})
            continue
        await backend.write(
            "MATCH (rt:ReasoningTrace {id: $id}) SET rt.judgedVerdict = $verdict, rt.judgedScore = $score, "
            "rt.judgedReason = $reason, rt.judgedBy = 'model', rt.judgedModel = 'fake-model', "
            "rt.judgedPrompt = 'outcome-v1', rt.judgedAt = $at, rt.judgedTraceUpdatedAt = $version",
            {"id": ids[key], "verdict": verdict, "score": {"succeeded": 1.0, "failed": 0.0}.get(verdict, 0.5),
             "reason": f"The run {key} was judged {verdict} by hand.", "at": T0, "version": version})
        scope = Scope(user, conversation_id=conversation)
        if how == "stale":
            await writer.reasoning.complete_trace(scope, ids[key], outcome=f"Ended {conversation} again.", success=None)
        elif how == "recorded-later":
            await writer.reasoning.complete_trace(scope, ids[key], outcome=f"Ended {conversation}.", success=True)
        elif how == "recorded-by-hand":
            await backend.write("MATCH (rt:ReasoningTrace {id: $id}) SET rt.success = true", {"id": ids[key]})


def _requests(model: LearnLLM) -> list[Any]:
    sent = [{"format": getattr(f, "__name__", None), "messages": call} for call, f in zip(model.calls, model.formats)]
    return sorted(sent, key=lambda r: json.dumps(r, sort_keys=True))


def _report(result: Any) -> list[Any]:
    return [[r.stage, r.windows, r.model_calls, r.written, r.dropped, list(r.failed), list(r.skipped), list(r.notes)]
            for r in result.stages]


async def _digests(backend: Any) -> list[Any]:
    return await backend.read(
        "MATCH (sk:Skill)-[:HAS_VERSION]->(v:SkillVersion) RETURN sk.id AS skill, sk.userId AS userId, "
        "sk.status AS status, sk.retiredReason AS retiredReason, v.id AS version, v.settingsDigest AS digest, "
        "v.memberCount AS members ORDER BY skill, version", {})


async def record(backend: Any, monkeypatch: Any, variant: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Every configuration of CONFIGS in turn on one store, each `learn()` for every scope of
    SCOPES and then once more for `u1` (which should make no call); `extra` is added to every
    configuration (the switch, for the tests of the switch on; never while recording)."""
    import neo4j_agent_memory.keys as keys_module

    counter = iter(range(10000))
    monkeypatch.setattr(keys_module, "new_origin", lambda: "store:recorded")
    monkeypatch.setattr(keys_module, "new_id", lambda: f"fixed-{next(counter):04d}")
    ticks = iter(range(100000))

    def clock() -> datetime:
        return T0 + timedelta(seconds=next(ticks))

    store = RecordingStore(backend)
    writer = Memory(store, Embedder(), BASE, clock=clock)
    await writer.setup()
    ids = {}
    for key, user, conversation, task, tools, success, _judged, policy in TRACES:
        ids[key] = await _trace(writer, user, conversation, task, tools, success, policy)
    await _judge_by_hand(backend, writer, ids, variant)  # below the recording: never in `calls`
    out: dict[str, Any] = {"ids": ids}
    for name, values in CONFIGS.items():
        model = LearnLLM(model_name=MODEL)
        cfg = BASE.with_values({**LEARN_CONFIG, **values, **(extra or {})})
        memory = Memory(store, Embedder(), cfg, llm=model, clock=clock)
        for label, scope in [*SCOPES.items(), ("u1-again", Scope("u1"))]:
            model.calls.clear()
            model.formats.clear()
            store.calls.clear()
            result = await memory.learn(scope)
            out[f"{name}/{label}"] = plain({"calls": store.calls, "requests": _requests(model), "report": _report(result),
                                            "digests": await _digests(backend)})
    return out


def _expected(backend: str, variant: str) -> dict[str, Any]:
    saved = json.loads(FIXTURE.read_text())
    if backend not in saved:
        pytest.skip(f"no recording for {backend}: the recording on the unchanged commit was made without it")
    return require_success(translate("learn_judged", saved[backend][variant]))


@pytest.mark.parametrize("variant", VARIANTS)
async def test_with_the_switch_off_learn_is_byte_identical_to_the_recording(store, monkeypatch, variant):
    recording = await record(store, monkeypatch, variant)
    backend = type(store).__name__
    if os.environ.get("NAM_RECORD_LEARN_JUDGED_FIXTURE") == "1":
        saved = json.loads(FIXTURE.read_text()) if FIXTURE.is_file() else {}
        saved.setdefault(backend, {})[variant] = recording
        FIXTURE.write_text(json.dumps(saved, indent=1, sort_keys=True) + "\n")
    expected = _expected(backend, variant)
    assert_as_recorded(recording, expected)
    # The script exercises what it claims: calls were made, with failed and not-recorded runs shown.
    texts = json.dumps([v["requests"] for k, v in expected.items() if k != "ids"])
    assert "Run 1 (succeeded)" in texts and "(failed)" in texts and "(not recorded)" in texts
    for key, value in expected.items():
        if key != "ids":
            for report in value["report"]:
                assert "judged_failed" not in report[3] and "judged_failed_families" not in report[3]
                assert not any("judged verdict" in note for note in report[7])


def _as_switch_off(value: Any) -> Any:
    """The calls of a run with the switch on, with the judged trace read put back as the plain one."""
    from neo4j_agent_memory import queries as Q

    swap = {Q.LEARN_TRACES_JUDGED_USER: Q.LEARN_TRACES_USER, Q.LEARN_TRACES_JUDGED_SHARED: Q.LEARN_TRACES_SHARED}
    if isinstance(value, str):
        return swap.get(value, value)
    if isinstance(value, list):
        return [_as_switch_off(v) for v in value]
    return value


async def test_with_the_switch_on_and_no_current_judged_failure_only_the_trace_read_differs(store, monkeypatch):
    """Every verdict on a trace with success None is a success, "cannot tell", stale or
    given up (the `no-failed` store); failures sit only where they cannot count (a recorded outcome,
    another user). The model requests, the writes and the digests are those of the recording."""
    from neo4j_agent_memory import queries as Q

    recording = await record(store, monkeypatch, "no-failed", {"learn.judged_outcomes": True})
    expected = _expected(type(store).__name__, "no-failed")
    recording, expected = normalise_minted(recording), normalise_minted(expected)
    assert sorted(recording) == sorted(expected)
    reads = 0
    for key, value in expected.items():
        if key == "ids":
            assert recording[key] == value
            continue
        got = recording[key]
        reads += sum(1 for call in got["calls"] if call[0] == "read" and call[1] in (Q.LEARN_TRACES_JUDGED_USER,
                                                                                     Q.LEARN_TRACES_JUDGED_SHARED))
        assert _as_switch_off(got["calls"]) == value["calls"], key
        assert got["requests"] == value["requests"], key
        assert got["digests"] == value["digests"], key
        for mine, theirs in zip(got["report"], value["report"], strict=True):
            assert "judged_failed" not in mine[3] and "judged_failed_families" not in mine[3]
            notes = [n for n in mine[7] if not n.endswith("trace(s) with no recorded outcome had no current judged verdict")]
            assert [*mine[:7], notes] == theirs, key
    assert reads == len(CONFIGS) * 3  # the judged statement in place of the plain one, every time
    # The stale, the given-up and the never-judged trace of u1 have no current verdict.
    assert "3 trace(s) with no recorded outcome had no current judged verdict" in recording["learn/u1"]["report"][0][7]
