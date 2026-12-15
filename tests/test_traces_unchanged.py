"""`Memory.context()` with `context.traces` on: the Traces section's reader and ordering are the one
function `Memory.recall_traces()` shares, and the recording below is what the section returns.

The recording in `fixtures/traces_unchanged.json` was made by `record()` below:
`NAM_RECORD_TRACES_FIXTURE=1 uv run pytest tests/test_traces_unchanged.py` rewrites the entry of
each backend it runs on. Do not rewrite it to make this test pass: a difference is a change in
what `context()` renders, or in the statements it sends, with the section on.

The statements a later change replaced are expected in their current form through the one
translation table, `tests/support/recording_compatibility.py`. Its trace output translation
also accounts for the warning removed after a budget cut in budget/u1 and budget/u1-c1 (#502)
and the numbered omissions in shortened trace lines (#557)."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from conftest import DIM, axis
from neo4j_agent_memory import EmbeddingConfig, Memory, MemoryConfig, Scope
from support.recording import RecordingStore, plain
from test_off_means_unchanged import T0
from support.recording_compatibility import assert_as_recorded, expected_recording

pytestmark = pytest.mark.w0_exit

FIXTURE = Path(__file__).parent / "fixtures" / "traces_unchanged.json"
QUERY = "move my booking"
BASE = MemoryConfig(embedding=EmbeddingConfig(model="fixed-embedder", dimensions=DIM))
ON = BASE.with_values({"context.traces": True})

# Each configuration the context is assembled under, by name.
CONFIGS = {
    "on": {},
    "budget": {"context.token_budget": 300, "context.traces_share": 0.5},
    "omit": {"context.traces_failed": "omit"},
    "warnings": {"context.traces_warnings": 2},
    "no-dedupe": {"context.traces_dedupe": False},
    "max-1": {"context.traces_max": 1},
    "short": {"context.traces_chars": 200, "context.traces_steps": 2},
    "pool-2": {"context.traces_pool": 2},
    "composed": {"context.guidance": True, "context.guidance_compose": True, "context.instructions": True},
}
SCOPES = {"u1": Scope("u1"), "u1-c1": Scope("u1", conversation_id="c1"), "u2": Scope("u2"), "shared": Scope("")}


class Embedder:
    """The query and 'booking' tasks near axis 0, ranked by how far they tilt away (one tilt per
    '!', so no two tie); anything else on axis 5."""

    def embed_query(self, text: str) -> list[float]:
        if text == QUERY:
            return axis(0)
        if "booking" in text:
            return axis(0, tilt=0.07 * (1 + text.count("!")))
        return axis(5)


async def _trace(memory: Memory, user: str, conversation: str, task: str, tools: list[str], *,
                 success: bool | None = True, outcome: str | None = "Moved.", complete: bool = True) -> None:
    scope = Scope(user, conversation_id=conversation)
    trace = await memory.reasoning.start_trace(scope, task)
    for n, tool in enumerate(tools):
        step = await memory.reasoning.add_step(scope, trace.id, thought="think", action=f"Called {tool} for step {n}",
                                               observation="seen")
        status = "error" if tool.startswith("x") else "success"
        await memory.reasoning.record_tool_call(scope, step.id, tool, {"day": "fri", "n": n},
                                                result={"ok": status == "success"}, status=status,
                                                error="refused" if status == "error" else None)
    if complete:
        await memory.reasoning.complete_trace(scope, trace.id, outcome=outcome, success=success)


async def record(backend: Any, monkeypatch: Any) -> dict[str, Any]:
    import neo4j_agent_memory.keys as keys_module

    counter = iter(range(10000))
    monkeypatch.setattr(keys_module, "new_origin", lambda: "store:recorded")
    monkeypatch.setattr(keys_module, "new_id", lambda: f"fixed-{next(counter):04d}")
    ticks = iter(range(100000))

    def clock():
        return T0 + timedelta(seconds=next(ticks))

    store = RecordingStore(backend)
    writer = Memory(store, Embedder(), ON, clock=clock)
    await writer.setup()
    await writer.remember(Scope("u1", conversation_id="c1"), [
        {"id": "m1", "role": "user", "content": "Please move my booking to Friday.", "created_at": T0},
        {"id": "m2", "role": "assistant", "content": "Done, it is on Friday now.", "created_at": T0 + timedelta(minutes=1)},
    ])
    await writer.long_term.add_preference(Scope("u1"), "travel", "Always confirm before moving a booking")
    await _trace(writer, "u1", "c1", "booking", ["find_booking"], success=None, outcome="Not sure it moved")
    await _trace(writer, "u1", "c2", "booking!!!!", ["find_booking", "move_booking"], success=True)
    await _trace(writer, "u1", "c3", "booking!", ["xcharge"], success=False, outcome="It failed. " * 30)
    await _trace(writer, "u1", "c4", "booking!!", ["xrefund"], success=False, outcome=None)
    await _trace(writer, "u1", "c5", "booking!!!", ["find_booking", "move_booking"], success=True)  # same chain
    await _trace(writer, "u1", "c6", "booking!!!!!", ["find_booking"], complete=False)  # running
    await _trace(writer, "u1", "c7", "Rebook the booking!!!!!!" + " with detail" * 40,
                 ["a", "b", "a", "c", "xd", "e", "b", "f"], success=True, outcome="Rebooked. " * 50)
    await _trace(writer, "u1", "c8", "unrelated chore", ["sweep"], success=True)
    await _trace(writer, "u2", "c9", "booking!", ["other_tool"], success=True)
    await _trace(writer, "", "c10", "booking!!", ["shared_tool"], success=None)
    out: dict[str, Any] = {}
    for name, values in CONFIGS.items():
        memory = Memory(store, Embedder(), ON.with_values(values), clock=clock)
        for label, scope in SCOPES.items():
            store.calls.clear()
            context = await memory.context(QUERY, scope)
            out[f"{name}/{label}"] = plain({
                "calls": store.calls,
                "text": context.text,
                "sections": [[s.name, [[l.text, list(l.sources), l.kind, l.whole] for l in s.lines]] for s in context.sections],
                "legs": [[l.kind, l.leg, l.status, l.hits, l.reason] for l in context.legs],
                "tokens": context.tokens,
            })
    plain_memory = Memory(store, None, ON, clock=clock)
    store.calls.clear()
    context = await plain_memory.context(QUERY, Scope("u1"))
    out["no-embedder/u1"] = plain({"calls": store.calls, "text": context.text,
                                   "legs": [[l.kind, l.leg, l.status, l.hits, l.reason] for l in context.legs]})
    return out


async def test_context_with_traces_on_is_byte_identical_to_the_recording(store, monkeypatch):
    recording = await record(store, monkeypatch)
    backend = type(store).__name__
    expected = expected_recording("traces", FIXTURE, recording, "NAM_RECORD_TRACES_FIXTURE", backend)
    assert_as_recorded(recording, expected)
    # The script does exercise the section: lines of every kind of status, a cut, a warning.
    texts = " ".join(json.dumps(v["sections"]) for k, v in expected.items() if k.startswith("on/"))
    assert "Past run (succeeded)" in texts and "Past run (outcome not recorded)" in texts and "Warning," in texts
