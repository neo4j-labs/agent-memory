"""With every value of rows 9, 16, 17 and 18 at its default, the reasoning namespace,
search over traces, the context and `forget` send the same statements with the same
parameters, and leave the same store, as they did before those rows were built
(docs/candidates/16-reasoning-memory.md section 7, 09-procedural-memory.md section 15).

The recording in `fixtures/off_means_unchanged_reasoning.json` was made by `record()`
below on the unchanged code, at commit d38a7c6 on branch phase-3-context, before any
change for those rows: `NAM_RECORD_OFF_FIXTURE=1 uv run pytest
tests/test_off_means_unchanged_reasoning.py` rewrites it. Do not rewrite it to make
this test pass; a difference is a change in what the default configuration does.

Since W0, the statements a W0 change replaced are expected in their new form through the one
translation table, `tests/support/w0_recordings.py` (ADR 0244); every result must still be what
was recorded.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any

from conftest import DIM
from neo4j_agent_memory import EmbeddingConfig, Memory, MemoryConfig, Scope
from support.recording import RecordingStore, dump, plain
from test_off_means_unchanged import T0, Embedder, with_complete_forget
from support.w0_recordings import assert_as_recorded, expected_recording

FIXTURE = Path(__file__).parent / "fixtures" / "off_means_unchanged_reasoning.json"


async def record(backend: Any, monkeypatch: Any) -> dict[str, Any]:
    """A fixed script of the reasoning calls, on the default configuration."""
    import neo4j_agent_memory.keys as keys_module

    counter = iter(range(1000))
    monkeypatch.setattr(keys_module, "new_id", lambda: f"fixed-{next(counter):03d}")
    ticks = iter(range(1000))
    store = RecordingStore(backend)
    config = MemoryConfig(embedding=EmbeddingConfig(model="fixed-embedder", dimensions=DIM))
    memory = Memory(store, Embedder(), config, clock=lambda: T0 + timedelta(seconds=next(ticks)))
    await memory.setup()
    store.calls.clear()
    alice = Scope("alice", conversation_id="c1")
    await memory.remember(alice, [{"id": "m1", "role": "user", "content": "Please move my booking to Friday.", "created_at": T0}])
    trace = await memory.reasoning.start_trace(alice, "Move a booking to another day")
    step = await memory.reasoning.add_step(alice, trace.id, thought="look it up", action="Looked up the booking",
                                           observation="found it")
    await memory.reasoning.record_tool_call(alice, step.id, "find_booking", {"day": "Friday"}, result={"ok": True})
    second = await memory.reasoning.add_step(alice, trace.id, action="Moved the booking")
    await memory.reasoning.record_tool_call(alice, second.id, "move_booking", {"to": "Friday"}, result={"error": "full"},
                                            status="error", error="full")
    await memory.reasoning.complete_trace(alice, trace.id, outcome="Moved to Friday", success=True)
    other = await memory.reasoning.start_trace(Scope("alice", conversation_id="c2"), "Cancel a booking")
    await memory.reasoning.complete_trace(Scope("alice", conversation_id="c2"), other.id, outcome="Cancelled", success=None)
    with_steps = await memory.reasoning.get_trace_with_steps(alice, trace.id)
    listed = await memory.reasoning.list_traces(Scope("alice"))
    stats = await memory.reasoning.get_tool_stats(Scope("alice"))
    similar = await memory.reasoning.get_similar_traces(Scope("alice"), "move a booking", success_only=False)
    search = await memory.search("booking", Scope("alice"), kinds=["message", "trace"], k=5)
    context = await memory.context("Move my booking", alice)
    context_user = await memory.context("Move my booking", Scope("alice"), token_budget=500)
    flushed = await memory.flush()
    before_delete = await dump(backend)
    await memory.forget(Scope("alice", conversation_id="c1"))
    after_conversation_delete = await dump(backend)
    await memory.forget(Scope("alice"))
    after_user_delete = await dump(backend)
    return plain({
        "calls": store.calls,
        "with_steps": [[s.step_number, s.action, [c.tool_name for c in s.tool_calls]] for s in with_steps.steps],
        "listed": [t.id for t in listed],
        "stats": [[s.name, s.total_calls, s.successful_calls, s.failed_calls] for s in stats],
        "similar": [[h.kind, h.id, sorted(h.legs)] for h in similar.hits],
        "search": [[h.kind, h.id, sorted(h.legs)] for h in search.hits],
        "context": [context.text, [s.name for s in context.sections], context_user.text],
        "flushed": [len(flushed.stages), flushed.passes],
        "before_delete": before_delete,
        "after_conversation_delete": after_conversation_delete,
        "after_user_delete": after_user_delete,
    })



async def test_off_means_unchanged_for_reasoning(store, monkeypatch):
    recording = await record(store, monkeypatch)
    expected = expected_recording("reasoning", FIXTURE, recording, "NAM_RECORD_OFF_FIXTURE")
    expected["calls"] = with_complete_forget(expected["calls"], "reasoning")  # ADR 0100
    assert_as_recorded(recording, expected)
