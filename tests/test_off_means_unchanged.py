"""With every write stage off (the default), the library sends the same statements
with the same parameters, and leaves the same store, as it did before the write
path existed (docs/candidates/write-path-runner.md, sections 1 and 12).

The recording in `fixtures/off_means_unchanged.json` was made by `record()` below
on the unchanged code, at commit 3e0281a on branch phase-3-write, before any
step-1 change: `NAM_RECORD_OFF_FIXTURE=1 uv run pytest tests/test_off_means_unchanged.py`
rewrites it. Do not rewrite it to make this test pass; a difference is a change
in what the default configuration does.

Since W0, the statements a W0 change replaced are expected in their new form through the one
translation table, `tests/support/w0_recordings.py` (ADR 0244); every result must still be what
was recorded.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from conftest import DIM, axis
from neo4j_agent_memory import EmbeddingConfig, Memory, MemoryConfig, Scope
from support.recording import RecordingStore, dump, plain
from support.w0_recordings import assert_as_recorded, expected_recording

FIXTURE = Path(__file__).parent / "fixtures" / "off_means_unchanged.json"
T0 = datetime(2026, 11, 26, 9, 0, tzinfo=timezone.utc)


class Embedder:
    def embed_query(self, text: str) -> list[float]:
        return axis(len(text) % DIM, tilt=0.1)


async def record(backend: Any, monkeypatch: Any) -> dict[str, Any]:
    """A fixed script of the public calls, on the default configuration."""
    import neo4j_agent_memory.keys as keys_module

    counter = iter(range(1000))
    monkeypatch.setattr(keys_module, "new_id", lambda: f"fixed-{next(counter):03d}")
    ticks = iter(range(1000))
    store = RecordingStore(backend)
    config = MemoryConfig(embedding=EmbeddingConfig(model="fixed-embedder", dimensions=DIM))
    memory = Memory(store, Embedder(), config, clock=lambda: T0 + timedelta(seconds=next(ticks)))
    await memory.setup()
    store.calls.clear()  # setup() polls index state on Neo4j, a different number of times per run
    alice = Scope("alice", conversation_id="c1")
    await memory.remember(alice, [
        {"id": "m1", "role": "user", "content": "My budget for the trip is 6200 euros.", "created_at": T0},
        {"id": "m2", "role": "assistant", "content": "Noted: a budget of 6200 euros.", "created_at": T0 + timedelta(minutes=1)},
    ])
    await memory.remember(Scope("alice", conversation_id="c2"), [{"id": "m3", "role": "user", "content": "I live in Lisbon."}])
    await memory.remember(Scope("", conversation_id="shared"), [{"id": "m4", "role": "user", "content": "A shared budget note."}])
    grace = await memory.long_term.add_entity(alice, "Grace", "person", description="my sister")
    lisbon = await memory.long_term.add_entity(alice, "Lisbon", "location")
    await memory.long_term.add_relationship(alice, grace.id, lisbon.id, "LIVES_IN")
    await memory.long_term.add_fact(alice, "user", "HAS_BUDGET", "6200 euros")
    await memory.long_term.add_preference(alice, "travel", "Prefers trains to planes")
    search = await memory.search("budget", alice, kinds=["message", "fact", "preference", "entity"], k=5)
    context = await memory.context("What is my budget?", alice)
    before_delete = await dump(backend)
    await memory.forget(Scope("alice", conversation_id="c1"))
    after_conversation_delete = await dump(backend)
    await memory.forget(Scope("alice"))
    after_user_delete = await dump(backend)
    return plain({
        "calls": store.calls,
        "search": [[h.kind, h.id, sorted(h.legs)] for h in search.hits],
        "context": context.text,
        "before_delete": before_delete,
        "after_conversation_delete": after_conversation_delete,
        "after_user_delete": after_user_delete,
    })


def with_complete_forget(calls: list[Any], recording: str = "default") -> list[Any]:
    """The recorded calls with each `forget` batch replaced by the fixed list `forget` sends
    since ADR 0100, with the same parameters and `conversationFound`, after the read that
    answers it for a conversation. A forget batch is recognised by its first
    statement, Phase 1's DELETE_SCOPE_TOOL_CALLS. The fixture is not re-recorded: every other
    call, and the stores after each forget, must still be what it recorded (a store with no
    feature data loses nothing more)."""
    from neo4j_agent_memory import queries as Q
    from support.w0_recordings import batched_user_forget

    out = []
    for call in calls:
        if call[0] == "write_batch" and call[1] and call[1][0][0] == Q.DELETE_SCOPE_TOOL_CALLS:
            params = call[1][0][1]
            scope = Scope(params["userId"] or "", conversation_id=params["conversationId"])
            if scope.conversation_id is not None:
                # Since the review of 2026-11-27: one read of whether the store holds anything of
                # the conversation, and its answer sent with every statement (both scripts forget
                # a conversation that holds messages).
                out.append(["read", Q.FORGET_JOB, {"jobId": f"forget:{params['userId'] or ''}"}])
                out.append(["read", Q.FORGET_CONVERSATION_FOUND, params])
            sent = {**params, "conversationFound": True}
            call = ["write_batch", [[cypher, sent] for cypher in Q.forget_statements(scope)]]
            if scope.conversation_id is None:
                out.extend(batched_user_forget(call[1], recording))
                continue
        out.append(call)
    return out


async def test_off_means_unchanged(store, monkeypatch):
    recording = await record(store, monkeypatch)
    expected = expected_recording("default", FIXTURE, recording, "NAM_RECORD_OFF_FIXTURE")
    expected["calls"] = with_complete_forget(expected["calls"])
    assert_as_recorded(recording, expected)
