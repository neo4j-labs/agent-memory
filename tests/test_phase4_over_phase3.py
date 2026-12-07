"""Phase 4's surfaces over what `phase-3` holds since the merge of 2026-11-27: the sync facade
reaches the calls the protocol does not name yet (`record_decision`, `get_precedents`, ADR
0098), a run recorded through the trace decorator is a trace `record_decision` can rest on,
and `forget` through the facade removes everything of its scope, whatever the switches say
(ADR 0100). Both backends. No model."""

from __future__ import annotations

import pytest

from neo4j_agent_memory import Decision, Scope
from neo4j_agent_memory.api import MemoryAPI, SyncMemoryAPI
from neo4j_agent_memory.tracing import tool, traced
from phase4_support import BACKENDS, CONFIG, sync_memory

S = Scope("u1", conversation_id="c1")
U = Scope("u1")


@pytest.fixture(params=BACKENDS)
def kind(request):
    return request.param


def test_the_facade_records_and_finds_decisions_and_forgets_them(kind, tmp_path):
    sync = sync_memory(kind, tmp_path)
    try:
        assert isinstance(sync, SyncMemoryAPI) and isinstance(sync.memory, MemoryAPI)
        [message] = sync.remember(S, [{"role": "user", "content": "Book the night train to Vienna."}])

        @tool
        def book(train):
            return {"booked": train}

        @traced(sync, S, task="book a train")
        def agent(question):
            return book("night train")["booked"]

        assert agent("which train?") == "night train"
        [trace] = sync.reasoning.list_traces(S)  # the decorator's run
        decision = sync.reasoning.record_decision(
            S, chosen="the night train", alternatives=["a flight"], based_on=[message.id], trace_id=trace.id)
        assert isinstance(decision, Decision) and decision.conversation_id == "c1"
        found = sync.reasoning.get_precedents(U, "night train")
        assert [hit.id for hit in found.hits] == [decision.id]
        kept = sync.reasoning.record_decision(U, chosen="trains over flights", precedent=decision.id)
        sync.forget(S)  # every value off: the conversation's decision, trace and messages go
        assert [hit.id for hit in sync.reasoning.get_precedents(U, "night train").hits] == []
        assert [hit.id for hit in sync.reasoning.get_precedents(U, "trains").hits] == [kept.id]
        assert sync.short_term.get_conversation(S) is None
        sync.forget(U)
        assert sync.reasoning.get_precedents(U, "trains").hits == ()
    finally:
        sync.close()


def test_the_composed_guidance_reaches_a_sync_context(kind, tmp_path):
    """A phase-3 value set on the facade's Memory changes what its context returns, as on Memory."""
    sync = sync_memory(kind, tmp_path, config=CONFIG.with_values({
        "context.assemble": True, "context.guidance": True, "context.guidance_compose": True}))
    try:
        sync.remember(S, [{"role": "user", "content": "My budget is $6,200."}])
        context = sync.context("What is my budget?", U)
        assert context.sections[0].name == "guidance" and "6,200" in context.text
    finally:
        sync.close()
