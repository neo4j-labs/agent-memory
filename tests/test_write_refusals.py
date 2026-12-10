"""Writes that refuse leave the store as it was, and the rules of the conversations and ids they
name (docs/candidates/28-w0-foundations.md section 9): issue 23 (`set_decision_outcome`, ADR 0240),
issue 24 (a batch of messages all or nothing, ADR 0247), issue 33 (facts, preferences and decisions
create their conversation or refuse another user's, ADR 0248), refusals made before the write
(ADR 0255), and `ToolCallStatus` (ADR 0257)."""

from __future__ import annotations

import asyncio
import enum
import time
from dataclasses import replace
from datetime import datetime, timezone
from typing import Any

import pytest

from conftest import DIM, NEO4J_AUTH, NEO4J_DATABASE, NEO4J_URI, axis
from neo4j_agent_memory import (
    AgentMemoryError, EmbeddingConfig, Memory, MemoryConfig, NotFoundError, Scope, ScopeError, ToolCallStatus,
)
from neo4j_agent_memory.namespaces._ids import MAX_ID_CHARS
from neo4j_agent_memory.stores import Neo4jStore
from support.recording import dump, recording_memory, writes

T0 = datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)
ALICE = Scope("alice", conversation_id="alice-conv")
BOB_IN_ALICES = Scope("bob", conversation_id="alice-conv")
CONFIG = MemoryConfig(embedding=EmbeddingConfig(model="test-embedder", dimensions=DIM))


class Embedder:
    def __init__(self) -> None:
        self.texts: list[str] = []

    def embed_query(self, text: str) -> list[float]:
        self.texts.append(text)
        return axis(len(text) % DIM)


async def make(store: Any) -> Memory:
    return await recording_memory(store, Embedder(), CONFIG, T0)


# --- Issue 23: a decision's outcome alone --------------------------------------------------------


async def test_set_decision_outcome_changes_the_outcome_and_nothing_else(store):
    memory = await make(store)
    r = memory.reasoning
    first = await r.record_decision(ALICE, chosen="Casa do Rio", alternatives=["Hotel Avenida"], reason="by the river",
                                    outcome="booked", decision_id="d-1")
    changed = await r.set_decision_outcome(ALICE, "d-1", "cancelled")
    assert changed.outcome == "cancelled"
    assert (changed.alternatives, changed.reason, changed.text) == (
        ("Hotel Avenida",), "by the river", "Chose Casa do Rio over Hotel Avenida because by the river.")
    assert changed == replace(first, outcome="cancelled")
    assert (await r.set_decision_outcome(ALICE, "d-1", None)).outcome is None


async def test_record_decision_still_replaces_every_field(store):
    """Replace semantics are kept: fields left out are cleared."""
    memory = await make(store)
    r = memory.reasoning
    await r.record_decision(ALICE, chosen="Casa do Rio", alternatives=["Hotel Avenida"], reason="by the river",
                            outcome="booked", decision_id="d-1")
    again = await r.record_decision(ALICE, chosen="Casa do Rio", outcome="cancelled", decision_id="d-1")
    assert (again.alternatives, again.reason, again.text) == ((), None, "Chose Casa do Rio.")


async def test_set_decision_outcome_refuses_what_record_decision_refuses(store):
    memory = await make(store)
    r = memory.reasoning
    await r.record_decision(ALICE, chosen="Casa do Rio", decision_id="d-1")
    fact = await memory.long_term.add_fact(ALICE, "user", "HAS_BUDGET", "6200 euros")
    await store.write("CREATE (:Statement:Decision {id: 'd-stage', userId: 'alice', chosen: 'x', origin: 'distill'})", {})
    before = await dump(store)
    with pytest.raises(NotFoundError, match="no decision d-none in this scope"):
        await r.set_decision_outcome(ALICE, "d-none", "booked")
    with pytest.raises(NotFoundError, match="no decision d-1 in this scope"):  # another user's: not told from an unknown one
        await r.set_decision_outcome(Scope("bob"), "d-1", "booked")
    with pytest.raises(ValueError, match="written by a write stage"):
        await r.set_decision_outcome(ALICE, "d-stage", "booked")
    with pytest.raises(ValueError, match="a statement of another kind"):
        await r.set_decision_outcome(ALICE, fact.id, "booked")
    assert await dump(store) == before


# --- Issue 24 and ADR 0255: a batch of messages, all or nothing ----------------------------------


async def test_a_batch_with_an_id_of_another_conversation_writes_nothing(store):
    memory = await make(store)
    await memory.remember(Scope("alice", conversation_id="c1"), [{"id": "m-1", "role": "user", "content": "first, in c1"}])
    before = await dump(store)
    memory.store.calls.clear()
    with pytest.raises(ScopeError) as raised:
        await memory.remember(Scope("alice", conversation_id="c2"), [
            {"id": "m-new", "role": "user", "content": "new, in c2"},
            {"id": "m-1", "role": "user", "content": "clashing id, in c2"},
            {"id": "m-new2", "role": "user", "content": "also new, in c2"},
        ])
    assert str(raised.value) == "messages ['m-1'] belong to another conversation or scope; nothing was written"
    assert writes(memory) == []
    assert memory.embedder.texts == ["first, in c1"]  # refused before the batch was embedded
    assert await dump(store) == before  # c2 is not created either


async def test_a_batch_that_gives_one_id_twice_stores_the_last(store):
    """As always: within one batch the last message with an id is the one stored."""
    memory = await make(store)
    first, _, again = await memory.remember(ALICE, [{"id": "m-1", "role": "user", "content": "one"},
                                                    {"id": "m-2", "role": "user", "content": "two"},
                                                    {"id": "m-1", "role": "user", "content": "one again"}])
    assert first == again and again.content == "one again"
    assert [m.id for m in (await memory.short_term.get_conversation(ALICE)).messages] == ["m-1", "m-2"]


async def test_a_batch_that_gives_an_id_held_elsewhere_twice_names_it_once(store):
    memory = await make(store)
    await memory.remember(Scope("alice", conversation_id="c1"), [{"id": "m-1", "role": "user", "content": "in c1"}])
    with pytest.raises(ScopeError, match=r"^messages \['m-1'\] belong to another conversation or scope"):
        await memory.remember(ALICE, [{"id": "m-1", "role": "user", "content": "a"}, {"id": "m-1", "role": "user", "content": "b"}])


@pytest.mark.parametrize("value", [b"x", ["m"], ("m", 1), {"m": 1}, bytearray(b"y")])
async def test_a_message_id_that_is_a_collection_is_refused_before_anything_is_written(store, value):
    """On both engines alike: before, such an id raised a raw error, mostly after its message was
    written (bytes were stored on Neo4j)."""
    memory = await make(store)
    memory.store.calls.clear()
    with pytest.raises(TypeError, match=f"^id must be a string, got {type(value).__name__}"):
        await memory.remember(ALICE, [{"id": value, "role": "user", "content": "hello"}])
    with pytest.raises(TypeError, match=f"^message_id must be a string, got {type(value).__name__}"):
        await memory.short_term.add_message(ALICE, "user", "hello", message_id=value)
    assert memory.store.calls == []


class SlowEmbedder:
    """An embedder that takes a while, and lets other tasks run meanwhile."""

    async def async_embed_query(self, text: str) -> list[float]:
        await asyncio.sleep(0.3)
        return axis(1)

    def embed_query(self, text: str) -> list[float]:
        raise AssertionError("the asynchronous form is the one used")


async def test_writers_to_one_conversation_do_not_wait_on_each_others_embedder(store):
    memory = await recording_memory(store, SlowEmbedder(), CONFIG, T0)
    started = time.perf_counter()
    await asyncio.gather(*(memory.short_term.add_message(ALICE, "user", f"m{i}") for i in range(4)))
    assert time.perf_counter() - started < 0.9  # four embeddings of 0.3 s, at once; one after another is 1.2 s
    assert len((await memory.short_term.get_conversation(ALICE)).messages) == 4


@pytest.mark.parametrize("value, refusal", [("y" * (MAX_ID_CHARS + 1), f"is longer than {MAX_ID_CHARS} characters"),
                                            ("a\ud800b", "is not valid text: it holds a lone surrogate")])
async def test_a_message_id_the_stores_cannot_keep_as_given_is_refused(store, value, refusal):
    memory = await make(store)
    memory.store.calls.clear()
    with pytest.raises(ValueError, match=f"^id {refusal}"):
        await memory.remember(ALICE, [{"id": value, "role": "user", "content": "hello"}])
    with pytest.raises(ValueError, match=f"^message_id {refusal}"):
        await memory.short_term.add_message(ALICE, "user", "hello", message_id=value)
    assert memory.store.calls == []


async def test_message_ids_keep_what_they_accepted_before(store):
    """An empty message id makes a new one, and a number, a datetime or True is kept as given;
    `0` and `False`, empty values, make a new one: unchanged."""
    memory = await make(store)
    first, second, third, fourth, fifth, sixth = await memory.remember(ALICE, [
        {"id": "", "role": "user", "content": "a"},
        {"id": 7, "role": "user", "content": "b"},
        {"id": T0, "role": "user", "content": "c"},
        {"id": True, "role": "user", "content": "d"},
        {"id": 0, "role": "user", "content": "e"},
        {"id": False, "role": "user", "content": "f"},
    ])
    assert first.id and first.id != "" and (second.id, third.id, fourth.id) == (7, T0, True)
    assert fifth.id and fifth.id != 0 and sixth.id and sixth.id is not False


async def test_another_users_message_id_is_refused_the_same_way(store):
    memory = await make(store)
    await memory.remember(Scope("bob", conversation_id="b1"), [{"id": "m-1", "role": "user", "content": "bob's"}])
    before = await dump(store)
    with pytest.raises(ScopeError, match=r"^messages \['m-1'\] belong to another conversation or scope"):
        await memory.short_term.add_message(ALICE, "user", "alice's", message_id="m-1")
    assert await dump(store) == before


async def test_another_users_conversation_is_refused_before_the_write(store):
    memory = await make(store)
    await memory.remember(ALICE, [{"id": "a-1", "role": "user", "content": "alice's"}])
    before = await dump(store)
    memory.store.calls.clear()
    with pytest.raises(ScopeError, match=r"were not written to conversation alice-conv: the conversation or a message"):
        await memory.remember(BOB_IN_ALICES, [{"id": "b-1", "role": "user", "content": "bob's"}])
    assert writes(memory) == [] and memory.embedder.texts == ["alice's"]
    assert await dump(store) == before


async def test_a_trace_in_another_users_conversation_is_refused_before_the_embedding(store):
    memory = await make(store)
    await memory.remember(ALICE, [{"id": "a-1", "role": "user", "content": "alice's"}])
    before, embedded = await dump(store), list(memory.embedder.texts)
    memory.store.calls.clear()
    with pytest.raises(ScopeError, match="^conversation alice-conv belongs to another scope$"):
        await memory.reasoning.start_trace(BOB_IN_ALICES, "bob's task")
    assert writes(memory) == [] and memory.embedder.texts == embedded
    assert await dump(store) == before


# --- Two Memory objects at once: the refusals after the first check -------------------------------


@pytest.fixture
async def two_writers(store):
    """Two Memory objects over one store, the first with the slow embedder: on Neo4j each over
    its own connection, as two processes would be; on Relate, which has one writer per file,
    over the one store."""
    other = Neo4jStore.connect(NEO4J_URI, NEO4J_AUTH, NEO4J_DATABASE) if isinstance(store, Neo4jStore) else store
    first = await recording_memory(store, SlowEmbedder(), CONFIG, T0)
    second = Memory(other, Embedder(), CONFIG, clock=lambda: T0)
    try:
        yield first, second
    finally:
        if other is not store:
            await other.close()


async def test_a_conversation_created_while_the_task_is_embedded_refuses_the_trace(store, two_writers):
    """`start_trace` reads the conversation's owner before the task is embedded; when the other
    user creates it meanwhile, the write's own guard refuses it too: nothing is written."""
    first, second = two_writers
    started = asyncio.gather(first.reasoning.start_trace(Scope("bob", conversation_id="c-race"), "bob's task"))
    await asyncio.sleep(0.05)  # the refusal read has run; the embedding is still going
    await second.short_term.add_message(Scope("alice", conversation_id="c-race"), "user", "alice's")
    with pytest.raises(ScopeError, match="^conversation c-race belongs to another scope$"):
        await started
    assert await store.read("MATCH (rt:ReasoningTrace) RETURN rt.id AS id", {}) == []
    row = (await store.read("MATCH (c:Conversation {id: 'c-race'}) RETURN c.userId AS user", {}))[0]
    assert row["user"] == "alice"


async def test_an_id_taken_while_the_batch_is_embedded_refuses_the_batch(store, two_writers):
    """`add_message` reads the refusal before the batch is embedded, and MESSAGES_WRITE repeats
    the check at the write: an id another writer took meanwhile writes nothing (the conversation
    of the refused batch not created; the embedding is then spent)."""
    first, second = two_writers
    slow = asyncio.gather(first.short_term.add_message(Scope("alice", conversation_id="c1"), "user", "slow",
                                                       message_id="m-race"))
    await asyncio.sleep(0.05)  # the refusal read has run; the embedding is still going
    await second.short_term.add_message(Scope("alice", conversation_id="c2"), "user", "fast", message_id="m-race")
    with pytest.raises(ScopeError, match=r"messages \['m-race'\] were not written to conversation c1"):
        await slow
    stored = await store.read("MATCH (m:Message {id: 'm-race'}) RETURN m.conversationId AS conversation", {})
    assert [row["conversation"] for row in stored] == ["c2"]


async def test_a_message_resent_with_its_id_is_replaced(store):
    """The messages' same-id rule is unchanged: content and metadata replaced, place kept."""
    memory = await make(store)
    (first,) = await memory.remember(ALICE, [{"id": "a-1", "role": "user", "content": "draft"}])
    (again,) = await memory.remember(ALICE, [{"id": "a-1", "role": "user", "content": "corrected"}])
    assert (again.content, again.index) == ("corrected", first.index)


# --- Issue 33: facts, preferences and decisions in a conversation --------------------------------


async def test_another_users_conversation_is_refused_by_facts_preferences_and_decisions(store):
    memory = await make(store)
    await memory.remember(ALICE, [{"role": "user", "content": "hello"}])
    before = await dump(store)
    memory.store.calls.clear()
    for call in (memory.long_term.add_fact(BOB_IN_ALICES, "Bob", "LIKES", "tea"),
                 memory.long_term.add_preference(BOB_IN_ALICES, "drinks", "tea"),
                 memory.reasoning.record_decision(BOB_IN_ALICES, chosen="tea")):
        with pytest.raises(ScopeError) as raised:
            await call
        assert str(raised.value) == "conversation alice-conv belongs to another scope"
    assert writes(memory) == []
    assert await dump(store) == before


async def test_a_new_conversation_is_created_on_first_use_and_an_existing_one_is_not_touched(store):
    memory = await make(store)
    new = Scope("bob", conversation_id="bob-new")
    fact = await memory.long_term.add_fact(new, "Bob", "LIKES", "tea")
    assert fact.conversation_id == "bob-new"
    (listed,) = await memory.short_term.list_sessions(Scope("bob"))
    assert (listed.id, listed.user_id, listed.message_count) == ("bob-new", "bob", 0)
    await memory.remember(ALICE, [{"role": "user", "content": "hello"}])
    conversation = await memory.short_term.get_conversation(ALICE)
    await memory.long_term.add_preference(ALICE, "drinks", "coffee")
    await memory.reasoning.record_decision(ALICE, chosen="coffee")
    assert await memory.short_term.get_conversation(ALICE) == conversation  # its updatedAt included


async def test_a_decision_on_a_trace_takes_the_traces_conversation(store):
    memory = await make(store)
    trace = await memory.reasoning.start_trace(ALICE, "choose a drink")
    decision = await memory.reasoning.record_decision(Scope("alice"), chosen="tea", trace_id=trace.id)
    assert decision.conversation_id == "alice-conv"


# --- ADR 0255: add_entity refuses before writing -------------------------------------------------


async def chain(store: Any, memory: Memory) -> None:
    """Grace merged into Anna, and Anna merged into Ada: a chain of two, as no call of the library
    makes it (merges re-point earlier tombstones), written directly."""
    for name in ("Grace", "Anna", "Ada"):
        await memory.long_term.add_entity(ALICE, name, "person")
    ids = {e["name"]: e["id"] for e in await store.read("MATCH (e:Entity) RETURN e.name AS name, e.id AS id", {})}
    await store.write("MATCH (g:Entity {id: $g}), (a:Entity {id: $a}) SET g.mergedInto = $a, a.mergedInto = $ada",
                      {"g": ids["Grace"], "a": ids["Anna"], "ada": ids["Ada"]})


async def test_add_entity_refuses_a_merge_chain_before_writing(store):
    memory = await make(store)
    await chain(store, memory)
    before = await dump(store)
    memory.store.calls.clear()
    embedded = list(memory.embedder.texts)
    with pytest.raises(AgentMemoryError, match="itself merged into .*the update would reach a tombstone"):
        await memory.long_term.add_entity(ALICE, "Grace", "person", description="changed")
    assert writes(memory) == [] and memory.embedder.texts == embedded  # refused before the embedding too
    assert await dump(store) == before


async def test_add_entity_refuses_a_merge_into_a_missing_entity_before_writing(store):
    memory = await make(store)
    await memory.long_term.add_entity(ALICE, "Grace", "person")
    await store.write("MATCH (e:Entity {name: 'Grace'}) SET e.mergedInto = 'gone'", {})
    before = await dump(store)
    with pytest.raises(NotFoundError, match="no entity gone in this scope"):
        await memory.long_term.add_entity(ALICE, "Grace", "person", description="changed")
    assert await dump(store) == before


async def test_add_entity_still_updates_the_entity_a_name_was_merged_into(store):
    memory = await make(store)
    grace = await memory.long_term.add_entity(ALICE, "Grace", "person")
    anna = await memory.long_term.add_entity(ALICE, "Anna", "person")
    await memory.long_term.merge_duplicate_entities(ALICE, grace.id, anna.id)
    updated = await memory.long_term.add_entity(ALICE, "Grace", "person", description="my sister")
    assert (updated.id, updated.description) == (anna.id, "my sister")


# --- ADR 0257: ToolCallStatus ---------------------------------------------------------------------


class OwnStatus(enum.Enum):
    TIMEOUT = "timeout"


class Valued:
    """Not an enumeration: anything whose `value` is a status was accepted, and still is."""

    value = "pending"


async def test_record_tool_call_takes_a_tool_call_status_or_its_value(store):
    memory = await make(store)
    trace = await memory.reasoning.start_trace(ALICE, "task")
    step = await memory.reasoning.add_step(ALICE, trace.id)
    given = [ToolCallStatus.CANCELLED, "failure", OwnStatus.TIMEOUT, Valued()]
    for status in given:
        await memory.reasoning.record_tool_call(ALICE, step.id, "search", {}, status=status)
    rows = await store.read("MATCH (tc:ToolCall) RETURN tc.status AS status ORDER BY tc.createdAt", {})
    assert [row["status"] for row in rows] == ["cancelled", "failure", "timeout", "pending"]
    assert all(type(row["status"]) is str for row in rows)
    with pytest.raises(ValueError, match="status must be one of"):
        await memory.reasoning.record_tool_call(ALICE, step.id, "search", {}, status="done")

