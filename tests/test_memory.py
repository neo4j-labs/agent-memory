"""The core `Memory` verbs and namespaces: storing and reading messages, entities, facts and
preferences, the read-only store, id conflicts, scopes, and the argument and limit checks, on
both backends."""

from __future__ import annotations

import ast
import re
import tomllib
from dataclasses import fields
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from conftest import DIM
from neo4j_agent_memory import (
    EmbeddingLengthError,
    Memory,
    NotFoundError,
    ReadOnlyError,
    Scope,
    ScopeError,
)
from support.recording import dump

ALICE = Scope("alice", conversation_id="c-alice")
BOB = Scope("bob", conversation_id="c-bob")
WORDS = ["budget", "travel", "python", "weather", "pizza", "alice", "acme"]


class VocabEmbedder:
    """Each known word is an axis; a text embeds as the sum of its words.
    Unknown text lands on the last axis. Counts its calls."""

    def __init__(self, dimensions: int = DIM) -> None:
        self.dimensions = dimensions
        self.calls = 0

    def embed_query(self, text: str) -> list[float]:
        self.calls += 1
        vector = [0.0] * self.dimensions
        for word in text.lower().replace("?", " ").split():
            if word in WORDS:
                vector[WORDS.index(word)] += 1.0
        if not any(vector):
            vector[-1] = 1.0
        return vector


@pytest.fixture
async def memory(store, config):
    m = Memory(store, embedder=VocabEmbedder(), config=config)
    await m.setup()
    return m


async def count(store, cypher: str) -> int:
    return (await store.read(cypher, {}))[0]["n"]


# --- Short-term memory -------------------------------------------------------------


async def test_messages_keep_insertion_order_when_timestamps_tie(store, config):
    tick = datetime(2026, 1, 1, tzinfo=timezone.utc)
    memory = Memory(store, config=config, clock=lambda: tick)
    await memory.setup()
    for i in range(5):
        await memory.short_term.add_message(ALICE, "user", f"message {i}")
    conversation = await memory.short_term.get_conversation(ALICE)
    assert [m.content for m in conversation.messages] == [f"message {i}" for i in range(5)]
    assert [m.index for m in conversation.messages] == list(range(5))
    recent = await memory.short_term.get_conversation(ALICE, limit=2)
    assert [m.content for m in recent.messages] == ["message 3", "message 4"]


async def test_messages_order_by_when_they_were_said(memory):
    now = datetime.now(timezone.utc)
    await memory.remember(ALICE, [{"role": "user", "content": "second", "created_at": now}])
    await memory.remember(ALICE, [{"role": "user", "content": "first", "created_at": now - timedelta(hours=1)}])
    conversation = await memory.short_term.get_conversation(ALICE)
    assert [m.content for m in conversation.messages] == ["first", "second"]


async def test_metadata_round_trips_and_no_message_chain_is_written(memory, store):
    metadata = {"tags": ["a", "b"], "nested": {"deep": 1}, "flag": True}
    [message] = await memory.remember(ALICE, [{"role": "assistant", "content": "hi", "metadata": metadata}])
    assert message.metadata == metadata
    assert (await memory.short_term.get_conversation(ALICE)).messages[0].metadata == metadata
    await memory.remember(ALICE, [{"role": "user", "content": "again"}])
    assert await count(store, "MATCH ()-[r]->() WHERE type(r) IN ['NEXT_MESSAGE', 'FIRST_MESSAGE'] RETURN count(r) AS n") == 0


@pytest.mark.w0_exit
async def test_replaying_a_write_changes_nothing(memory, store):
    batch = [{"role": "user", "content": "one", "id": "m-1"}, {"role": "user", "content": "two", "id": "m-2"}]
    first = await memory.remember(ALICE, batch)
    before = await dump(store)
    indexes = await store.read("SHOW INDEXES YIELD name, type, labelsOrTypes, properties RETURN *", {})
    again = await memory.remember(ALICE, batch)
    assert [(m.id, m.index) for m in again] == [(m.id, m.index) for m in first] == [("m-1", 0), ("m-2", 1)]
    assert await count(store, "MATCH (m:Message) RETURN count(m) AS n") == 2
    assert await dump(store) == before
    assert await store.read("SHOW INDEXES YIELD name, type, labelsOrTypes, properties RETURN *", {}) == indexes


async def test_another_users_conversation_is_refused(memory):
    await memory.remember(ALICE, [{"role": "user", "content": "mine"}])
    intruder = Scope("bob", conversation_id=ALICE.conversation_id)
    with pytest.raises(ScopeError):
        await memory.remember(intruder, [{"role": "user", "content": "not yours"}])
    with pytest.raises(ScopeError):
        await memory.reasoning.start_trace(intruder, "snoop")
    assert await memory.short_term.get_conversation(intruder) is None
    assert [m.content for m in (await memory.short_term.get_conversation(ALICE)).messages] == ["mine"]


async def test_reads_stay_in_the_users_scope(memory):
    await memory.remember(ALICE, [{"role": "user", "content": "alice budget"}])
    await memory.remember(BOB, [{"role": "user", "content": "bob budget"}])
    await memory.long_term.add_entity(Scope("bob"), "Acme", "ORGANIZATION")
    assert [c.id for c in await memory.short_term.list_sessions(Scope("alice"))] == ["c-alice"]
    hits = (await memory.search("budget", Scope("alice"), kinds=["message", "entity"])).items()
    assert [h.content for h in hits] == ["alice budget"]
    assert await memory.long_term.get_entity_by_name(Scope("alice"), "Acme") is None
    assert await memory.short_term.delete_message(Scope("alice"), hits[0].id) is True
    bob_message = (await memory.short_term.get_conversation(BOB)).messages[0]
    assert await memory.short_term.delete_message(Scope("alice"), bob_message.id) is False


async def test_deleting_a_conversation_and_a_user(memory, store):
    other = Scope("alice", conversation_id="c-other")
    await memory.remember(ALICE, [{"role": "user", "content": "budget"}])
    await memory.remember(other, [{"role": "user", "content": "travel"}])
    await memory.remember(BOB, [{"role": "user", "content": "bob"}])
    trace = await memory.reasoning.start_trace(ALICE, "plan")
    step = await memory.reasoning.add_step(ALICE, trace.id, thought="think")
    await memory.reasoning.record_tool_call(ALICE, step.id, "calc", {"x": 1})
    await memory.long_term.add_fact(ALICE, "alice", "LIKES", "budgets")  # recorded in c-alice
    await memory.long_term.add_entity(Scope("alice"), "Acme", "ORGANIZATION")

    await memory.short_term.clear_session(ALICE)
    assert await memory.short_term.get_conversation(ALICE) is None
    for label in ("ReasoningTrace", "AgentStep", "ToolCall", "Statement"):
        assert await count(store, f"MATCH (n:{label}) RETURN count(n) AS n") == 0, label
    assert len((await memory.short_term.get_conversation(other)).messages) == 1
    assert await memory.long_term.get_entity_by_name(Scope("alice"), "Acme") is not None

    await memory.forget(Scope("alice"))
    assert await memory.short_term.list_sessions(Scope("alice")) == []
    assert await memory.long_term.get_entity_by_name(Scope("alice"), "Acme") is None
    assert len((await memory.short_term.get_conversation(BOB)).messages) == 1


def test_the_removal_verb_is_forget_and_delete_is_gone():
    """ADR 0080: the top-level verb is `forget`, with no `delete` alias; the
    namespaces keep the compliance kit's method names."""
    from neo4j_agent_memory import Memory as Facade
    from neo4j_agent_memory.memory import LongTermMemory, ReasoningMemory, ShortTermMemory

    assert callable(getattr(Facade, "forget", None))
    assert not hasattr(Facade, "delete")
    public = {name for name in dir(Facade) if not name.startswith("_")}
    assert not {name for name in public if name.startswith("delete")}
    assert callable(getattr(ShortTermMemory, "delete_message", None))
    assert callable(getattr(ShortTermMemory, "clear_session", None))
    for namespace in (ShortTermMemory, LongTermMemory, ReasoningMemory):
        assert not hasattr(namespace, "forget"), namespace.__name__


async def test_read_only_refuses_every_write(store, config):
    writer = Memory(store, config=config)
    await writer.setup()
    await writer.remember(ALICE, [{"role": "user", "content": "hello"}])
    embedder = VocabEmbedder()
    reader = Memory(store, embedder=embedder, config=config, read_only=True)
    await reader.setup()
    attempts = [
        reader.remember(ALICE, [{"role": "user", "content": "x"}]),
        reader.short_term.add_message(ALICE, "user", "x"),
        reader.short_term.delete_message(ALICE, "anything"),
        reader.short_term.clear_session(ALICE),
        reader.forget(Scope("alice")),
        reader.long_term.add_entity(ALICE, "Acme", "ORGANIZATION"),
        reader.long_term.add_fact(ALICE, "a", "b", "c"),
        reader.long_term.add_preference(ALICE, "food", "pizza"),
        reader.long_term.add_relationship(ALICE, "e1", "e2", "KNOWS"),
        reader.long_term.merge_duplicate_entities(ALICE, "e1", "e2"),
        reader.reasoning.start_trace(ALICE, "task"),
        reader.reasoning.add_step(ALICE, "t1", thought="x"),
        reader.reasoning.record_tool_call(ALICE, "s1", "tool", {}),
        reader.reasoning.complete_trace(ALICE, "t1"),
    ]
    for attempt in attempts:
        with pytest.raises(ReadOnlyError):
            await attempt
    assert embedder.calls == 0
    assert [m.content for m in (await reader.short_term.get_conversation(ALICE)).messages] == ["hello"]


async def test_a_write_before_setup_is_refused_and_leaves_the_store_usable(store, config):
    """A write to a store with no schema record says to call setup() first and writes
    nothing, so setup() still creates the schema and the write then succeeds."""
    from neo4j_agent_memory import SchemaError

    memory = Memory(store, VocabEmbedder(), config)
    with pytest.raises(SchemaError, match=r"call setup\(\) before"):
        await memory.remember(ALICE, [{"role": "user", "content": "my budget is 6200"}])
    with pytest.raises(SchemaError, match=r"call setup\(\) before"):
        await memory.long_term.add_entity(ALICE, "Acme", "ORGANIZATION")
    assert (await store.read("MATCH (n) RETURN count(n) AS n", {}))[0]["n"] == 0
    assert (await memory.setup()).action == "created"
    assert len(await memory.remember(ALICE, [{"role": "user", "content": "my budget is 6200"}])) == 1
    # Another Memory over another store object, never given setup(), reads the schema record and writes.
    other = Memory(CountingStore(store), VocabEmbedder(), config)
    await other.long_term.add_fact(ALICE, "Alice", "HAS_BUDGET", "6200")


async def test_read_only_setup_does_not_create_a_schema(store, config):
    with pytest.raises(ReadOnlyError):
        await Memory(store, config=config, read_only=True).setup()


async def test_a_wrong_length_embedding_is_refused_before_the_write(store, config):
    memory = Memory(store, embedder=VocabEmbedder(DIM + 1), config=config)
    await memory.setup()
    with pytest.raises(EmbeddingLengthError):
        await memory.remember(ALICE, [{"role": "user", "content": "budget"}])
    with pytest.raises(EmbeddingLengthError):
        await memory.long_term.add_entity(ALICE, "Acme", "ORGANIZATION")
    assert await count(store, "MATCH (n) WHERE NOT n:PipelineMeta RETURN count(n) AS n") == 0


# --- Search --------------------------------------------------------------------------


async def test_search_names_the_legs_that_did_not_run(store, config):
    memory = Memory(store, config=config)
    await memory.setup()
    await memory.remember(ALICE, [{"role": "user", "content": "my budget"}])
    result = await memory.search("budget", ALICE, kinds=["message", "trace"])
    assert [h.item.content for h in result.hits] == ["my budget"]
    legs = {(leg.kind, leg.leg): leg for leg in result.legs}
    assert legs[("message", "vector")].status == "skipped" and "embedder" in legs[("message", "vector")].reason
    assert legs[("message", "fulltext")].status == "ran" and legs[("message", "fulltext")].hits == 1
    assert legs[("trace", "fulltext")].status == "ran" and legs[("trace", "fulltext")].hits == 0

    nothing = await memory.search("?!", ALICE, kinds=["message"])
    assert nothing.hits == () and nothing.legs[1].status == "skipped" and "letters" in nothing.legs[1].reason

    off = Memory(store, embedder=VocabEmbedder(), config=config.with_values({"search.vector": False}))
    assert (await off.search("budget", ALICE, kinds=["message"])).legs[0].status == "off"


async def test_the_vector_leg_filters_inside_the_index(memory):
    # Bob's messages sit right on the query vector; Alice's are further away.
    await memory.remember(BOB, [{"role": "user", "content": "budget"} for _ in range(30)])
    await memory.remember(ALICE, [{"role": "user", "content": "budget travel"}, {"role": "user", "content": "budget python"}])
    result = await memory.search("zzz budget", ALICE, kinds=["message"], k=2)
    vector = [h for h in result.hits if "vector" in h.scores]
    assert len(vector) == 2 and all(h.item.user_id == "alice" for h in result.hits)


async def test_hits_record_their_legs_and_threshold_applies_to_vector_scores(memory):
    await memory.remember(ALICE, [{"role": "user", "content": "budget"}, {"role": "user", "content": "weather report"}])
    result = await memory.search("budget", ALICE, kinds=["message"])
    by_content = {h.item.content: h for h in result.hits}
    assert set(by_content["budget"].legs) == {"vector", "fulltext"}
    assert by_content["budget"].scores["vector"] == pytest.approx(1.0)
    assert by_content["weather report"].legs == ("vector",)  # orthogonal: cosine score 0.5
    strict = await memory.search("budget", ALICE, kinds=["message"], threshold=0.9)
    assert [h.item.content for h in strict.hits] == ["budget"]
    assert (await memory.search("budget", ALICE, kinds=["message"], k=1)).hits[0].item.content == "budget"


# --- Long-term memory ---------------------------------------------------------------


async def test_entities_merge_on_type_and_normalised_name(memory):
    scope = Scope("alice")
    acme = await memory.long_term.add_entity(scope, "Acme Corp", "ORGANIZATION")
    again = await memory.long_term.add_entity(scope, "acme", "organization", description="Makes anvils")
    assert again.id == acme.id and again.name == "Acme Corp" and again.aliases == ("acme",)
    assert again.description == "Makes anvils" and again.key == "alice|organization|acme"
    mercury = await memory.long_term.add_entity(scope, "Mercury", "OBJECT")
    planet = await memory.long_term.add_entity(scope, "Mercury", "LOCATION")
    assert mercury.id != planet.id
    assert (await memory.long_term.get_entity_by_name(scope, "acme")).id == acme.id
    # Only the description says "anvils", so only the fulltext leg can tell.
    hits = (await memory.long_term.search_entities(scope, "anvils")).hits
    assert [h.id for h in hits if "fulltext" in h.legs] == [acme.id]


async def test_relationships_are_typed_or_fall_back_as_nams_writes_them(memory, store):
    scope = Scope("alice")
    alice = await memory.long_term.add_entity(scope, "Alice", "PERSON")
    acme = await memory.long_term.add_entity(scope, "Acme", "ORGANIZATION")
    works = await memory.long_term.add_relationship(scope, alice.id, acme.id, "works at", properties={"confidence": 0.8})
    assert (works.type, works.predicate, works.name, works.properties["confidence"]) == ("WORKS_AT", None, "WORKS_AT", 0.8)
    near = await memory.long_term.add_relationship(scope, alice.id, acme.id, "LOCATED_AT")
    assert (near.type, near.predicate, near.name) == ("RELATED_TO", "located_at", "LOCATED_AT")
    assert (await memory.long_term.add_relationship(scope, alice.id, acme.id, "WORKS_AT")).id == works.id
    rows = await store.read("MATCH (:Entity)-[r]->(:Entity) RETURN type(r) AS t, r.predicate AS p ORDER BY t", {})
    assert rows == [{"t": "RELATED_TO", "p": "located_at"}, {"t": "WORKS_AT", "p": None}]
    with pytest.raises(ValueError):
        await memory.long_term.add_relationship(scope, alice.id, acme.id, "KNOWS", properties={"id": "x"})
    with pytest.raises(NotFoundError):
        await memory.long_term.add_relationship(scope, alice.id, "missing", "KNOWS")
    with pytest.raises(NotFoundError):
        await memory.long_term.add_relationship(Scope("bob"), alice.id, acme.id, "KNOWS")


async def test_related_entities_follow_depth_and_type(memory):
    scope = Scope("alice")
    a, b, c = [await memory.long_term.add_entity(scope, n, "PERSON") for n in ("Ann", "Ben", "Cat")]
    await memory.long_term.add_relationship(scope, a.id, b.id, "KNOWS")
    await memory.long_term.add_relationship(scope, b.id, c.id, "WORKS_WITH")  # fallback
    related = memory.long_term.get_related_entities
    assert [e.name for e in await related(scope, a.id)] == ["Ben"]
    assert [e.name for e in await related(scope, a.id, depth=2)] == ["Ben", "Cat"]
    assert [e.name for e in await related(scope, c.id)] == ["Ben"]  # either direction
    assert [e.name for e in await related(scope, a.id, relationship_type="KNOWS", depth=2)] == ["Ben"]
    assert [e.name for e in await related(scope, b.id, relationship_type="Works_With")] == ["Cat"]
    assert [e.name for e in await related(scope, b.id, relationship_type="RELATED_TO")] == ["Cat"]
    with pytest.raises(ValueError):
        await related(scope, a.id, depth=4)


async def test_merging_entities_moves_relationships_and_keeps_a_tombstone(memory):
    scope = Scope("alice")
    alice = await memory.long_term.add_entity(scope, "Alice Johnson", "PERSON")
    dup = await memory.long_term.add_entity(scope, "A. Johnson", "PERSON")
    acme = await memory.long_term.add_entity(scope, "Acme", "ORGANIZATION")
    sf = await memory.long_term.add_entity(scope, "San Francisco", "LOCATION")
    await memory.long_term.add_relationship(scope, dup.id, acme.id, "WORKS_AT")
    await memory.long_term.add_relationship(scope, sf.id, dup.id, "HOME_OF")
    merged = await memory.long_term.merge_duplicate_entities(scope, dup.id, alice.id, canonical_name="Alice J.")
    assert merged.id == alice.id and merged.canonical_name == "Alice J." and merged.aliases == ("A. Johnson",)
    assert [e.name for e in await memory.long_term.get_related_entities(scope, alice.id)] == ["Acme", "San Francisco"]
    assert [e.name for e in await memory.long_term.get_related_entities(scope, sf.id)] == ["Alice Johnson"]
    assert (await memory.long_term.get_entity(scope, dup.id)).merged_into == alice.id
    assert (await memory.long_term.get_entity_by_name(scope, "A. Johnson")).id == alice.id
    assert (await memory.long_term.add_entity(scope, "A Johnson", "PERSON")).id == alice.id  # follows the tombstone
    with pytest.raises(ValueError):
        await memory.long_term.merge_duplicate_entities(scope, dup.id, alice.id)


async def test_facts_and_preferences_are_statements(memory, store):
    scope = Scope("alice")
    fact = await memory.long_term.add_fact(scope, "Alice", "WORKS_AT", "Acme")
    assert fact.text == "Alice works at Acme"
    await memory.long_term.add_preference(scope, "food", "Likes pizza", context="lunch")
    await memory.long_term.add_preference(scope, "travel", "Likes pizza in Rome")
    labels = await store.read("MATCH (s:Statement) RETURN labels(s) AS l ORDER BY s.text", {})
    assert [sorted(row["l"]) for row in labels] == [["Fact", "Statement"], ["Preference", "Statement"], ["Preference", "Statement"]]
    food = (await memory.long_term.search_preferences(scope, "pizza", category="food")).items()
    assert [(p.preference, p.context) for p in food] == [("Likes pizza", "lunch")]
    assert len((await memory.long_term.search_preferences(scope, "pizza")).items()) == 2
    assert [f.id for f in (await memory.long_term.search_facts(scope, "acme")).items()] == [fact.id]
    assert (await memory.long_term.search_facts(Scope("bob"), "acme")).hits == ()


# --- Reasoning memory ---------------------------------------------------------------


async def test_a_trace_records_steps_and_tool_calls(memory):
    trace = await memory.reasoning.start_trace(ALICE, "plan the budget", session_id="s-1")
    assert (trace.session_id, trace.completed_at, trace.success) == ("s-1", None, None)
    steps = [await memory.reasoning.add_step(ALICE, trace.id, thought=f"step {i}") for i in range(3)]
    assert [s.step_number for s in steps] == [1, 2, 3]
    call = await memory.reasoning.record_tool_call(
        ALICE, steps[0].id, "calc", {"a": [1, 2]}, result={"sum": 3}, duration_ms=7
    )
    assert (call.arguments, call.result, call.status, call.duration_ms) == ({"a": [1, 2]}, {"sum": 3}, "success", 7)
    await memory.reasoning.record_tool_call(ALICE, steps[0].id, "calc", {}, status="timeout", error="slow")
    await memory.reasoning.record_tool_call(ALICE, steps[1].id, "calc", {}, status="cancelled")
    done = await memory.reasoning.complete_trace(ALICE, trace.id, outcome="balanced", success=True)
    assert done.success is True and done.completed_at is not None
    full = await memory.reasoning.get_trace_with_steps(ALICE, trace.id)
    assert [len(s.tool_calls) for s in full.steps] == [2, 1, 0]
    [stats] = await memory.reasoning.get_tool_stats(ALICE)
    assert (stats.total_calls, stats.successful_calls, stats.failed_calls, stats.avg_duration_ms) == (3, 1, 1, 7.0)
    assert await memory.reasoning.get_trace_with_steps(Scope("bob"), trace.id) is None
    with pytest.raises(NotFoundError):
        await memory.reasoning.add_step(Scope("bob"), trace.id, thought="intrude")
    with pytest.raises(NotFoundError):
        await memory.reasoning.record_tool_call(ALICE, "no-such-step", "calc", {})
    with pytest.raises(ValueError):
        await memory.reasoning.record_tool_call(ALICE, steps[0].id, "calc", {}, status="exploded")


async def test_tool_stats_count_only_the_scopes_conversation_and_sessions_stay_user_wide(memory):
    """With a scope that names a conversation, get_tool_stats counts that conversation's
    tool calls only, as list_traces narrows to it; list_sessions lists every conversation of the
    user whatever the scope names."""
    for conversation, tool in (("c1", "search"), ("c2", "calc")):
        scope = Scope("alice", conversation_id=conversation)
        await memory.short_term.add_message(scope, "user", f"hello from {conversation}")
        trace = await memory.reasoning.start_trace(scope, f"task in {conversation}")
        step = await memory.reasoning.add_step(scope, trace.id, thought="think")
        await memory.reasoning.record_tool_call(scope, step.id, tool, {})
    c1 = Scope("alice", conversation_id="c1")
    assert [s.name for s in await memory.reasoning.get_tool_stats(c1)] == ["search"]
    assert [s.name for s in await memory.reasoning.get_tool_stats(c1, "calc")] == []
    assert [s.name for s in await memory.reasoning.get_tool_stats(Scope("alice"))] == ["calc", "search"]
    assert [t.task for t in await memory.reasoning.list_traces(c1)] == ["task in c1"]
    assert sorted(c.id for c in await memory.short_term.list_sessions(c1)) == ["c1", "c2"]


async def test_traces_list_by_conversation_and_search_by_task(memory):
    other = Scope("alice", conversation_id="c-other")
    first = await memory.reasoning.start_trace(ALICE, "plan the travel budget")
    await memory.reasoning.start_trace(other, "check the weather")
    await memory.reasoning.complete_trace(ALICE, first.id, success=True)
    assert [t.id for t in await memory.reasoning.list_traces(ALICE)] == [first.id]
    assert len(await memory.reasoning.list_traces(Scope("alice"))) == 2
    similar = await memory.reasoning.get_similar_traces(Scope("alice"), "budget travel", limit=5)
    assert [t.id for t in similar.items()] == [first.id]  # the weather trace never succeeded
    assert similar.hits[0].legs == ("vector", "fulltext")
    anything = await memory.reasoning.get_similar_traces(Scope("alice"), "budget travel", success_only=False)
    assert len(anything.items()) == 2
    plain = await Memory(memory.store, None, memory.config).search("budget travel", Scope("alice"), kinds=["trace"])
    assert [hit.id for hit in plain.hits] == [first.id] and plain.hits[0].legs == ("fulltext",)


# --- Regression checks --------------------------------------------------------------


@pytest.mark.parametrize(
    "first, second",
    [
        # user 'a|b' type 'person' vs user 'a' type 'b|person', same name
        ((Scope("a|b"), "x", "person"), (Scope("a"), "x", "b|person")),
        # user 'a' name 'b|c' type 't' vs user 'a|t' name 'c' type 'b'
        ((Scope("a"), "b|c", "t"), (Scope("a|t"), "c", "b")),
    ],
)
async def test_one_users_entity_cannot_be_overwritten_by_another_through_a_key_collision(memory, first, second):
    owner, name, kind = first
    mine = await memory.long_term.add_entity(owner, name, kind, description="the owner's secret")
    other_scope, other_name, other_kind = second
    theirs = await memory.long_term.add_entity(other_scope, other_name, other_kind, description="written by the other user")
    assert theirs.id != mine.id and theirs.key != mine.key and theirs.user_id == other_scope.user_id
    again = await memory.long_term.get_entity(owner, mine.id)
    assert (again.description, again.aliases) == ("the owner's secret", ())


async def test_an_entity_write_never_changes_another_users_entity_with_the_same_key(memory, store):
    from neo4j_agent_memory import queries as Q

    mine = await memory.long_term.add_entity(Scope("alice"), "Acme", "ORGANIZATION", description="alice's")
    params = {**Scope("bob").params(), "now": datetime.now(timezone.utc), "entities": [
        {"key": mine.key, "id": "other", "name": "ACME", "normName": "acme", "type": "ORGANIZATION",
         "description": "bob's", "embedding": None}
    ]}
    await store.write(Q.ENTITIES_WRITE, params)
    again = await memory.long_term.get_entity(Scope("alice"), mine.id)
    assert (again.description, again.aliases, again.updated_at) == ("alice's", (), mine.updated_at)


async def test_redelivering_a_message_keeps_its_place_and_its_processing_status(store, config):
    ticks = iter(datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(minutes=i) for i in range(10))
    memory = Memory(store, config=config, clock=lambda: next(ticks))
    await memory.setup()
    for i in (1, 2, 3):
        await memory.remember(ALICE, [{"role": "user", "content": f"m{i}", "id": f"m{i}"}])
    await store.write("MATCH (m:Message {id: 'm1'}) SET m.extractionStatus = 'done'", {})
    before = await memory.short_term.get_conversation(ALICE)

    again = await memory.remember(ALICE, [{"role": "user", "content": "m1", "id": "m1"}])

    after = await memory.short_term.get_conversation(ALICE)
    assert [m.id for m in after.messages] == ["m1", "m2", "m3"]
    assert after.messages == before.messages and again[0] == before.messages[0]
    rows = await store.read("MATCH (m:Message {id: 'm1'}) RETURN m.extractionStatus AS s, m.ingestedAt AS at", {})
    assert rows == [{"s": "done", "at": datetime(2026, 1, 1, tzinfo=timezone.utc)}]


async def test_an_explicit_created_at_on_redelivery_is_applied(memory):
    said = datetime(2025, 5, 1, tzinfo=timezone.utc)
    await memory.remember(ALICE, [{"role": "user", "content": "a", "id": "m-1"}])
    again = await memory.remember(ALICE, [{"role": "user", "content": "a", "id": "m-1", "created_at": said}])
    assert again[0].created_at == said


async def test_adding_a_merged_entity_by_name_updates_the_entity_it_was_merged_into(memory):
    scope = Scope("alice")
    bob = await memory.long_term.add_entity(scope, "Bob", "PERSON")
    robert = await memory.long_term.add_entity(scope, "Robert", "PERSON")
    await memory.long_term.merge_duplicate_entities(scope, bob.id, robert.id)
    updated = await memory.long_term.add_entity(scope, "Bob", "PERSON", description="new description")
    assert (updated.id, updated.description) == (robert.id, "new description")
    assert (await memory.long_term.get_entity(scope, robert.id)).description == "new description"
    assert (await memory.long_term.get_entity(scope, bob.id)).description is None  # the tombstone is untouched
    hits = (await memory.long_term.search_entities(scope, "description")).hits
    assert [h.id for h in hits] == [robert.id]


async def test_a_merge_repoints_earlier_tombstones_so_updates_reach_the_live_entity(memory):
    scope = Scope("alice")
    a, b, c = [await memory.long_term.add_entity(scope, n, "PERSON") for n in ("Al", "Albert", "Bert")]
    await memory.long_term.merge_duplicate_entities(scope, a.id, b.id)
    await memory.long_term.merge_duplicate_entities(scope, b.id, c.id)
    assert (await memory.long_term.get_entity(scope, a.id)).merged_into == c.id
    updated = await memory.long_term.add_entity(scope, "Al", "PERSON", description="reaches Bert")
    assert (updated.id, updated.description) == (c.id, "reaches Bert")


async def test_a_relationship_to_a_merged_entity_is_refused_and_not_written(memory, store):
    scope = Scope("alice")
    bob = await memory.long_term.add_entity(scope, "Bob", "PERSON")
    robert = await memory.long_term.add_entity(scope, "Robert", "PERSON")
    acme = await memory.long_term.add_entity(scope, "Acme", "ORGANIZATION")
    await memory.long_term.merge_duplicate_entities(scope, bob.id, robert.id)
    for source, target in ((bob.id, acme.id), (acme.id, bob.id)):
        with pytest.raises(ValueError, match=f"merged into {robert.id}"):
            await memory.long_term.add_relationship(scope, source, target, "KNOWS")
    assert await count(store, "MATCH (:Entity)-[r]-(:Entity) RETURN count(r) AS n") == 0


async def test_the_relationship_writes_skip_a_merged_end(memory, store):
    from neo4j_agent_memory import queries as Q

    scope = Scope("alice")
    bob = await memory.long_term.add_entity(scope, "Bob", "PERSON")
    robert = await memory.long_term.add_entity(scope, "Robert", "PERSON")
    acme = await memory.long_term.add_entity(scope, "Acme", "ORGANIZATION")
    await memory.long_term.merge_duplicate_entities(scope, bob.id, robert.id)
    row = {"sourceId": bob.id, "targetId": acme.id, "type": "KNOWS", "predicate": "pals", "id": "r", "method": "x", "props": {}}
    for statement in (Q.RELATIONSHIPS_WRITE, Q.RELATED_TO_WRITE):
        await store.write(statement, {**scope.params(), "now": datetime.now(timezone.utc), "relationships": [row]})
    assert await count(store, "MATCH (:Entity)-[r]-(:Entity) RETURN count(r) AS n") == 0


async def test_deleting_a_message_needs_the_scopes_conversation(memory):
    [message] = await memory.remember(ALICE, [{"role": "user", "content": "keep me"}])
    elsewhere = Scope("alice", conversation_id="c-other")
    assert await memory.short_term.delete_message(elsewhere, message.id) is False
    assert [m.id for m in (await memory.short_term.get_conversation(ALICE)).messages] == [message.id]
    assert await memory.short_term.delete_message(Scope("alice"), message.id) is True  # no conversation: user-wide


async def test_the_threshold_also_removes_a_rejected_hit_from_the_fulltext_leg(memory):
    await memory.remember(ALICE, [{"role": "user", "content": "budget travel python weather"}])
    # The vector leg scores it about 0.75 for "budget"; the fulltext leg matches the word.
    loose = await memory.search("budget", ALICE, kinds=["message"])
    assert set(loose.hits[0].legs) == {"vector", "fulltext"}
    strict = await memory.search("budget", ALICE, kinds=["message"], threshold=0.9)
    assert strict.hits == ()
    vector = next(leg for leg in strict.legs if leg.leg == "vector")
    assert (vector.hits, vector.thresholded) == (0, 1)


async def test_tool_payloads_round_trip_and_raw_strings_are_returned_unchanged(memory, store):
    trace = await memory.reasoning.start_trace(ALICE, "task")
    step = await memory.reasoning.add_step(ALICE, trace.id, thought="t")
    as_text = await memory.reasoning.record_tool_call(ALICE, step.id, "calc", "42", result="true")
    as_values = await memory.reasoning.record_tool_call(ALICE, step.id, "calc", 42, result=None)
    assert (as_text.arguments, as_text.result) == ("42", "true")
    assert (as_values.arguments, as_values.result) == (42, None)
    # A tool call written the way NAMS's OTel ingest writes it: raw strings, no marker.
    await store.write(
        "MATCH (s:AgentStep {id: $step}) CREATE (s)-[:USED_TOOL]->(:ToolCall {id: 'nams-tc', stepId: $step, "
        "toolName: 'calc', input: '42', output: 'null', status: 'success', createdAt: $now})",
        {"step": step.id, "now": datetime.now(timezone.utc)},
    )
    trace = await memory.reasoning.get_trace_with_steps(ALICE, trace.id)
    raw = next(c for c in trace.steps[0].tool_calls if c.id == "nams-tc")
    assert (raw.arguments, raw.result) == ("42", "null")


def test_reconcile_and_summarize_configs_are_exported():
    """Exported like the other sections."""
    import neo4j_agent_memory as package
    from neo4j_agent_memory import MemoryConfig, ReconcileConfig, SummarizeConfig

    assert {"ReconcileConfig", "SummarizeConfig"} <= set(package.__all__)
    assert type(MemoryConfig().reconcile) is ReconcileConfig and type(MemoryConfig().summarize) is SummarizeConfig


def test_package_exports_resolve_once_and_are_documented():
    import neo4j_agent_memory as package

    exports = set(package.__all__)
    assert len(exports) == len(package.__all__)
    for name in exports:
        assert getattr(package, name) is not None, name

    tools = Path(__file__).resolve().parents[1] / "docs" / "tools"
    api = tomllib.loads((tools / "api_reference_notes.toml").read_text(encoding="utf-8"))
    sections = tomllib.loads((tools / "configuration_notes.toml").read_text(encoding="utf-8"))
    config = package.MemoryConfig()
    documented = {type(getattr(config, f.name)).__name__ for f in fields(config) if f.name in sections}
    assert exports <= api.keys() | documented | {"MemoryConfig"}


def test_package_names_imported_in_documentation_examples_are_exported():
    import neo4j_agent_memory as package

    examples = Path(__file__).resolve().parents[1] / "docs" / "modules" / "ROOT" / "examples"
    imports = {
        alias.name
        for path in examples.rglob("*.py")
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path)))
        if isinstance(node, ast.ImportFrom) and node.module == "neo4j_agent_memory"
        for alias in node.names
    }
    # engine is a public submodule. The optional HTTP client stays lazy on explicit import.
    exports = set(package.__all__)
    assert "Memory" in imports
    assert imports - {"engine", "MemoryClient"} <= exports
    assert exports.isdisjoint({"MemoryClient", "engine", "sync", "tracing", "graphrag", "__version__"})


def test_every_error_class_is_exported_from_the_package():
    """ADR 0224: SnapshotError and AnalyticsUnavailableError are exported like the other errors."""
    import inspect

    import neo4j_agent_memory as package
    from neo4j_agent_memory import errors

    classes = {name for name, obj in vars(errors).items()
               if inspect.isclass(obj) and issubclass(obj, Exception) and obj.__module__ == errors.__name__}
    assert {"SnapshotError", "AnalyticsUnavailableError"} <= classes
    assert classes <= set(package.__all__)
    assert all(getattr(package, name) is getattr(errors, name) for name in classes)


class CountingStore:
    """Passes every call to the store underneath and counts the reads and writes."""

    def __init__(self, inner) -> None:
        self.inner, self.calls = inner, 0

    async def read(self, cypher, params):
        self.calls += 1
        return await self.inner.read(cypher, params)

    async def write(self, cypher, params):
        self.calls += 1
        await self.inner.write(cypher, params)

    async def write_batch(self, ops):
        self.calls += 1
        await self.inner.write_batch(ops)

    async def close(self) -> None:
        await self.inner.close()


def _positive_counts(memory: Memory, bad) -> dict[str, list]:
    """The calls whose `limit` or `k` must be at least 1, by the argument's name."""
    return {
        "limit": [
            lambda: memory.short_term.search_messages(ALICE, "budget", limit=bad),
            lambda: memory.long_term.search_entities(ALICE, "acme", limit=bad),
            lambda: memory.long_term.search_preferences(ALICE, "food", limit=bad),
            lambda: memory.long_term.search_facts(ALICE, "acme", limit=bad),
            lambda: memory.reasoning.get_similar_traces(ALICE, "budget", limit=bad),
            lambda: memory.retention.archived(ALICE, limit=bad),
        ],
        "k": [
            lambda: memory.search("budget", ALICE, k=bad),
            lambda: memory.recall_procedures("budget", ALICE, k=bad),
            lambda: memory.recall_traces("budget", ALICE, k=bad),
            lambda: memory.reasoning.get_precedents(ALICE, "budget", k=bad),
        ],
    }


_ZERO_ALLOWED = {
    "list_sessions": lambda memory, bad: memory.short_term.list_sessions(ALICE, limit=bad),
    "list_traces": lambda memory, bad: memory.reasoning.list_traces(ALICE, limit=bad),
    "get_conversation": lambda memory, bad: memory.short_term.get_conversation(ALICE, limit=bad),
}


async def counting_memory(store, config) -> tuple[Memory, CountingStore]:
    await Memory(store, VocabEmbedder(), config).setup()
    counting = CountingStore(store)
    return Memory(counting, VocabEmbedder(), config), counting


@pytest.mark.parametrize("bad", [0, -1, True, 2.0, "5", None])
async def test_every_positive_limit_and_k_is_checked_by_one_rule_before_any_query(store, config, bad):
    """One rule (an integer, not a bool, of at least 1), one error type and a message
    naming the argument the caller passed, before anything reaches the store, on either engine."""
    memory, counting = await counting_memory(store, config)
    for name, made in _positive_counts(memory, bad).items():
        for make in made:
            with pytest.raises(ValueError, match=rf"^{name} must be a positive integer, got {bad!r}$"):
                await make()
    assert counting.calls == 0


@pytest.mark.parametrize("bad", [-1, True, 2.0, "5"])
@pytest.mark.parametrize("call", sorted(_ZERO_ALLOWED))
async def test_the_limits_that_accept_zero_refuse_the_rest_before_any_query(store, config, call, bad):
    """The three calls that always accepted 0 refuse a negative, a bool, a float or a string."""
    memory, counting = await counting_memory(store, config)
    with pytest.raises(ValueError, match=rf"^limit must be a non-negative integer, got {bad!r}$"):
        await _ZERO_ALLOWED[call](memory, bad)
    assert counting.calls == 0


@pytest.mark.parametrize("call", ["list_sessions", "list_traces"])
async def test_a_listing_refuses_a_limit_of_none(store, config, call):
    """None asks get_conversation for every message; the listings have no such meaning for it."""
    memory, counting = await counting_memory(store, config)
    with pytest.raises(ValueError, match=r"^limit must be a non-negative integer, got None$"):
        await _ZERO_ALLOWED[call](memory, None)
    assert counting.calls == 0


async def test_a_limit_of_zero_asks_for_nothing_where_it_always_did(store, config):
    """get_conversation, list_sessions and list_traces accepted 0 before the one rule, and still do."""
    memory = Memory(store, VocabEmbedder(), config)
    await memory.setup()
    await memory.remember(ALICE, [{"role": "user", "content": "my budget is 6200"}])
    await memory.reasoning.start_trace(ALICE, "plan")
    conversation = await memory.short_term.get_conversation(ALICE, limit=0)
    assert conversation is not None and conversation.messages == ()
    assert await memory.short_term.list_sessions(ALICE, limit=0) == []
    assert await memory.reasoning.list_traces(ALICE, limit=0) == []
    assert len(await memory.short_term.list_sessions(ALICE, limit=1)) == 1


@pytest.mark.parametrize("options, value, message", [
    ({}, 0, "n must be a positive integer, got 0"),
    ({"minimum": 0}, -1, "n must be a non-negative integer, got -1"),
    ({"maximum": 3}, 4, "n must be between 1 and 3, got 4"),
    ({"optional": True}, True, "n must be a positive integer or None, got True"),
    ({}, 2.0, "n must be a positive integer, got 2.0"),
])
def test_the_count_rule_words_each_form_as_before(options, value, message):
    """One rule (checks.check_count) for limit, k, top_k, depth and the budgets; the wording of each
    form is the wording each call had."""
    from neo4j_agent_memory.checks import check_count

    with pytest.raises(ValueError, match=rf"^{re.escape(message)}$"):
        check_count(value, "n", **options)
    check_count(None, "n", optional=True)
    check_count(3, "n", maximum=3)
