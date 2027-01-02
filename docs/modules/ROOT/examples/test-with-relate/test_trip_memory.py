"""Tests of an application's use of the memory, each on a fresh embedded Relate store.

Run with pytest (it needs pytest and pytest-asyncio), or as a script: python test_trip_memory.py
"""

# tag::imports[]
import json

import pytest
import pytest_asyncio

from neo4j_agent_memory import DistillConfig, Memory, MemoryConfig, Scope
from neo4j_agent_memory.stores import RelateStore
from neo4j_agent_memory.testing import ScriptedEmbedder, ScriptedLLM, scripted_embedding
from trip_planning import build  # your own seed data; here, the trip-planning sample memory

ALICE = Scope("alice", conversation_id="trip-planning")
# end::imports[]


# tag::fixture[]
@pytest_asyncio.fixture
async def memory():
    """A new store for each test, in memory only, closed whatever the test does."""
    memory = Memory(await RelateStore.open(":memory:"))
    try:
        await memory.setup()
        yield memory
    finally:
        await memory.close()
# end::fixture[]


# tag::file-fixture[]
@pytest_asyncio.fixture
async def memory_file(tmp_path):
    """A store file in pytest's temporary directory, for tests that reopen it."""
    path = tmp_path / "memory.rl"
    memory = Memory(await RelateStore.open(path))
    try:
        await memory.setup()
        yield memory, path
    finally:
        await memory.close()
# end::file-fixture[]


# tag::seeded[]
@pytest_asyncio.fixture
async def trip_memory(memory):
    """The memory fixture, filled with known data before the test."""
    await build(memory)
    return memory
# end::seeded[]


# tag::tests[]
@pytest.mark.asyncio
async def test_a_stored_message_is_found(memory):
    await memory.remember(ALICE, [{"role": "user", "content": "Our hotel in Lisbon is Casa do Rio."}])
    result = await memory.search("hotel Lisbon", Scope("alice"), kinds=["message"])
    assert [hit.item.content for hit in result.hits] == ["Our hotel in Lisbon is Casa do Rio."]


@pytest.mark.asyncio
async def test_users_do_not_see_each_other(memory):
    await memory.remember(ALICE, [{"role": "user", "content": "Our hotel in Lisbon is Casa do Rio."}])
    assert (await memory.search("hotel Lisbon", Scope("bob"))).hits == ()


@pytest.mark.asyncio
async def test_both_budgets_alice_gave_are_current(trip_memory):
    found = await trip_memory.long_term.search_facts(Scope("alice"), "budget")
    budgets = sorted(hit.item.object for hit in found.hits)
    assert budgets == ["$6,200 for the Lisbon trip", "$7,000 for the Lisbon trip"]


@pytest.mark.asyncio
async def test_the_graph_holds_what_was_written(memory):
    lisbon = await memory.long_term.add_entity(Scope("alice"), "Lisbon", "location")
    hotel = await memory.long_term.add_entity(Scope("alice"), "Casa do Rio", "organization")
    await memory.long_term.add_relationship(Scope("alice"), hotel.id, lisbon.id, "LOCATED_IN")
    rows = await memory.store.read(
        "MATCH (a:Entity {userId: $user})-[:LOCATED_IN]->(b:Entity) RETURN a.name AS hotel, b.name AS city",
        {"user": "alice"},
    )
    assert rows == [{"hotel": "Casa do Rio", "city": "Lisbon"}]


@pytest.mark.asyncio
async def test_forgetting_a_user_leaves_nothing_of_theirs(memory):
    await memory.remember(ALICE, [{"role": "user", "content": "Our hotel in Lisbon is Casa do Rio."}])
    await memory.forget(Scope("alice"))
    rows = await memory.store.read("MATCH (n {userId: 'alice'}) RETURN count(n) AS left", {})
    assert rows == [{"left": 0}]


@pytest.mark.asyncio
async def test_the_store_file_keeps_memory_after_reopening(memory_file):
    memory, path = memory_file
    await memory.remember(ALICE, [{"role": "user", "content": "Our hotel in Lisbon is Casa do Rio."}])
    await memory.close()  # a file has one open store at a time: close it before opening it again
    reopened = Memory(await RelateStore.open(path))
    try:
        assert (await reopened.search("Casa do Rio", Scope("alice"))).hits
    finally:
        await reopened.close()


@pytest.mark.asyncio
async def test_distill_writes_the_fact_the_model_gives():
    fact = {"kind": "fact", "message": 1, "text": "Alice's hotel in Lisbon is Casa do Rio.",
            "subject": "Alice", "predicate": "STAYS_AT", "object": "Casa do Rio", "denial": False,
            "event_date": None, "category": None, "chosen": None, "alternatives": [], "reason": None}
    llm = ScriptedLLM({"Distilled": lambda messages: json.dumps({"items": [fact]})})
    config = MemoryConfig(embedding=scripted_embedding(), distill=DistillConfig(enabled=True))
    memory = Memory(await RelateStore.open(":memory:"), embedder=ScriptedEmbedder(), llm=llm, config=config)
    try:
        await memory.setup()
        await memory.remember(ALICE, [{"role": "user", "content": "We're staying at Casa do Rio in Lisbon."}])
        await memory.flush()
        found = await memory.long_term.search_facts(Scope("alice"), "hotel Lisbon")
        assert [hit.item.text for hit in found.hits] == ["Alice's hotel in Lisbon is Casa do Rio."]
        assert llm.calls == {"Distilled": 1}
    finally:
        await memory.close()
# end::tests[]


if __name__ == "__main__":  # one dot per test that passes; the details of any that fails
    raise SystemExit(pytest.main([
        __file__, "-qq", "-p", "no:cacheprovider", "-o", "console_output_style=classic",
        "-o", "asyncio_default_fixture_loop_scope=function", "-W", "ignore::pytest.PytestAssertRewriteWarning",
    ]))
