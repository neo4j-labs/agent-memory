"""A memory written through one backend reads back the same through the other.

The data is moved with plain Cypher reads and writes, nothing else: every node
and relationship is read with its labels and properties and re-created on the
other engine, whose schema was made by setup(). The Memory API's answers on
the copy must match its answers on the original.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from conftest import open_neo4j
from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore
from test_memory import VocabEmbedder

USER = Scope("alice")
TRIP = Scope("alice", conversation_id="c-trip")
WORK = Scope("alice", conversation_id="c-work")

READ_NODES = (
    "MATCH (n) WHERE NOT n:PipelineMeta "
    "RETURN labels(n) AS labels, properties(n) AS props, coalesce(n.id, 'tool:' + n.toolName) AS key"
)
READ_RELATIONSHIPS = (
    "MATCH (a)-[r]->(b) RETURN coalesce(a.id, 'tool:' + a.toolName) AS a, type(r) AS type, "
    "properties(r) AS props, coalesce(b.id, 'tool:' + b.toolName) AS b"
)
WRITE_NODES = "UNWIND $rows AS row CREATE (n) SET n = row.props, n:$(row.labels), n.copyKey = row.key"
WRITE_RELATIONSHIPS = (
    "UNWIND $rows AS row MATCH (a {copyKey: row.a}), (b {copyKey: row.b}) "
    "CREATE (a)-[r:$(row.type)]->(b) SET r = row.props"
)
DROP_COPY_KEYS = "MATCH (n) WHERE n.copyKey IS NOT NULL REMOVE n.copyKey"


async def write_memory(memory: Memory) -> None:
    said = datetime(2026, 3, 1, 9, 0, tzinfo=timezone.utc)
    await memory.remember(
        TRIP,
        [
            {"role": "user", "content": "Planning travel to Rome on a budget", "created_at": said},
            {"role": "assistant", "content": "What is the budget?", "created_at": said + timedelta(minutes=1),
             "metadata": {"model": "x", "tags": ["a"]}},
            {"role": "user", "content": "Around 6200 euros", "created_at": said + timedelta(minutes=2)},
        ],
        )
    await memory.short_term.add_message(WORK, "user", "The python service is down", session_id="work-session")
    lt = memory.long_term
    alice = await lt.add_entity(USER, "Alice", "PERSON", description="Plans trips")
    acme = await lt.add_entity(USER, "Acme Corp", "ORGANIZATION")
    rome = await lt.add_entity(USER, "Rome", "LOCATION")
    dup = await lt.add_entity(USER, "A. Lice", "PERSON")
    await lt.add_relationship(USER, alice.id, acme.id, "WORKS_AT", properties={"confidence": 0.7})
    await lt.add_relationship(USER, dup.id, rome.id, "VISITING")
    await lt.merge_duplicate_entities(USER, dup.id, alice.id)
    await lt.add_fact(TRIP, "Alice", "BUDGET_IS", "6200 euros")
    await lt.add_preference(USER, "travel", "Prefers trains over planes", context="Europe")
    trace = await memory.reasoning.start_trace(TRIP, "plan the travel budget")
    step = await memory.reasoning.add_step(TRIP, trace.id, thought="sum the costs", action="calculate")
    await memory.reasoning.record_tool_call(TRIP, step.id, "calculator", {"items": [1, 2]}, result=3, duration_ms=4)
    await memory.reasoning.record_tool_call(TRIP, step.id, "calculator", {}, status="error", error="overflow")
    await memory.reasoning.complete_trace(TRIP, trace.id, outcome="6200 is enough", success=True)


async def read_memory(memory: Memory) -> dict:
    lt, rs = memory.long_term, memory.reasoning
    alice = await lt.get_entity_by_name(USER, "Alice")
    [trace] = await rs.list_traces(TRIP)
    search = await memory.search("budget travel", USER, kinds=["message", "fact", "preference", "entity", "trace"])
    return {
        "trip": await memory.short_term.get_conversation(TRIP),
        "recent": await memory.short_term.get_conversation(TRIP, limit=2),
        "sessions": await memory.short_term.list_sessions(USER),
        "alice": alice,
        "by_alias": await lt.get_entity_by_name(USER, "A. Lice"),
        "related": await lt.get_related_entities(USER, alice.id, depth=2),
        "works_at": await lt.get_related_entities(USER, alice.id, relationship_type="WORKS_AT"),
        "trace": await rs.get_trace_with_steps(TRIP, trace.id),
        "traces": await rs.list_traces(USER),
        "stats": await rs.get_tool_stats(USER),
        "similar": (await rs.get_similar_traces(USER, "travel budget")).items(),
        "preferences": (await lt.search_preferences(USER, "trains", category="travel")).items(),
        "search": sorted((h.kind, h.id, h.legs) for h in search.hits),
        "vector_scores": sorted((h.kind, h.id, round(h.scores["vector"], 5)) for h in search.hits if "vector" in h.scores),
    }


async def copy(source, target) -> None:
    nodes = await source.read(READ_NODES, {})
    relationships = await source.read(READ_RELATIONSHIPS, {})
    await target.write(WRITE_NODES, {"rows": nodes})
    await target.write(WRITE_RELATIONSHIPS, {"rows": relationships})
    await target.write(DROP_COPY_KEYS, {})
    counts = "MATCH (n) WHERE NOT n:PipelineMeta OPTIONAL MATCH (n)-[r]->() RETURN count(DISTINCT n) AS n, count(r) AS r"
    assert await target.read(counts, {}) == await source.read(counts, {})


@pytest.mark.parametrize("direction", ["relate-to-neo4j", "neo4j-to-relate"])
async def test_a_memory_reads_back_the_same_on_the_other_backend(direction, tmp_path, config):
    neo4j = await open_neo4j()
    relate = await RelateStore.open(tmp_path / "store.rl")
    source, target = (relate, neo4j) if direction == "relate-to-neo4j" else (neo4j, relate)
    try:
        original = Memory(source, embedder=VocabEmbedder(), config=config)
        await original.setup()
        await write_memory(original)
        copied = Memory(target, embedder=VocabEmbedder(), config=config)
        await copied.setup()
        await copy(source, target)

        expected, actual = await read_memory(original), await read_memory(copied)
        assert expected["trip"] is not None and len(expected["trip"].messages) == 3
        assert expected["search"] and expected["vector_scores"] and expected["trace"].steps[0].tool_calls
        assert [e.name for e in expected["related"]] == ["Acme Corp", "Rome"]
        assert expected["by_alias"] == expected["alice"] and expected["similar"] and expected["preferences"]
        assert {kind for kind, _, _ in expected["search"]} == {"message", "fact", "preference", "entity", "trace"}
        for name in expected:
            assert actual[name] == expected[name], name
    finally:
        await neo4j.close()
        await relate.close()
