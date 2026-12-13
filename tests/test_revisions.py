"""Revising a memory preserves its keys. Parent links alone order revisions."""

import asyncio
from datetime import datetime, timezone

import pytest

from neo4j_agent_memory import Memory, NotFoundError, ReadOnlyError, Scope, engine
from neo4j_agent_memory.revisions import revise
from neo4j_agent_memory.snapshot import restore_graph, snapshot_graph
from neo4j_agent_memory.stores import RelateStore
from support.recording import RecordingStore
from write_fakes import ScriptedLLM, item, items_reply

USER = Scope("user", "chat")
T = datetime(2026, 12, 10, tzinfo=timezone.utc)


async def history(store, identifier):
    return {row["r"]["rev"]: row["r"] for row in await store.read(
        "MATCH (m {identifier: $id})-[:EARLIER_REVISION]->(r:MemoryRevision) RETURN properties(r) AS r",
        {"id": identifier},
    )}


async def test_decision_history_and_snapshot(store, config, tmp_path):
    memory = Memory(store, config=config, clock=lambda: T)
    await memory.setup()
    first = await memory.reasoning.record_decision(USER, chosen="bus", alternatives=["train"], reason="cheap")
    second = await memory.reasoning.set_decision_outcome(USER, first.id, "cancelled")
    await memory.reasoning.set_decision_outcome(USER, first.id, "cancelled")
    third = await memory.reasoning.record_decision(USER, decision_id=first.id, chosen="train")
    earlier = await history(store, first.identifier)
    assert set(earlier) == {first.rev, second.rev}
    assert earlier[first.rev]["chosen"] == "bus" and earlier[first.rev]["alternatives"] == ["train"]
    assert earlier[second.rev]["outcome"] == "cancelled" and earlier[second.rev]["parentRevs"] == [first.rev]
    for row in earlier.values():
        assert row["head"] is False and row["kind"] == "Decision" and row["revAt"] == T
        assert row["identifier"] == third.identifier and row["reason"] == "cheap"
        assert "embedding" not in row
    assert not await store.read("MATCH (:MemoryRevision)-[r]->() RETURN type(r)", {})
    path = tmp_path / "graph.jsonl"
    await snapshot_graph(store, path)
    copy = await RelateStore.open(tmp_path / "copy.rl")
    try:
        await Memory(copy, config=config).setup()
        await restore_graph(copy, path)
        assert await history(copy, first.identifier) == earlier
    finally:
        await copy.close()


async def test_distilled_statement_keeps_old_content_but_pruning_removes_it(store, config):
    def answer(place):
        return items_reply(
            item("fact", 1, f"I live in {place}.", subject="I", predicate="live in", object=place),
            item("instruction", 1, f"Use {place} time.", category="time"),
        )

    llm = ScriptedLLM(answer("Paris"))
    memory = Memory(store, config=config.with_values({"distill.enabled": True}), llm=llm)
    await memory.setup()
    await memory.remember(USER, [{"role": "user", "content": "Which timezone?"}])
    await memory.flush()
    for reply in (answer("London"), answer("London")):
        await engine.reset_stage(memory, "distill", USER)
        llm.answer = reply
        await memory.flush()
    found = await store.read("MATCH (s:Statement)-[:EARLIER_REVISION]->(r) RETURN s.text AS text, "
                             "r.text AS old, r.preferenceKind AS kind ORDER BY text", {})
    assert found == [
        {"text": "I live in London.", "old": "I live in Paris.", "kind": None},
        {"text": "Use London time.", "old": "Use Paris time.", "kind": "instruction"},
    ]
    llm.answer = items_reply()
    await engine.reset_stage(memory, "distill", USER)
    await memory.flush()
    assert not await store.read("MATCH (r:MemoryRevision) RETURN r.rev", {})


@pytest.mark.parametrize("kind,field", [
    ("Fact", "text"), ("Preference", "preference"), ("Decision", "chosen"), ("Rule", "text"),
    ("Entity", "description"), ("Observation", "content"), ("Reflection", "content"),
    ("Community", "summary"), ("Skill", "description"),
])
async def test_revision_receiving_rule(store, config, kind, field):
    wrapper = RecordingStore(store)
    memory = Memory(wrapper, config=config)
    await memory.setup()
    statement = kind in ("Fact", "Preference", "Decision", "Rule")
    label = "Statement:" + kind if statement else kind
    await store.write(
        f"CREATE (m:{label} {{id: 'internal', identifier: 'public', rev: 'a', parentRevs: ['old'], "
        "userId: 'user', revAt: $time})", {"time": T},
    )

    async def receive(rev, parents):
        return await revise(memory, kind, "public",
                            {"rev": rev, "parentRevs": parents, "revAt": T, field: rev})

    wrapper.calls.clear()
    assert await receive("a", []) == "held"
    assert await receive("old", []) == "stale"
    assert all(call[0] == "read" for call in wrapper.calls)
    assert await receive("b", ["a"]) == "applied"
    assert await receive("c", ["a"]) == "branched"
    rows = await history(store, "public")
    assert rows["c"][field] == "c" and rows["c"]["head"] is True
    assert ("a" in rows) == statement
    (node,) = await store.read(f"MATCH (m:{label} {{id: 'internal'}}) RETURN properties(m) AS props", {})
    assert node["props"]["rev"] == "b" and node["props"][field] == "b"
    assert node["props"]["conflictId"] == rows["c"]["conflictId"]
    wrapper.calls.clear()
    assert await receive("c", ["a"]) == "held"
    assert await receive("a", []) == ("held" if statement else "stale")
    assert all(call[0] == "read" for call in wrapper.calls)
    assert await receive("d", ["b", "c"]) == "resolved"
    (node,) = await store.read(f"MATCH (m:{label} {{id: 'internal'}}) RETURN properties(m) AS props", {})
    assert node["props"]["rev"] == "d" and node["props"][field] == "d" and "conflictId" not in node["props"]
    earlier = await history(store, "public")
    if statement:
        assert set(earlier) == {"a", "b", "c"}
    elif kind == "Skill":
        assert {r["rev"] for r in await store.read("MATCH (:Skill)-[:HAS_VERSION]->(v) RETURN v.rev AS rev", {})} == {"b", "d"}
    else:
        assert earlier == {}
    assert all(not row["head"] and "conflictId" not in row for row in earlier.values())


async def test_multiple_heads_and_partial_replacement_preserve_conflicts(store, config):
    memory = Memory(store, config=config)
    await memory.setup()
    fact = await memory.long_term.add_fact(USER, "A", "is", "green")

    async def receive(rev, *parents):
        return await revise(memory, "fact", fact.identifier, {"rev": rev, "parentRevs": parents, "text": rev})

    assert await asyncio.gather(receive("x"), receive("y")) == ["branched", "branched"]
    rows = await history(store, fact.identifier)
    assert rows["x"]["conflictId"] == rows["y"]["conflictId"]
    assert await receive("z", "x") == "applied"
    rows = await history(store, fact.identifier)
    assert {rev for rev, r in rows.items() if r["head"]} == {"y", "z"}
    assert await receive("both", "z", "y", fact.rev) == "resolved"
    assert all(not r["head"] for r in (await history(store, fact.identifier)).values())


@pytest.mark.parametrize("scope", [USER, Scope("user")])
async def test_forget_clears_all_revisions_even_with_small_batches(store, config, scope):
    memory = Memory(store, config=config.with_values({"forget.batch_nodes": 1}))
    await memory.setup()
    decision = await memory.reasoning.record_decision(USER, chosen="tea")
    for choice in ("coffee", "soda", "juice"):
        await memory.reasoning.record_decision(USER, decision_id=decision.id, chosen=choice)
    await revise(memory, "Decision", decision.identifier, {"rev": "variant", "chosen": "water"})
    other = await memory.reasoning.record_decision(Scope("other"), chosen="tea")
    await memory.reasoning.set_decision_outcome(Scope("other"), other.id, "yes")
    assert len(await history(store, decision.identifier)) == 4
    await memory.forget(scope)
    assert await store.read("MATCH (r:MemoryRevision) RETURN r.rev AS rev", {}) == [{"rev": other.rev}]


@pytest.mark.parametrize("retained", [True, False])
async def test_message_deletion_removes_old_revisions_of_affected_statements(store, config, retained):
    memory = Memory(store, config=config)
    await memory.setup()
    messages = await memory.remember(USER, [{"role": "user", "content": "tea"}, {"role": "user", "content": "water"}])
    fact = await memory.long_term.add_fact(USER, "A", "likes", "tea")
    await revise(memory, "Fact", fact.identifier, {"rev": "later", "parentRevs": [fact.rev], "text": "water"})
    await store.write("MATCH (s:Statement), (m:Message) WHERE m.id IN $ids CREATE (s)-[:EXTRACTED_FROM]->(m)",
                      {"ids": [m.id for m in (messages if retained else messages[:1])]})
    assert await memory.short_term.delete_message(USER, messages[0].id)
    assert bool(await store.read("MATCH (s:Statement) RETURN s.id", {})) == retained
    assert not await store.read("MATCH (r:MemoryRevision) RETURN r.rev", {})


async def test_refused_revisions_leave_the_store_unchanged(store, config):
    memory = Memory(store, config=config)
    await memory.setup()
    fact = await memory.long_term.add_fact(USER, "A", "likes", "tea")
    with pytest.raises(ReadOnlyError):
        await revise(Memory(store, read_only=True), "fact", fact.identifier, {"rev": "new"})
    with pytest.raises(NotFoundError):
        await revise(memory, "Decision", fact.identifier, {"rev": "new"})
    for value in ({"rev": ""}, {"rev": "new", "parentRevs": ["new"]}, {"rev": "new", "parentRevs": "id"}):
        with pytest.raises(ValueError):
            await revise(memory, "fact", fact.identifier, value)
    assert not await history(store, fact.identifier)


@pytest.mark.parametrize("conversation", [True, False])
async def test_losing_a_source_removes_history_of_a_retained_decision(store, config, conversation):
    memory = Memory(store, config=config)
    await memory.setup()
    message = await memory.short_term.add_message(USER, "user", "tea")
    decision = await memory.reasoning.record_decision(Scope("user"), chosen="tea", based_on=[message.id])
    await memory.reasoning.set_decision_outcome(Scope("user"), decision.id, "served")
    assert await history(store, decision.identifier)
    if conversation:
        await memory.forget(USER)
    else:
        await memory.short_term.delete_message(USER, message.id)
    assert await store.read("MATCH (s:Decision) RETURN s.id AS id", {}) == [{"id": decision.id}]
    assert not await history(store, decision.identifier)


async def test_bounded_skill_forget_erases_extra_heads_and_versions_before_the_owner(store, config):
    memory = Memory(store, config=config.with_values({"forget.batch_nodes": 1}))
    await memory.setup()
    await store.write(
        "CREATE (s:Skill {id: 'skill', identifier: 'public', rev: 'b', origin: 'learn', userId: 'user'}), "
        "(s)-[:HAS_VERSION]->(:SkillVersion {id: 'first', rev: 'a'}), "
        "(s)-[:HAS_VERSION]->(:SkillVersion {id: 'second', rev: 'b'})", {},
    )
    assert await revise(memory, "Skill", "public", {"rev": "other", "description": "branch"}) == "branched"
    await memory.forget(Scope("user"))
    assert not await store.read("MATCH (n) WHERE n:Skill OR n:SkillVersion OR n:MemoryRevision RETURN n.id", {})
