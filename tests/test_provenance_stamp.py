"""Only a new revision changes the writer. Exercise both session and program writes."""

from datetime import datetime, timedelta, timezone

import pytest

from neo4j_agent_memory import Memory, Principal, Scope, SessionContext, VisibilityError, keys
from neo4j_agent_memory import engine
from neo4j_agent_memory.spaces import grants_user_agent
from neo4j_agent_memory.write.contributions import remove
from support.recording import RecordingStore, dump
from write_fakes import ScriptedLLM, ent, extract_reply, item, items_reply, rel

S = Scope("u", "c")
WRITER = Principal("editor", "human")


def session(memory):
    return memory.session(SessionContext("c", "u", "a", memory.origin, WRITER, grants_user_agent("u", "a")))


async def test_explicit_writes_by_session_and_program(store, config):
    memory = Memory(store, config=config)
    await memory.setup()
    editor = session(memory)
    first = await editor.long_term.add_entity("Amy", "person")
    second = await editor.long_term.add_entity("Ames", "person")
    merged = await editor.long_term.merge_duplicate_entities(first.id, second.id)
    fact = await editor.long_term.add_fact("I", "have", "tea")
    pref = await editor.long_term.add_preference("color", "blue")
    decision = await editor.reasoning.record_decision(chosen="train")
    updated = await editor.reasoning.set_decision_outcome(decision.id, "arrived")
    for record in (first, merged, fact, pref, decision, updated):
        result, = await editor.lookup(record.identifier, rev=record.rev)
        writer = result.provenance
        assert writer.stage == "explicit" and writer.principal == WRITER and writer.user_id == "u"
        assert writer.prompt is writer.model is None
    with pytest.raises(ValueError, match="by"):
        await editor.long_term.add_entity("Amy", "person", by="other")
    with pytest.raises(TypeError):
        await memory.long_term.add_entity(S, "Amy", "person", stage="resolve")
    replay = await memory.reasoning.set_decision_outcome(S, decision.id, "arrived", by="operator")
    assert replay.rev == updated.rev
    assert (await editor.lookup(decision.identifier))[0].provenance.principal == WRITER
    changed = await memory.reasoning.set_decision_outcome(S, decision.id, "late", by="operator")
    new, = await editor.lookup(changed.identifier)
    assert new.provenance.principal_id == "operator" and new.provenance.principal is None
    older, = await editor.lookup(decision.identifier, rev=updated.rev)
    assert older.provenance.principal == WRITER


async def test_contributions_keep_their_writer_and_removal_does_not_name_the_remover(store, config):
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    m = Memory(store, config=config.with_values({"agents.enabled": True}), clock=lambda: now)
    await m.setup()
    first = await session(m).long_term.add_entity("Ada", "person", description="first")
    now += timedelta(hours=1)
    await m.long_term.add_entity(Scope("v", agent_id="b"), "Ada", "person", description="second", by="app")
    current, = await m.lookup(Scope.workspace(), first.identifier)
    assert current.provenance.principal_id == "app" and current.item.description == "second"
    version, = await store.read("MATCH (c:EntityContribution {agentId:'a'}) RETURN c.rev AS rev", {})
    held, = await m.lookup(Scope.workspace(), first.identifier, rev=version["rev"])
    assert held.item.description == "first" and held.provenance.principal == WRITER
    assert held.provenance.agent_id == "a" and held.provenance.stage == "explicit"
    await remove(m, "b")
    chosen, = await m.lookup(Scope.workspace(), first.identifier)
    assert chosen.item.description == "first" and chosen.parent_revs == (current.rev,)
    assert chosen.provenance.stage == "choose"
    assert chosen.provenance.principal is chosen.provenance.principal_id is chosen.provenance.model is None


async def test_replay_with_a_different_model_preserves_the_previous_writer(store, config):
    def answer(value, model):
        return ScriptedLLM(items_reply(item("fact", 1, f"I like {value}.", subject="I", predicate="like", object=value)),
                           model_name=model)

    cfg = config.with_values({"distill.enabled": True})
    m = Memory(store, config=cfg, llm=answer("tea", "first"))
    await m.setup()
    await m.remember(S, [{"role": "user", "content": "My drink"}])
    await m.flush()
    key = (await store.read("MATCH (n:Statement) RETURN n.identifier AS key", {}))[0]["key"]
    initial, = await m.lookup(S, key)
    for value in ("tea", "water"):
        updated = Memory(store, config=cfg, llm=answer(value, "second"))
        await updated.setup()
        await engine.reset_stage(updated, "distill", S)
        await updated.flush()
        current, = await updated.lookup(S, key)
        if value == "tea":
            assert current.rev == initial.rev and current.provenance == initial.provenance
        else:
            assert current.parent_revs == (initial.rev,)
            assert current.provenance.model == "second"
            assert (await updated.lookup(S, key, rev=initial.rev))[0].provenance.model == "first"


@pytest.mark.parametrize("agents", [False, True])
async def test_relationship_provenance_is_reserved_before_store_access(store, config, agents):
    recording = RecordingStore(store)
    scope = Scope("u", "c", agent_id="a") if agents else S
    cfg = config.with_values({"agents.enabled": agents, "extract.enabled": True})
    reply = extract_reply([ent("Ada"), ent("Amy")], [rel("Ada", "Amy", "KNOWS")])
    memory = Memory(recording, config=cfg, llm=ScriptedLLM(reply))
    await memory.setup()
    await memory.remember(scope, [{"id": "m", "role": "user", "content": "Ada knows Amy."}])
    await memory.flush()
    [edge] = await store.read(
        "MATCH (s:Entity)-[r:KNOWS]->(t:Entity) RETURN s.id AS s, t.id AS t, r.method AS method, "
        "r.sourceMessages AS sources", {})
    assert (edge["method"], edge["sources"]) == ("llm", ["m"])
    source, target = edge["s"], edge["t"]
    editor = session(memory)
    denied = memory.session(SessionContext("c", "u", "a", memory.origin, WRITER))
    before = await dump(store)
    recording.calls.clear()
    with pytest.raises(VisibilityError):
        await denied.long_term.add_relationship(source, target, "KNOWS", properties={"method": "other"})
    for caller, args in ((memory.long_term, (scope,)), (editor.long_term, ())):
        with pytest.raises(ValueError, match="method.*ontologyRevision.*sourceMessages"):
            await caller.add_relationship(*args, target, source, "works with", properties={
                "method": "llm", "sourceMessages": ["other"], "ontologyRevision": "x",
            })
        for name in sorted(keys.RESERVED_RELATIONSHIP_PROPERTIES):
            with pytest.raises(ValueError, match=name):
                await caller.add_relationship(*args, source, target, "KNOWS", properties={
                    name: ["other"] if name == "sourceMessages" else "other", "since": 2024,
                })
    assert recording.calls == []
    assert await dump(store) == before
    await memory.long_term.add_relationship(scope, source, target, "KNOWS", properties={"since": 2024})
    updated = await editor.long_term.add_relationship(source, target, "KNOWS", properties={"since": 2025})
    assert updated.properties["since"] == 2025
    assert (updated.properties["method"], updated.properties["sourceMessages"]) == ("llm", ["m"])
