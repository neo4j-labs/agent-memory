"""Exact read, history and authorization on each supported store."""

from datetime import datetime, timezone

import pytest

from neo4j_agent_memory import (
    Community, Decision, Entity, Fact, Grant, LookupResult, Memory, NotFoundError, Observation,
    Preference, Principal, Reflection, Rule, Scope, ScopeError, SessionContext, Skill,
)
from neo4j_agent_memory.revisions import revise
from neo4j_agent_memory.spaces import grants_user_agent, grants_workspace
from sync_support import BACKENDS, sync_memory

T = datetime(2026, 1, 1, tzinfo=timezone.utc)
U = Scope("u", "chat")


def session(memory, grants):
    return memory.session(SessionContext("chat", "u", "a", memory.origin, Principal("staff", "human"), grants))


async def missing(identifier, read):
    with pytest.raises(NotFoundError) as exc:
        await read
    assert str(exc.value) == f"no memory {identifier!r}"


async def test_exact_read_and_no_substitution(store, config):
    m = Memory(store, config=config, clock=lambda: T)
    await m.setup()
    fact = await m.long_term.add_fact(U, "I", "like", "tea")
    pref = await m.long_term.add_preference(U, "drink", "plain")
    old = await m.long_term.add_entity(U, "Tea", "drink")
    new = await m.long_term.add_entity(U, "Green tea", "drink")
    await m.long_term.merge_duplicate_entities(U, old.id, new.id)
    await store.write("MATCH (a:Statement:Fact), (b:Statement:Preference) "
                      "SET a.validUntil=$date, a.archivedAt=$date CREATE (a)-[:SUPERSEDED_BY]->(b)", {"date": T})
    for item, model in ((fact, Fact), (pref, Preference)):
        result, = await m.lookup(Scope("u", "other"), item.identifier, origin=m.origin)
        assert isinstance(result, LookupResult) and isinstance(result.item, model)
        assert result.identifier == item.identifier and result.item == item
        assert result.rev == item.rev and result.parent_revs == () and result.rev_at == T
        assert result.origin == m.origin and result.space is result.conflict is None
        assert result.provenance.stage == "explicit" and result.provenance.user_id == "u"
    merged, = await m.lookup(U, old.identifier)
    assert isinstance(merged.item, Entity) and merged.item.id == old.id and merged.item.merged_into == new.id
    await missing(new.identifier, m.lookup(U, new.identifier, rev=new.rev))
    for identifier in ("", "unknown", "invalid\ud800", fact.id):
        await missing(identifier, m.lookup(U, identifier))
    with pytest.raises(TypeError):
        await m.lookup(U, 42)
    for scope, kwargs in ((Scope("other"), {}), (U, {"origin": "another"}), (U, {"rev": "old"})):
        await missing(fact.identifier, m.lookup(scope, fact.identifier, **kwargs))


async def test_revisions_conflicts_and_tombstones(store, config):
    m = Memory(store, config=config)
    await m.setup()
    first = await m.reasoning.record_decision(U, chosen="bus", reason="cheap")
    latest = await m.reasoning.set_decision_outcome(U, first.id, "cancelled")
    key = first.identifier
    prior, = await m.lookup(U, key, rev=first.rev)
    assert isinstance(prior.item, Decision) and prior.item == first
    assert await revise(m, "Decision", key, {"rev": "other", "parentRevs": [first.rev],
                                              "chosen": "train", "text": "train"}) == "branched"
    a, b = await m.lookup(U, key)
    assert a.conflict and a.conflict == b.conflict
    assert a.rev == latest.rev and a.item == latest
    assert b.rev == "other" and b.parent_revs == (first.rev,) and b.item.chosen == "train"
    assert b.item.outcome is b.item.reason is b.provenance.stage is None
    assert [b] == await m.lookup(U, key, rev="other")
    await store.write("MATCH (r:MemoryRevision {rev:'other'}) SET r.emptied=true", {})
    assert [a] == await m.lookup(U, key)
    await missing(key, m.lookup(U, key, rev="other"))
    await store.write("CREATE (:Tombstone {id:'one', identifier:$id, rev:$rev})", {"id": key, "rev": latest.rev})
    await missing(key, m.lookup(U, key))
    assert (await m.lookup(U, key, rev=first.rev))[0].item == first
    await store.write("CREATE (:Tombstone {id:'all', identifier:$id})", {"id": key})
    await missing(key, m.lookup(U, key, rev=first.rev))


async def test_derived_kinds_and_conversation_visibility(store, config):
    m = Memory(store, config=config)
    await m.setup()
    for label, model, props in [
        ("Statement:Rule", Rule, {"text": "r", "category": "rule", "saidAt": T}),
        ("Observation", Observation, {"content": "o", "conversationId": "chat", "startTime": T}),
        ("Reflection", Reflection, {"content": "x", "conversationId": "chat", "supersededById": "new"}),
        ("Community", Community, {"name": "a", "summary": "b", "size": 3}),
    ]:
        await store.write(f"CREATE (n:{label}) SET n += $props", {
            "props": {"id": label, "identifier": label, "rev": "r", "space": "user:u", "userId": "u",
                      "createdAt": T, **props}})
        result, = await m.lookup(U, label)
        assert isinstance(result.item, model) and result.provenance.stage is None
        assert result.item.id == label
        if model in (Observation, Reflection):
            await missing(label, m.lookup(Scope("u", "another"), label))
    await store.write("MATCH (r:Reflection) REMOVE r.conversationId", {})
    assert (await m.lookup(Scope("u", "another"), "Reflection"))[0].item.conversation_id is None


async def test_skill_versions_and_draft_visibility(store, config):
    m = Memory(store, config=config.with_values({"agents.enabled": True}))
    await m.setup()
    await store.write(
        "CREATE (s:Skill {id:'k', identifier:'skill', rev:'new', name:'A', latestVersionId:'v2', "
        "space:'agent:a', status:'draft', stage:'skills'}), "
        "(s)-[:HAS_VERSION]->(:SkillVersion {id:'v1', version:'1', rev:'old', skillMd:'first', stage:'learn'}), "
        "(s)-[:HAS_VERSION]->(:SkillVersion {id:'v2', version:'2', rev:'new', skillMd:'second'})", {})
    agent = session(m, grants_user_agent("u", "a"))
    for target in (agent, session(m, grants_workspace())):
        await missing("skill", target.lookup("skill"))
        await missing("skill", target.lookup("skill", rev="old"))
    await missing("skill", m.lookup(Scope.workspace(), "skill"))
    await store.write("MATCH (s:Skill) SET s.status='published'", {})
    now, = await agent.lookup("skill")
    old, = await agent.lookup("skill", rev="old")
    assert isinstance(now.item, Skill) and now.item.skill_md == "second" and now.item.version == "2"
    assert old.item.skill_md == "first" and old.item.version == "1" and old.provenance.stage == "learn"
    await missing("skill", session(m, grants_user_agent("u", "b")).lookup("skill"))


async def test_bound_and_partial_grants(store, config):
    m = Memory(store, config=config.with_values({"agents.enabled": True}))
    await m.setup()
    agent = session(m, grants_user_agent("u", "a"))
    fact = await agent.long_term.add_fact("user", "likes", "tea", level="agent")
    personal = await agent.long_term.add_preference("drink", "tea")
    result, = await agent.lookup(fact.identifier)
    assert result.space == "agent:a" and result.item.id == fact.id
    for grants in [grants_user_agent("v", "a"), grants_user_agent("u", "b"), (Grant("agent:a", "read"),)]:
        await missing(fact.identifier, session(m, grants).lookup(fact.identifier))
    for part in ["runs", "numbers"]:
        await missing(personal.identifier, session(m, (Grant("user:*", "read", part),)).lookup(personal.identifier))


@pytest.mark.parametrize("kind", BACKENDS)
def test_sync_lookup(kind, tmp_path):
    with sync_memory(kind, tmp_path) as memory:
        item = memory.long_term.add_fact(U, "I", "like", "tea")
        assert memory.lookup(U, item.identifier, rev=item.rev)[0].item == item
        assert session(memory, grants_user_agent("u", "a")).lookup(item.identifier)[0].item == item


async def test_context_exposes_conflicts_without_rendering_a_second_head(store, config):
    from test_levels_read import Embedder

    cfg = config.with_values({"agents.enabled": True, "context.statements": True})
    m = Memory(store, Embedder(), config=cfg)
    await m.setup()
    fact = await m.long_term.add_fact(Scope("u"), "Lisbon", "is", "beautiful")
    before = await m.context("Lisbon", Scope("u"))
    assert await revise(m, "Fact", fact.identifier, {
        "rev": "other", "text": "other head", "object": "other", "predicate": "is", "subject": "Lisbon"
    }) == "branched"
    first, other = await m.lookup(U, fact.identifier)
    context = await m.context("Lisbon", Scope("u"))
    line, = [line for section in context.sections for line in section.lines if fact.id in line.sources]
    assert line.conflict_id == first.conflict == other.conflict and first.conflict
    assert before.text == context.text and "other head" not in context.text


async def test_retired_agent_space_is_visible_only_to_the_workspace(store, config):
    memory = Memory(store, config=config.with_values({"agents.enabled": True}))
    await memory.setup()
    await memory.agents.create(Scope.workspace(), "a", name="A")
    current = session(memory, grants_user_agent("u", "a"))
    fact = await current.long_term.add_fact("Lisbon", "is", "beautiful", level="agent")
    await memory.agents.delete(Scope.workspace(), "a")
    with pytest.raises(ScopeError, match="the agent is retired"):
        await current.lookup(fact.identifier)
    await missing(fact.identifier, memory.lookup(Scope("u", agent_id="a"), fact.identifier))
    assert (await memory.lookup(Scope.workspace(), fact.identifier))[0].item.id == fact.id
