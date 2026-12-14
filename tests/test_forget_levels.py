"""A user's erasure follows provenance across agent, team and workspace records."""

import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from neo4j_agent_memory import Grant, Memory, NotFoundError, Principal, Scope, SessionContext, VisibilityError
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.spaces import grants_user_agent, grants_workspace
from support.recording import dump
from test_write_extract import said
from test_write_summarize import model


@pytest.fixture
async def memory(store, config):
    m = Memory(store, config=config.with_values({"agents.enabled": True}))
    await m.setup()
    for user, agent in [("u", "a"), ("v", "a"), ("w", "b")]:
        scope = Scope(user, "run-" + user, agent_id=agent)
        await m.remember(scope, [{"id": "m-" + user, "role": "user", "content": "test " + user}])
    return m


def session(m, grants):
    return m.session(SessionContext("run-u", "u", "a", m.origin, Principal("operator", "human"), grants))


async def references(store):
    return await store.read("MATCH (n:Tombstone) RETURN n.identifier AS id, n.rev AS rev, n.space AS space, "
                            "n.forgottenBy AS actor, n.reason AS reason ORDER BY id", {})


@pytest.mark.parametrize("erase", ["user", "conversation", "message"])
async def test_support_across_levels(memory, store, erase):
    await store.write(
        "MATCH (u:Message {id:'m-u'}), (v:Message {id:'m-v'}), (w:Message {id:'m-w'}) "
        "UNWIND $rows AS row CREATE (s:Statement:Fact) SET s += row "
        "WITH s, row, u, v, w CREATE (s)-[:EXTRACTED_FROM]->(u) "
        "FOREACH (_ IN CASE WHEN row.id='shared' THEN [1] ELSE [] END | CREATE (s)-[:EXTRACTED_FROM]->(v))",
        {"rows": [{"id": key, "identifier": key, "rev": "r", "space": keyspace, "text": key,
                   "conversationId": "run-u"} for key, keyspace in [
            ("released", "agent:a"), ("team", "team:t"), ("shared", "agent:a"), ("repeat", "agent:a")]]})
    await store.write("MATCH (v:Message {id:'m-v'}), (s:Statement {id:'repeat'}) "
                      "CREATE (p:Statement:Fact {id:'proof', identifier:'proof', rev:'r', space:'agent:a'})"
                      "-[:EXTRACTED_FROM]->(v), (p)-[:RESTATES]->(s)", {})
    actor = session(memory, grants_user_agent("u", "a"))
    if erase == "user":
        await memory.forget(Scope("u"), reason="error", by="operator")
    elif erase == "conversation":
        await actor.forget(reason="error")
    else:
        assert await actor.short_term.delete_message("m-u", reason="error")
    rows = await store.read("MATCH (s:Statement) RETURN s.id AS id, s.boundUserId AS user ORDER BY id", {})
    assert rows == [{"id": k, "user": "v"} for k in ("proof", "repeat", "shared")]
    assert not await store.read("MATCH (s:Statement)-[:EXTRACTED_FROM]->(:Message {id:'m-u'}) RETURN s.id AS id", {})
    assert await references(store) == [
        {"id": k, "space": space, "rev": None, "actor": "operator", "reason": "error"}
        for k, space in [("released", "agent:a"), ("team", "team:t")]]
    with pytest.raises(NotFoundError):
        await memory.lookup(Scope("w", agent_id="a"), "shared")
    assert (await memory.lookup(Scope("v", agent_id="a"), "shared"))[0].item.id == "shared"


async def test_entity_counts_contributions_and_review_pairs(memory, store):
    await store.write(
        "MATCH (u:Message {id:'m-u'}), (v:Message {id:'m-v'}), (c:Conversation {id:'run-u'}) "
        "CREATE (e:Entity {id:'e', key:'e', identifier:'e', rev:'new', name:'Corp', type:'company', "
        "space:'org:', description:'first', mentionCount:2}), "
        "(d:Entity {id:'d', key:'d', identifier:'d', rev:'old', name:'Alone', space:'org:'}), "
        "(u)-[:MENTIONS]->(e), (v)-[:MENTIONS]->(e), (u)-[:MENTIONS]->(d), (e)-[:SAME_AS {status:'pending'}]->(d), "
        "(e)<-[:CONTRIBUTES_TO]-(:EntityContribution {id:'a', agentId:'a', source:'extract', updatedAt:$now, rev:'a', "
        "description:'first', runIds:['run-u']}), "
        "(e)<-[:CONTRIBUTES_TO]-(:EntityContribution {id:'b', agentId:'b', source:'extract', updatedAt:$now, rev:'b', "
        "description:'second', runIds:['run-v']}), "
        "(c)-[:HAS_VERDICT]->(:Verdict {id:'judge'}), "
        "(:RunSet {id:'sample'})-[:INCLUDES]->(c)", {"now": datetime.now(timezone.utc)})
    await memory.forget(Scope("u"))
    rows = await store.read("MATCH (e:Entity) RETURN e.description AS description,e.mentionCount AS mentions,e.stage AS stage", {})
    assert rows == [{"description": "second", "mentions": 1, "stage": "choose"}]
    assert [(r["id"], r["rev"]) for r in await references(store)] == [("d", None), ("e", "a")]
    assert not await store.read("MATCH (v:Verdict) RETURN v.id AS id", {})
    assert await store.read("MATCH (r:RunSet) RETURN r.erasedMembers AS n", {}) == [{"n": 1}]


async def test_skills_keep_only_remaining_support(memory, store):
    await store.write(
        "MATCH (a:Conversation {id:'run-u'}), (b:Conversation {id:'run-v'}) "
        "CREATE (a)-[:HAS_TRACE]->(u:ReasoningTrace {id:'tu', userId:'u', conversationId:'run-u', space:'user:u'}), "
        "(b)-[:HAS_TRACE]->(v:ReasoningTrace {id:'tv', userId:'v', conversationId:'run-v', space:'user:v'}), "
        "(:Skill {id:'s', identifier:'s', rev:'s', space:'agent:a'})-[:HAS_VERSION]->"
        "(sv:SkillVersion {id:'sv', memberCount:2}), (sv)-[:DISTILLED_FROM]->(u), (sv)-[:DISTILLED_FROM]->(v), "
        "(:Skill {id:'d', identifier:'d', rev:'d', space:'agent:a'})-[:HAS_VERSION]->"
        "(:SkillVersion {id:'dv', memberCount:1})-[:DISTILLED_FROM]->(u)", {})
    await memory.forget(Scope("u"))
    assert await store.read("MATCH (v:SkillVersion) OPTIONAL MATCH (v)-[:DISTILLED_FROM]->(t) "
                            "RETURN v.id AS id,v.memberCount AS count,collect(t.id) AS members", {}) == [
        {"id": "sv", "count": 1, "members": ["tv"]}]
    assert [(r["id"], r["rev"]) for r in await references(store)] == [("d", None)]


async def test_agent_erasure_keeps_personal_runs_and_other_agents(memory, store):
    for user, agent in [("u", "a"), ("w", "b")]:
        await memory.long_term.add_fact(Scope(user, agent_id=agent), "X", "is", "Y", level="agent")
    await memory.forget(Scope.agent("a"))
    assert await store.read("MATCH (s:Statement) RETURN s.space AS space", {}) == [{"space": "agent:b"}]
    assert await store.read("MATCH (c:Conversation) RETURN c.agentId AS agent ORDER BY c.id", {}) == [
        {"agent": ""}, {"agent": ""}, {"agent": "b"}]
    assert [r["space"] for r in await references(store)] == ["agent:a"]


async def test_restricted_forget_changes_nothing(memory, store):
    current = await dump(store)
    for grants in (grants_workspace(), (Grant("user:u", "read"),)):
        with pytest.raises(VisibilityError):
            await session(memory, grants).forget()
    for scope, error in ((Scope(""), VisibilityError), (Scope.workspace(), VisibilityError),
                         (Scope("u", agent_id="a"), ValueError)):
        with pytest.raises(error):
            await memory.forget(scope)
    assert await dump(store) == current


async def test_single_user_reflections_are_bound_and_retain_remaining_provenance(store, config):
    cfg = config.with_values({"agents.enabled": True, "summarize.enabled": True, "summarize.stretch_targets": 2,
                              "summarize.period_conversations": 2, "summarize.min_conversations": 2,
                              "summarize.levels": ["observation", "conversation", "period", "recurring"]})
    m = Memory(store, config=cfg, llm=model())
    await m.setup()
    for i in range(4):
        scope = Scope("u", f"c{i}", agent_id="a")
        await m.remember(scope, said(*(f"Report {n}" for n in range(6)), prefix=f"c{i}-"))
    await m.flush()
    rows = await store.read("MATCH (r:Reflection) WHERE r.kind IS NOT NULL "
                            "RETURN r.identifier AS id, r.kind AS kind, r.userId AS owner", {})
    assert {r["kind"] for r in rows} == {"period", "recurring"}
    for row in rows:
        assert row["owner"] == "u"
        assert await m.lookup(Scope("u", agent_id="a"), row["id"])
        with pytest.raises(NotFoundError):
            await m.lookup(Scope("v", agent_id="a"), row["id"])
    await m.forget(Scope("u", "c0"))
    assert {r["id"] for r in await store.read("MATCH (r:Reflection) WHERE r.kind IS NOT NULL "
                                              "RETURN r.identifier AS id", {})} == {r["id"] for r in rows}
    await m.forget(Scope("u"))
    assert not await store.read("MATCH (r:Reflection) RETURN r.id AS id", {})


@pytest.mark.parametrize("batch_nodes", [None, 3], ids=["transaction", "batched"])
@pytest.mark.parametrize("second", ["u", "v"], ids=["single-owner", "multiple-owners"])
async def test_delayed_agent_period_cannot_restore_erased_inputs(store, config, monkeypatch, batch_nodes, second):
    now = datetime(2030, 1, 1, tzinfo=timezone.utc)
    cfg = config.with_values({
        "agents.enabled": True, "forget.batch_nodes": batch_nodes, "flush.lease_seconds": 1,
        "summarize.enabled": True, "summarize.stretch_targets": 2,
        "summarize.period_conversations": 2, "summarize.min_conversations": 2,
        "summarize.levels": ["observation", "conversation", "period"],
    })
    # Make the conversation summaries current so the next flush has only the
    # agent's analysis lease, with no individual conversation claim to wait for.
    peer = Memory(store, config=cfg.with_values({"summarize.min_conversations": 3}),
                  llm=model(), clock=lambda: now)
    await peer.setup()
    for i, owner in enumerate(("u", second)):
        await peer.remember(Scope(owner, f"c{i}", agent_id="a"),
                            said(*(f"Report {n}" for n in range(6)), prefix=f"c{i}-"))
    await peer.flush()
    summaries = await store.read(
        "MATCH (r:Reflection {space:'agent:a'}) RETURN r.id AS id, r.userId AS owner ORDER BY r.conversationId", {})
    assert [r["owner"] for r in summaries] == ["u", second]
    llm = model()
    worker = Memory(store, config=cfg, llm=llm, clock=lambda: now)
    await worker.setup()
    write = worker._write_for_user
    paused, resume = asyncio.Event(), asyncio.Event()
    candidate = []

    async def delay(user, ops, **kwargs):
        if user == "agent:a" and any(q == Q.USER_REFLECTION_WRITE for q, _ in ops):
            candidate.extend(p["props"] for q, p in ops if q == Q.USER_REFLECTION_WRITE)
            paused.set()
            await resume.wait()
        return await write(user, ops, **kwargs)

    monkeypatch.setattr(worker, "_write_for_user", delay)
    flush = asyncio.create_task(worker.flush())
    try:
        await asyncio.wait_for(paused.wait(), 15)
        [period] = candidate
        assert period["kind"] == "period" and period["userId"] == ("u" if second == "u" else None)
        assert set(period["sourceIds"]) == {r["id"] for r in summaries}
        assert len(llm.calls) == 1
        now += timedelta(seconds=2)
        await asyncio.wait_for(peer.forget(Scope("u")), 30)
        assert not flush.done()
    finally:
        resume.set()
        await asyncio.wait_for(flush, 30)
    assert not await store.read("MATCH (r:Reflection {space:'agent:a',kind:'period'}) RETURN r.id", {})
    assert await store.read("MATCH (r:Reflection {space:'agent:a'}) RETURN r.id AS id", {}) == (
        [{"id": summaries[1]["id"]}] if second == "v" else [])
