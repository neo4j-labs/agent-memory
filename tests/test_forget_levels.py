"""A user's erasure follows provenance across agent, team and workspace records."""

import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from neo4j_agent_memory import Grant, Memory, NotFoundError, Principal, Scope, SessionContext, VisibilityError
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.spaces import grants_team_writer, grants_user, grants_user_agent, grants_workspace
from support.entity_merges import merge_pair, references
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


def session(m, grants, team=None):
    return m.session(SessionContext("run-u", "u", "a", m.origin, Principal("operator", "human"), grants, team))


@pytest.mark.parametrize("writer", ["scope", "session", "team-only"])
async def test_explicit_team_writes_follow_user_without_team_grant(store, config, writer):
    memory = Memory(store, config=config.with_values({"agents.enabled": True}))
    await memory.setup()
    if writer == "scope":
        item = await memory.long_term.add_fact(Scope("u", team_id="t"), "Desk", "uses", "rail", level="team")
    else:
        grants = grants_team_writer("t")
        if writer == "session":
            grants += grants_user("u")
        actor = session(memory, grants, "t")
        item = await actor.long_term.add_fact("Desk", "uses", "rail", level="team")
    assert item.conversation_id == ("run-u" if writer == "session" else None)
    other = Scope("v", team_id="t")
    keep = await memory.long_term.add_fact(other, "Desk", "uses", "road", level="team")
    assert (await memory.lookup(other, item.identifier))[0].item.id == item.id
    with pytest.raises(NotFoundError):
        await memory.lookup(Scope("u"), item.identifier)
    await memory.forget(Scope("u"), reason="legal", by="operator")
    assert await store.read("MATCH (s:Statement) RETURN s.id AS id", {}) == [{"id": keep.id}]
    assert await references(store) == [
        {"id": item.identifier, "space": "team:t", "rev": None, "actor": "operator", "reason": "legal"}]
    assert (await memory.lookup(other, keep.identifier))[0].item == keep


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


@pytest.mark.parametrize("bob_agent", ["support", "research"])
async def test_forget_rechooses_another_users_description_and_embedding(store, config, bob_agent):
    from test_write_extract import Embedder

    embedder = Embedder()
    now = datetime.now(timezone.utc)
    memory = Memory(store, embedder, config.with_values({"agents.enabled": True}), clock=lambda: now)
    await memory.setup()
    alice = Scope("alice", agent_id="support")
    bob = Scope("bob", agent_id=bob_agent)
    product = await memory.long_term.add_entity(bob, "Seal", "product", description="Spare part")
    now += timedelta(seconds=1)
    updated = await memory.long_term.add_entity(alice, "Seal", "product", description="Private note")
    assert updated.description == "Private note"
    [lost] = await store.read("MATCH (c:EntityContribution {forUserId:'alice'}) RETURN c.rev AS rev", {})
    await memory.forget(Scope("alice"), reason="error", by="operator")
    assert (await memory.long_term.get_entity(bob, product.id)).description == "Spare part"
    assert embedder.texts[-1] == "Seal: Spare part"
    assert await references(store) == [
        dict(id=product.identifier, space="org:", rev=lost["rev"], actor="operator", reason="error")]
    with pytest.raises(NotFoundError):
        await memory.lookup(bob, product.identifier, rev=lost["rev"])
    assert "Private note" not in str(await dump(store))


async def test_forget_keeps_another_users_mention_and_unattributed_legacy_data(memory, store):
    add = memory.long_term.add_entity
    scope = Scope("u", agent_id="a")
    product = await add(scope, "Seal", "product", description="First")
    await store.write("MATCH (m:Message {id:'m-v'}), (e:Entity {id:$id}) CREATE (m)-[:MENTIONS]->(e)",
                      {"id": product.id})
    old = await add(scope, "Parts", "product", description="Older")
    await store.write("MATCH (c:EntityContribution {entityId:$id}) SET c.id='legacy' REMOVE c.forUserId",
                      {"id": old.id})
    await add(scope, "Parts", "product", description="New")
    await memory.forget(Scope("u"))
    get = memory.long_term.get_entity
    assert (await get(Scope("v"), product.id)).description is None
    assert (await get(Scope("v"), old.id)).description == "Older"
    assert len(await references(store)) == 2
    assert await store.read("MATCH (c:EntityContribution) RETURN c.id AS id", {}) == [{"id": "legacy"}]


async def test_conversation_without_messages_and_deleting_an_unrelated_message(memory, store):
    add = memory.long_term.add_entity
    first = await add(Scope("u", "empty", agent_id="a"), "First", "product")
    other = await add(Scope("v", "empty", agent_id="a"), "Second", "product")
    unlinked = await add(Scope("u", "run-u", agent_id="a"), "Part", "product", description="Explicit")
    actor = session(memory, grants_user_agent("u", "a"))
    assert await actor.short_term.delete_message("m-u")
    assert await actor.long_term.get_entity(unlinked.id) == unlinked
    await actor.forget()
    await memory.forget(Scope("u", "empty"))
    assert await memory.long_term.get_entity(Scope("v"), other.id) == other
    assert {r["id"] for r in await references(store) if r["rev"] is None} == {
        first.identifier, unlinked.identifier}
    for item in [unlinked, first]:
        with pytest.raises(NotFoundError):
            await memory.long_term.get_entity(Scope("v"), item.id)


@pytest.mark.parametrize("kind", ["KNOWS", "works with"])
async def test_shared_relationship_restores_each_property_until_last_support(memory, store, kind):
    add = memory.long_term.add_entity
    owner = Scope("w", agent_id="b")
    first = await add(owner, "First", "person")
    second = await add(owner, "Second", "person")
    link = memory.long_term.add_relationship
    args = (first.id, second.id, kind)
    bob = Scope("v", agent_id="a")
    actor = session(memory, grants_user_agent("u", "a"))
    edge = await link(bob, *args, properties={"color": "red", "year": 2024})
    await actor.long_term.add_relationship(*args, properties={"color": "blue", "year": None, "note": "private"})
    await link(bob, *args, properties={"other": [1, 2]})
    query = "MATCH (:Entity)-[r {id:$id}]->(:Entity) RETURN properties(r) AS p"
    assert (await store.read(query, {"id": edge.id}))[0]["p"]["color"] == "blue"
    [removed] = await store.read("MATCH (c:EntityContribution {forUserId:'u'}) RETURN c.rev AS rev", {})
    await memory.forget(Scope("u"), reason="legal", by="operator")
    [row] = await store.read(query, {"id": edge.id})
    assert (row["p"]["color"], row["p"]["year"], row["p"]["other"]) == ("red", 2024, [1, 2])
    assert "note" not in row["p"] and "private" not in str(await dump(store))
    assert await references(store) == [dict(id=edge.id, rev=removed["rev"], space="org:",
                                            reason="legal", actor="operator")]
    await memory.forget(Scope("v"))
    assert not await store.read(query, {"id": edge.id})
    assert await memory.long_term.get_entity(owner, first.id) == first
    assert await memory.long_term.get_entity(owner, second.id) == second


async def test_relationship_support_survives_a_merge_and_conversation_forget(memory, store):
    add = memory.long_term.add_entity
    owner = Scope("w", agent_id="b")
    first = await add(owner, "First", "person")
    second = await add(owner, "Second", "person")
    survivor = await add(owner, "Survivor", "person")
    user = session(memory, grants_user_agent("u", "a"))
    await user.long_term.add_relationship(first.id, second.id, "KNOWS", properties={"note": "lost"})
    await memory.long_term.add_relationship(owner, first.id, second.id, "KNOWS", properties={"other": True})
    await memory.long_term.merge_duplicate_entities(owner, first.id, survivor.id)
    await user.forget()
    assert "lost" not in str(await dump(store))
    assert await store.read("MATCH (:Entity)-[r:KNOWS]->(:Entity) RETURN r.other AS other", {}) == [
        {"other": True}, {"other": True}]


async def test_forget_erases_reassigned_statement_despite_cross_agent_restatement(store, config):
    from test_runs_assign import matching_runs

    memory = await matching_runs(store, config)
    await memory.runs.assign(Scope.workspace(), ["r2"], "b")
    [moved] = await store.read("MATCH (s:Fact {space:'agent:b'}) RETURN s.identifier AS id", {})
    await memory.forget(Scope("u2"))
    assert any(r["id"] == moved["id"] and r["space"] == "agent:b" for r in await references(store))
    with pytest.raises(NotFoundError):
        await memory.lookup(Scope.workspace(), moved["id"])
    assert await store.read("MATCH (s:Statement) RETURN s.space AS space, s.boundUserId AS user, count(*) AS n",
                            {}) == [{"space": "agent:a", "user": "u1", "n": 2}]


@pytest.mark.parametrize("method", ["confirm", "direct"])
@pytest.mark.parametrize("erase", ["source", "target"])
@pytest.mark.parametrize("batch", ["default", "interrupt"])
async def test_forget_merged_entity(store, config, monkeypatch, method, erase, batch):
    from neo4j_agent_memory import engine
    from test_write_extract import Embedder

    if batch == "interrupt":
        config = config.with_values({"forget.batch_nodes": 1})
    embedder = Embedder()
    memory = Memory(store, embedder, config.with_values({"agents.enabled": True}))
    await memory.setup()
    a, b, workspace = Scope("u", agent_id="a"), Scope("v", agent_id="a"), Scope.workspace()
    add = memory.long_term.add_entity
    private = await add(a, "Private Name", "company", description="Private transfer")
    public = await add(b, "Public Name", "company", description="Public text" if erase == "target" else None)
    await add(b, "PUBLIC NAME", "company")
    source, target = (private, public) if erase == "source" else (public, private)
    fact = await memory.long_term.add_fact(b, "Transit", "runs", "daily", level="agent")
    await store.write("MATCH (s:Statement {id:$fact}), (e:Entity {id:$entity}) CREATE (s)-[:ABOUT]->(e)",
                      {"fact": fact.id, "entity": source.id})
    await merge_pair(memory, source, target, method)
    get = memory.long_term.get_entity_by_name
    merged = await get(workspace, "Private Name")
    assert merged.id == target.id
    aliases = "MATCH (a:Alias) RETURN a.norm AS norm"
    copied = method == "confirm" and erase == "source"
    if copied:
        assert merged.description == "Private transfer"
        assert embedder.texts[-1] == "Public Name: Private transfer"
        assert await store.read(aliases, {}) == [{"norm": "private name"}]
    [lost] = await store.read("MATCH (c:EntityContribution {forUserId:'u'}) RETURN c.rev AS rev", {})
    embedder.texts.clear()

    async def check_repair():
        assert await get(workspace, "Private Name") is None
        live = await get(workspace, "PUBLIC NAME")
        assert live.id == public.id and live.identifier == public.identifier and live.merged_into is None
        assert live.aliases == ("PUBLIC NAME",) and live.description == public.description
        if erase == "source":
            assert live.rev != merged.rev
            assert await store.read("MATCH (e:Entity) RETURN e.parentRevs AS parents", {}) == [
                {"parents": [merged.rev]}]
        assert not await store.read(aliases, {})
        assert await store.read("MATCH (s:Fact)-[:ABOUT]->(e:Entity) RETURN s.id AS fact, e.id AS entity", {}) == [
            {"fact": fact.id, "entity": public.id}]
        assert "Private transfer" not in str(await dump(store))
        assert {(r["id"], r["rev"]) for r in await references(store)} == {
            (private.identifier, lost["rev"]), (private.identifier, None)}
        if copied:
            assert embedder.texts == ["Public Name"]
            [row] = await store.read("MATCH (e:Entity) RETURN e.embedding AS vector", {})
            assert row["vector"] == pytest.approx(Embedder().embed_query("Public Name"))

    if batch == "interrupt":
        write = memory._forget.write_erasure

        async def interrupt(job, ops, **kwargs):
            await write(job, ops, **kwargs)
            if any(q == Q.TOMBSTONE_RECORD for q, _ in ops):
                raise RuntimeError("after retiring the contribution")

        with monkeypatch.context() as patch:
            patch.setattr(memory._forget, "write_erasure", interrupt)
            with pytest.raises(RuntimeError, match="after retiring"):
                await memory.forget(Scope("u"))
        await check_repair()
        assert await engine.reclaim(memory) == 1
    else:
        await memory.forget(Scope("u"))
    await check_repair()


@pytest.mark.parametrize("method", ["confirm", "direct"])
async def test_forget_prunes_spellings_added_after_merge(memory, store, method):
    a, b = Scope("u", agent_id="a"), Scope("v", agent_id="a")
    add = memory.long_term.add_entity
    source = await add(a, "PRIVATE NAME", "company")
    target = await add(b, "Public Name", "company")
    await merge_pair(memory, source, target, method)
    await add(a, "Private Name", "company")
    await add(b, "PUBLIC NAME", "company")
    get = memory.long_term.get_entity_by_name
    assert (await get(b, "Private Name")).id == target.id

    await memory.forget(Scope("u"))
    assert await get(b, "Private Name") is None
    assert (await get(b, "Public Name")).aliases == ("PUBLIC NAME",)
    assert not await store.read("MATCH (a:Alias) RETURN a.norm AS norm", {})


@pytest.mark.parametrize("nested", [False, True])
async def test_forget_rechooses_merged_member_while_preserving_other_support(store, config, nested):
    from test_write_extract import Embedder

    embedder = Embedder()
    now = datetime.now(timezone.utc)
    memory = Memory(store, embedder, config.with_values({"agents.enabled": True, "curation.direct_writes": True}),
                    clock=lambda: now)
    await memory.setup()
    a, b = Scope("u", agent_id="a"), Scope("v", agent_id="a")
    add = memory.long_term.add_entity
    member = await add(b, "Supported", "company", description="Other user")
    now += timedelta(seconds=1)
    await add(a, "Supported", "company", description="Private transfer")
    target = await add(Scope(""), "Official", "company")
    await memory.remember(Scope("v", "run-v", agent_id="a"), said("Supported"))
    await store.write("MATCH (e:Entity {id:$id}), (m:Message {id:'m1'}) CREATE (m)-[:MENTIONS]->(e)",
                      {"id": member.id})
    if nested:
        middle = await add(b, "Middle", "company")
        await merge_pair(memory, member, middle, "confirm")
        await merge_pair(memory, middle, target, "confirm")
    else:
        await merge_pair(memory, member, target, "confirm")
    assert (await memory.long_term.get_entity(b, target.id)).description == "Private transfer"
    embedder.texts.clear()
    await memory.forget(Scope("u"))
    live = await memory.long_term.get_entity_by_name(b, "Supported")
    assert live.id == target.id and live.description == "Other user"
    assert (await memory.long_term.get_entity(b, member.id)).description == "Other user"
    names = {"Supported", "Official", "Middle"} if nested else {"Supported", "Official"}
    assert set(embedder.texts) == {f"{name}: Other user" for name in names}
    assert "Private transfer" not in str(await dump(store))
    rows = await store.read("MATCH (a:Alias)-[:ALIAS_OF]->(e:Entity {id:$id}) RETURN a.norm AS norm, e.mentionCount AS n",
                            {"id": target.id})
    assert {(r["norm"], r["n"]) for r in rows} == {(n.lower(), 1) for n in names - {"Official"}}
    assert await store.read("MATCH (c:EntityContribution {source:'admin'}) RETURN c.entityId AS id", {}) == [
        {"id": target.id}]
    assert len(await references(store)) == 1


async def test_forget_repointed_member_scrubs_intermediate_copies_and_keeps_admin(store, config):
    memory = Memory(store, config=config.with_values({"agents.enabled": True, "curation.direct_writes": True}))
    await memory.setup()
    add = memory.long_term.add_entity
    a, b = Scope("u", agent_id="a"), Scope("v", agent_id="a")
    member = await add(a, "Private Name", "company", description="Private transfer")
    middle = await add(b, "Middle", "company")
    target = await add(Scope(""), "Official", "company", description="Administrator")
    await merge_pair(memory, member, middle, "confirm")
    await merge_pair(memory, middle, target, "confirm")
    assert (await memory.long_term.get_entity_by_name(b, "Private Name")).id == target.id
    await memory.forget(Scope("u"))
    assert await memory.long_term.get_entity_by_name(b, "Private Name") is None
    live = await memory.long_term.get_entity_by_name(b, "Middle")
    assert live.id == target.id and live.description == "Administrator" and live.aliases == ("Middle",)
    assert await store.read("MATCH (a:Alias) RETURN a.norm AS norm", {}) == [{"norm": "middle"}]
    assert "Private transfer" not in str(await dump(store))
    await memory.review.unmerge(Scope.workspace(), middle.id)
    restored = await memory.long_term.get_entity(b, middle.id)
    assert not restored.aliases and restored.description is None


async def _interrupt_relationship_forget(memory, monkeypatch, writer):
    write = memory._forget.write_erasure

    async def interrupt(job, ops, **kwargs):
        await write(job, ops, **kwargs)
        if any(q == Q.ERASE_RELATION_CHOICE for q, _ in ops):
            raise RuntimeError("after relationship retirement")

    with monkeypatch.context() as patch:
        patch.setattr(memory._forget, "write_erasure", interrupt)
        with pytest.raises(RuntimeError, match="after relationship retirement"):
            await memory.forget(writer)


@pytest.mark.parametrize("creator_first", [True, False])
@pytest.mark.parametrize("batch", ["default", "single", "interrupt"])
@pytest.mark.parametrize("keep_one", [False, True])
async def test_forget_last_relationship_rechecks_both_ends(store, config, monkeypatch, creator_first, batch, keep_one):
    from neo4j_agent_memory import engine

    if batch != "default":
        config = config.with_values({"forget.batch_nodes": 1})
    memory = Memory(store, config=config.with_values({"agents.enabled": True}))
    await memory.setup()
    owner, writer, viewer = Scope("owner"), Scope("writer"), Scope("viewer")
    add = memory.long_term.add_entity
    a = await add(owner, "One", "person")
    b = await add(owner, "Two", "person")
    if keep_one:
        await add(viewer, "Two", "person", description="Independent")
    edge = await memory.long_term.add_relationship(writer, a.id, b.id, "KNOWS", properties={"note": "sensitive"})
    [relation] = await store.read("MATCH (c:EntityContribution {forUserId:'writer'}) RETURN c.rev AS rev", {})
    created = await store.read("MATCH (c:EntityContribution {forUserId:'owner'})-[:CONTRIBUTES_TO]->(e) "
                               "RETURN e.identifier AS id, c.rev AS rev", {})

    async def erase_writer():
        if batch != "interrupt":
            await memory.forget(writer)
            return
        await _interrupt_relationship_forget(memory, monkeypatch, writer)
        assert (edge.id, relation["rev"]) in {(r["id"], r["rev"]) for r in await references(store)}
        assert await engine.reclaim(memory) == 1

    if creator_first:
        await memory.forget(owner)
        assert [e.id for e in await memory.long_term.get_related_entities(viewer, a.id)] == [b.id]
        await erase_writer()
    else:
        await erase_writer()
        assert not await memory.long_term.get_related_entities(viewer, a.id)
        assert (await memory.long_term.get_entity(viewer, a.id)).id == a.id
        await memory.forget(owner)
    assert not await store.read("MATCH ()-[r:KNOWS]->() RETURN r.id", {})
    assert await store.read("MATCH (c:EntityContribution) RETURN c.forUserId AS owner", {}) == (
        [{"owner": "viewer"}] if keep_one else [])
    assert await store.read("MATCH (e:Entity) RETURN e.id AS id", {}) == ([{"id": b.id}] if keep_one else [])
    records = {(r["id"], r["rev"]) for r in created} | {(edge.id, relation["rev"]), (a.identifier, None)}
    if keep_one:
        assert (await memory.long_term.get_entity(viewer, b.id)).description == "Independent"
    else:
        records.add((b.identifier, None))
    for item in [a] if keep_one else [a, b]:
        assert await memory.long_term.get_entity_by_name(viewer, item.name) is None
        with pytest.raises(NotFoundError):
            await memory.lookup(viewer, item.identifier)
    refs = await references(store)
    assert len(refs) == len(records)
    assert {(r["id"], r["rev"]) for r in refs} == records


async def test_forget_relationship_orphan_and_independent_message(memory, store):
    owner = Scope("v", agent_id="a")
    add = memory.long_term.add_entity
    source = await add(owner, "One", "person")
    target = await add(owner, "Two", "person")
    link = memory.long_term.add_relationship
    writer = Scope("u", agent_id="a")
    orphan = await link(writer, source.id, target.id, "KNOWS", properties={"note": "orphan"})
    live = await link(writer, target.id, source.id, "KNOWS", properties={"note": "explicit"})
    other = await link(owner, source.id, target.id, "works with", properties={"note": "independent"})
    # Older unmerges deleted only the public copy, leaving both private links.
    await store.write("MATCH ()-[r:KNOWS {id:$id}]->() DELETE r", {"id": orphan.id})
    await store.write("MATCH ()-[r:KNOWS {id:$id}]->() SET r.sourceMessages=['m-v']", {"id": live.id})
    support = ("MATCH (:Entity)<-[o:SUPPORTED_BY]-(c:EntityContribution)-[p:TARGETS]->(:Entity) "
               "RETURN c.entityId AS id, c.rev AS rev, o.note AS position, p.note AS note")
    before = await store.read(support, {})
    assert {r["note"] for r in before} == {"orphan", "explicit", "independent"}
    await memory.forget(Scope("u"))
    assert await store.read(support, {}) == [r for r in before if r["id"] == other.id]
    assert not await store.read("MATCH (c:EntityContribution {forUserId:'u'}) RETURN c.id", {})
    assert await store.read("MATCH ()-[r:KNOWS]->() RETURN r.id AS id, r.sourceMessages AS sources, "
                            "r.note AS note, r.method AS method", {}) == [
        dict(id=live.id, sources=["m-v"], note=None, method="llm")]
    assert {(r["id"], r["rev"]) for r in await references(store)} == {
        (r["id"], r["rev"]) for r in before if r["id"] != other.id}


async def test_forget_merged_relationship_interrupted_with_both_ends_unsupported(store, config, monkeypatch):
    from neo4j_agent_memory import engine

    memory = Memory(store, config=config.with_values({"agents.enabled": True, "forget.batch_nodes": 1}))
    await memory.setup()
    owner, writer = Scope("owner"), Scope("writer")
    source, target, other = [await memory.long_term.add_entity(owner, name, "person")
                             for name in ("Source", "Target", "Other")]
    await memory.long_term.add_relationship(writer, source.id, other.id, "KNOWS", properties={"note": "private"})
    await merge_pair(memory, source, target, "direct")
    await memory.forget(owner)
    assert len(await store.read("MATCH (e:Entity) RETURN e.id", {})) == 3
    await _interrupt_relationship_forget(memory, monkeypatch, writer)
    assert await engine.reclaim(memory) == 1
    assert not await store.read("MATCH (e:Entity) RETURN e.id", {})
    assert not await store.read("MATCH (c:EntityContribution) RETURN c.id", {})
    assert {r["id"] for r in await references(store) if r["rev"] is None} == {
        source.identifier, target.identifier, other.identifier}


@pytest.mark.parametrize("first", ["message", "conversation"])
@pytest.mark.parametrize("other", [False, True])
async def test_extracted_workspace_entity_cannot_outlive_its_users_erasure(store, first, other):
    """Deleting the only message that mentions an extracted workspace entity must not hide
    the entity from the user's later erasure (notebook 04 with a real model, #532)."""
    from neo4j_agent_memory import MemoryConfig
    from neo4j_agent_memory.testing import ScriptedEmbedder, ScriptedLLM, scripted_embedding

    config = MemoryConfig(embedding=scripted_embedding()).with_values(
        {"agents.enabled": True, "extract.enabled": True})
    llm = ScriptedLLM(entities={"Vireo824": ("object", None)})
    memory = Memory(store, ScriptedEmbedder(), config, llm=llm)
    await memory.setup()

    def actor(user, run):
        return memory.session(SessionContext(run, user, "a", memory.origin, Principal("a", "agent"),
                                             grants_user_agent(user, "a")))

    alice = actor("u", "run-u")
    [pickup] = await alice.remember([{"role": "user", "content": "My pickup code is Vireo824."}])
    if other:
        await actor("v", "run-v").remember([{"role": "user", "content": "Is Vireo824 my code too?"}])
    await memory.flush()

    async def entities():
        return await store.read("MATCH (e:Entity {name:'Vireo824'}) RETURN e.space AS space, "
                                "e.mentionCount AS mentions", {})

    assert await entities() == [{"space": "org:", "mentions": 2 if other else 1}]
    [identifier] = [r["i"] for r in await store.read("MATCH (e:Entity {name:'Vireo824'}) RETURN e.identifier AS i", {})]

    async def retired():
        # A whole-memory tombstone (no revision) records the entity's retirement.
        return await store.read("MATCH (t:Tombstone {identifier:$i}) WHERE t.rev IS NULL "
                                "RETURN t.space AS space, t.reason AS reason", {"i": identifier})

    expected = [] if other else [{"space": "org:", "reason": "user_request"}]
    if first == "message":
        assert await alice.short_term.delete_message(pickup.id, reason="user_request")
    else:
        await alice.forget(reason="user_request")
    # The narrower deletion already retires an entity it leaves without support; another
    # user's surviving mention keeps it. The user's erasure then leaves nothing more behind.
    remaining = [{"space": "org:", "mentions": 1}] if other else []
    assert (await entities(), await retired()) == (remaining, expected)
    await memory.forget(Scope("u"))
    assert (await entities(), await retired()) == (remaining, expected)
