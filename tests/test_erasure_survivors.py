"""Erasing one contributor must narrow access in live data and in recovered copies."""

from datetime import datetime, timezone

import pytest

from neo4j_agent_memory import Memory, NotFoundError, Scope
from neo4j_agent_memory.snapshot import restore_graph, snapshot_graph
from neo4j_agent_memory.stores import RelateStore


@pytest.fixture
async def memory(store, config):
    m = Memory(store, config=config.with_values({"agents.enabled": True}))
    await m.setup()
    for user in ("u", "v"):
        await m.remember(Scope(user, "run-" + user, agent_id="a"),
                         [{"id": "m-" + user, "role": "user", "content": "source " + user}])
    return m


async def test_restore_rebinds_shared_memory_and_prunes_unattributed_history(memory, store, tmp_path):
    await store.write(
        "MATCH (u:Message {id:'m-u'}), (v:Message {id:'m-v'}) "
        "CREATE (s:Statement:Fact {id:'shared', identifier:'shared', rev:'r', space:'agent:a', agentId:'a', "
        "text:'shared policy', conversationId:'run-u'}), (s)-[:EXTRACTED_FROM]->(u), (s)-[:EXTRACTED_FROM]->(v), "
        "(s)-[:EARLIER_REVISION]->(:MemoryRevision {id:'shared:old', identifier:'shared', kind:'Fact', "
        "rev:'old', text:'private historical text', head:false}), "
        "(p:Statement:Fact {id:'peer', identifier:'peer', rev:'r', space:'agent:a', agentId:'a', "
        "text:'corroborated policy'})-[:EXTRACTED_FROM]->(u), "
        "(q:Statement:Fact {id:'proof', identifier:'proof', rev:'r', space:'agent:a', agentId:'a', "
        "text:'corroboration'})-[:EXTRACTED_FROM]->(v), (q)-[:RESTATES]->(p)", {})
    await store.write(
        "MATCH (u:Conversation {id:'run-u'}), (v:Conversation {id:'run-v'}) "
        "CREATE (u)-[:HAS_OBSERVATION]->(x:Observation {id:'x', identifier:'x', rev:'r', space:'agent:a', "
        "userId:'u', conversationId:'run-u'}), (v)-[:HAS_OBSERVATION]->(y:Observation {id:'y', identifier:'y', "
        "rev:'r', space:'agent:a', userId:'v', conversationId:'run-v'}), "
        "(p:Reflection {id:'period', identifier:'period', rev:'r', space:'agent:a', "
        "sourceIds:['x','y'], content:'summary'}), (p)-[:GROUNDED_IN]->(x), (p)-[:GROUNDED_IN]->(y), "
        "(:Reflection {id:'recurring', identifier:'recurring', rev:'r', space:'agent:a', "
        "sourceIds:['period'], content:'trend'})-[:GROUNDED_IN]->(p)", {})
    released = await memory.long_term.add_fact(Scope("u", "run-u", agent_id="a"), "Alex", "likes", "tea",
                                               level="agent")
    await memory.review.release(Scope.workspace(), [released.id])
    visitor = Scope("w", agent_id="a")
    assert await memory.lookup(visitor, released.identifier)
    assert await memory.lookup(visitor, "shared", rev="old")
    before = tmp_path / "before.jsonl"
    await snapshot_graph(store, before)
    await memory.forget(Scope("u"))

    async def check(m):
        user = Scope("v", agent_id="a")
        for key in ("shared", "peer", "proof", "period", "recurring"):
            assert await m.lookup(user, key)
            with pytest.raises(NotFoundError):
                await m.lookup(visitor, key)
        for scope in (user, visitor, Scope.workspace()):
            with pytest.raises(NotFoundError):
                await m.lookup(scope, released.identifier)
            with pytest.raises(NotFoundError):
                await m.lookup(scope, "shared", rev="old")
        assert (await m.lookup(user, "shared"))[0].item.conversation_id is None
        assert await m.store.read("MATCH (p:Reflection {id:'period'}) RETURN p.sourceIds AS ids", {}) == [
            {"ids": ["y"]}]

    await check(memory)
    dest = await RelateStore.open(tmp_path / "target.rl")
    try:
        restored = Memory(dest, config=memory.config)
        await restored.setup()
        await restore_graph(dest, before, forgotten=store)
        await restored.setup()
        await check(restored)
    finally:
        await dest.close()


@pytest.mark.parametrize("latest", ["lost", "kept"])
async def test_each_skill_version_needs_its_own_surviving_support(memory, store, tmp_path, latest):
    await store.write(
        "MATCH (a:Conversation {id:'run-u'}), (b:Conversation {id:'run-v'}) "
        "CREATE (a)-[:HAS_TRACE]->(u:ReasoningTrace {id:'tu', userId:'u', conversationId:'run-u', space:'user:u'}), "
        "(b)-[:HAS_TRACE]->(v:ReasoningTrace {id:'tv', userId:'v', conversationId:'run-v', space:'user:v'}), "
        "(s:Skill {id:'s', identifier:'skill', rev:'published', name:'How to', status:'published', "
        "latestVersionId:$latest, publishedAt:$now, agentId:'a', space:'agent:a'})-[:HAS_VERSION]->"
        "(lost:SkillVersion {id:'lost', rev:'r1', space:'agent:a', skillMd:'u only', memberCount:1}), "
        "(lost)-[:DISTILLED_FROM]->(u), (lost)-[:HAS_STEP]->(:SkillStep {id:'step', description:'private'}), "
        "(lost)-[:HAS_COMPONENT]->(:SkillComponent {id:'part', description:'private'}), "
        "(s)-[:HAS_VERSION]->(kept:SkillVersion {id:'kept', rev:'r2', space:'agent:a', "
        "skillMd:'shared', memberCount:2}), (kept)-[:DISTILLED_FROM]->(u), (kept)-[:DISTILLED_FROM]->(v)",
        {"latest": latest, "now": datetime.now(timezone.utc)})
    user = Scope("v", agent_id="a")
    assert (await memory.lookup(user, "skill", rev="r1"))[0].item.skill_md == "u only"
    before = tmp_path / "before.jsonl"
    await snapshot_graph(store, before)
    await memory.forget(Scope("u"))

    async def check():
        with pytest.raises(NotFoundError):
            await memory.lookup(user, "skill", rev="r1")
        if latest == "lost":
            with pytest.raises(NotFoundError):
                await memory.lookup(user, "skill")
        else:
            assert (await memory.lookup(user, "skill"))[0].item.skill_md == "shared"
        assert (await memory.lookup(user, "skill", rev="r2"))[0].item.skill_md == "shared"
        assert not await store.read("MATCH (n) WHERE n:SkillStep OR n:SkillComponent RETURN n.id AS id", {})
        assert await store.read(
            "MATCH (v:SkillVersion) RETURN v.rev AS rev, v.memberCount AS n, v.skillMd AS body ORDER BY rev", {}
        ) == [{"rev": "r1", "n": None, "body": None}, {"rev": "r2", "n": 1, "body": "shared"}]
        assert await store.read("MATCH (t:Tombstone {identifier:'skill'}) RETURN t.rev AS rev", {}) == [{"rev": "r1"}]

    await check()
    await memory.wipe(Scope.workspace())
    await restore_graph(store, before)
    await check()


async def test_an_emptied_agent_head_still_guards_its_earlier_revision_on_restore(memory, store, tmp_path):
    user = Scope("u", "run-u", agent_id="a")
    other = Scope("v", agent_id="a")
    old = await memory.reasoning.record_decision(user, chosen="private choice", level="agent")
    head = await memory.reasoning.set_decision_outcome(user, old.id, "result")
    await memory.forget_memory(Scope.workspace(), old.identifier, rev=head.rev, reason="legal")
    before = tmp_path / "after-head-forget.jsonl"
    await snapshot_graph(store, before)
    await memory.wipe(Scope.workspace())
    await restore_graph(store, before)
    [prior] = await memory.lookup(user, old.identifier, rev=old.rev)
    assert prior.item.chosen == "private choice" and prior.item.conversation_id == user.conversation_id
    with pytest.raises(NotFoundError):
        await memory.lookup(other, old.identifier, rev=old.rev)
    with pytest.raises(NotFoundError):
        await memory.lookup(user, old.identifier)
    await memory.forget(Scope("u"))
    assert not await store.read(
        "MATCH (r:MemoryRevision {identifier:$identifier}) RETURN r.rev AS rev", {"identifier": old.identifier})
