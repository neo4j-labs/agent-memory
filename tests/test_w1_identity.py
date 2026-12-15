"""End-to-end identity, revision and erasure checks with agents enabled on both engines."""

from datetime import datetime, timezone

import pytest

from neo4j_agent_memory import Memory, NotFoundError, Scope, VisibilityError, forgetting, keys, queries as Q, revisions
from neo4j_agent_memory.snapshot import restore_graph, snapshot_graph
from neo4j_agent_memory.spaces import grants_workspace, grants_workspace_admin
from neo4j_agent_memory.write.communities import write_partition
from support.recording import dump
from test_community_summaries import llm
from support.skill_scenarios import finish, run, session, setup
from test_write_extract import said
from write_fakes import ScriptedLLM, ent, extract_reply

U = Scope("alice", "chat", agent_id="a")
W = Scope.workspace()


@pytest.fixture
async def memory(store, config):
    m = Memory(store, config=config.with_values({"agents.enabled": True}))
    await m.setup()
    return m


async def test_forget_then_recover_in_the_same_store(store, config, tmp_path):
    model = ScriptedLLM(extract_reply([ent("Delta", "organization", "A company")]))
    m = Memory(store, config=config.with_values({"agents.enabled": True, "extract.enabled": True}), llm=model)
    await m.setup()
    await m.remember(U, said("Delta is a company.", prefix="only"))
    await m.flush()
    entity, = await store.read("MATCH (e:Entity) RETURN e.identifier AS id", {})
    statement = await m.long_term.add_fact(Scope("bob"), "cars", "have", "wheels")
    ids = [statement.identifier, entity["id"]]
    before = tmp_path / "before.jsonl"
    await snapshot_graph(store, before)
    await m.forget_memory(Scope("bob"), statement.identifier, reason="error")
    await m.forget(Scope("alice"))
    assert await forgetting.forgotten(m, [(i, None) for i in ids]) == {(i, None) for i in ids}
    await m.wipe(W, keep_workbench=False)
    await restore_graph(store, before)
    assert not await store.read("MATCH (n) WHERE (n:Statement OR n:Entity OR n:MemoryRevision) "
                                "AND n.identifier IN $ids RETURN n.id AS id", {"ids": ids})
    for kind, identifier in zip(("Fact", "Entity"), ids):
        with pytest.raises(NotFoundError):
            await m.lookup(Scope("bob"), identifier)
        assert await revisions.revise(m, kind, identifier, {"rev": "later", "text": "return"}) == "forgotten"


async def test_in_place_edits_keep_identifiers(store, config):
    cfg = config.with_values({"agents.enabled": True, "communities.summaries": True})
    m = Memory(store, config=cfg, llm=llm())
    await m.setup()
    original = await m.long_term.add_entity(U, "Alpha", "company", description="first")
    await m.long_term.add_entity(U, "Alpha", "company", description="second")
    decision = await m.reasoning.record_decision(U, chosen="train")
    await m.reasoning.set_decision_outcome(U, decision.id, "arrived")
    for first, value in ((original, "second"), (decision, "arrived")):
        edited, = await m.lookup(U, first.identifier)
        assert edited.identifier == first.identifier and edited.rev != first.rev and edited.parent_revs == (first.rev,)
        assert value in (getattr(edited.item, "description", None), getattr(edited.item, "outcome", None))

    # Drive the same window upsert the summarizer uses twice, changing only the content.
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    for content in ("first", "second"):
        candidate = {**keys.mint("summarize", "summarize-v1", "fake-model"), "id": "obs",
                     "props": {"content": content, "agentId": "a", "userId": "alice", "space": "agent:a"}}
        await store.write(Q.OBSERVATION_WRITE, {"now": now, "conversationId": "chat", "observations": [candidate]})
        if content == "first":
            identifier, previous = candidate["identifier"], candidate["rev"]
    changed, = await m.lookup(U, identifier)
    assert changed.item.content == "second" and changed.identifier == identifier
    assert changed.rev != previous and changed.parent_revs == (previous,)

    # A supplied partition exercises the community summary writer even without a projection.
    members = [original.id, *[(await m.long_term.add_entity(U, name, "company")).id for name in ("Beta", "Gamma")]]
    await write_partition(m, "alice", [members])
    await m.flush()
    node, = await store.read("MATCH (n:Community) RETURN properties(n) AS props", {})
    props = node["props"]
    assert props["summary"]
    await store.write("MATCH (n:Community) REMOVE n.summaryInputHash", {})
    changed_model = llm(lambda _: '{"title":"Companies","summary":"Three companies."}')
    m = Memory(store, config=cfg, llm=changed_model)
    await m.setup()
    await m.flush()
    summary, = await m.lookup(U, props["identifier"])
    assert summary.item.summary == "Three companies." and summary.provenance.stage == "communities"
    assert summary.rev != props["rev"] and summary.parent_revs == (props["rev"],)


async def test_parallel_heads_share_a_conflict_until_resolved(memory):
    first = await memory.reasoning.record_decision(U, chosen="bus")
    second = await memory.reasoning.set_decision_outcome(U, first.id, "cancelled")
    key = first.identifier
    assert await revisions.revise(memory, "Decision", key, {
        "rev": "parallel", "parentRevs": [first.rev], "chosen": "train", "text": "train",
    }) == "branched"
    left, right = await memory.lookup(U, key)
    assert left.conflict and left.conflict == right.conflict and {left.rev, right.rev} == {second.rev, "parallel"}
    assert await revisions.revise(memory, "Decision", key, {
        "rev": "joint", "parentRevs": [left.rev, right.rev], "chosen": "taxi", "text": "taxi",
    }) == "resolved"
    joint, = await memory.lookup(U, key)
    assert joint.conflict is None and joint.rev == "joint" and joint.item.chosen == "taxi"


@pytest.mark.parametrize("copy", ["latest", "stale", "unknown"])
async def test_restore_knows_which_workspace_withdrawals_a_skill_superseded(store, config, tmp_path, copy):
    memory = await setup(store, config)
    for cid in ("first", "second"):
        await run(memory, cid)
    agent = Scope.agent("a")
    sid = await finish(memory, agent, await memory.skills.distill(agent))
    # Deliberately tie every publication and withdrawal timestamp.
    memory = Memory(store, config=memory.config, clock=lambda: datetime(2026, 12, 1, tzinfo=timezone.utc))
    await memory.setup()
    await memory.skills.publish(W, sid, audience="workspace")
    row, = await store.read("MATCH (s:Skill {id:$id}) RETURN s.identifier AS key", {"id": sid})
    key = row["key"]
    source = tmp_path / "workspace.jsonl"
    for cycle in range(2):
        if copy == "stale" and cycle == 1:
            await snapshot_graph(store, source)
        await memory.skills.unpublish(W, sid)
        step, = await store.read("MATCH (s:Skill {id:$id}) RETURN s.rev AS rev", {"id": sid})
        await memory.skills.publish(W, sid, audience="workspace")
        current, = await memory.lookup(W, key)
        assert current.parent_revs == (step["rev"],)
    if copy != "stale":
        await snapshot_graph(store, source)
    if copy == "unknown":
        await forgetting.write_withdrawal(memory, identifier=key, rev="unrelated", space="org:")

    await memory.wipe(W, keep_workbench=False)
    await restore_graph(store, source)
    marks = await store.read("MATCH (w:Withdrawal {identifier:$key}) RETURN w.rev AS rev", {"key": key})
    assert len(marks) == (3 if copy == "unknown" else 2)
    if copy == "latest":
        restored, = await memory.lookup(W, key)
        assert restored == current
        assert (await memory.skills.get(W, sid)).status == "published"
    else:
        with pytest.raises(NotFoundError):
            await memory.lookup(W, key)
        assert not await store.read("MATCH (v:SkillVersion) RETURN v.id AS id", {})


async def test_withdrawals_leave_content_and_prevent_stale_publication(store, config, tmp_path):
    m = await setup(store, config)
    agent = Scope.agent("a")
    for cid in ("first", "second"):
        await run(m, cid)
    job = await m.skills.distill(agent, conversation_ids=["first", "second"])
    sid = await finish(m, agent, job)
    await m.skills.publish(W, sid, audience="workspace")
    skill, = await store.read("MATCH (s:Skill) RETURN s.identifier AS key, s.rev AS rev", {})
    personal = await m.long_term.add_fact(Scope("bob"), "A", "is", "B")
    before = tmp_path / "public.jsonl"
    await snapshot_graph(store, before)
    reopened = Memory(store, config=m.config)
    await forgetting.write_withdrawal(reopened, identifier=personal.identifier, rev=personal.rev, space="user:bob")
    assert await store.read("MATCH (w:Withdrawal) RETURN w.origin AS origin", {}) == [{"origin": m.origin}]
    assert (await m.lookup(Scope("bob"), personal.identifier))[0].item == personal
    await m.skills.unpublish(W, sid)
    assert (await m.skills.get(W, sid)).space == "agent:a"
    assert not await m.skills.recall(W, "booking")
    assert not [r async for r in forgetting.tombstones(m, spaces=["org:", "user:bob"])]
    assert await store.read("MATCH (w:Withdrawal) RETURN w.identifier AS id, w.space AS space ORDER BY space", {}) == [
        {"id": skill["key"], "space": "org:"}, {"id": personal.identifier, "space": "user:bob"}]
    await m.wipe(W, keep_workbench=False)
    await restore_graph(store, before)
    for scope, key in ((W, skill["key"]), (Scope("bob"), personal.identifier)):
        with pytest.raises(NotFoundError):
            await m.lookup(scope, key)
    assert not await store.read("MATCH (s:Skill {space:'org:'}) RETURN s.id AS id", {})


async def test_administrator_wipe_preserves_all_records(memory, store):
    fact = await memory.long_term.add_fact(Scope("alice"), "tea", "is", "hot")
    other = await memory.long_term.add_fact(Scope("bob"), "ice", "is", "cold")
    await forgetting.write_withdrawal(memory, identifier=other.identifier, rev=other.rev, space="user:bob")
    await memory.forget(Scope("alice"))
    before = await dump(store)
    with pytest.raises(VisibilityError):
        await session(memory, grants_workspace()).wipe()
    assert await dump(store) == before

    async def ledger():
        return await store.read("MATCH (n) WHERE n:Tombstone OR n:Withdrawal OR "
                                "(n:PipelineMeta AND (n.id='store' OR n.erasedAt IS NOT NULL)) "
                                "RETURN properties(n) AS props ORDER BY n.id", {})

    records = await ledger()
    assert len(records) == 4
    await session(memory, grants_workspace_admin()).wipe()
    for keep in (True, False):
        if not keep:
            await memory.wipe(W, keep_workbench=False)
        assert await ledger() == records
        assert await revisions.revise(memory, "Fact", fact.identifier, {"rev": "new", "text": "replay"}) == "forgotten"


@pytest.mark.parametrize("cleanup", ["identifier", "agent", "user", "conversation"])
async def test_emptied_primary_does_not_orphan_history(memory, store, cleanup):
    original = await memory.reasoning.record_decision(U, chosen="bus", level="agent")
    edited = await memory.reasoning.set_decision_outcome(U, original.id, "late")
    key = original.identifier
    await memory.forget_memory(U, key, rev=edited.rev, reason="legal")
    with pytest.raises(NotFoundError):
        await memory.lookup(U, key)
    earlier, = await memory.lookup(U, key, rev=original.rev)
    assert earlier.item.chosen == "bus" and earlier.item.outcome is None
    with pytest.raises(NotFoundError):
        await memory.lookup(Scope("eve", agent_id="a"), key, rev=original.rev)
    if cleanup == "identifier":
        await memory.forget_memory(U, key, reason="error")
    elif cleanup == "agent":
        await memory.forget(Scope.agent("a"))
    elif cleanup == "user":
        await memory.forget(Scope("alice"))
    else:
        await memory.forget(Scope("alice", "chat"))
    assert not await store.read("MATCH (r:MemoryRevision {identifier:$id}) RETURN r.rev AS rev", {"id": key})
    assert await forgetting.forgotten(memory, [(key, None)]) == {(key, None)}
    assert await revisions.revise(memory, "Decision", key, {"rev": "return", "parentRevs": [edited.rev]}) == "forgotten"


@pytest.mark.parametrize("revive", [False, True])
async def test_team_erasure_reaches_history_after_forgetting_a_revision(memory, store, revive):
    scope = Scope("alice", team_id="red")
    other = Scope("bob", team_id="red")
    original = await memory.reasoning.record_decision(scope, chosen="bus", level="team")
    edited = await memory.reasoning.set_decision_outcome(other, original.id, "late")
    key = original.identifier
    await memory.forget_memory(scope, key, rev=edited.rev, reason="error")
    [earlier] = await memory.lookup(other, key, rev=original.rev)
    assert earlier.item.chosen == "bus" and "alice" not in repr(earlier)
    if revive:
        assert await revisions.revise(memory, "Decision", key, {
            "rev": "child", "parentRevs": [edited.rev], "chosen": "car", "text": "car",
        }) == "applied"
        [current] = await memory.lookup(other, key)
        assert current.item.chosen == "car" and "alice" not in repr(current)
    await memory.forget(Scope("alice"))
    with pytest.raises(NotFoundError):
        await memory.lookup(other, key, rev=original.rev)
    assert not await store.read("MATCH (r:MemoryRevision {identifier:$id}) RETURN r.rev AS rev", {"id": key})
    assert await forgetting.forgotten(memory, [(key, None)]) == {(key, None)}


async def test_sibling_and_binding_survive_primary_erasure(memory, store):
    original = await memory.reasoning.record_decision(U, chosen="bus", level="agent")
    current = await memory.reasoning.set_decision_outcome(U, original.id, "late")
    key = current.identifier
    assert await revisions.revise(memory, "Decision", key, {
        "rev": "other", "parentRevs": [original.rev], "chosen": "train", "text": "train",
    }) == "branched"
    await memory.forget_memory(U, key, reason="legal", rev=current.rev)
    sibling, = await memory.lookup(U, key)
    assert sibling.rev == "other" and sibling.item.chosen == "train" and sibling.conflict
    assert await revisions.revise(memory, "Decision", key, {
        "rev": "joint", "parentRevs": [current.rev, "other"], "chosen": "car", "text": "car",
    }) == "resolved"
    sole, = await memory.lookup(U, key)
    assert sole.rev == "joint" and sole.item.chosen == "car" and sole.conflict is None
    with pytest.raises(NotFoundError):
        await memory.lookup(Scope("eve", agent_id="a"), key)
    assert (await memory.lookup(U, key, rev=original.rev))[0].item.chosen == "bus"
    await memory.forget_memory(U, key, reason="legal")
    assert not await store.read("MATCH (r:MemoryRevision {identifier:$id}) RETURN r.rev AS rev", {"id": key})


async def test_forgetting_a_publication_head_preserves_older_skill_versions(store, config):
    memory = await setup(store, config)
    for name in ("first", "second"):
        await run(memory, name)
    agent = Scope.agent("a")
    sid = await finish(memory, agent, await memory.skills.distill(agent))
    first, = await store.read("MATCH (s:Skill {id:$id}) RETURN s.identifier AS key, s.rev AS rev", {"id": sid})
    key = first["key"]
    assert await revisions.revise(memory, "Skill", key, {
        "rev": "edit", "parentRevs": [first["rev"]], "name": "edited", "skillMd": "edited contents",
    }) == "applied"
    await memory.skills.publish(W, sid, audience="workspace")
    current, = await memory.lookup(W, key)
    assert current.rev != "edit"
    await memory.forget_memory(W, key, rev=current.rev, reason="legal")
    with pytest.raises(NotFoundError):
        await memory.lookup(W, key)
    with pytest.raises(NotFoundError):
        await memory.lookup(W, key, rev="edit")
    assert (await memory.lookup(W, key, rev=first["rev"]))[0].item.skill_md
    assert await store.read("MATCH (s:Skill {id:$id}) RETURN s.status AS status, s.retiredReason AS why", {"id": sid}) == [
        {"status": "archived", "why": "forgotten"}]
    await memory.forget_memory(W, key, reason="legal")
    assert not await store.read("MATCH (v:SkillVersion) RETURN v.id AS id", {})
