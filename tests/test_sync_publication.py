"""Real HTTP round trips between a local Relate file and the two reference server backends."""

from datetime import timedelta

import pytest

from neo4j_agent_memory import Memory, NotFoundError, Scope
from neo4j_agent_memory._slice_format import read
from neo4j_agent_memory.reference_server import create_app
from neo4j_agent_memory.remote import PullRequest
from neo4j_agent_memory.stores import RelateStore
from support.curation_scenarios import W, evidence, reviewer, scripted as curator
from support.slice_scenarios import assert_reissued_refused
from support.sync_cases import A

from support.sync_http import OTHER, client, sync


@pytest.mark.parametrize("author", ["desk", "other"])
async def test_team_demotion_withdraws_only_the_published_revision(sync, tmp_path, author):
    from neo4j_agent_memory import engine

    local, remote, clock = sync.local, sync.remote, sync.clock
    memory = Memory(sync.server.store, config=sync.server.config.with_values({"curation.enabled": True}),
                    clock=clock)
    await memory.setup()
    scope = Scope("sam", "team-source", agent_id=author)
    fact = await memory.long_term.add_fact(scope, "Team", "meets", "Friday", level="agent")
    await engine.run_stage(memory, "curation", Scope.workspace())
    [proposal] = await memory.review.pending(Scope.workspace(), kind="promotion")
    session = reviewer(memory, team="red")
    await session.review.decide(proposal.id, "promote", level="team")
    await local.slices.pull(remote, users=["sam"])
    [published] = await local.lookup(A, fact.identifier)
    assert published.space == "team:red" and published.rev != fact.rev
    old = tmp_path / "published"
    await remote.pull(PullRequest(("sam",)), old)

    clock.now += timedelta(minutes=1)
    assert await session.curation.demote([fact.id], reason="Schedule changed") == 1
    [restored] = await memory.lookup(scope, fact.identifier)
    assert restored.space == "agent:" + author and restored.rev not in (fact.rev, published.rev)
    info = await local.slices.pull(remote, users=["sam"])
    assert "team:red" in info.spaces and info.withdrawals == 1 and info.tombstones == 0
    assert await local.store.read(
        "MATCH (w:Withdrawal) RETURN w.identifier AS id, w.rev AS rev, w.space AS space, "
        "w.origin AS origin, w.withdrawnBy AS actor", {}) == [
            {"id": fact.identifier, "rev": published.rev, "space": "team:red", "origin": memory.origin, "actor": None}]
    assert not await local.store.read("MATCH (s:Statement {space:'team:red'}) RETURN s.id", {})
    if author == "desk":
        [own] = await local.lookup(A, fact.identifier)
        assert (own.space, own.rev) == (restored.space, restored.rev)
    else:
        with pytest.raises(NotFoundError):
            await local.lookup(A, fact.identifier)
    async with client(create_app(sync.server, sync.path), OTHER) as other:
        info = await other.pull(PullRequest(("sam",)), tmp_path / "outside")
        assert "team:red" not in info.spaces and info.withdrawals == 0

    await assert_reissued_refused(sync.local, sync.clock, old, "withdrawn memory")


async def test_only_visible_tombstones_without_space_or_actor(sync, tmp_path):
    visible = set()
    hidden = set()
    for scope, level, expected in [
        (A, "agent", visible), (A, "personal", visible),
        (A, "team", visible),
        (Scope("sam", "hidden", agent_id="other"), "agent", hidden),
        (Scope("sam", "elsewhere", agent_id="desk", team_id="blue"), "team", hidden),
        (Scope("lee", "another", agent_id="desk"), "personal", hidden),
    ]:
        fact = await sync.server.long_term.add_fact(scope, "Clinic", "opens", "Friday", level=level)
        expected.add(fact.identifier)
        await sync.server.forget_memory(scope, fact.identifier, reason="error", by="private-actor")
    file = tmp_path / "redacted"
    info = await sync.remote.pull(PullRequest(("sam",)), file)
    assert info.tombstones == 3
    deleted = [r for r in read(file)[1] if r["t"] == "tombstone"]
    assert {t["identifier"] for t in deleted} == visible
    assert all(set(t) == {"t", "identifier", "origin", "reason", "at", "rev"} for t in deleted)
    assert all(value not in file.read_text() for value in [*hidden, "private-actor"])
    await sync.local.slices.pull(sync.remote, users=["sam"])
    assert await sync.local.store.read(
        "MATCH (t:Tombstone) RETURN t.identifier AS id, t.space AS space, t.forgottenBy AS actor ORDER BY id",
        {}) == [{"id": i, "space": None, "actor": None} for i in sorted(visible)]


async def test_workspace_unpublish_removes_skill_and_retains_withdrawal_across_pulls(sync):
    from support.skill_scenarios import draft_skill

    _, sid, _ = await draft_skill(sync.server.store, sync.server.config, agent="other", conversations=("first", "second"))
    workspace = Scope.workspace()
    await sync.server.skills.publish(workspace, sid, audience="workspace")
    [row] = await sync.server.store.read("MATCH (s:Skill {id:$id}) RETURN s.identifier AS id", {"id": sid})
    await sync.local.slices.pull(sync.remote, users=["sam"])
    [promoted] = await sync.local.lookup(A, row["id"])
    assert (promoted.space, promoted.origin) == ("org:", sync.server.origin)

    sync.clock.now += timedelta(minutes=1)
    await sync.server.skills.unpublish(workspace, sid, by="private-actor")
    for _ in range(2):
        sync.clock.now += timedelta(minutes=1)
        info = await sync.local.slices.pull(sync.remote, users=["sam"])
        assert info.withdrawals == 1 and info.tombstones == 0
        with pytest.raises(NotFoundError):
            await sync.local.lookup(A, promoted.identifier)
        assert not await sync.local.store.read("MATCH (s:Skill) RETURN s.id", {})
        assert await sync.local.store.read(
            "MATCH (w:Withdrawal) RETURN w.identifier AS id, w.rev AS rev, w.origin AS origin, "
            "w.space AS space, w.withdrawnBy AS actor", {}) == [
                {"id": promoted.identifier, "rev": promoted.rev, "origin": sync.server.origin,
                 "space": "org:", "actor": None}]


async def test_zero_budget_keeps_a_pin_until_the_server_withdraws_it(sync, tmp_path):
    from neo4j_agent_memory.slices import SliceBudget

    entity = await sync.server.long_term.add_entity(A, "Acme", "organization")
    unpinned = await sync.server.long_term.add_entity(A, "Bakery", "organization")
    # Keep the decision local through refresh: an acknowledged write would already belong to the server.
    local = Memory(await RelateStore.open(tmp_path / "pins.rl"), clock=sync.clock,
                   config=sync.local.config.with_values({"outbox.enabled": False}))
    try:
        await local.setup()
        await local.slices.pull(sync.remote, users=["sam"])
        assert await local.lookup(A, unpinned.identifier)
        decision = await local.reasoning.record_decision(A, chosen="visit", entities=[entity.id], level="agent")
        sync.clock.now += timedelta(minutes=1)
        budget = SliceBudget(0, 0)
        info = await local.slices.pull(sync.remote, users=["sam"], budget=budget)
        assert not info.withdrawn
        with pytest.raises(NotFoundError):
            await local.lookup(A, unpinned.identifier)
        assert await local.lookup(A, decision.identifier)
        assert await local.store.read(
            "MATCH (d:Statement {id:$id})-[:ABOUT]->(e:Entity) RETURN d.space AS space, e.id AS id",
            {"id": decision.id}) == [{"space": "agent:desk", "id": entity.id}]
        sync.clock.now += timedelta(minutes=1)
        await sync.server.forget_memory(A, entity.identifier, reason="error")
        info = await local.slices.pull(sync.remote, users=["sam"], budget=budget)
        assert info.withdrawn == (entity.id,)
        assert await local.store.read("MATCH (d:Statement {id:$id}) RETURN d.space AS space",
                                      {"id": decision.id}) == [{"space": "quarantine:"}]
        with pytest.raises(NotFoundError):
            await local.lookup(A, decision.identifier)
    finally:
        await local.close()


async def _pull_scored_fact(sync):
    memory = await curator(sync.server.store, sync.server.config, clock=sync.clock,
                           extra={"curation.promote_at": 0.6})
    await evidence(memory, "sam", "a", verdict="success")
    await evidence(memory, "lee", "b", verdict="success")
    await memory.flush()
    [row] = await memory.store.read(
        "MATCH (p:Proposal {status:'promoted', rule:'score'})-[:PROPOSES]->(s:Statement {space:'org:'}) "
        "RETURN s.id AS id, s.identifier AS identifier, p.score AS score", {})
    assert row["score"] == pytest.approx(0.68)
    identifier = row["identifier"]
    await sync.local.slices.pull(sync.remote, users=["sam"])
    [published] = await sync.local.lookup(A, identifier)
    assert published.space == "org:" and published.origin == sync.server.origin
    return memory, W, row, published


async def _refresh_scored_fact(sync, identifier):
    sync.clock.now += timedelta(minutes=2)
    info = await sync.local.slices.pull(sync.remote, users=["sam"])
    with pytest.raises(NotFoundError):
        await sync.local.lookup(A, identifier)
    return info


async def test_removing_a_scored_workspace_fact_retires_it_on_the_cache(sync):
    memory, workspace, row, published = await _pull_scored_fact(sync)
    await memory.curation.remove(workspace, [row["id"]])
    info = await _refresh_scored_fact(sync, published.identifier)
    assert info.tombstones == 1


async def test_demoting_a_scored_workspace_fact_withdraws_it_from_the_cache(sync):
    memory, workspace, row, published = await _pull_scored_fact(sync)
    await memory.curation.demote(workspace, [row["id"]], reason="New evidence")
    [restored] = await memory.lookup(workspace, published.identifier)
    assert restored.space == "agent:a"
    info = await _refresh_scored_fact(sync, published.identifier)
    assert info.withdrawals == 1
    assert await sync.local.store.read(
        "MATCH (w:Withdrawal {identifier:$id}) RETURN w.space AS space, w.rev AS rev",
        {"id": published.identifier}) == [{"space": "org:", "rev": published.rev}]
