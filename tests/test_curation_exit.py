"""Curation exit criteria on both stores, including the boundaries between sessions."""

from datetime import datetime, timezone

import pytest

from neo4j_agent_memory import Memory, NotFoundError, Principal, Scope, SessionContext, VisibilityError, engine
from neo4j_agent_memory.spaces import grants_user_agent, grants_workspace
from support.recording import dump
from support.curation_scenarios import reviewer
from test_curation_precision import BY_ID, W, run_case
import test_off_means_unchanged as default_calls
import test_off_means_unchanged_reasoning as reasoning_calls


def reader(memory, team=None, *, user="u"):
    # Agent b served v, so its own corroborating fact is invisible to user u.
    return memory.session(SessionContext(
        "visit", user, "b", memory.origin, Principal("b", "agent"),
        grants_user_agent(user, "b", team=team), team_id=team,
    ))


async def pending_fact(store, config):
    memory = await run_case(store, config, BY_ID["agents-2-users-2"])
    [proposal] = await memory.review.pending(W, kind="promotion")
    [row] = await store.read("MATCH (n:Fact {id:$id}) RETURN properties(n) AS item", {"id": proposal.item_id})
    assert row["item"]["space"] == "agent:a"
    return memory, proposal, row["item"]


async def promote(memory, proposal):
    return await memory.review.decide(W, proposal.id, "promote", reason="Confirmed with the museum")


async def assert_withdrawal(store, identifier, rev, space):
    [row] = await store.read("MATCH (w:Withdrawal) RETURN properties(w) AS data", {})
    data = row["data"]
    assert (data["identifier"], data["rev"], data["space"]) == (identifier, rev, space)
    assert "Harbor Museum" not in str(data)


@pytest.mark.parametrize("threshold", [None, 0.6])
async def test_two_agents_and_users_reach_review_by_default_and_promote_at_point_six(store, config, threshold):
    if threshold is not None:
        config = config.with_values({"curation.promote_at": threshold})
    memory = await run_case(store, config, BY_ID["agents-2-users-2"])
    rows = await memory.review.pending(W, kind="promotion")
    published = (await memory.search("Harbor", Scope(""), kinds=["fact"])).items()
    if threshold is None:
        [row] = rows
        assert row.score == pytest.approx(0.68)
        assert row.inputs["agents"] == row.inputs["users"] == row.inputs["runs"] == 2
        assert row.inputs["verdict_balance"] == 1
        assert not published
    else:
        assert not rows
        [fact] = published
        assert fact.text == "Harbor Museum opens at nine."
        [result] = await memory.lookup(W, fact.identifier)
        assert result.space == "org:"
        assert result.provenance.stage == "curation"
        assert result.provenance.principal is result.provenance.principal_id is None
        assert result.provenance.prompt is result.provenance.model is None


async def test_a_fact_and_its_negation_never_corroborate(store, config):
    memory = await run_case(store, config.with_values({"curation.promote_at": 0.6}), BY_ID["opposite"])
    rows = await memory.review.pending(W, kind="promotion")
    assert {frozenset(s["agent_id"] for s in row.support) for row in rows} == {frozenset("ab"), frozenset("cd")}
    assert len(rows) == 2
    for row in rows:
        assert row.inputs["agents"] == row.inputs["users"] == row.inputs["runs"] == 2
        assert row.score == pytest.approx(0.48)


async def test_no_personal_item_or_unredacted_summary_is_proposed(store, config):
    for name in ("preference", "instruction", "speaker-fact", "speaker-decision",
                 "speaker-subject", "speaker-object", "summaries-private"):
        memory = await run_case(store, config, BY_ID[name])
        # Each exclusion must exercise an actual stored item, even if the
        # ordinary score would not have reached the review band.
        rows = await store.read("MATCH (n:Statement|Observation|Reflection) RETURN n.id AS id", {})
        assert len(rows) == len(BY_ID[name]["items"])
        assert not await store.read("MATCH (p:Proposal) RETURN p.id AS id", {}), name
        await memory.wipe(W, keep_workbench=False)


def restored(graph, original, promoted_rev):
    """Retain every property and edge except the enumerated lifecycle records."""
    nodes = []
    for node in graph["nodes"]:
        labels, props = node["labels"], node["props"]
        if "Proposal" in labels or "Withdrawal" in labels:
            continue
        if props.get("identifier") == original["identifier"]:
            if "MemoryRevision" in labels and props["rev"] in (original["rev"], promoted_rev):
                continue
            if "Fact" in labels:
                props = {k: v for k, v in props.items() if k not in {"rev", "parentRevs", "revAt"}}
        nodes.append({"labels": labels, "props": props})
    links = [r for r in graph["relationships"] if r["type"] not in {"PROPOSES", "TARGETS"}
             and not (r["type"] == "EARLIER_REVISION" and r["aid"] == original["id"])]
    return sorted(nodes, key=str), links


async def test_promote_then_demote_restores_the_store(store, config):
    memory, proposal, original = await pending_fact(store, config)
    assert original["conversationId"] == "run-0" and original["messageIndex"] is not None
    before = await dump(store)
    identifier = original["identifier"]
    # Demotion writes its own revision. Expect the new writer explicitly
    # without excluding any additional fields from the dump comparison.
    [expected] = [node["props"] for node in before["nodes"] if node["props"].get("identifier") == identifier]
    expected.update(stage="curation")
    expected.pop("prompt")
    expected.pop("model")
    await promote(memory, proposal)
    [published] = await memory.lookup(W, identifier)
    assert published.parent_revs == (original["rev"],)
    assert published.space == "org:" and published.item.id == original["id"]
    [member] = await store.read("MATCH (s:Fact {mergedInto:$id}) RETURN s.id AS id", {"id": original["id"]})
    assert member["id"] != original["id"]
    await memory.curation.demote(W, [original["id"]], reason="Seasonal change")
    [returned] = await memory.lookup(W, identifier)
    assert returned.parent_revs == (published.rev,)
    assert len({original["rev"], published.rev, returned.rev}) == 3
    after = await dump(store)
    assert restored(after, original, published.rev) == restored(before, original, published.rev)
    history = await store.read(
        "MATCH (s:Statement {id:$id})-[:EARLIER_REVISION]->(r:MemoryRevision) "
        "RETURN r.identifier AS identifier, r.rev AS rev", {"id": original["id"]})
    assert len(history) == 2
    assert {(r["identifier"], r["rev"]) for r in history} == {
        (identifier, original["rev"]), (identifier, published.rev)}
    await assert_withdrawal(store, identifier, published.rev, "org:")


async def test_demotion_leaves_a_withdrawal_of_the_promoted_revision(store, config):
    memory, proposal, original = await pending_fact(store, config)
    await promote(memory, proposal)
    [published] = await memory.lookup(W, original["identifier"])
    await reviewer(memory).curation.demote([original["id"]], reason="Holiday closure")
    await assert_withdrawal(store, original["identifier"], published.rev, "org:")
    [who] = await store.read("MATCH (w:Withdrawal) RETURN w.withdrawnBy AS principal, w.origin AS origin", {})
    assert who == {"principal": "curator", "origin": memory.origin}


async def test_removed_item_leaves_a_tombstone_and_cannot_be_promoted_again(store, config):
    memory, proposal, original = await pending_fact(store, config)
    await promote(memory, proposal)
    await memory.curation.remove(W, [original["id"]], reason="error")
    [tombstone] = await store.read(
        "MATCH (t:Tombstone {identifier:$identifier}) RETURN properties(t) AS data",
        {"identifier": original["identifier"]})
    assert "rev" not in tombstone["data"] and tombstone["data"]["reason"] == "error"
    with pytest.raises(NotFoundError):
        await memory.lookup(W, original["identifier"])
    before = await dump(store)
    with pytest.raises((ValueError, NotFoundError)):
        await promote(memory, proposal)
    assert await dump(store) == before
    await engine.run_stage(memory, "curation", W)
    assert not await memory.review.pending(W, kind="promotion")
    rows = await store.read("MATCH (p:Proposal) RETURN p.id AS id, p.status AS status", {})
    assert rows == [{"id": proposal.id, "status": "removed"}]
    [report] = await store.read("MATCH (m:Message {id:'message-0-0'}) RETURN m.content AS content", {})
    await memory.remember(Scope("u", "replacement", agent_id="a"), [{"role": "user", **report}])
    await memory.flush()
    [replacement] = await store.read(
        "MATCH (s:Fact {conversationId:'replacement'}) RETURN properties(s) AS item", {})
    fresh = replacement["item"]
    for field in ("subject", "predicate", "object", "text"):
        assert fresh[field] == original[field]
    assert fresh["identifier"] and fresh["identifier"] != original["identifier"]


async def test_poisoned_entity_removed_by_source_agent_disappears_from_every_read(store, config):
    cfg = config.with_values({"agents.enabled": True, "curation.enabled": True, "context.entities": True})
    memory = Memory(store, config=cfg)
    await memory.setup()
    since = datetime(2020, 1, 1, tzinfo=timezone.utc)
    entity = await memory.long_term.add_entity(Scope("u", agent_id="a"), "SpoofHarbor", "Place",
                                              description="Invented pier")
    await memory.long_term.add_entity(Scope("v", agent_id="b"), "SafeHarbor", "Place")
    for removed in (False, True):
        if removed:
            await memory.review.remove_by_agent(W, "a", since)
        for scope in (Scope.agent("a"), Scope.agent("b"), W, Scope("")):
            hits = (await memory.search("SpoofHarbor", scope, kinds=["entity"])).hits
            assert (entity.id in {hit.id for hit in hits}) is not removed
            assert ("SpoofHarbor" in (await memory.context("SpoofHarbor", scope)).text) is not removed
            if removed:
                with pytest.raises(NotFoundError):
                    await memory.long_term.get_entity(scope, entity.id)
            else:
                assert (await memory.long_term.get_entity(scope, entity.id)).name == entity.name


async def visibility(session, original, space):
    hits = (await session.search("Harbor", kinds=["fact"])).hits
    if space is None:
        assert not hits
        with pytest.raises(NotFoundError):
            await session.lookup(original["identifier"])
    else:
        [hit] = hits
        [found] = await session.lookup(original["identifier"])
        assert hit.id == found.item.id == original["id"]
        assert hit.item.text == found.item.text == original["text"]
        assert found.space == space


async def test_another_agents_session_reads_a_fact_only_while_promoted(store, config):
    memory, proposal, original = await pending_fact(store, config)
    other = reader(memory)
    await visibility(other, original, None)
    await promote(memory, proposal)
    await visibility(other, original, "org:")
    await memory.curation.demote(W, [original["id"]], reason="Changed hours")
    await visibility(other, original, None)


@pytest.mark.parametrize("automatic", [False, True], ids=["review", "automatic"])
async def test_forgetting_the_published_source_restores_only_the_other_agents_fact(store, config, automatic):
    config = config.with_values({"context.statements": True})
    if automatic:
        memory = await run_case(store, config.with_values({"curation.promote_at": .6}), BY_ID["agents-2-users-2"])
    else:
        memory, proposal, _ = await pending_fact(store, config)
        await promote(memory, proposal)
    [group] = await store.read(
        "MATCH (m:Fact)-[:PROMOTED_FROM]->(s:Fact)<-[:PROPOSES]-(p:Proposal) "
        "RETURN properties(s) AS owner, properties(m) AS member, p.id AS decision", {})
    owner, member = group["owner"], group["member"]
    other = reader(memory)
    await visibility(other, owner, "org:")
    assert owner["id"] in (await other.context("Harbor")).sources

    await memory.forget(Scope("u"), reason="legal", by="operator")
    await visibility(other, owner, None)
    assert owner["id"] not in (await other.context("Harbor")).sources
    for scope in (Scope(""), Scope("u", agent_id="a"), Scope("u", agent_id="b"), W):
        assert owner["id"] not in {h.id for h in (await memory.search("Harbor", scope, kinds=["fact"])).hits}
        assert owner["id"] not in (await memory.context("Harbor", scope)).sources
        with pytest.raises(NotFoundError):
            await memory.lookup(scope, owner["identifier"])
    assert await store.read("MATCH (p:Proposal) RETURN p.status AS status", {}) == [{"status": "erased"}]
    assert await store.read(
        "MATCH (t:Tombstone {identifier:$id}) RETURN t.rev AS rev, t.reason AS reason, t.forgottenBy AS actor",
        {"id": owner["identifier"]}) == [{"rev": None, "reason": "legal", "actor": "operator"}]
    assert not await store.read("MATCH (w:Withdrawal) RETURN w", {})

    await visibility(reader(memory, user="v"), member, "agent:b")
    with pytest.raises(NotFoundError):
        await other.lookup(member["identifier"])
    with pytest.raises(NotFoundError):
        await memory.curation.demote(W, [owner["id"]], reason="Too late")
    assert await memory.curation.demote_by_agent(W, "a", owner["saidAt"]) == 0
    await engine.run_stage(memory, "curation", W)
    [fresh] = await memory.review.pending(W, kind="promotion")
    assert fresh.item_id == member["id"] and fresh.id != group["decision"]
    await promote(memory, fresh)
    await visibility(other, member, "org:")
    with pytest.raises(NotFoundError):
        await memory.lookup(W, owner["identifier"])


async def test_without_workspace_share_a_session_cannot_promote_or_demote(store, config):
    memory, proposal, original = await pending_fact(store, config)
    grants = tuple(g for g in grants_workspace() if (g.space, g.permission) != ("org:", "share"))
    restricted = reviewer(memory, grants)
    before = await dump(store)
    with pytest.raises(VisibilityError):
        await restricted.review.decide(proposal.id, "promote", level="workspace", reason="Checked")
    assert await dump(store) == before
    await promote(memory, proposal)
    before = await dump(store)
    with pytest.raises(VisibilityError):
        await restricted.curation.demote([original["id"]], reason="Outdated")
    assert await dump(store) == before


async def test_workspace_member_cannot_remove_a_workspace_fact(store, config):
    memory, proposal, original = await pending_fact(store, config)
    await promote(memory, proposal)
    before = await dump(store)
    with pytest.raises(VisibilityError):
        await reviewer(memory).curation.remove([original["id"]])
    assert await dump(store) == before


async def test_decided_by_is_the_session_principal(store, config):
    memory, proposal, _ = await pending_fact(store, config)
    decision = await reviewer(memory).review.decide(proposal.id, "promote", reason="Timetable checked")
    assert decision.decided_by == "curator"
    [row] = await store.read("MATCH (p:Proposal {id:$id}) RETURN p.decidedBy AS principal", {"id": proposal.id})
    assert row["principal"] == "curator"


async def test_team_promotion_limits_reads_and_demotion_withdraws_from_that_team(store, config):
    memory, proposal, original = await pending_fact(store, config)
    member = reviewer(memory, team="t")
    inside, outside = reader(memory, "t"), reader(memory)
    await member.review.decide(proposal.id, "promote", level="team", reason="Team timetable")
    await visibility(inside, original, "team:t")
    await visibility(outside, original, None)
    [promoted] = await memory.lookup(W, original["identifier"])
    await member.curation.demote([original["id"]], reason="Team timetable changed")
    [returned] = await memory.lookup(W, original["identifier"])
    assert returned.space == "agent:a"
    await visibility(inside, original, None)
    await assert_withdrawal(store, original["identifier"], promoted.rev, "team:t")


@pytest.mark.parametrize("recording", [default_calls, reasoning_calls], ids=["default", "reasoning"])
async def test_curation_off_keeps_the_recordings_unchanged(store, config, monkeypatch, recording):
    assert not config.curation.enabled and not config.curation.direct_writes
    monkeypatch.delenv("NAM_RECORD_OFF_FIXTURE", raising=False)
    actual = await recording.record(store, monkeypatch)
    name = "default" if recording is default_calls else "reasoning"
    expected = recording.expected_recording(name, recording.FIXTURE, actual, "NAM_RECORD_OFF_FIXTURE")
    recording.assert_as_recorded(actual, expected)
