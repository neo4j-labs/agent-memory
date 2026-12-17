"""A review row describes its evidence without disclosing the conversations."""

import json

import pytest

from neo4j_agent_memory import (
    ConfigError, Grant, Memory, Principal, Scope, ScopeError, SessionContext, StaleError, VisibilityError, engine,
)
from neo4j_agent_memory.spaces import grants_workspace
from support.curation_scenarios import W, differing, evidence, intervene_after, promotion_evidence, quota_memory, scripted
from support.recording import dump, unchanged

ORG = (Grant("org:", "share"), Grant("org:", "read"))
SOURCE = (Grant("agent:a", "read"), Grant("user:sam", "read", "runs"))
BOTH = (*SOURCE, Grant("agent:b", "read"), Grant("user:lee", "read", "runs"))


def reviewer(memory, grants, *, team=None):
    return memory.session(SessionContext("s", "", "a", memory.origin, Principal("member", "human"),
                                         grants, team_id=team)).review


async def pair(store, config, **settings):
    memory = await scripted(store, config, extra=settings)
    await evidence(memory, "sam", "a")
    await evidence(memory, "lee", "b")
    await memory.flush()
    [proposal] = await memory.review.pending(W, kind="promotion")
    return memory, proposal


async def test_off_and_scoped_stage(store, config):
    memory = await scripted(store, config, extra={"curation.enabled": False},
                            wordings={"a": "Acme a\nstatus", "b": "Acme b\nstatus"})
    await evidence(memory, "sam", "a")
    await evidence(memory, "lee", "b")
    await memory.flush()
    assert not await store.read("MATCH (p:Proposal) RETURN p", {})
    with pytest.raises(ConfigError):
        await engine.run_stage(memory, "curation", W)
    memory = await scripted(store, config)
    assert not (await engine.run_stage(memory, "curation", Scope.agent("other"))).written
    result = await engine.run_stage(memory, "curation", Scope.agent("a"))
    assert result.written == {"proposals": 1}
    assert not (await engine.run_stage(memory, "curation", W)).written
    [row] = await memory.review.pending(W, kind="promotion")
    assert row.score == pytest.approx(.48)
    assert row.inputs == {"agent_ids": ["a", "b"], "agents": 2, "users": 2, "runs": 2, "trusted": 1,
                          "verdict_balance": 0, "contradicts_curated": 0, "blocked": ["wording"]}
    assert row.text == "Acme a\n    status" and row.item_kind == "fact"
    assert (row.status, row.kind, row.stage, row.target_space) == ("proposed", "promotion", "curation", "org:")
    assert row.wordings_differ
    assert [s["text"] for s in row.support] == ["Acme a\n    status", "Acme b\n    status"]
    assert "confidential" not in repr(row) and "run-a" not in repr(row)
    assert not await memory.review.pending(W)
    assert not await memory.review.pending(W, kind="promotion", limit=0)
    [link] = await store.read("MATCH (p:Proposal)-[:PROPOSES]->(i) RETURN p.id AS id, i.id AS item", {})
    assert link == {"id": row.id, "item": row.item_id}


async def test_scores_below_review_not_stored_then_reconsidered(store, config):
    memory = await scripted(store, config)
    await evidence(memory, "sam", "a")
    await memory.flush()
    assert not await store.read("MATCH (p:Proposal) RETURN p", {})
    await evidence(memory, "lee", "b", verdict="success")
    await memory.flush()
    [row] = await memory.review.pending(W, kind="promotion")
    assert row.score == pytest.approx(.58) and row.inputs["verdict_balance"] == .5
    assert [s["verdicts"] for s in row.support] == [{"none": 1}, {"success": 1}]
    assert "private assessment" not in repr(row)


async def test_reject_and_reopen_only_on_large_score_change(store, config):
    memory, row = await pair(store, config, **{"curation.reopen_delta": .15})
    rejected = await memory.review.decide(W, row.id, "reject", by="Lee", reason="Insufficient evidence")
    assert rejected.status == "rejected" and rejected.reason == "Insufficient evidence"
    assert rejected.decided_by == "Lee" and rejected.decided_at
    for agent, expected in (("a", []), ("b", [pytest.approx(.68)])):
        await memory.verdicts.record(W, conversation_id=f"run-{agent}", value="success")
        await memory.flush()
        assert [p.score for p in await memory.review.pending(W, kind="promotion")] == expected
    await memory.flush()
    [again] = await memory.review.pending(W, kind="promotion")
    assert again.id != row.id and again.decided_by is None
    with pytest.raises(ValueError):
        await memory.review.decide(W, row.id, "promote")


async def test_support_change_invalidates_prior_review_id(store, config):
    memory, row = await pair(store, config)
    await store.write("MATCH (s:Statement {id:$id}) SET s.rev='updated', s.text='different'",
                      {"id": row.support[1]["id"]})
    assert not await memory.review.pending(W, kind="promotion")
    with pytest.raises(ValueError) as error:
        await memory.review.decide(W, row.id, "promote")
    assert isinstance(error.value, StaleError)
    with pytest.raises(StaleError):
        await reviewer(memory, grants_workspace()).decide(row.id, "promote")
    await memory.flush()
    [updated] = await memory.review.pending(W, kind="promotion")
    assert updated.id != row.id and updated.support[1]["text"] == "different"


async def test_recount_excludes_only_the_erased_evidence(store, config):
    from neo4j_agent_memory.write.curation import recount

    memory, row = await pair(store, config)
    ids = [s["id"] for s in row.support]
    for kwargs in ({"excluding_runs": {"run-a"}}, {"excluding_message": "m-run-a"}):
        remaining, inputs = await recount(memory, ids, **kwargs)
        assert remaining == ids[1:] and inputs["agent_ids"] == ["b"]
        assert inputs["users"] == inputs["runs"] == 1


async def test_session_review_filters_each_quoted_item_separately(store, config):
    memory, row = await pair(store, config)
    for grants in (ORG, (*ORG, Grant("agent:a", "read")), (*ORG, Grant("agent:*", "read"),
                                                           Grant("user:*", "read", "numbers"))):
        [blank] = await reviewer(memory, grants).pending(kind="promotion")
        assert blank.text is None and "Acme" not in repr(blank)
        assert blank.inputs == row.inputs and len(blank.support) == 2
    [one] = await reviewer(memory, (*ORG, *SOURCE)).pending(kind="promotion")
    assert one.text == row.text and one.support[0]["text"] == row.text and one.support[1]["text"] is None
    assert await reviewer(memory, grants_workspace()).pending(kind="promotion") == [row]
    before = await dump(store)
    with pytest.raises(VisibilityError):
        await memory.review.pending(Scope.agent("a"), kind="promotion")
    with pytest.raises(VisibilityError):
        await memory.review.decide(Scope.agent("a"), row.id, "promote")
    for grants in (ORG, SOURCE, (*ORG, Grant("agent:a", "read"))):
        for decision in ("promote", "reject"):
            with pytest.raises(VisibilityError):
                await reviewer(memory, grants).decide(row.id, decision)
    with pytest.raises(ValueError, match="by"):
        await reviewer(memory, grants_workspace()).decide(row.id, "promote", by="forged")
    assert await dump(store) == before
    result = await reviewer(memory, (ORG[0], *SOURCE)).decide(row.id, "reject", reason="Wrong")
    assert (result.decided_by, result.decided_by_kind, result.status) == ("member", "human", "rejected")
    assert not await memory.review.pending(W, kind="promotion")


async def test_session_promotion_and_curated_target(store, config):
    memory, row = await pair(store, config)
    promoted = await reviewer(memory, (ORG[0], *BOTH)).decide(row.id, "promote", reason="Verified")
    assert (promoted.target_space, promoted.status, promoted.decided_by) == ("org:", "promoted", "member")
    assert promoted.decided_by_kind == "human" and promoted.reason == "Verified"
    await evidence(memory, "new", "c", verdict="success")
    await memory.flush()
    [other] = await memory.review.pending(W, kind="promotion")
    assert other.target_id == row.item_id and other.target_name == row.text
    assert await store.read("MATCH (p:Proposal)-[:TARGETS]->(s:Statement) RETURN p.id AS p, s.id AS s", {}) == [
        {"p": other.id, "s": row.item_id}]


async def test_session_retargets_to_its_team_only(store, config):
    memory, row = await pair(store, config)
    before = await dump(store)
    with pytest.raises(ScopeError):
        await reviewer(memory, grants_workspace()).decide(row.id, "promote", level="team")
    with pytest.raises(ScopeError):
        await memory.review.decide(W, row.id, "promote", level="team")
    with pytest.raises(ValueError):
        await memory.review.decide(W, row.id, "promote", level="other")
    team = Grant("team:red", "share")
    for grants in ((*ORG, *SOURCE), (*ORG, team)):
        with pytest.raises(VisibilityError):
            await reviewer(memory, grants, team="red").decide(row.id, "promote", level="team")
    assert await dump(store) == before
    decided = await reviewer(memory, (*ORG, *BOTH, team), team="red").decide(row.id, "promote", level="team")
    assert decided.target_space == "team:red" and decided.decided_by == "member"


@pytest.mark.parametrize("rejected", [False, True])
@pytest.mark.parametrize("user", ["sam", "lee"])
async def test_forget_removes_unmerged_support_from_private_review_rows(store, config, user, rejected):
    memory, proposal = await pair(store, config)
    if rejected:
        await memory.review.decide(W, proposal.id, "reject")
    gone = next(s["id"] for s in proposal.support if s["agent_id"] == ("a" if user == "sam" else "b"))
    eraser = Memory(store, config=config)
    await eraser.setup()
    await eraser.forget(Scope(user))
    rows = await store.read("MATCH (p:Proposal) RETURN properties(p) AS props", {})
    if gone == proposal.item_id:
        assert not rows
        return
    [row] = rows
    p = row["props"]
    inputs = json.loads(p["inputs"])
    assert gone not in repr(p)
    assert p["supportIds"] == [proposal.item_id] and len(p["supportRevs"]) == 1
    assert inputs["runs"] == inputs["agents"] == inputs["users"] == 1
    assert inputs["agent_ids"] == ["a"]


@pytest.mark.parametrize("index", [0, 1])
async def test_unresolved_conflict_stays_in_review(store, config, index):
    from neo4j_agent_memory.revisions import revise

    memory, proposed = await pair(store, config)
    [item] = await store.read("MATCH (s:Statement {id:$id}) RETURN s.identifier AS identifier",
                              {"id": proposed.support[index]["id"]})
    peer = Memory(store, config=memory.config)
    await peer.setup()
    assert await revise(peer, "Fact", item["identifier"], {
        "rev": "second", "parentRevs": [], "text": "A distinct claim",
    }) == "branched"
    with pytest.raises(ValueError, match="conflicting revisions") as error:
        await memory.review.decide(W, proposed.id, "promote")
    assert isinstance(error.value, StaleError)
    [retained] = await memory.review.pending(W, kind="promotion")
    assert retained.id == proposed.id and retained.status == "proposed" and "conflicting" in retained.reason
    assert not await store.read("MATCH (s:Statement {space:'org:'}) RETURN s.id", {})
    assert not await store.read("MATCH (s:Statement) WHERE s.mergedInto IS NOT NULL RETURN s.id", {})


async def test_listing_requires_workspace_read_even_with_source_access(store, config):
    memory, proposed = await pair(store, config)
    view = reviewer(memory, (Grant("org:", "share"), *SOURCE))
    before = await dump(store)
    with pytest.raises(VisibilityError):
        await view.pending(kind="promotion")
    assert await dump(store) == before
    # A decision on an already known id requires share on the target and
    # read on its source, independently of listing permission.
    assert (await view.decide(proposed.id, "reject")).status == "rejected"


@pytest.mark.parametrize("change", ["erasing", "promote", "reject", "rescored"])
async def test_rejection_checks_the_current_decision_and_support(store, config, monkeypatch, change):
    from neo4j_agent_memory import queries as Q
    from neo4j_agent_memory.namespaces import review

    memory, proposed = await pair(store, config)
    peer = Memory(store, config=memory.config)
    await peer.setup()

    async def race():
        if change == "erasing":
            await store.write(Q.FORGET_JOB_START, {"jobId": "forget:lee"})
        elif change in ("promote", "reject"):
            # Promotion changes the revision at commit. Rejection leaves the
            # revision intact but the decision read back belongs to the peer.
            await peer.review.decide(W, proposed.id, change, by="another reviewer")
        else:
            await store.write("MATCH (p:Proposal {id:$id}) SET p.inputs='{}'", {"id": proposed.id})

    intervene_after(monkeypatch, review, "_promotion_rows", race)
    with pytest.raises(ValueError, match="no longer pending") as error:
        await memory.review.decide(W, proposed.id, "reject", by="late reviewer")
    assert isinstance(error.value, StaleError)
    assert not await store.read("MATCH (p:Proposal {decidedBy:'late reviewer'}) RETURN p.id", {})


@pytest.mark.parametrize("decision", ["promote", "reject"])
async def test_decision_preserves_unrelated_store_failure(store, config, monkeypatch, decision):
    memory, proposed = await pair(store, config)
    write = store.write_batch

    async def collide(ops):
        await write([*ops, ("CREATE (:PipelineMeta {id:'store', workspaceId:''})", {})])

    before = await dump(store)
    monkeypatch.setattr(store, "write_batch", collide)
    with pytest.raises(Exception, match=r"(?i)pipeline_meta_key|uniqueness|already exists") as error:
        await memory.review.decide(W, proposed.id, decision)
    assert not isinstance(error.value, StaleError)
    assert await dump(store) == before


async def test_reviewer_without_source_grant_gets_only_the_space_kind(store, config):
    from support.curation_scenarios import reviewer as unbound

    memory, proposed = await pair(store, config)
    with pytest.raises(VisibilityError) as error:
        await unbound(memory, ORG).review.decide(proposed.id, "promote")
    assert vars(error.value) == {"permission": "read", "space": "agent"}


async def test_unreadable_wording_is_hidden_and_blocks_any_approval(store, config):
    memory, row = await differing(store, config)
    assert row.wordings_differ and row == (await reviewer(memory, grants_workspace()).pending(kind="promotion"))[0]
    partial = reviewer(memory, (*ORG, *SOURCE))
    [view] = await partial.pending(kind="promotion")
    assert view.wordings_differ and view.support[0] == row.support[0]
    assert view.support[1]["agent_id"] == "b" and "Acme is open." not in repr(view)
    assert all(view.support[1][k] is None for k in ("text", "subject", "predicate", "object"))
    before = await dump(store)
    for choice in ({}, {"wording": row.item_id}, {"wording": row.support[1]["id"]}, {"text": "Acme opens."}):
        with pytest.raises(VisibilityError):
            await partial.decide(row.id, "promote", **choice)
        assert await dump(store) == before


async def test_equal_wording_still_requires_every_source_grant(store, config):
    memory, row = await pair(store, config)
    before = await dump(store)
    with pytest.raises(VisibilityError):
        await reviewer(memory, (*ORG, *SOURCE)).decide(row.id, "promote")
    assert await dump(store) == before


async def test_replayed_explicit_facts_share_only_the_proposal(store, config, tmp_path):
    from neo4j_agent_memory import NotFoundError
    from neo4j_agent_memory.outbox import apply, entries
    from neo4j_agent_memory.spaces import grants_user_agent
    from support.sync_cases import NOW, local_cache

    memory = await scripted(store, config, clock=lambda: NOW, extra={
        "curation.direct_writes": True, "curation.review_at": 0., "curation.promote_at": 0.})
    await memory.long_term.add_entity(Scope(""), "Blender B9", "product")
    facts = {}
    for user, agent in (("alice", "support"), ("bob", "research")):
        cache = await local_cache(config, tmp_path / f"{agent}.rl", outbox=True)
        actor = Principal(agent, "agent")
        grants = grants_user_agent(user, agent)
        try:
            online = memory.session(SessionContext(agent, user, agent, memory.origin, actor, grants))
            await online.slices.export(path=tmp_path / agent, users=[user])
            await cache.slices.apply(tmp_path / agent)
            session = cache.session(SessionContext(agent, user, agent, cache.origin, actor, grants))
            facts[agent] = await session.long_term.add_fact("Blender B9", "lid_seal_part_is", "S-12", level="agent")
            [ack] = await apply(memory, actor, grants, await entries(cache, ["pending"]))
            assert ack.result == "applied"
        finally:
            await cache.close()

    await memory.flush()
    rows = await memory.review.pending(W, kind="promotion")
    assert len(rows) == 1
    [row] = rows
    assert {s["id"] for s in row.support} == {f.id for f in facts.values()}
    assert row.inputs["agents"] == 2 and row.inputs["users"] == row.inputs["trusted"] == row.inputs["runs"] == 0
    assert row.inputs["blocked"] == ["sources", "users", "trusted"]
    assert not await store.read("MATCH (q:PipelineMeta) WHERE q.used IS NOT NULL RETURN q.id", {})
    assert not await store.read("MATCH (s:Statement)-[:ABOUT]->() RETURN s.id", {})
    assert await reviewer(memory, grants_workspace()).pending(kind="promotion") == [row]
    grants = grants_user_agent("alice", "support")
    partial = reviewer(memory, (*grants, Grant("org:", "share")))
    [view] = await partial.pending(kind="promotion")
    assert {s["agent_id"]: s["text"] for s in view.support} == {"support": row.text, "research": None}
    with pytest.raises(VisibilityError):
        await partial.decide(row.id, "promote")
    session = memory.session(SessionContext("support", "alice", "support", memory.origin,
                                            Principal("support", "agent"), grants))
    scope = Scope("alice", "support", agent_id="support")
    [own] = await memory.lookup(scope, facts["support"].identifier)
    assert own.space == "agent:support" and await session.lookup(facts["support"].identifier) == [own]
    with pytest.raises(NotFoundError):
        await memory.lookup(scope, facts["research"].identifier)
    with pytest.raises(NotFoundError):
        await session.lookup(facts["research"].identifier)


@pytest.mark.parametrize("matches", [0, 2])
async def test_unresolved_explicit_subjects_stay_separate(store, config, matches):
    memory = await scripted(store, config)
    for agent, kind in zip("ab", ("product", "organization")):
        scope = Scope("user-" + agent, agent_id=agent)
        if matches:
            await memory.long_term.add_entity(scope, "Blender B9", kind)
        await memory.long_term.add_fact(scope, "Blender B9", "lid_seal_part_is", "S-12", level="agent")
    await memory.flush()
    rows = await memory.review.pending(W, kind="promotion")
    assert len(rows) == 2
    assert all(len(p.support) == 1 and "about" in p.inputs["blocked"] for p in rows)


@pytest.mark.parametrize("field", ["subject", "object"])
async def test_explicit_alias_resolution_uses_only_live_entities_and_rechecks_approval(store, config, field):
    memory = await scripted(store, config)
    a, b = Scope("sam", agent_id="a"), Scope("lee", agent_id="b")
    old = await memory.long_term.add_entity(a, "Kitchen Mixer", "product")
    live = await memory.long_term.add_entity(a, "Blender B9", "product")
    await memory.long_term.merge_duplicate_entities(a, old.id, live.id)
    for scope, name in ((a, "The KITCHEN mixer"), (b, "Blender B9")):
        subject, obj = (name, "S-12") if field == "subject" else ("S-12", name)
        await memory.long_term.add_fact(scope, subject, "fits", obj, level="agent")
    await memory.flush()
    [row] = await memory.review.pending(W, kind="promotion")
    assert row.wordings_differ and row.inputs["blocked"] == ["sources", "wording", "users", "trusted"]
    peer = Memory(store, config=memory.config)
    await peer.setup()
    await peer.long_term.add_entity(a, "Kitchen Mixer", "organization")
    with pytest.raises(ValueError, match="refresh") as error:
        await memory.review.decide(W, row.id, "promote", wording=row.item_id)
    assert isinstance(error.value, StaleError)
    await memory.flush()
    rows = await memory.review.pending(W, kind="promotion")
    assert len(rows) == 2 and all(len(p.support) == 1 for p in rows)
    assert {p.inputs["blocked"][0] for p in rows} == {"sources", "about"}


async def test_explicit_fact_does_not_change_extracted_evidence_or_promotion(store, config):
    memory, extracted = await pair(store, config)
    private = await memory.long_term.add_fact(Scope("sam", agent_id="a"), "Acme", "is", "open", level="agent")
    await memory.flush()
    rows = await memory.review.pending(W, kind="promotion")
    assert extracted in rows
    [explicit] = [row for row in rows if row != extracted]
    assert explicit.item_id == private.id and "sources" in explicit.inputs["blocked"]
    memory = await scripted(store, config, extra={"curation.promote_at": .48})
    report = (await memory.flush()).stage("curation")
    assert report.written["promoted"] == 1
    [remaining] = await memory.review.pending(W, kind="promotion")
    assert remaining.item_id == private.id
    assert await store.read("MATCH (s:Fact {space:'org:'}) RETURN s.id AS id", {}) == [{"id": extracted.item_id}]


async def test_review_cap_resets_at_utc_midnight_and_exempts_scored_proposals(store, config):
    from datetime import datetime, timedelta, timezone

    now = datetime(2026, 12, 10, 16, 59, tzinfo=timezone(timedelta(hours=-7)))
    memory = await scripted(store, config, clock=lambda: now, extra={"curation.max_review_per_agent_per_day": 2})
    scope = Scope("sam", "run-a", agent_id="a")
    for n in range(5):
        await memory.long_term.add_fact(scope, "Blender B9", "supports", f"part {n}", level="agent")
    report = (await memory.flush()).stage("curation")
    assert report.written == {"proposals": 2} and report.dropped == {"review_cap": 3}
    first = await memory.review.pending(W, kind="promotion")
    assert len(first) == 2
    assert await store.read("MATCH (s:Fact {space:'agent:a', boundUserId:'sam'}) RETURN count(s) AS n", {}) == [{"n": 5}]
    await evidence(memory, "sam", "a")
    await evidence(memory, "lee", "b")
    report = (await memory.flush()).stage("curation")
    assert report.written == {"proposals": 1} and report.dropped == {"review_cap": 3}
    [scored] = [p for p in await memory.review.pending(W, kind="promotion") if p not in first]
    assert scored.score == pytest.approx(.48) and not scored.inputs["blocked"]
    now += timedelta(minutes=2)
    report = (await memory.flush()).stage("curation")
    assert report.written == {"proposals": 2} and report.dropped == {"review_cap": 1}
    assert len(await memory.review.pending(W, kind="promotion")) == 5


async def test_review_cap_charges_each_agent_once_and_never_a_refresh(store, config):
    from support.sync_cases import NOW

    memory = await scripted(store, config, clock=lambda: NOW, extra={"curation.max_review_per_agent_per_day": 1})
    a = Scope("sam", agent_id="a")
    await memory.long_term.add_entity(a, "Acme", "company")
    for agent in "aab":
        scope = Scope("user-" + agent, agent_id=agent)
        await memory.long_term.add_fact(scope, "Acme", "is", "open", level="agent")
    await memory.flush()
    [first] = await memory.review.pending(W, kind="promotion")
    assert len(first.support) == 3
    # A new member invalidates the prior id but refreshes the existing review.
    await memory.long_term.add_fact(Scope("lee", agent_id="c"), "Acme", "is", "open", level="agent")
    report = (await memory.flush()).stage("curation")
    assert not report.dropped
    [again] = await memory.review.pending(W, kind="promotion")
    assert again.id != first.id and len(again.support) == 4
    assert await store.read("MATCH (q:PipelineMeta) WHERE q.id STARTS WITH 'curation-review:' "
                            "RETURN q.id AS id, q.used AS used ORDER BY id", {}) == [
        {"id": f"curation-review:2026-12-10:{agent}", "used": 1} for agent in "ab"]


async def _last_slot(store, config, review):
    from neo4j_agent_memory.write.curation_queries import quota_id
    from support.sync_cases import NOW

    memory = await quota_memory(store, config, clock=lambda: NOW)
    if review:
        await memory.long_term.add_entity(Scope("sam", agent_id="a"), "Acme", "company")
        for agent in "ab":
            scope = Scope("user-" + agent, agent_id=agent)
            await memory.long_term.add_fact(scope, "Acme", "is", "open", level="agent")
    else:
        await promotion_evidence(memory)
    return memory, {"id": quota_id(NOW, "b", review=review), "limit": 1, "amount": 1}


def _intercept_charge(monkeypatch, memory, peer, race):
    original = memory._write_metadata
    failures = []

    async def intercept(ops):
        if not any(params.get("id") == peer["id"] for _, params in ops):
            return await original(ops)
        monkeypatch.setattr(memory, "_write_metadata", original)
        failure = await race(ops)
        failures.append(failure)
        raise failure

    monkeypatch.setattr(memory, "_write_metadata", intercept)
    return failures


async def _rolled_back_write(memory, ops):
    async with unchanged(memory.store):
        with pytest.raises(Exception) as failure:
            await memory._write_metadata(ops)
    return failure.value


async def _assert_peer_charge(memory, peer, blocks, bands):
    pending = await memory.review.pending(W, kind="promotion")
    assert [row.inputs["blocked"] for row in pending] == blocks
    assert await memory.store.read("MATCH (p:Proposal) RETURN p.band AS band", {}) == bands
    assert await memory.store.read("MATCH (q:PipelineMeta) WHERE q.id STARTS WITH 'curation' "
                                   "RETURN q.id AS id, q.used AS used", {}) == [{"id": peer["id"], "used": 1}]


@pytest.mark.parametrize("review,dropped,written,blocks,bands", [
    pytest.param(True, {"review_cap": 1}, {}, [], [], id="admission"),
    pytest.param(False, {}, {"proposals": 1}, [["daily_cap"]], [{"band": "review"}], id="promotion"),
])
async def test_curation_last_slot_race(store, config, monkeypatch, review, dropped, written, blocks, bands):
    from neo4j_agent_memory import queries as Q

    memory, peer = await _last_slot(store, config, review)

    async def exhaust(ops):
        await store.write(Q.QUOTA_CHARGE, peer)
        return await _rolled_back_write(memory, ops)

    failures = _intercept_charge(monkeypatch, memory, peer, exhaust)
    report = (await memory.flush()).stage("curation")
    assert len(failures) == 1
    assert report.dropped == dropped and report.written == written
    await _assert_peer_charge(memory, peer, blocks, bands)


@pytest.mark.parametrize("review,blocks,bands", [
    pytest.param(True, [], [], id="admission"),
    pytest.param(False, [[]], [{"band": "promote"}], id="promotion"),
])
async def test_curation_last_slot_preserves_unrelated_write_failure(store, config, monkeypatch, review, blocks, bands):
    from neo4j_agent_memory import queries as Q

    memory, peer = await _last_slot(store, config, review)

    async def collide(ops):
        # Fail after both charges, then spend the slot before the error reaches admission.
        failure = await _rolled_back_write(memory, [*ops, ("CREATE (:PipelineMeta {id:'store', workspaceId:''})", {})])
        await store.write(Q.QUOTA_CHARGE, peer)
        return failure

    failures = _intercept_charge(monkeypatch, memory, peer, collide)
    with pytest.raises(Exception, match=r"(?i)pipeline_meta_key|uniqueness|already exists") as caught:
        await memory.flush()
    assert len(failures) == 1 and caught.value is failures[0]
    await _assert_peer_charge(memory, peer, blocks, bands)


async def test_narrow_pass_retains_other_groups_and_retries_interrupted_work(store, config, monkeypatch):
    from neo4j_agent_memory.write import curation

    memory = await scripted(store, config)
    for agent in "ab":
        await memory.long_term.add_fact(Scope("u", agent_id=agent), agent, "likes", "travel", level="agent")
    assert (await engine.run_stage(memory, "curation", Scope.agent("a"))).written == {"proposals": 1}
    assert not (await engine.run_stage(memory, "curation", Scope.agent("a"))).written
    [first] = await memory.review.pending(W, kind="promotion")
    assert first.support[0]["agent_id"] == "a"
    assert await reviewer(memory, grants_workspace()).pending(kind="promotion") == [first]
    with pytest.raises(VisibilityError):
        await reviewer(memory, SOURCE).pending(kind="promotion")

    async def interrupted(*args, **kwargs):
        raise RuntimeError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(curation, "_write", interrupted)
        with pytest.raises(RuntimeError, match="interrupted"):
            await memory.flush()
    assert (await memory.flush()).stage("curation").written == {"proposals": 1}
    assert not (await engine.run_stage(memory, "curation", W)).written
    assert len(await memory.review.pending(W, kind="promotion")) == 2


async def test_only_changed_group_fetches_evidence_and_proposals(store, config):
    from neo4j_agent_memory import queries as Q
    from neo4j_agent_memory.write.curation_candidates import _PENDING
    from support.recording import RecordingStore

    recording = RecordingStore(store)
    memory = await scripted(recording, config)
    scope = Scope("u", agent_id="a")
    first, second = [await memory.long_term.add_fact(scope, name, "is", "open", level="agent")
                     for name in ("Harbor", "Pier")]
    await memory.flush()
    await store.write("MATCH (s:Statement {id:$id}) SET s.rev='edited', s.text='changed'", {"id": first.id})
    recording.calls.clear()
    await memory.flush()
    for query in (_PENDING["Statement"], Q.ERASE_SUPPORT_MESSAGES[False]):
        assert [call[2]["ids"] for call in recording.calls if call[:2] == ["read", query]] == [[first.id]]
    assert not (await engine.run_stage(memory, "curation", W)).written
    assert {p.item_id for p in await memory.review.pending(W, kind="promotion")} == {first.id, second.id}


async def test_group_changes_on_merge_move_and_comparison_removal(store, config):
    memory, first = await pair(store, config, **{"curation.review_at": .2})
    await memory.review.decide(W, first.id, "promote")
    await evidence(memory, "third", "c")
    await memory.flush()
    [match] = await memory.review.pending(W, kind="promotion")
    assert match.target_id == first.item_id
    await memory.curation.demote(W, [first.item_id], "withdraw")
    await memory.flush()
    [joined] = await memory.review.pending(W, kind="promotion")
    assert not joined.target_id and len(joined.support) == 3
    await memory.forget(Scope("lee"))
    await memory.flush()
    [recounted] = await memory.review.pending(W, kind="promotion")
    assert {s["agent_id"] for s in recounted.support} == {"a", "c"}
    assert not (await engine.run_stage(memory, "curation", W)).written
    assert await memory.review.pending(W, kind="promotion") == [recounted]


async def test_repeat_review_cap_count_follows_selected_agent_and_user(store, config):
    memory = await scripted(store, config, extra={"curation.max_review_per_agent_per_day": 0})
    for agent in "abc":
        await memory.long_term.add_fact(Scope("user" + agent, agent_id=agent), agent, "is", "open", level="agent")
    assert (await memory.flush()).stage("curation").dropped == {"review_cap": 3}
    for scope in (Scope.agent("a"), Scope("userb")):
        assert (await engine.run_stage(memory, "curation", scope)).dropped == {"review_cap": 1}
    assert not (await engine.run_stage(memory, "curation", Scope.agent("other"))).dropped
