"""A review row describes its evidence without disclosing the conversations."""

import json

import pytest

from neo4j_agent_memory import (
    ConfigError, Grant, Memory, Principal, Scope, ScopeError, SessionContext, VisibilityError, engine,
)
from neo4j_agent_memory.spaces import grants_workspace
from support.recording import dump
from write_fakes import ScriptedLLM, ent, extract_reply, item, targets

W = Scope.workspace()
ORG = (Grant("org:", "share"), Grant("org:", "read"))
SOURCE = (Grant("agent:a", "read"), Grant("user:sam", "read", "runs"))


async def scripted(store, config, *, fields=None, extra=None, **kwargs):
    settings = {"agents.enabled": True, "curation.enabled": True, "distill.enabled": True,
                "distill.prompt": "distill-v3", "extract.enabled": True,
                "distill.roles": ("user", "assistant", "tool"), "extract.roles": ("user", "assistant", "tool")}
    settings.update(extra or {})

    def distill(text):
        return json.dumps({"items": [
            item("fact", n, f"Acme {body.split()[0]}\nstatus", subject="Acme", predicate="is", object="open",
                 denial="closed" in body, about_speaker=False)
            for n, _, body in targets(text)
        ]})

    llm = ScriptedLLM(by_format={"DistilledV3": fields or distill,
                                 "Extracted": extract_reply([ent("Acme", "organization")])})
    memory = Memory(store, config=config.with_values(settings), llm=llm, **kwargs)
    await memory.setup()
    return memory


def reviewer(memory, grants, *, team=None):
    return memory.session(SessionContext("s", "", "a", memory.origin, Principal("member", "human"),
                                         grants, team_id=team)).review


async def evidence(memory, user, agent, *, role="user", run=None, verdict=None, denial=False):
    run = run or f"run-{agent}"
    text = f"{agent} confidential transcript claiming Acme is {'closed' if denial else 'open'}"
    await memory.remember(Scope(user, run, agent_id=agent), [{"role": role, "content": text, "id": f"m-{run}"}])
    if verdict:
        await memory.verdicts.record(W, conversation_id=run, value=verdict, rationale="private assessment")


async def pair(store, config, **settings):
    memory = await scripted(store, config, extra=settings)
    await evidence(memory, "sam", "a")
    await evidence(memory, "lee", "b")
    await memory.flush()
    [proposal] = await memory.review.pending(W, kind="promotion")
    return memory, proposal


async def test_off_and_scoped_stage(store, config):
    memory = await scripted(store, config, extra={"curation.enabled": False})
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
                          "verdict_balance": 0, "contradicts_curated": 0, "blocked": []}
    assert row.text == "Acme a\n    status" and row.item_kind == "fact"
    assert (row.status, row.kind, row.stage, row.target_space) == ("proposed", "promotion", "curation", "org:")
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
    with pytest.raises(ValueError):
        await memory.review.decide(W, row.id, "promote")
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
    promoted = await reviewer(memory, (ORG[0], *SOURCE)).decide(row.id, "promote", reason="Verified")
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
    decided = await reviewer(memory, (*ORG, *SOURCE, team), team="red").decide(row.id, "promote", level="team")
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
    assert await revise(memory, "Fact", item["identifier"], {
        "rev": "second", "parentRevs": [], "text": "A distinct claim",
    }) == "branched"
    with pytest.raises(ValueError, match="conflicting revisions"):
        await memory.review.decide(W, proposed.id, "promote")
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


@pytest.mark.parametrize("change", ["erasing", "competing", "rescored"])
async def test_rejection_checks_the_current_decision_and_support(store, config, monkeypatch, change):
    from neo4j_agent_memory import queries as Q
    from neo4j_agent_memory.namespaces import review

    memory, proposed = await pair(store, config)
    original = review._promotion_rows

    async def race(*args):
        rows = await original(*args)
        monkeypatch.setattr(review, "_promotion_rows", original)
        if change == "erasing":
            await store.write(Q.FORGET_JOB_START, {"jobId": "forget:lee"})
        else:
            update = ("p.status='rejected', p.decidedBy='another reviewer'" if change == "competing"
                      else "p.inputs='{}'")
            await store.write("MATCH (p:Proposal {id:$id}) SET " + update, {"id": proposed.id})
        return rows

    monkeypatch.setattr(review, "_promotion_rows", race)
    with pytest.raises(ValueError, match="no longer pending"):
        await memory.review.decide(W, proposed.id, "reject", by="late reviewer")
    assert not await store.read("MATCH (p:Proposal {decidedBy:'late reviewer'}) RETURN p.id", {})
