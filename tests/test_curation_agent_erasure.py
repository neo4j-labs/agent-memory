"""An erasure must reach the review queue, including its indirect dependencies."""

import pytest

from neo4j_agent_memory import Memory, NotFoundError, Scope, engine, queries as Q
from neo4j_agent_memory.write import curation
from test_curation_erasure_barrier import _candidates
from test_curation_proposals import W, evidence, pair
from write_fakes import ScriptedLLM


async def test_agent_forget_scrubs_pending_and_rejected_summary_copies(store, config):
    settings = {"agents.enabled": True, "curation.enabled": True, "summarize.enabled": True,
                "summarize.reflect_min_observations": 1, "curation.redact": lambda text: text}
    memory = Memory(store, config=config.with_values(settings),
                    llm=ScriptedLLM(by_format={"Summary": lambda _: '{"summary":"agent-only summary"}'}))
    await memory.setup()
    await evidence(memory, "sam", "a")
    await memory.flush()
    rows = await memory.review.pending(W, kind="promotion")
    assert {r.item_kind for r in rows} == {"observation", "reflection"}
    assert all(r.text == "agent-only summary" for r in rows)
    await memory.review.decide(W, rows[0].id, "reject", reason="private review note")

    # Erasure must still work after an operator switches curation off.
    eraser = Memory(store, config=config.with_values({"agents.enabled": True}))
    await eraser.setup()
    await eraser.forget(Scope.agent("a"))
    assert not await store.read("MATCH (p:Proposal) RETURN p.id", {})
    assert await store.read("MATCH (m:Message) RETURN m.id AS id", {}) == [{"id": "m-run-a"}]


@pytest.mark.parametrize("agent", ["a", "b"])
async def test_agent_forget_retires_or_rescores_the_whole_group(store, config, agent):
    memory, row = await pair(store, config)
    await memory.forget(Scope.agent(agent))
    proposals = await store.read("MATCH (p:Proposal) RETURN properties(p) AS props", {})
    if agent == "a":
        assert not proposals
        return
    [survivor] = await memory.review.pending(W, kind="promotion")
    assert survivor.id != row.id
    with pytest.raises(NotFoundError):
        await memory.review.decide(W, row.id, "promote")
    assert survivor.support == row.support[:1]
    assert survivor.score == pytest.approx(.24)
    assert survivor.inputs["users"] == survivor.inputs["agents"] == survivor.inputs["runs"] == 1
    assert survivor.inputs["agent_ids"] == ["a"]
    assert row.support[1]["id"] not in repr(proposals)
    assert len(proposals[0]["props"]["supportRevs"]) == 1


async def _compared(store, config, denial):
    memory = await _candidates(store, config)
    scope = Scope("other", "withdrawn", agent_id="third")
    fact = await memory.long_term.add_fact(scope, "Acme", "is", "open", level="agent")
    await store.write(
        "MATCH (f:Statement {id:$id}), (e:Entity {name:'Acme'}) "
        "SET f.space='org:', f.curated=true, f.denial=$denial, f.text='sensitive comparison' "
        "REMOVE f.boundUserId MERGE (f)-[:ABOUT]->(e)", {"id": fact.id, "denial": denial})
    await engine.run_stage(memory, "curation", W)
    [row] = await memory.review.pending(W, kind="promotion")
    assert row.target_id == fact.id and row.target_name == "sensitive comparison"
    assert row.inputs["contradicts_curated"] == int(denial)
    return memory, row


@pytest.mark.parametrize("denial", [False, True])
async def test_existing_review_cannot_disclose_or_decide_a_withdrawn_comparison(store, config, denial):
    memory, row = await _compared(store, config, denial)
    await store.write(Q.FORGET_JOB_START, {"jobId": "forget:other"})
    assert not await memory.review.pending(W, kind="promotion")
    for action in ("reject", "promote"):
        with pytest.raises(ValueError, match="no longer pending"):
            await memory.review.decide(W, row.id, action)
    report = await engine.run_stage(memory, "curation", W)
    assert report.dropped == {"the user is being forgotten": 1}
    assert not await memory.review.pending(W, kind="promotion")


async def test_comparison_must_still_be_a_live_curated_fact(store, config):
    memory, row = await _compared(store, config, True)
    await store.write("MATCH (s:Statement {id:$id}) SET s.space='agent:third'", {"id": row.target_id})
    assert not await memory.review.pending(W, kind="promotion")
    with pytest.raises(ValueError, match="no longer pending"):
        await memory.review.decide(W, row.id, "reject")


async def test_erasing_a_merged_contributor_hides_the_comparison(store, config):
    memory, row = await _compared(store, config, False)
    member = await memory.long_term.add_fact(
        Scope("peer", "support", agent_id="fourth"), "Acme", "is", "open", level="agent")
    await store.write(Q.CURATION_MERGE_MEMBERS, {"id": row.target_id, "ids": [member.id]})
    assert await memory.review.pending(W, kind="promotion")
    await store.write(Q.FORGET_JOB_START, {"jobId": "forget:peer"})
    assert not await memory.review.pending(W, kind="promotion")
    report = await engine.run_stage(memory, "curation", W)
    assert report.dropped == {"the user is being forgotten": 1}


@pytest.mark.parametrize("event", ["forget", "revise", "close"])
async def test_transaction_rechecks_a_compared_fact(store, config, monkeypatch, event):
    memory, row = await _compared(store, config, True)
    [record] = await store.read("MATCH (p:Proposal) RETURN properties(p) AS proposal", {})
    original = memory._write_metadata

    async def race(ops):
        if event == "forget":
            await store.write(Q.FORGET_JOB_START, {"jobId": "forget:other"})
        elif event == "revise":
            await store.write("MATCH (s:Statement {id:$id}) SET s.rev='changed'", {"id": row.target_id})
        else:
            await store.write("MATCH (s:Statement {id:$id}) SET s.validUntil=$now",
                              {"id": row.target_id, "now": memory._now()})
        await original(ops)

    monkeypatch.setattr(memory, "_write_metadata", race)
    assert not await curation.commit(memory, record["proposal"], [
        ("MATCH (p:Proposal {id:$id}) SET p.status='promoted'", {"id": row.id}),
        (Q.QUOTA_CHARGE, {"id": "curation:test", "amount": 1, "limit": 10}),
    ])
    assert not await store.read("MATCH (p:Proposal {status:'promoted'}) RETURN p", {})
    assert not await store.read("MATCH (p:PipelineMeta {id:'curation:test'}) RETURN p", {})


async def test_erasing_a_supporter_preserves_the_curated_contradiction(store, config):
    memory, row = await _compared(store, config, True)
    await memory.forget(Scope.agent("b"))
    [survivor] = await memory.review.pending(W, kind="promotion")
    assert survivor.target_id == row.target_id
    assert survivor.inputs["contradicts_curated"] == 1
    assert survivor.inputs["blocked"] == ["agents", "users", "contradicts_curated"]
