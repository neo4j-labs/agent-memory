"""A pending whole-user erasure excludes all proposals relying on that user's evidence."""

from datetime import timedelta, timezone

import pytest

from neo4j_agent_memory import Memory, Scope, VisibilityError, engine, queries as Q
from neo4j_agent_memory.write import curation
from support.curation_scenarios import W, evidence, reviewer, scripted
from test_curation_proposals import ORG, pair
from write_fakes import ScriptedLLM


async def test_forget_still_starts_without_a_store_origin(store):
    job = {"jobId": "forget:old"}
    await store.write(Q.FORGET_JOB_START, job)
    await store.write(Q.FORGET_JOB_ADVANCE, {**job, "nextStatement": 3})
    await store.write(Q.FORGET_JOB_START, job)
    assert await store.read(Q.FORGET_JOB, job) == [{"nextStatement": 3}]
    assert not await store.read("MATCH (p:PipelineMeta {id:'store'}) RETURN p", {})


async def _offset_erasure(memory):
    # Older records stored the UTC offset directly. Newer forget jobs read
    # their request back first, which can already give it a named UTC zone.
    [job] = await curation._jobs(memory, {"alice"})
    await memory.store.write("MATCH (j:PipelineMeta {id:$id}) SET j.erasedAt=$at",
                             {"id": job["id"], "at": job["erasedAt"].astimezone(timezone.utc)})


async def _new_run_after_forget(store, config, *, offset=False):
    memory = Memory(store, config=config.with_values({"agents.enabled": True, "curation.enabled": True}))
    await memory.setup()
    fact = ("Blender B9", "lid_seal_part_is", "S-12")
    await memory.long_term.add_fact(Scope("alice", "c1", agent_id="a"), *fact, level="agent")
    await memory.forget(Scope("alice"))
    if offset:
        await _offset_erasure(memory)
    new = await memory.long_term.add_fact(Scope("alice", "c2", agent_id="a"), *fact, level="agent")
    return memory, new


@pytest.mark.parametrize("offset", [False, True])
async def test_curation_after_forget_proposes_and_promotes_new_fact(store, config, offset):
    memory, fact = await _new_run_after_forget(store, config, offset=offset)
    result = await memory.flush()
    assert not result.failed and result.stage("curation").written == {"proposals": 1}
    [row] = await memory.review.pending(W, kind="promotion")
    assert row.item_id == fact.id
    with pytest.raises(VisibilityError):
        await reviewer(memory, ORG).review.decide(row.id, "promote")
    human = reviewer(memory)
    assert await human.review.pending(kind="promotion") == [row]
    approved = await human.review.decide(row.id, "promote")
    assert (approved.status, approved.decided_by) == ("promoted", "curator")


async def test_job_comparison_matches_read_back_instant(store, config):
    memory, _ = await _new_run_after_forget(store, config, offset=True)
    jobs = await curation._jobs(memory, {"alice"})
    assert jobs and jobs[0]["erasedAt"] is not None
    assert await store.read(
        "UNWIND $jobs AS row MATCH (j:PipelineMeta {id:row.id, workspaceId:''}) "
        f"RETURN {Q._erasure_unchanged('row.erasedAt')} AS same", {"jobs": jobs}) == [{"same": True}]


@pytest.mark.parametrize("event", ["forget", "generation", "instant", "failure"])
async def test_curation_after_forget_rechecks_job_at_commit(store, config, monkeypatch, event):
    memory, _ = await _new_run_after_forget(store, config)
    original = memory._write_metadata
    observed = []

    async def race(ops):
        if ops[0][0] == curation._CHECK_JOBS:
            [job] = ops[0][1]["jobs"]
            observed.append(job["id"])
            if event == "forget":
                peer = Memory(store, config=memory.config)
                await peer.setup()
                await peer.forget(Scope("alice"))
            elif event == "generation":
                await store.write("MATCH (j:PipelineMeta {id:$id}) SET j.eraseGeneration=j.eraseGeneration+1", job)
            elif event == "instant":
                await store.write("MATCH (j:PipelineMeta {id:$id}) SET j.erasedAt=$at",
                                  {"id": job["id"], "at": job["erasedAt"] + timedelta(microseconds=1)})
            else:
                raise RuntimeError("unrelated write failure")
        await original(ops)

    monkeypatch.setattr(memory, "_write_metadata", race)
    if event == "failure":
        with pytest.raises(RuntimeError, match="unrelated write failure"):
            await memory.flush()
    else:
        result = await memory.flush()
        assert not result.failed and not result.stage("curation").written
    assert observed == ["forget:alice"]
    assert not await store.read("MATCH (p:Proposal) RETURN p.id", {})


async def test_leased_flush_writes_new_conversation_after_forget(store, config):
    memory = await scripted(store, config, extra={"extract.enabled": False, "curation.enabled": False})
    await evidence(memory, "alice", "a", run="c1")
    await memory.forget(Scope("alice"))
    await _offset_erasure(memory)
    await evidence(memory, "alice", "a", run="c2")
    result = await memory.flush()
    assert result.complete and result.stage("distill").written == {"facts": 1}
    assert await store.read("MATCH (f:Fact)-[:EXTRACTED_FROM]->(m:Message) RETURN m.conversationId AS run",
                            {}) == [{"run": "c2"}]


async def _candidates(store, config):
    source = await scripted(store, config, extra={"curation.enabled": False})
    await evidence(source, "sam", "a")
    await evidence(source, "lee", "b")
    await source.flush()
    return await scripted(store, config)


async def test_pending_erasure_excludes_whole_group_before_reconciliation(store, config, monkeypatch):
    memory = await _candidates(store, config)
    await store.write(Q.FORGET_JOB_START, {"jobId": "forget:lee"})

    async def unexpected(*args):
        pytest.fail("a pending user's evidence reached reconciliation")

    history = curation.history

    async def permitted(memory, ids):
        assert "run-b" not in ids
        return await history(memory, ids)

    monkeypatch.setattr(curation, "history", permitted)
    monkeypatch.setattr(curation, "_targets", unexpected)
    result = await engine.run_stage(memory, "curation", W)
    assert result.dropped == {"the user is being forgotten": 1}
    assert not await store.read("MATCH (p:Proposal) RETURN p.id", {})


async def test_hidden_curated_contradiction_never_counts_as_no_contradiction(store, config):
    memory = await _candidates(store, config)
    scope = Scope("other", "withdrawn", agent_id="third")
    fact = await memory.long_term.add_fact(scope, "Acme", "is", "open", level="agent")
    await store.write(
        "MATCH (f:Statement {id:$id}), (e:Entity {name:'Acme'}) "
        "SET f.space='org:', f.curated=true, f.denial=true REMOVE f.boundUserId "
        "MERGE (f)-[:ABOUT]->(e)", {"id": fact.id})
    await store.write(Q.FORGET_JOB_START, {"jobId": "forget:other"})
    report = await engine.run_stage(memory, "curation", W)
    assert report.dropped == {"the user is being forgotten": 1}
    assert not await store.read("MATCH (p:Proposal) RETURN p.id", {})


async def test_forget_of_curated_source_during_model_call_invalidates_comparison(store, config, monkeypatch):
    from neo4j_agent_memory.write.reconcile import ReconcileStage

    source = await _candidates(store, config)
    scope = Scope("other", "withdrawn", agent_id="third")
    fact = await source.long_term.add_fact(scope, "Acme", "is", "closed", level="agent")
    await store.write(
        "MATCH (f:Statement {id:$id}), (e:Entity {name:'Acme'}) "
        "SET f.space='org:', f.curated=true REMOVE f.boundUserId "
        "MERGE (f)-[:ABOUT]->(e)", {"id": fact.id})
    memory = Memory(store, config=source.config.with_values({"reconcile.enabled": True}), llm=source.llm)
    await memory.setup()
    compared = []

    async def interrupted(self, run, pairs):
        compared.extend(pairs)
        await store.write(Q.FORGET_JOB_START, {"jobId": "forget:other"})
        return []

    monkeypatch.setattr(ReconcileStage, "_decide", interrupted)
    report = await engine.run_stage(memory, "curation", W)
    assert compared and report.dropped == {"the user is being forgotten": 1}
    assert not await store.read("MATCH (p:Proposal) RETURN p.id", {})


@pytest.mark.parametrize("batch", [None, 100])
async def test_pending_erasure_hides_existing_proposal_and_blocks_decisions(store, config, batch):
    memory, row = await pair(store, config)
    await store.write(Q.FORGET_JOB_START, {"jobId": "forget:lee"})
    memory = Memory(store, config=memory.config.with_values({"forget.batch_nodes": batch}))
    await memory.setup()
    assert not await memory.review.pending(W, kind="promotion")
    with pytest.raises(ValueError, match="no longer pending"):
        await memory.review.decide(W, row.id, "reject")
    assert await store.read("MATCH (p:Proposal) RETURN p.status AS status", {}) == [{"status": "proposed"}]


async def test_pending_user_text_never_reaches_summary_redaction(store, config):
    settings = {"agents.enabled": True, "summarize.enabled": True, "summarize.reflect_min_observations": 1}
    memory = Memory(store, config=config.with_values(settings),
                    llm=ScriptedLLM(by_format={"Summary": lambda _: '{"summary":"private"}'}))
    await memory.setup()
    await evidence(memory, "sam", "a")
    await memory.flush()
    # A cross-run reflection may have no user on it. Follow its grounding.
    await store.write(
        "MATCH (o:Observation) CREATE (r:Reflection {id:'period', identifier:'period-identifier', "
        "rev:'r', agentId:'a', space:'agent:a', content:'private'})"
        "-[:GROUNDED_IN {id:'period:' + o.id}]->(o)", {})
    await store.write(Q.FORGET_JOB_START, {"jobId": "forget:sam"})

    def redact(text):
        pytest.fail("an erasing user's summary reached the redaction hook")

    memory = Memory(store, config=config.with_values({
        "agents.enabled": True, "curation.enabled": True, "curation.redact": redact}))
    await memory.setup()
    await memory.flush()
    assert not await store.read("MATCH (p:Proposal) RETURN p.id", {})


@pytest.mark.parametrize("finish", [False, True])
async def test_forget_between_discovery_and_commit_blocks_entire_batch(store, config, monkeypatch, finish):
    memory = await _candidates(store, config)
    original = curation._write
    observed = []

    async def interrupted(memory, proposal, items):
        observed.append(proposal["id"])
        if finish:
            await memory.forget(Scope("lee"))
        else:
            await store.write(Q.FORGET_JOB_START, {"jobId": "forget:lee"})
        return await original(memory, proposal, items)

    monkeypatch.setattr(curation, "_write", interrupted)
    report = await engine.run_stage(memory, "curation", W)
    assert observed and not report.written
    assert not await store.read("MATCH (p:Proposal) RETURN p.id", {})


@pytest.mark.parametrize("event", ["pending", "completed", "revised"])
async def test_peer_change_at_transaction_boundary_rolls_back_approval_and_quota(store, config, monkeypatch, event):
    memory, row = await pair(store, config)
    peer = Memory(store, config=memory.config)
    await peer.setup()
    proposal = (await store.read("MATCH (p:Proposal) RETURN properties(p) AS p", {}))[0]["p"]
    assert await curation.admitted(memory, proposal)
    original = memory._write_metadata

    async def race(ops):
        if event == "revised":
            await store.write("MATCH (s:Statement {id:$id}) SET s.rev='changed'", {"id": row.support[1]["id"]})
        elif event == "completed":
            await peer.forget(Scope("lee"))
        else:
            await store.write(Q.FORGET_JOB_START, {"jobId": "forget:lee"})
        await original(ops)

    monkeypatch.setattr(memory, "_write_metadata", race)
    assert not await curation.commit(memory, proposal, [
        ("MATCH (p:Proposal {id:$id}) SET p.status='promoted'", {"id": row.id}),
        (Q.QUOTA_CHARGE, {"id": "curation:test", "amount": 1, "limit": 10}),
    ])
    assert not await store.read("MATCH (p:Proposal {status:'promoted'}) RETURN p", {})
    assert not await store.read("MATCH (p:PipelineMeta {id:'curation:test'}) RETURN p", {})
