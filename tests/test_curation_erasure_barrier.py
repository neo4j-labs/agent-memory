"""A pending whole-user erasure excludes all proposals relying on that user's evidence."""

from datetime import timedelta, timezone

import pytest

from neo4j_agent_memory import Memory, Scope, VisibilityError, engine, queries as Q
from neo4j_agent_memory.forgetting import job_versions
from neo4j_agent_memory.write import curation
from neo4j_agent_memory.write.curation_eligibility import admitted, commit
from neo4j_agent_memory.write.curation_queries import CHECK_JOBS, REVIEW_CHARGE
from support.curation_scenarios import W, evidence, intervene_after, reviewer, scripted
from support.recording import dump, unchanged
from test_curation_exit import reader
from test_curation_moves import setup
from test_curation_proposals import ORG, pair
from write_fakes import ScriptedLLM


async def test_forget_still_starts_without_a_store_origin(store):
    job = {"jobId": "forget:old"}
    await store.write(Q.FORGET_JOB_START, job)
    await store.write(Q.FORGET_JOB_ADVANCE, {**job, "nextStatement": 3})
    await store.write(Q.FORGET_JOB_START, job)
    assert await store.read(Q.FORGET_JOB, job) == [{"nextStatement": 3}]
    assert not await store.read("MATCH (p:PipelineMeta {id:'store'}) RETURN p", {})


@pytest.mark.parametrize("erasing", ["alice", "other"])
async def test_team_promotion_checks_served_user_before_redaction(store, config, erasing):
    seen = []

    def redact(text):
        seen.append(text)
        return text

    memory = await setup(store, config, **{"context.statements": True, "curation.redact": redact})
    fact = await memory.long_term.add_fact(Scope("alice", team_id="red"), "Pier", "opens", "Monday", level="team")
    assert await store.read(
        "MATCH (s:Statement) RETURN s.forUserId AS served, s.boundUserId AS bound, s.userId AS owner, "
        "s.conversationId AS run", {}) == [dict(served="alice", bound=None, owner=None, run=None)]
    assert fact.id in (await reader(memory, "red").context("Pier")).sources
    other = reader(memory)
    assert fact.id not in (await other.context("Pier")).sources

    await store.write(Q.FORGET_JOB_START, {"jobId": "forget:" + erasing})
    if erasing == "alice":
        async with unchanged(store):
            with pytest.raises(ValueError, match="no longer available"):
                await memory.curation.promote(W, [fact.id])
        assert not seen
        assert fact.id not in (await other.context("Pier")).sources
    else:
        assert await memory.curation.promote(W, [fact.id]) == 1
        assert "Pier" in seen
        assert fact.id in (await other.context("Pier")).sources


async def test_pending_served_member_hides_comparison_and_review(store, config):
    from test_curation_agent_erasure import _compared

    memory, row = await _compared(store, config, False)
    member = await memory.long_term.add_fact(Scope("alice", team_id="red"), "Acme", "is", "open", level="team")
    await store.write(Q.CURATION_MERGE_MEMBERS, {"id": row.target_id, "ids": [member.id]})
    assert await memory.review.pending(W, kind="promotion")
    await store.write(Q.FORGET_JOB_START, {"jobId": "forget:alice"})
    async with unchanged(store):
        assert not await memory.review.pending(W, kind="promotion")
        for action in ("promote", "reject"):
            with pytest.raises(ValueError, match="no longer pending"):
                await memory.review.decide(W, row.id, action)
    report = await engine.run_stage(memory, "curation", W)
    assert report.dropped == {"the user is being forgotten": 1}


async def _offset_erasure(memory):
    # Older records stored the UTC offset directly. Newer forget jobs read
    # their request back first, which can already give it a named UTC zone.
    [job] = await job_versions(memory, {"alice"})
    await memory.store.write("MATCH (j:PipelineMeta {id:$id}) SET j.erasedAt=$at",
                             {"id": job["id"], "at": job["erasedAt"].astimezone(timezone.utc)})


@pytest.mark.parametrize("event", ["pending", "completed", "instant", "equivalent"])
async def test_team_batch_rechecks_served_users_at_commit(store, config, monkeypatch, event):
    memory = await setup(store, config)
    await memory.forget(Scope("alice"))
    await _offset_erasure(memory)
    facts = [await memory.long_term.add_fact(Scope(user, team_id="red"), subject, "opens", "Monday", level="team")
             for user, subject in (("bob", "Museum"), ("alice", "Pier"))]
    original = memory._write_metadata
    before = []

    async def race(ops):
        if ops[0][0] == CHECK_JOBS:
            jobs = ops[0][1]["jobs"]
            assert [job["id"] for job in jobs] == ["forget:alice", "forget:bob"]
            at = jobs[0]["erasedAt"]
            if event in ("pending", "completed"):
                await store.write(Q.FORGET_JOB_START, {"jobId": "forget:alice"})
                if event == "completed":
                    # Keep both the instant and the statements unchanged to isolate the generation check.
                    await store.write(Q.FORGET_JOB_DELETE, dict(jobId="forget:alice", at=at, reason="legal",
                                                                by="admin", byKind="human"))
            else:
                at = at + timedelta(microseconds=1) if event == "instant" else at.astimezone(timezone(timedelta(hours=3)))
                await store.write("MATCH (j:PipelineMeta {id:'forget:alice'}) SET j.erasedAt=$at", {"at": at})
            before.append(await dump(store))
        await original(ops)

    monkeypatch.setattr(memory, "_write_metadata", race)
    ids = [fact.id for fact in facts]
    if event == "equivalent":
        assert await memory.curation.promote(W, ids) == 2
        assert len(before) == 1
    else:
        with pytest.raises(ValueError, match="changed before promotion"):
            await memory.curation.promote(W, ids)
        assert before == [await dump(store)]


async def test_served_target_erasure_blocks_proposal_and_review_charge(store, config, monkeypatch):
    memory = await setup(store, config)
    agent = Scope("bob", "run", agent_id="a")
    await memory.long_term.add_entity(agent, "Pier", "Place")
    fact = await memory.long_term.add_fact(Scope("alice", team_id="red"), "Pier", "opens", "Monday", level="team")
    assert await memory.curation.promote(W, [fact.id]) == 1
    await memory.long_term.add_fact(agent, "Pier", "opens", "Monday", level="agent")
    original = memory._write_metadata
    charged = []

    async def race(ops):
        if any(query == REVIEW_CHARGE for query, _ in ops):
            charged.extend(job["id"] for job in ops[0][1]["jobs"])
            await store.write(Q.FORGET_JOB_START, {"jobId": "forget:alice"})
        await original(ops)

    monkeypatch.setattr(memory, "_write_metadata", race)
    report = await engine.run_stage(memory, "curation", W)
    assert charged == ["forget:alice", "forget:bob"]
    assert not report.written
    assert not await store.read("MATCH (p:Proposal {status:'proposed'}) RETURN p", {})
    assert not await store.read("MATCH (q:PipelineMeta) WHERE q.used IS NOT NULL RETURN q", {})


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
    jobs = await job_versions(memory, {"alice"})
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
        if ops[0][0] == CHECK_JOBS:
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
    from support.verdict_projection import VerdictMeter

    meter = VerdictMeter(store)
    memory = await _candidates(meter, config)
    await store.write(Q.FORGET_JOB_START, {"jobId": "forget:lee"})

    async def unexpected(*args):
        pytest.fail("a pending user's evidence reached reconciliation")

    monkeypatch.setattr(curation, "_targets", unexpected)
    with meter.projection(["run-a"], returned=[]):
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


@pytest.mark.parametrize("event", ["pending", "revised", "removed"])
async def test_summary_rechecks_grounded_support_after_quota_read(store, config, monkeypatch, event):
    from neo4j_agent_memory import forgetting

    seen = []

    def redact(text):
        seen.append(text)
        return "safe"

    memory = await setup(store, config, **{"curation.redact": redact})
    peer = await setup(store, config, **{"forget.batch_nodes": 1})
    await evidence(memory, "sam", "a")
    # Both summaries depend on Sam only through grounding, one and two hops away.
    await store.write(
        "MATCH (m:Message {id:'m-run-a'}) "
        "CREATE (o:Observation {id:'o', rev:'v1', agentId:'a', space:'agent:a', content:'private observation'})"
        "-[:GROUNDED_IN]->(m), "
        "(:Reflection {id:'r', rev:'v1', agentId:'a', space:'agent:a', content:'private reflection'})"
        "-[:GROUNDED_IN]->(o), "
        "(:Observation {id:'control', rev:'v1', agentId:'b', space:'agent:b', userId:'lee', content:'eligible'})", {})

    async def change():
        assert not seen
        if event == "pending":
            context = await forgetting.deletion_context(peer, Scope("sam"), "user_request", None)
            await peer._forget.start_erasure("sam", context)
            assert await store.read(Q.FORGET_JOB, {"jobId": "forget:sam"}) == [{"nextStatement": 0}]
            assert not memory._forget.interrupted("sam")
        else:
            update = "SET n.rev='v2', n.content='edited'" if event == "revised" else "DETACH DELETE n"
            await peer.store.write("MATCH (n) WHERE n.id IN ['o','r'] " + update, {})

    intervene_after(monkeypatch, curation, "_today", change)
    report = (await memory.flush()).stage("curation")
    assert report.written == {"proposals": 1}
    assert await store.read("MATCH (p:Proposal) RETURN p.itemId AS item", {}) == [{"item": "control"}]
    assert await store.read(
        "MATCH (q:PipelineMeta) WHERE q.used IS NOT NULL RETURN q.id ENDS WITH ':b' AS control, q.used AS used",
        {}) == [{"control": True, "used": 1}]
    assert seen == ["eligible"]


@pytest.mark.parametrize("finish", [False, True])
async def test_forget_between_discovery_and_commit_blocks_entire_batch(store, config, monkeypatch, finish):
    memory = await _candidates(store, config)
    original = curation._write
    observed = []

    async def interrupted(memory, proposal, items, **kwargs):
        observed.append(proposal["id"])
        if finish:
            await memory.forget(Scope("lee"))
        else:
            await store.write(Q.FORGET_JOB_START, {"jobId": "forget:lee"})
        return await original(memory, proposal, items, **kwargs)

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
    assert await admitted(memory, proposal)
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
    assert not await commit(memory, proposal, [
        ("MATCH (p:Proposal {id:$id}) SET p.status='promoted'", {"id": row.id}),
        (Q.QUOTA_CHARGE, {"id": "curation:test", "amount": 1, "limit": 10}),
    ])
    assert not await store.read("MATCH (p:Proposal {status:'promoted'}) RETURN p", {})
    assert not await store.read("MATCH (p:PipelineMeta {id:'curation:test'}) RETURN p", {})
