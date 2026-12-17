"""Curation discovery, store row bounds and comparison with a forced workspace pass."""

import json
import random

import pytest

from neo4j_agent_memory import Memory, Scope, VisibilityError, engine
from support.curation_scenarios import W, evidence, reviewer, scripted
from support.scale_metrics import MeteredStore, profile


@pytest.mark.parametrize("hook", [False, True])
async def test_unchanged_flush_row_bound(store, config, hook):
    meter = MeteredStore(store)
    calls = []

    def redact(text):
        calls.append(text)
        return "safe"

    memory = Memory(meter, config=config.with_values({
        "agents.enabled": True, "curation.enabled": True,
        "curation.redact": redact if hook else None,
        "curation.max_review_per_agent_per_day": 2,
    }))
    await memory.setup()
    expected_rows = 3 if hook else 1
    for start, end in ((1, 100), (101, 10_000)):
        for offset in range(start, end + 1, 500):
            await store.write(
                "UNWIND range($first, $last) AS i WITH toString(i) AS k "
                "CREATE (:Statement:Fact {id:'s'+k,rev:'v',agentId:'a',space:'agent:a', "
                "subject:'City',predicate:'has',object:k,text:k}) "
                "CREATE (:Observation {id:'o'+k,rev:'v',agentId:'b',space:'agent:b',content:k}) "
                "CREATE (:Reflection {id:'r'+k,rev:'v',agentId:'c',space:'agent:c',content:k})",
                {"first": offset, "last": min(end, offset + 499)})
        await memory.flush()
        assert bool(calls) == hook
        before = len(calls)
        meter.reset()
        report = (await memory.flush()).stage("curation")
        assert not report.written and len(calls) == before
        assert report.dropped == {"review_cap": (end - 2) * (3 if hook else 1)}
        assert meter.rows == expected_rows
    await store.write(
        "UNWIND range(1,5000) AS i CREATE (:Statement:Fact {id:'personal'+toString(i), "
        "space:'user:sam',userId:'sam'})", {})
    meter.reset()
    await memory.flush()
    assert meter.rows == expected_rows


@pytest.mark.parametrize("review", [True, False])
async def test_only_cap_blocked_group_retries_after_utc_rollover(store, config, review):
    from datetime import timedelta

    from neo4j_agent_memory import queries as Q
    from neo4j_agent_memory.write.curation_queries import quota_id
    from support.sync_cases import NOW

    now = NOW
    memory = await scripted(store, config, clock=lambda: now, extra={
        "curation.promote_at": .6, "curation.max_review_per_agent_per_day": 1,
        "curation.max_auto_per_agent_per_day": 1,
    })
    await store.write(Q.QUOTA_CHARGE, {"id": quota_id(now, "a", review=review), "amount": 1, "limit": 1})
    if review:
        await memory.long_term.add_fact(Scope("sam", agent_id="a"), "Museum", "opens", "daily", level="agent")
    else:
        for agent in "ab":
            await evidence(memory, "user-" + agent, agent, verdict="success")
    await memory.flush()
    pending = await memory.review.pending(W, kind="promotion")
    if review:
        assert not pending
    else:
        assert pending[0].inputs["blocked"] == ["daily_cap"]
    assert not (await memory.flush()).stage("curation").written
    assert not (await engine.run_stage(memory, "curation", W)).written
    now += timedelta(days=1)
    result = (await memory.flush()).stage("curation")
    assert result.written == ({"proposals": 1} if review else {"proposals": 1, "promoted": 1})
    assert not (await engine.run_stage(memory, "curation", W)).written
    assert not (await memory.flush()).stage("curation").written


async def test_about_discovery_and_full_pass_follow_only_direct_links(store, config):
    memory = await scripted(store, config)
    await store.write(
        "UNWIND ['bare','mixed','speaker'] AS id "
        "CREATE (:Statement:Fact {id:id, rev:'v', space:'agent:a', agentId:'a', "
        "subject:id, predicate:'is', object:'open', text:id})", {})
    await store.write(
        "MATCH (s:Statement {id:'mixed'}), (p:Statement {id:'speaker'}) "
        "CREATE (c:Statement:Fact {id:'shared', rev:'v', space:'org:', curated:true, "
        "subject:'mixed', predicate:'is', object:'open', text:'shared'}) "
        "CREATE (e:Entity {id:'place', space:'org:', name:'Harbor'}), "
        "(u:Entity {id:'person', space:'user:sam', name:'private', type:' Person ', normName:' USER '}) "
        "CREATE (s)-[:ABOUT]->(e), (s)-[:ABOUT]->(e), (c)-[:ABOUT]->(e), "
        "(s)-[:ABOUT]->(:Entity {id:'private', space:'user:sam', name:'private'}), "
        "(s)-[:ABOUT]->(:Other {id:'wrong', space:'org:'}), "
        "(p)-[:ABOUT]->(u), (u)-[:ABOUT]->(s), (e)-[:ABOUT]->(u)", {})

    assert (await memory.flush()).stage("curation").written == {"proposals": 2}
    rows = await memory.review.pending(W, kind="promotion")
    assert {p.item_id: p.target_id for p in rows} == {"bare": "", "mixed": "shared"}
    assert await reviewer(memory).review.pending(kind="promotion") == rows
    assert "private" not in repr(rows)
    with pytest.raises(VisibilityError):
        await reviewer(memory, ()).review.pending(kind="promotion")

    async def stamps():
        return {r["id"]: r["state"] for r in await store.read(
            "MATCH (m:PipelineMeta) WHERE m.id STARTS WITH 'curate:Statement:' "
            "OR m.id STARTS WITH 'curate:Curated:' RETURN m.throughId AS id, m.unitState AS state", {})}

    before = await stamps()
    assert before["mixed"] == before["bare"] + ["place"]
    assert before["shared"][1:] == before["mixed"][1:]
    assert not (await engine.run_stage(memory, "curation", W)).written
    assert await memory.review.pending(W, kind="promotion") == rows
    assert await stamps() == before

    # Losing eligibility must drop the old cursor even with no revision change.
    await store.write(
        "MATCH (s:Statement {id:'mixed'}), (u:Entity {id:'person'}), "
        "(b:Statement {id:'bare'}), (c:Statement {id:'shared'}) "
        "CREATE (s)-[:ABOUT]->(u) SET b.space='team:t' DETACH DELETE c", {})
    await memory.flush()
    assert await stamps() == {}


async def test_relate_about_reads_do_not_grow_with_unlinked_entities(tmp_path, config):
    # EXPLAIN can pass with an indexed lookup of *every* workspace entity per fact.
    from neo4j_agent_memory.stores import RelateStore
    from support.recording import RecordingStore

    def node_reads(plan):
        own = (plan.get("actual") or {}).get("node_reads", 0)
        return own + sum(node_reads(child) for child in plan.get("children", ()))

    store = await RelateStore.open(tmp_path / "store.rl")
    recording = RecordingStore(store)
    config = config.with_values({"agents.enabled": True, "curation.enabled": True})
    async with Memory(recording, config=config) as memory:
        await memory.setup()
        await store.write(
            "CREATE (:Statement:Fact {id:'a', rev:'v', space:'agent:a', agentId:'a', text:'one'}), "
            "(:Statement:Fact {id:'b', rev:'v', space:'org:', curated:true, text:'two'})", {})
        await memory.flush()
        recording.calls.clear()
        await engine.run_stage(memory, "curation", W)
        lookups = [call for call in recording.calls if call[0] == "read" and "[:ABOUT" in call[1]]

        async def costs():
            return [node_reads((await profile(store, query, params))[1]) for _, query, params in lookups]

        before = await costs()
        assert any(before)
        await store.write(
            "UNWIND range(1, 500) AS i CREATE (:Entity {id:toString(i), space:'org:'})", {})
        assert await costs() == before


async def _snapshot(store):
    """Compare every decision, band, score, input and moved fact without generated keys."""
    proposals = []
    for row in await store.read("MATCH (p:Proposal) RETURN properties(p) AS p", {}):
        p = row["p"]
        inputs = json.loads(p.pop("inputs"))
        for source in inputs.get("support", ()):
            source.pop("id")
        for key in ("id", "itemId", "createdAt", "decidedAt", "autoAt", "promotedRev", "supportIds",
                    "erasedAt", "supportRevs", "comparisonRevs", "textFrom"):
            p.pop(key, None)
        for key in ("targetId", "supersedesId"):
            p[key] = bool(p.get(key))
        proposals.append(json.dumps(dict(p, inputs=inputs), sort_keys=True))
    live = await store.read(
        "MATCH (s:Statement {space:'org:',curated:true}) RETURN s.promotedFrom AS owner, "
        "s.text AS text, s.denial AS denial ORDER BY owner, text", {})
    return sorted(proposals), live


async def _sequence(store, config, *, full):
    # Separate the message stages from curation so the reference never runs
    # the incremental stage before its explicit workspace pass.
    writer = await scripted(store, config, extra={"curation.enabled": False})
    worker = Memory(store, config=config.with_values({
        "agents.enabled": True, "curation.enabled": True, "curation.review_at": .2, "curation.promote_at": .60,
    }))
    await worker.setup()
    rng = random.Random(514)
    agents = list("abcdefg")
    rng.shuffle(agents)
    log = []

    async def flush():
        await writer.flush()
        if full:
            await engine.run_stage(worker, "curation", W)
        else:
            await worker.flush()
        log.append(await _snapshot(store))

    for index, agent in enumerate(agents):
        await evidence(writer, "user-" + agent, agent, denial=index in (2, 5))
        if index in (1, 4):
            for source in rng.sample(agents[max(0, index - 2):index + 1], 2):
                await writer.verdicts.record(W, conversation_id="run-" + source, value="success")
        if index in (3, 6):
            await writer.forget(Scope("user-" + agents[index - 3]))
        scope = Scope("user-" + agent, agent_id=agent)
        await writer.long_term.add_fact(scope, "Acme", "supports", rng.choice(["voice", "mail"]), level="agent")
        await flush()
        if rng.choice([True, False]):
            await flush()
    assert any(live for _, live in log)
    return log


async def test_mixed_sequence_matches_full_pass(store, config):
    incremental = await _sequence(store, config, full=False)
    # The backend fixture is disposable. Restore the same empty graph before
    # replay, including the private quotas and erasure generations.
    await store.write("MATCH (n) DETACH DELETE n", {})
    assert incremental == await _sequence(store, config, full=True)


async def test_automatic_promotion_updates_unchanged_comparison_in_same_pass(store, config):
    memory = await scripted(store, config, extra={"curation.review_at": .2, "curation.promote_at": .6})
    for agent in "abcd":
        await evidence(memory, "user-" + agent, agent, denial=agent in "cd")
    await memory.flush()
    before = await memory.review.pending(W, kind="promotion")
    assert len(before) == 2 and all(not row.target_id for row in before)

    for agent in "ab":
        await memory.verdicts.record(W, conversation_id="run-" + agent, value="success")
    report = (await memory.flush()).stage("curation")
    assert report.written["promoted"] == 1
    [denial] = await memory.review.pending(W, kind="promotion")
    assert denial.inputs["contradicts_curated"] == 1
    assert denial.inputs["agent_ids"] == ["c", "d"]
    assert denial.target_id == next(row.item_id for row in before if row.inputs["agent_ids"] == ["a", "b"])
    assert not (await engine.run_stage(memory, "curation", W)).written
    assert await memory.review.pending(W, kind="promotion") == [denial]


@pytest.mark.parametrize("outcome,early", [("success", True), ("success", False), (None, False), ("cannot_tell", False)])
async def test_flush_reuses_verdict_projection_after_promotion(store, config, outcome, early):
    from support.verdict_projection import NOW, VerdictMeter

    meter = VerdictMeter(store)
    memory = await scripted(meter, config, extra={"curation.review_at": .2, "curation.promote_at": .55})
    success = outcome == "success"
    await evidence(memory, "sam", "a", verdict="success" if success else None)
    await evidence(memory, "lee", "b", verdict="failure")
    if not early:
        await evidence(memory, "kai", "c", denial=True, verdict="failure")
    if outcome == "cannot_tell":
        await store.write(
            "MATCH (c:Conversation {id:'run-a'}) CREATE (c)-[:HAS_VERDICT]->"
            "(:Verdict {id:'judge', createdAt:$now, source:'judge', value:'cannot_tell'})", {"now": NOW})
    await memory.flush()
    # The same message supports a second Acme fact. Its id puts the denial
    # before or after the corroborated fact in the (agent, id) queue.
    await store.write(
        "MATCH (s:Statement {agentId:'a'})-[:EXTRACTED_FROM]->(m:Message), (s)-[:ABOUT]->(e:Entity) "
        "CREATE (d:Statement:Fact {id:$id, rev:'v', agentId:'a', space:'agent:a', denial:true, "
        "subject:s.subject, predicate:s.predicate, object:s.object, text:s.text})-[:EXTRACTED_FROM]->(m) "
        "CREATE (d)-[:ABOUT]->(e)", {"id": "!before" if early else "~after"})
    await memory.flush()
    before = await memory.review.pending(W, kind="promotion")
    [claim] = [row for row in before if row.inputs["agent_ids"] == ["a", "b"]]
    [denial] = [row for row in before if row != claim]
    assert not denial.target_id

    # Only B changed. Promoting A+B brings the unchanged denial back into
    # enqueue, which needs A again and, in the later group, also C.
    await memory.verdicts.record(W, conversation_id="run-b", value="success")
    extra = [] if early else ["run-c"]
    returned = ["run-b", *extra] if outcome is None else ["run-a", "run-b", *extra]
    with meter.projection(["run-a", "run-b"], extra, returned=returned):
        report = (await memory.flush()).stage("curation")
    assert meter.requested == ["run-a", "run-b", *extra]
    assert report.written == {"promoted": 1, "proposals": 1 if early else 2}
    [promoted] = await store.read(
        "MATCH (p:Proposal {status:'promoted'}) RETURN p.score AS score, p.inputs AS inputs", {})
    assert promoted["score"] == pytest.approx(.68 if success else .58)
    inputs = json.loads(promoted["inputs"])
    assert inputs["agents"] == inputs["users"] == inputs["runs"] == 2
    vote = {"success" if success else "none": 1}
    assert [s["verdicts"] for s in inputs["support"]] == [vote, {"success": 1}]
    [row] = await memory.review.pending(W, kind="promotion")
    if early:
        assert row == denial  # skipped by the order cutoff
    else:
        assert row.target_id == claim.item_id and row.inputs["contradicts_curated"] == 1
        assert row.score == pytest.approx(.48) and row.inputs["runs"] == 2
        assert {s["agent_id"]: s["verdicts"] for s in row.support} == {"a": vote, "c": {"failure": 1}}

    await memory.verdicts.record(W, conversation_id="run-a", value="failure")
    with meter.projection(["run-a", *extra]):
        await memory.flush()
    [row] = await memory.review.pending(W, kind="promotion")
    assert row.target_id == claim.item_id and row.inputs["verdict_balance"] == -1
    assert row.score == pytest.approx(.24 if early else .48)


@pytest.mark.parametrize("phase", ["discovery", "enqueue"])
@pytest.mark.parametrize("failure", [False, True], ids=["cancel", "error"])
async def test_curation_joins_independent_reads(store, config, monkeypatch, phase, failure):
    import asyncio

    from neo4j_agent_memory import StoreError, queries as Q
    from neo4j_agent_memory.write import curation_cursor as cursor
    from neo4j_agent_memory.write.curation_candidates import _PENDING
    from neo4j_agent_memory.write.curation_eligibility import _OWNERS

    memory = await scripted(store, config)
    fact = await memory.long_term.add_fact(Scope("u", agent_id="a"), "Park", "opens", "daily", level="agent")
    queries = ((cursor.CHANGES["Statement"], cursor.GONE["Statement"]) if phase == "discovery" else
               (_PENDING["Statement"], Q.ERASE_SUPPORT_MESSAGES[False], _OWNERS["Statement"]))
    started, finished = set(), set()
    ready = asyncio.Event()
    error = StoreError("read failed")
    original = memory._read

    async def read(query, params):
        if query not in queries:
            return await original(query, params)
        if phase == "enqueue":
            assert params["ids"] == [fact.id]
        started.add(query)
        if len(started) == len(queries):
            ready.set()
        try:
            await ready.wait()
            if failure and query == queries[0]:
                raise error
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            finished.add(query)

    with monkeypatch.context() as patch:
        patch.setattr(memory, "_read", read)
        async with asyncio.timeout(5):
            task = asyncio.create_task(engine.run_stage(memory, "curation", W))
            try:
                await ready.wait()
            finally:
                if not failure or not ready.is_set():
                    task.cancel()
            with pytest.raises(StoreError if failure else asyncio.CancelledError) as caught:
                await task
            if failure:
                assert caught.value is error
    assert finished == set(queries)
    assert not await store.read("MATCH (p:PipelineMeta) WHERE p.id STARTS WITH 'curate:' RETURN p.id", {})
    assert (await memory.flush()).stage("curation").written == {"proposals": 1}
