"""Curation discovery, store row bounds and comparison with a forced workspace pass."""

import json
import random

import pytest

from neo4j_agent_memory import Memory, Scope, VisibilityError, engine
from support.curation_scenarios import W, evidence, reviewer, scripted
from support.scale_metrics import MeteredStore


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
    from test_workspace import profile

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
