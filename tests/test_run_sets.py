"""A frozen membership with live metrics, current permissions and a private export."""

import json
from datetime import UTC, datetime, timedelta

import pytest

from neo4j_agent_memory import Memory, NotFoundError, Principal, Scope, SessionContext, VisibilityError
from neo4j_agent_memory.spaces import grants_agent_wide, grants_user, grants_workspace

A = Scope.agent("a")
W = Scope.workspace()
T = datetime(2026, 1, 2, tzinfo=UTC)


def session(m, grants, agent="a"):
    return m.session(SessionContext("chat", "u", agent, m.origin, Principal("owner", "human"), grants))


@pytest.fixture
async def memory(store, config):
    m = Memory(store, config=config.with_values({"agents.enabled": True}), clock=lambda: T)
    await m.setup()
    for agent in ("a", "b"):
        await m.agents.create(W, agent, name=agent)
    s = Scope("u", "run1", agent_id="a")
    await m.short_term.add_message(s, "user", "please", token_count=3)
    trace = await m.reasoning.start_trace(s, "task")
    step = await m.reasoning.add_step(s, trace.id, action="search")
    await m.reasoning.record_tool_call(s, step.id, "fetch", {}, status="timeout")
    await m.runs.complete(s, task="lookup", outcome="ok", success=True, completed_at=T + timedelta(seconds=3))
    await m.verdicts.record(s, value="partial", score=.7)
    await m.runs.complete(Scope("v", "run2", agent_id="a"), success=False)
    await m.runs.start(Scope("v", "other", agent_id="b"))
    return m


async def test_create_and_move(memory):
    m = memory
    member = session(m, grants_workspace(), "")
    agent = session(m, grants_agent_wide("a"))
    with pytest.raises(ValueError, match="agent_id"):
        await m.run_sets.create(W, name="missing", conversation_ids=["run1"])
    with pytest.raises(ValueError, match="other.*unknown"):
        await m.run_sets.create(A, name="mixed", conversation_ids=["run1", "unknown", "other"])
    with pytest.raises(VisibilityError):
        await agent.run_sets.create(name="other", agent_id="b", conversation_ids=["other"])
    assert await member.run_sets.list() == []
    before = await member.run_sets.create(name="before", agent_id="a", conversation_ids=["run1"],
                                          held_out=True, description="prior", filter="metadata only")
    after = await agent.run_sets.create(name="after", conversation_ids=["run2", "run1", "run1"])
    await m.runs.start(Scope("u", "later", agent_id="a"))
    assert await agent.run_sets.get(before.id) == before
    assert after.conversation_ids == ("run1", "run2") and before.held_out
    assert len(await m.run_sets.list(A)) == 2
    assert await m.run_sets.list(Scope.agent("b")) == []
    with pytest.raises(NotFoundError):
        await m.run_sets.get(Scope.agent("b"), before.id)
    await m.runs.assign(W, ["run2"], "b")
    moved = await m.run_sets.get(A, after.id)
    assert moved.held_elsewhere == 1 and moved.conversation_ids == after.conversation_ids
    comparison = await agent.run_sets.compare(before.id, after.id)
    assert comparison == await member.run_sets.compare(before.id, after.id)
    right, delta = comparison.right, comparison.delta
    assert (right.completed, right.runs, right.succeeded, right.failed) == (2, 2, 1, 1)
    assert (right.success_rate, right.average_steps, right.average_tool_calls) == (.5, .5, .5)
    assert (right.tool_failure_rate, right.average_duration_ms, right.average_tokens) == (1, 1500, 1.5)
    assert (right.judged, right.average_score, right.held_elsewhere, right.erased) == (1, .7, 1, 0)
    assert right.verdicts == dict(success=0, partial=1, failure=0, cannot_tell=0, none=1)
    assert delta.runs == 1 and delta.success_rate == -.5 and delta.verdicts["none"] == 1
    await m.store.write(
        "MATCH (s:RunSet)-[i:INCLUDES]->(c:Conversation {id: 'run2'}) SET s.erasedMembers = s.erasedMembers + 1 DELETE i",
        {})
    erased = (await m.run_sets.compare(W, before.id, after.id)).right
    assert (erased.runs, erased.erased, erased.held_elsewhere) == (1, 1, 0)


async def test_export(memory, tmp_path):
    m = memory
    one = await m.run_sets.create(A, name="single", conversation_ids=["run1"])
    many = await m.run_sets.create(A, name="mixed", conversation_ids=["run1", "run2"])
    path = tmp_path / "set.jsonl"
    for call in (m.run_sets.export(A, one.id, path), m.run_sets.export(Scope("u"), many.id, path),
                 session(m, grants_agent_wide("a")).run_sets.export(one.id, path),
                 session(m, grants_user("u")).run_sets.export(many.id, path)):
        with pytest.raises(VisibilityError):
            await call
        assert not path.exists()
    assert await session(m, grants_user("u")).run_sets.export(one.id, path) == 1
    assert path.stat().st_mode & 0o777 == 0o600
    assert json.loads(path.read_text()) == dict(run_id="run1", task="lookup", first_user_message="please",
        outcome="ok", success=True, effective_verdict=dict(value="partial", score=.7, source="human"))
    with pytest.raises(FileExistsError):
        await m.run_sets.export(W, one.id, path)
    other = tmp_path / "both.jsonl"
    assert await session(m, grants_workspace()).run_sets.export(many.id, other) == 2
    assert json.loads(other.read_text().splitlines()[-1])["effective_verdict"] is None


async def test_list_batches_members_and_preserves_order(store, config):
    from support.scale_metrics import MeteredStore

    meter = MeteredStore(store)
    m = Memory(meter, config=config.with_values({"agents.enabled": True}))
    await m.setup()
    await store.write(
        "CREATE (:Conversation {id:'a', userId:'u', agentId:'a', space:'user:u'}), "
        "(:Conversation {id:'b', userId:'v', agentId:'b', space:'user:v'}), "
        "(:RunSet {id:'hidden', name:'private', agentId:'b', heldOut:false, erasedMembers:0, createdAt:$now})",
        {"now": T})
    agent = session(m, grants_agent_wide("a"))
    counts = []
    for start, size in ((1, 5), (6, 500)):
        await store.write(
            "MATCH (a:Conversation {id:'a'}), (b:Conversation {id:'b'}) UNWIND range($start, $size) AS i "
            "CREATE (s:RunSet {id:toString(i), name:toString(i), agentId:'a', createdAt:$now, heldOut:true, "
            "erasedMembers:1}) FOREACH (_ IN CASE WHEN i > 1 THEN [1] ELSE [] END | "
            "CREATE (s)-[:INCLUDES]->(b) CREATE (s)-[:INCLUDES]->(a))",
            {"start": start, "size": size, "now": T})
        meter.reset()
        items = await m.run_sets.list(A)
        counts.append(meter.statements)
        assert items == await agent.run_sets.list()
        assert [s.id for s in items] == sorted(str(i) for i in range(1, size + 1))
        assert not items[0].conversation_ids
        assert all(s.held_out and s.erased_members == 1 and s.agent_id == "a" for s in items)
        assert all(s.conversation_ids == ("a", "b") and s.held_elsewhere == 1 for s in items[1:])
        assert items[-1] == await m.run_sets.get(A, items[-1].id)
        assert len(await m.run_sets.list(W)) == size + 1
    assert counts[0] == counts[1]
    with pytest.raises(VisibilityError):
        await session(m, grants_user("u")).run_sets.list()


@pytest.mark.parametrize("runs,count", [(1, 1), (1, 1000), (1001, 1)])
async def test_export_verdict_projection(store, config, tmp_path, runs, count):
    from support.verdict_projection import seeded

    m, ids = await seeded(store, config, runs=runs, count=count)
    item = await m.run_sets.create(A, name="selected", conversation_ids=ids)
    path = tmp_path / "selected.jsonl"
    with m.store.projection([]), pytest.raises(VisibilityError):
        await session(m, grants_agent_wide("a")).run_sets.export(item.id, path)
    assert not path.exists()
    with m.store.projection(ids):
        assert await m.run_sets.export(W, item.id, path) == runs
    exported = [json.loads(line) for line in path.read_text().splitlines()]
    assert [row["run_id"] for row in exported] == ids
    assert all(row["effective_verdict"] == dict(value="success", score=.8, source="human") for row in exported)


async def test_export_verdict_projection_matches_history(store, config, tmp_path):
    from neo4j_agent_memory import queries as Q
    from neo4j_agent_memory.namespaces.verdicts import choose
    from support.verdict_projection import mixed_histories

    m, records = await mixed_histories(store, config)
    await m.runs.start(Scope("erasing", "hidden", agent_id="a"))
    await m.verdicts.record(W, conversation_id="hidden", value="success")
    item = await m.run_sets.create(A, name="mixed", conversation_ids=[*records, "hidden"])
    await store.write(Q.FORGET_JOB_START, {"jobId": "forget:erasing"})
    expected = {cid: dict(value=v.value, score=v.score, source=v.source) if (v := choose(entries)) else None
                for cid, entries in records.items()}
    member = session(m, (*grants_agent_wide("a"), *grants_user("u")))
    for i, call in enumerate((lambda path: m.run_sets.export(Scope("u"), item.id, path),
                              lambda path: member.run_sets.export(item.id, path))):
        path = tmp_path / f"mixed-{i}.jsonl"
        with m.store.projection(records, returned=[cid for cid in records if records[cid]]):
            assert await call(path) == len(records)
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert {row["run_id"]: row["effective_verdict"] for row in rows} == expected
