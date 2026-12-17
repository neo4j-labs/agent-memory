"""Runs, timings, transcript ordering, pagination and access."""
from datetime import datetime, timedelta, timezone

import pytest
from neo4j_agent_memory import Memory, NotFoundError, Principal, Scope, ScopeError, SessionContext, VisibilityError
from neo4j_agent_memory.spaces import grants_agent_wide, grants_user_agent, grants_workspace

T = datetime(2026, 1, 2, tzinfo=timezone.utc)
S = Scope("u", "chat", agent_id="a")
W = Scope.workspace()


@pytest.fixture
async def memory(store, config):
    m = Memory(store, config=config.with_values({"agents.enabled": True}))
    await m.setup()
    return m


def sess(m, grants, user="", agent=""):
    return m.session(SessionContext("chat", user, agent, m.origin, Principal("operator", "human"), grants))


async def test_upsert_and_times(memory):
    r = await memory.runs.complete(S, task="task", success=False, started_at=T, completed_at=T + timedelta(seconds=3))
    assert r.duration_ms == 3000 and r.completed_at == T + timedelta(seconds=3)
    r = await memory.runs.complete(S, success=True, completed_at=T + timedelta(seconds=6))
    assert r.task == "task" and r.success and r.duration_ms == 6000
    with pytest.raises(ScopeError):
        await memory.runs.start(Scope("other", "chat"))
    with pytest.raises(ValueError):
        await memory.runs.start(S, started_at=datetime(2026, 1, 1))
    with pytest.raises(ValueError):
        await memory.runs.complete(S, completed_at=T - timedelta(seconds=1))
    assert await memory.runs.get(W, conversation_id="chat") == r
    assert await memory.runs.get(Scope("other", "chat")) is None


async def test_transcript_and_influences(memory):
    m = memory
    await m.runs.start(S, started_at=T)
    entity = await m.long_term.add_entity(S, "Lisbon", "City")
    tr = await m.reasoning.start_trace(S, "visit", started_at=T)
    with pytest.raises(NotFoundError):
        await m.reasoning.add_step(S, tr.id, influenced=["wrong"])
    step = await m.reasoning.add_step(S, tr.id, action="one", influenced=[entity.id], created_at=T)
    next_step = await m.reasoning.add_step(S, tr.id, action="two", created_at=T + timedelta(seconds=4))
    await m.reasoning.record_tool_call(S, step.id, "lookup", {"city": "Lisbon"})
    await m.reasoning.complete_trace(S, tr.id, outcome="booked", success=True)
    await m.short_term.add_messages(S, [
        {"role": "user", "content": "visit", "created_at": T + timedelta(seconds=1), "token_count": 3},
        {"role": "assistant", "content": "ok", "created_at": T + timedelta(seconds=2),
         "after_step_id": step.id, "token_count": 4},
    ])
    with pytest.raises(ValueError):
        await m.runs.start(S, started_at=T + timedelta(seconds=2))
    with pytest.raises(ValueError):
        await m.runs.complete(S, completed_at=T + timedelta(seconds=1))
    with pytest.raises(NotFoundError):
        await m.short_term.add_message(Scope("u", "other"), "user", "no", after_step_id=step.id)
    for count in (-1, True, 1.5):
        with pytest.raises(ValueError):
            await m.short_term.add_message(S, "user", "no", token_count=count)
    r = await m.runs.get(S)
    assert (r.task, r.outcome, r.success) == ("visit", "booked", True)
    assert (r.token_count, r.message_count, r.step_count, r.tool_call_count) == (7, 2, 2, 1)
    assert [item.kind for item in r.transcript] == ["message", "step", "message", "step"]
    assert r.transcript[1].step.tool_calls[0].tool_name == "lookup"
    assert r.transcript[-1].step.id == next_step.id
    assert await m.store.read("MATCH ()-[i:INFLUENCED]->() RETURN i.source AS source", {}) == [{"source": "caller"}]


async def test_paging(memory):
    await memory.store.write(
        "UNWIND $rows AS row CREATE (c:Conversation) SET c += row",
        {"rows": [dict(id=f"run-{i:03d}", userId="u", space="user:u", createdAt=T, startedAt=T,
                       agentId="a" if i % 2 else "b") for i in range(120)]},
    )
    seen, after = [], None
    while True:
        page = await memory.runs.list(S, limit=13, after=after)
        seen.extend(r.id for r in page.items)
        after = page.next
        if after is None:
            break
    assert seen == [f"run-{i:03d}" for i in range(120)]
    assert len((await memory.runs.list(W, agent_id="b", limit=1000)).items) == 60
    for bad in (0, 1001, False):
        with pytest.raises(ValueError):
            await memory.runs.list(W, limit=bad)


async def test_list_cursor_follows_the_last_returned_run(memory):
    # One page ends before an older run. The next ends inside a timestamp tie.
    await memory.store.write(
        "UNWIND $rows AS row CREATE (c:Conversation) SET c += row",
        {"rows": [dict(id=cid, userId="u", space="user:u", createdAt=T - timedelta(days=age))
                  for cid, age in (("x", 0), ("y", 0), ("a", 1), ("b", 1), ("c", 1), ("d", 1))]},
    )
    first = await memory.runs.list(S, limit=2)
    assert first.next == f"{T.isoformat()}|y"
    second = await memory.runs.list(S, limit=2, after=first.next)
    assert second.next == f"{(T - timedelta(days=1)).isoformat()}|b"
    third = await memory.runs.list(S, limit=2, after=second.next)
    assert third.next is None
    assert [run.id for page in (first, second, third) for run in page.items] == list("xyabcd")


def test_run_lookup_has_no_paging_protocol():
    from neo4j_agent_memory._scope_filter import run_lookup_query

    grants = dict(exact=True, wildcard=False, agent=None)
    lookup = run_lookup_query(**grants)
    assert "$conversationId" in lookup and " AS startedAt" in lookup
    assert all(token not in lookup for token in ("$cursor", "$after", "$limit", "$since", "$end", "ORDER BY", "collect("))
    for invalid in (dict(fields="criteria"), dict(after=True), dict(mixed=True), dict(since=True), dict(daily=True)):
        with pytest.raises(TypeError, match="unexpected keyword"):
            run_lookup_query(**grants, **invalid)


async def test_grants_and_scope(memory):
    m = memory
    user = sess(m, grants_user_agent("u", "a"), "u", "a")
    agent = sess(m, grants_agent_wide("a"), agent="a")
    member = sess(m, grants_workspace())
    await user.runs.start(task="private", subject="top secret", kind="booking")
    await user.remember([{"role": "user", "content": "sensitive"}])
    r = await user.runs.complete(outcome="booked", success=True)
    assert r.id == "chat" and r.agent_id == "a"
    assert await user.runs.get() == await member.runs.get(conversation_id="chat")
    assert (await m.short_term.get_conversation(S)).agent_id == "a"
    await m.runs.start(Scope("other", "x", agent_id="b"))
    assert len((await member.runs.list()).items) == 2
    assert len((await member.runs.list(agent_id="b")).items) == 1
    [summary] = (await agent.runs.list()).items
    assert summary.task is summary.outcome is summary.kind is summary.first_user_message is summary.subject is None
    assert summary.success and summary.message_count == 1
    assert (await m.runs.list(Scope.agent("a"))).items == (summary,)
    with pytest.raises(NotFoundError):
        await user.runs.get(conversation_id="x")
    for call in (agent.runs.get(), member.runs.start(), agent.runs.list(agent_id="b"), m.runs.start(W),
                 m.runs.get(Scope.agent("a")), m.runs.complete(Scope.agent("a"))):
        with pytest.raises(VisibilityError):
            await call


async def test_completion_closes_short_stretch(store, config):
    from test_write_summarize import model, observations

    cfg = config.with_values({"agents.enabled": True, "summarize.enabled": True,
                              "summarize.stretch_targets": 20, "summarize.min_open_targets": 4})
    m = Memory(store, config=cfg, llm=model())
    await m.setup()
    await m.runs.start(S)
    assert (await m.runs.get(S)).extraction_state == {"summarize": "pending"}
    await m.short_term.add_message(S, "user", "Find a departure")
    await m.flush()
    assert not await observations(store)
    await m.runs.complete(S, success=True)
    await m.flush()
    assert len(await observations(store)) == 1
    assert (await m.runs.get(S)).extraction_state == {"summarize": "done"}
    await m.short_term.add_message(S, "user", "Book that departure")
    await m.flush()
    assert len(await observations(store)) == 1
    assert (await m.runs.get(S)).extraction_state == {"summarize": "pending"}


async def test_extracted_influences_are_local_to_the_run(store, config):
    from write_fakes import ScriptedLLM, ent, extract_reply

    cfg = config.with_values({"agents.enabled": True, "extract.enabled": True})
    m = Memory(store, config=cfg, llm=ScriptedLLM(extract_reply([ent("Lisbon"), ent("Porto")])))
    await m.setup()
    await m.short_term.add_message(S, "user", "Look for trains to Lisbon and Porto")
    for run in (S, Scope("u", "other", agent_id="a")):
        trace = await m.reasoning.start_trace(run, "look up")
        step = await m.reasoning.add_step(run, trace.id, action="look up")
        await m.reasoning.record_tool_call(run, step.id, "lookup", {"city": "Lisbon"})
    await m.flush()
    rows = await store.read(
        "MATCH (c:Conversation)-[:HAS_TRACE]->(:ReasoningTrace)-[:HAS_STEP]->(:AgentStep)"
        "-[r:INFLUENCED]->(e:Entity) RETURN c.id AS id, r.source AS source, e.name AS entity", {})
    assert rows == [{"id": S.conversation_id, "source": "extract", "entity": "Lisbon"}]
    assert (await m.runs.get(S)).extraction_state == {"extract": "done"}


async def test_overlapping_grants_keep_the_user_read_and_redact_the_wide_read(memory):
    m = memory
    for user, agent, cid in (("u", "a", "own"), ("u", "b", "other"), ("v", "a", "wide"), ("v", "b", "private")):
        await m.runs.start(Scope(user, cid, agent_id=agent), task=cid, started_at=T)
    combined = sess(m, (*grants_user_agent("u", "a"), *grants_agent_wide("a")), "u", "a")
    first = await combined.runs.list(limit=2)
    rest = await combined.runs.list(limit=2, after=first.next)
    assert {r.id: r.task for r in (*first.items, *rest.items)} == {"own": "own", "other": "other", "wide": None}
    assert {r.id for r in (await combined.runs.list(agent_id="a")).items} == {"own", "wide"}
    assert len((await sess(m, grants_workspace(), "u", "a").runs.list()).items) == 4


async def test_stale_supplied_run_times_cannot_recreate_erased_data(memory):
    m = memory
    await m.runs.start(S)
    await m.forget(Scope("u"))
    with pytest.raises(ScopeError):
        await m.runs.start(S, started_at=T)
    with pytest.raises(ScopeError):
        await m.runs.complete(S, completed_at=T)
    assert await m.runs.get(S) is None


@pytest.mark.parametrize("outcome", ["cancel", "error"])
@pytest.mark.parametrize("method,args,reads", [
    ("list", (), 4), ("stats", (), 5), ("daily", (1, "UTC"), 3), ("observations", (), 3),
])
async def test_summary_reads_join_siblings(memory, outcome, method, args, reads):
    from support.read_barrier import ReadBarrier
    from support.recording import RecordingStore
    from write_fakes import ScriptedLLM

    await memory.runs.start(S)
    barrier = ReadBarrier(reads, outcome)

    class BarrierStore(RecordingStore):
        async def read(self, cypher, params):
            if "ids" not in params:
                return await super().read(cypher, params)
            assert params["ids"] == ["chat"]
            await barrier.wait(cypher, fail="t.completedAt IS NOT NULL" in cypher)

    m = Memory(BarrierStore(memory.store), config=memory.config.with_values({"extract.enabled": True}), llm=ScriptedLLM())
    await barrier.check(getattr(m.runs, method)(S, *args))
