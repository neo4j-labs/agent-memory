"""Read-time workbench metrics and the text boundary on both stores."""

import json
from datetime import UTC, datetime, timedelta

import pytest

from neo4j_agent_memory import Memory, Principal, Scope, ScopeError, SessionContext, ToolGap, VisibilityError
from neo4j_agent_memory.spaces import grants_agent_wide, grants_user, grants_user_agent, grants_workspace
from write_fakes import ScriptedLLM

W = Scope.workspace()
A = Scope.agent("a")
S = Scope("u", "one", agent_id="a")
T = datetime(2026, 1, 13, 12, tzinfo=UTC)


def session(m, grants):
    return m.session(SessionContext("one", "u", "a", m.origin, Principal("operator", "human"), grants))


@pytest.fixture
async def memory(store, config):
    m = Memory(store, config=config.with_values({"agents.enabled": True}), clock=lambda: T)
    await m.setup()
    await m.agents.create(W, "a", name="One", expected_tools=["lookup"])
    await m.runs.start(S, task="check calendar", kind="booking", started_at=T - timedelta(days=3))
    await m.short_term.add_message(S, "user", "A fresh question", token_count=5)
    t = await m.reasoning.start_trace(S, "calendar")
    step = await m.reasoning.add_step(S, t.id, action="private")
    for value in ({"found": False}, {"error": None}, {}, "", {"found": True}):
        await m.reasoning.record_tool_call(S, step.id, "lookup", {}, result=value, duration_ms=40)
    for status in ("timeout", "failure", "error", "pending", "cancelled"):
        await m.reasoning.record_tool_call(S, step.id, "check", {}, result="private", status=status)
    await m.runs.complete(S, success=True)
    await m.verdicts.record(S, value="success", score=0.8)
    other = Scope("v", "two", agent_id="a")
    await m.runs.start(other, started_at=T - timedelta(days=1))
    await m.short_term.add_message(other, "user", "lookup hotel")
    await m.runs.complete(other, success=False)
    await m.runs.start(Scope("v", "three", agent_id="a"))
    await m.runs.complete(Scope("u", "four", agent_id="b"), success=True)
    return m


@pytest.mark.parametrize("page_size", [1, 128])
async def test_aggregate_values(memory, monkeypatch, page_size):
    from neo4j_agent_memory.namespaces import aggregates

    monkeypatch.setattr(aggregates, "_PAGE_SIZE", page_size)
    m = memory
    stats = await m.runs.stats(A)
    assert stats == await m.runs.stats(W, agent_id="a")
    assert (stats.runs, stats.completed, stats.in_progress, stats.success_rate) == (3, 2, 1, 0.5)
    assert (stats.average_steps, stats.average_tool_calls, stats.tool_failure_rate) == (1 / 3, 10 / 3, 0.5)
    assert (stats.open_run, stats.last_started_at, stats.judged, stats.average_score) == (True, T, 1, 0.8)
    assert stats.extraction_counts["done"] == 3
    assert (await m.runs.stats(S)).runs == 1
    assert (await m.runs.stats(Scope.agent(""))).success_rate is None
    assert (await m.runs.stats(W)).runs == 4
    days = await m.runs.daily(A, 6, "UTC")
    assert [d.success_rate for d in days] == [None, None, 1, 1, .5, 0]
    assert [d.runs for d in days] == [0, 0, 1, 0, 1, 1]
    assert (days[2].tokens, days[2].average_steps, days[2].tool_failure_rate) == (5, 1, .5)
    assert [d.success_rate for d in await m.runs.daily(W, 2, "UTC", agent_id="a")] == [.5, 0]
    assert (await m.runs.daily(A, 1, "UTC", 1))[0].success_rate is None
    usage = {t.name: t for t in await m.runs.tool_usage(A)}
    assert usage["lookup"].expected and usage["lookup"].average_duration_ms == 40
    assert not usage["check"].expected and usage["check"].failure_share == 1
    assert usage["check"].failures == 5 and usage["check"].average_duration_ms is None
    first, second = await m.runs.tool_gaps(A)
    assert (first.name, first.empty_answers, first.diagnosis) == ("lookup", 4, "missing_or_unspecific")
    assert (second.failures, second.timeouts, second.diagnosis) == (2, 1, "unreliable")
    assert first.run_ids == second.run_ids == ("one",)
    assert not first.snippets and not second.snippets
    assert await m.runs.step_vocabulary(W) == [("private", 1)]
    assert (await m.runs.similar(W, "hotel", agent_id="a", k=1))[0].id == "two"
    assert (await m.runs.similar(W, "booking", agent_id="a", k=1))[0].id == "one"
    assert not await m.runs.unmet_criteria(A)


async def test_grants_and_markers(memory):
    m = memory
    member = session(m, grants_workspace())
    agent = session(m, grants_agent_wide("a"))
    unaffiliated = session(m, grants_user("u"))
    user = session(m, grants_user_agent("u", "a"))
    assert (await user.runs.stats()).runs == 1
    assert (await member.runs.tool_gaps(agent_id="a"))[1].snippets
    assert not (await agent.runs.tool_gaps())[1].snippets
    for method, args in (("stats", ()), ("daily", (1, "UTC")), ("markers", ()), ("tool_usage", ()),
                         ("tool_gaps", ()), ("unmet_criteria", ())):
        assert await getattr(agent.runs, method)(*args) == await getattr(m.runs, method)(A, *args)
        with pytest.raises(VisibilityError):
            await getattr(unaffiliated.runs, method)(*args)
        with pytest.raises(VisibilityError):
            await getattr(agent.runs, method)(*args, agent_id="b")
    for method, kwargs in (("step_vocabulary", {}), ("similar", dict(query="foo", agent_id="a")), ("observations", {})):
        with pytest.raises(VisibilityError):
            await getattr(agent.runs, method)(**kwargs)
        with pytest.raises(VisibilityError):
            await getattr(m.runs, method)(A, **kwargs)
    with pytest.raises(VisibilityError):
        await agent.runs.add_marker("skill_published", "One", T)
    with pytest.raises(ValueError):
        await m.runs.add_marker(W, "criteria_changed", "Forged", T, agent_id="a")
    marker = await member.runs.add_marker("skill_published", "One", T - timedelta(days=1), agent_id="a")
    await m.agents.update(W, "a", criteria=["check"])
    first, second = await agent.runs.markers()
    assert first == marker and second.kind == "criteria_changed"
    assert not await m.runs.markers(Scope.agent("b"))


async def test_observations(memory):
    m = memory
    await m.store.write(
        "UNWIND $rows AS row CREATE (o:Observation) SET o += row",
        {"rows": [dict(id=i, agentId="a", space="agent:a", userId=u, conversationId=c, content="private", createdAt=T)
                  for i, u, c in [("o1", "u", "one"), ("o2", "v", "two"), ("o3", None, None)]]})
    assert [(o.id, o.classification) for o in await m.runs.observations(W)] == [
        ("o1", "good"), ("o2", "bad"), ("o3", "good")]
    assert [o.id for o in await m.runs.observations(S)] == ["o1", "o3"]
    assert not any(o.classification for o in await m.runs.observations(W, classify=False))
    await m.verdicts.record(S, value="partial")
    assert (await m.runs.observations(S))[0].classification == "bad"
    existing_session = session(m, grants_user_agent("u", "a"))
    assert [o.id for o in await existing_session.runs.observations()] == ["o1", "o3"]
    await m.agents.delete(W, "a")
    with pytest.raises(ScopeError, match="the agent is retired"):
        await existing_session.runs.observations()
    assert not await m.runs.observations(S)
    assert [o.id for o in await m.runs.observations(W)] == ["o1", "o2", "o3"]


async def test_unmet_criteria_follow_revision(store, config):
    result = dict(value="partial", score=.3, rationale="Unchecked", criteria=[dict(index=1, met=False, note="Missed")])
    m = Memory(store, config=config.with_values({"agents.enabled": True, "outcome.runs": True}),
               llm=ScriptedLLM(by_format={"CriteriaJudgement": lambda _: json.dumps(result)}))
    await m.setup()
    for agent in ("a", "b"):
        await m.agents.create(W, agent, name=agent, criteria=["check"], judge_on_complete=True)
    await m.runs.complete(S, task="confirm order")
    await m.flush()
    [unmet] = await m.runs.unmet_criteria(A)
    assert (unmet.criterion, unmet.runs, unmet.run_ids) == ("check", 1, ("one",))
    await m.runs.assign(W, ["one"], "b")
    assert not await m.runs.unmet_criteria(Scope.agent("b"))
    assert (await m.runs.stats(Scope.agent("b"))).judged == 1


@pytest.fixture
async def tool_step(store, config):
    m = Memory(store, config=config.with_values({"agents.enabled": True}))
    await m.setup()
    trace = await m.reasoning.start_trace(S, "find")
    step = await m.reasoning.add_step(S, trace.id, action="search")
    return m, step.id


async def test_tool_gap_json_answers_and_text_grants(tool_step):
    m, step_id = tool_step
    outputs = ('{"found": false}', {"found": False}, '{"error": "down"}')
    for i, output in enumerate(outputs):
        await m.reasoning.record_tool_call(S, step_id, "lookup", {}, result=output, tool_call_id=str(i))

    [gap] = await m.runs.tool_gaps(S)
    assert (gap.empty_answers, gap.diagnosis, gap.run_ids) == (3, "missing_or_unspecific", ("one",))
    assert gap.snippets == ('{"found": false}', '{"found": false}', '{"error": "down"}')
    assert await session(m, grants_user_agent("u", "a")).runs.tool_gaps() == [gap]
    [redacted] = await m.runs.tool_gaps(A)
    assert redacted == ToolGap("lookup", 3, 0, 0, 3, "missing_or_unspecific", ("one",), ())
    assert await session(m, grants_agent_wide("a")).runs.tool_gaps() == [redacted]
    with pytest.raises(VisibilityError):
        await m.runs.tool_gaps(Scope("u"))
    with pytest.raises(VisibilityError):
        await session(m, grants_user("u")).runs.tool_gaps()

    rows = await m.store.read("MATCH (t:ToolCall) RETURN t.output AS output ORDER BY t.id", {})
    assert [row["output"] for row in rows] == [json.dumps(value) for value in outputs]


async def test_tool_gap_native_and_json_answers_match(tool_step):
    m, step_id = tool_step
    cases = [({}, True), ("", True), ({"found": False}, True), ({"error": "x"}, True),
             ({"found": True}, False), ("plain text", False), ([], False)]
    expected = {}
    for i, (value, empty) in enumerate(cases):
        for kind, result in (("native", value), ("json", json.dumps(value))):
            name = f"{kind}-{i}"
            await m.reasoning.record_tool_call(S, step_id, name, {}, result=result)
            if empty:
                expected[name] = ToolGap(name, 1, 0, 0, 1, "missing_or_unspecific", ("one",), ())
    # The recording adds a third encoding. Two decodes still leave nonempty text.
    await m.reasoning.record_tool_call(S, step_id, "nested", {}, result=json.dumps('{"found": false}'))
    assert {gap.name: gap for gap in await m.runs.tool_gaps(A)} == expected


async def test_tool_gap_raw_payloads_custom_empty_keys_and_excerpt_limit(store, config):
    cfg = config.with_values({"agents.enabled": True, "runs.empty_answer_keys": ("missing",)})
    m = Memory(store, config=cfg)
    await m.setup()
    trace = await m.reasoning.start_trace(S, "find")
    step = await m.reasoning.add_step(S, trace.id, action="search")
    for value in ({"found": False}, {"error": True}, {"missing": None}, []):
        await m.reasoning.record_tool_call(S, step.id, "search", {}, result=value)
    # Native calls encode their output, but imported tool records can hold raw strings.
    await store.write(
        "MATCH (s:AgentStep {id:$step}) UNWIND $rows AS row "
        "CREATE (s)-[:USED_TOOL]->(t:ToolCall {toolName:'search'}) SET t += row",
        {"step": step.id, "rows": [
            {"id": "1", "output": "", "status": "success"},
            {"id": "2", "output": "raw response", "status": "success"},
            {"id": "3", "output": "begin " + "x" * 500 + " end", "status": "failure"},
        ]})
    [gap] = await m.runs.tool_gaps(W)
    assert (gap.empty_answers, gap.failures, len(gap.snippets)) == (2, 1, 3)
    assert "" in gap.snippets
    [excerpt] = [s for s in gap.snippets if s.startswith("begin")]
    assert len(excerpt) < 250 and "end" not in excerpt
    [redacted] = await m.runs.tool_gaps(A)
    assert (redacted.empty_answers, redacted.failures, redacted.snippets) == (2, 1, ())
