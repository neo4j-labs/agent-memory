"""Read-time workbench metrics and the text boundary on both stores."""

import json
from datetime import UTC, datetime, timedelta, timezone
from unittest.mock import AsyncMock

import pytest

from neo4j_agent_memory import Memory, Principal, Scope, ScopeError, SessionContext, ToolGap, VisibilityError
from neo4j_agent_memory._batching import BATCH_SIZE
from neo4j_agent_memory.spaces import grants_agent_wide, grants_user, grants_user_agent, grants_workspace
from support.run_pages import RunPageMeter, seed_runs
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
    monkeypatch.setattr(aggregates, "_CONTENT_PAGE_SIZE", page_size)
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


async def test_observations(memory, monkeypatch):
    from neo4j_agent_memory.namespaces import aggregates

    monkeypatch.setattr(aggregates, "_PAGE_SIZE", 1)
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


@pytest.mark.parametrize("tz", ["Asia/Tokyo", "America/Los_Angeles"])
async def test_daily_calendar_boundaries_and_rolling_window(store, config, tz, monkeypatch):
    from zoneinfo import ZoneInfo

    from neo4j_agent_memory.namespaces import aggregates

    monkeypatch.setattr(aggregates, "_PAGE_SIZE", 1)

    now = datetime(2026, 11, 2, 12, tzinfo=UTC)
    zone = ZoneInfo(tz)
    m = Memory(RunPageMeter(store), config=config.with_values({"agents.enabled": True}), clock=lambda: now)
    await m.setup()
    # The west coast switches back to standard time during this window.
    first = datetime(2026, 10, 31, tzinfo=zone)
    middle = datetime(2026, 11, 1, tzinfo=zone)
    end = datetime(2026, 11, 3, tzinfo=zone)
    west = ZoneInfo("America/Los_Angeles")

    def fixed(t):
        # Store offsets, not ZoneInfo objects, in the Bolt fixture.
        return t.replace(tzinfo=timezone(t.utcoffset())) if t is not None else None

    await store.write("UNWIND $rows AS row CREATE (c:Conversation) SET c += row", {
        "rows": [
            dict(id=cid, space="user:u", userId="u", agentId="a", createdAt=fixed(created), startedAt=fixed(start),
                 completedAt=now, success=success)
            for cid, created, start, success in (
                ("before", now, first - timedelta.resolution, False),
                ("trailing", now, first.astimezone(west), True),
                ("created", middle, None, False),
                ("last", now, end - timedelta.resolution, True),
                ("future", now, end.astimezone(west), False),
            )
        ]
    })
    expected, _ = await m.store.measure(m.runs.daily(A, 2, tz, 2))
    # Neither out-of-window run should reach enrichment, even at the exact end instant.
    assert m.store.pages == [1, 1, 1]
    assert [(p.runs, p.success_rate) for p in expected] == [(1, .5), (1, .5)]
    assert await session(m, grants_agent_wide("a")).runs.daily(2, tz, 2) == expected
    assert await m.runs.daily(S, 2, tz, 2) == expected
    assert await session(m, grants_user_agent("u", "a")).runs.daily(2, tz, 2) == expected
    assert (await m.runs.stats(A, since=first)).runs == 4
    assert (await m.runs.stats(A, since=middle)).runs == 3
    assert (await m.runs.stats(A, since=middle + timedelta.resolution)).runs == 2


@pytest.mark.parametrize("method,args,project,expected,text_only", [
    ("stats", (), lambda stats: (stats.runs, stats.judged), (2, 0), False),
    ("tool_usage", (), list, [], False),
    ("tool_gaps", (), list, [], False),
    ("unmet_criteria", (), list, [], False),
    ("step_vocabulary", (), list, [], True),
    ("similar", ("calendar",), lambda runs: [r.id for r in runs], ["three", "two"], True),
    ("observations", (), lambda rows: [o.id for o in rows], ["now"], True),
])
async def test_since_all_reports_and_grants(memory, monkeypatch, method, args, project, expected, text_only):
    from neo4j_agent_memory.namespaces import aggregates

    monkeypatch.setattr(aggregates, "_PAGE_SIZE", 1)
    monkeypatch.setattr(aggregates, "_CONTENT_PAGE_SIZE", 1)
    m = memory
    first = T - timedelta(days=3)
    await m.store.write("UNWIND $rows AS row CREATE (o:Observation) SET o += row", {
        "rows": [dict(id=i, agentId="a", space="agent:a", content="text", createdAt=when, conversationId=run)
                 for i, when, run in (("linked", T, "one"), ("older", first, None), ("now", T, None))]
    })
    call = getattr(m.runs, method)
    original = await call(W, *args, agent_id="a")
    assert original == await call(W, *args, agent_id="a", since=None)
    assert original == await call(W, *args, agent_id="a", since=first)
    later = await call(W, *args, agent_id="a", since=first + timedelta.resolution)
    assert later == await getattr(session(m, grants_workspace()).runs, method)(
        *args, agent_id="a", since=first + timedelta.resolution)
    assert project(later) == expected
    with pytest.raises(ValueError, match="timezone-aware"):
        await call(W, *args, agent_id="a", since=T.replace(tzinfo=None))
    with pytest.raises(VisibilityError):
        await getattr(session(m, grants_user("u")).runs, method)(*args, agent_id="a", since=T)
    if text_only:
        with pytest.raises(VisibilityError):
            await getattr(session(m, grants_agent_wide("a")).runs, method)(*args, agent_id="a", since=T)
        with pytest.raises(VisibilityError):
            await call(A, *args, agent_id="a", since=T)


async def test_since_overlapping_grants(memory, monkeypatch):
    from neo4j_agent_memory.namespaces import aggregates

    monkeypatch.setattr(aggregates, "_PAGE_SIZE", 1)
    monkeypatch.setattr(aggregates, "_CONTENT_PAGE_SIZE", 1)
    m = memory
    first = T - timedelta(days=3)
    exact = session(m, grants_user_agent("u", "a"))
    wide = session(m, grants_agent_wide("a"))
    mixed = session(m, (*grants_agent_wide("a"), *grants_user_agent("u", "a")))
    assert await exact.runs.stats(since=first) == await m.runs.stats(S, since=first)
    assert await mixed.runs.stats(since=first) == await wide.runs.stats(since=first) == await m.runs.stats(A)
    assert (await mixed.runs.tool_gaps(since=first))[0].snippets
    assert not (await wide.runs.tool_gaps(since=first))[0].snippets


async def test_unassigned_overlap_paging_and_exclusions(store, config, monkeypatch):
    from neo4j_agent_memory import Grant

    m = Memory(store, config=config.with_values({"agents.enabled": True}), clock=lambda: T)
    await m.setup()
    await store.write("UNWIND $rows AS row CREATE (c:Conversation) SET c += row", {
        "rows": [dict(id=cid, task=cid, space=space, userId=user, agentId=agent, createdAt=T)
                 for cid, space, user, agent in (
                     ("absent", "user:u", "u", None), ("empty", "user:v", "v", ""),
                     ("outside", "user:u", "u", "b"), ("private", "user:v", "v", "b"),
                     ("blocked", "user:x", "x", ""), ("hidden", "other", "u", None),
                 )]
    })

    async def excluded():
        return {"x"}

    monkeypatch.setattr(m._forget, "excluded_users", excluded)
    # The session has both an Unassigned-wide grant and access to u's own text.
    mixed = m.session(SessionContext("chat", "u", "", m.origin, Principal("owner", "human"),
                                     (Grant("agent:", "read"), Grant("user:*", "read", "numbers"),
                                      Grant("user:u", "read"), Grant("user:x", "read"))))
    seen = []
    after = None
    while True:
        page = await mixed.runs.list(limit=1, after=after)
        seen.extend((r.id, r.task) for r in page.items)
        after = page.next
        if not after:
            break
    assert seen == [("absent", "absent"), ("empty", None), ("outside", "outside")]
    assert [r.id for r in (await mixed.runs.list(agent_id="")).items] == ["absent", "empty"]
    assert await mixed.runs.stats(since=T) == await m.runs.stats(Scope.agent(""), since=T)
    assert (await mixed.runs.daily(1, "UTC"))[0].runs == 2


async def test_step_vocabulary_counts_and_orders_across_pages(memory, monkeypatch):
    from neo4j_agent_memory.namespaces import aggregates

    monkeypatch.setattr(aggregates, "_PAGE_SIZE", 1)
    await memory.store.write(
        "MATCH (c:Conversation {agentId:'a'}) "
        "CREATE (c)-[:HAS_TRACE]->(rt:ReasoningTrace {space:c.space}) "
        "WITH c, rt UNWIND ['z', c.id, 'a'] AS action "
        "CREATE (rt)-[:HAS_STEP]->(:AgentStep {space:c.space, actionTaken:action})", {})
    assert await memory.runs.step_vocabulary(W, 2) == [("a", 3), ("z", 3)]
    assert await session(memory, grants_user_agent("u", "a")).runs.step_vocabulary(2) == [("a", 1), ("one", 1)]


@pytest.fixture
async def report_memory(store, config):
    m = Memory(RunPageMeter(store), config=config.with_values({"agents.enabled": True}), clock=lambda: T)
    await m.setup()
    await seed_runs(store, "a", "recent", 4, T)
    await seed_runs(store, "a", "older", 2, T - timedelta(days=30))
    return m


async def test_unmet_criteria_pages_preserve_effective_verdicts(report_memory, monkeypatch):
    from neo4j_agent_memory import UnmetCriterion, queries as Q
    from neo4j_agent_memory.namespaces import aggregates

    m = report_memory
    monkeypatch.setattr(aggregates, "_PAGE_SIZE", 3)
    await m.agents.create(W, "a", name="One", criteria=["check"])
    revision = (await m.agents.criteria(W, "a")).id
    # All verdict timestamps tie. Higher ids win within the same source,
    # except that a judge's cannot_tell never overrides a conclusive result.
    await m.store.write(
        "UNWIND $rows AS row MATCH (c:Conversation {id:row.run}) "
        "CREATE (c)-[:HAS_VERDICT]->(v:Verdict) SET v += row.props",
        {"rows": [dict(run=run, props=dict(id=str(i), createdAt=T, source=source, value=value,
                                           criteriaRevisionId=revision if source == "judge" else None,
                                           criteria=json.dumps([dict(criterion="check", met=met)] * 2)))
                  for i, (run, source, value, met) in enumerate([
                      ("recent1", "judge", "success", True), ("recent1", "judge", "failure", False),
                      ("recent1", "judge", "cannot_tell", True), ("recent2", "human", "cannot_tell", True),
                      ("recent2", "judge", "failure", False), ("recent4", "judge", "failure", False),
                      ("older1", "judge", "failure", False),
                  ])]})
    result, rows = await m.store.measure(m.runs.unmet_criteria(A))
    assert result == [UnmetCriterion("check", 3, ("older1", "recent1", "recent4"))]
    assert m.store.pages == [3, 3]
    assert m.store.projections == {frozenset({"id", "agentId"})}
    # Two pages and the end cursor, two revision lookups and four verdicts.
    assert rows == 3 + 2 + 4
    assert m.store.statements == 10
    wide = session(m, grants_agent_wide("a"))
    assert await wide.runs.unmet_criteria(since=T) == await m.runs.unmet_criteria(A, since=T) == [
        UnmetCriterion("check", 2, ("recent1", "recent4"))]
    await m.store.write(Q.FORGET_JOB_START, {"jobId": "forget:u"})
    assert await wide.runs.unmet_criteria() == await m.runs.unmet_criteria(A) == []


@pytest.mark.parametrize("request_params,result", [
    ({"cursor": {}}, []),
    ({"cursor": {}}, [{"id": "a", "startedAt": T}]),
    ({"cursor": {}}, [{"runs": []}]),
    ({"cursor": {}}, [{"runs": None, "startedAt": None}]),
    ({"cursor": {}}, [{"runs": [], "startedAt": None}] * 2),
    ({}, [{"runs": [], "startedAt": None}]),
])
async def test_page_meter_requires_the_requested_envelope(request_params, result):
    store = RunPageMeter(AsyncMock())
    store.inner.read.return_value = result
    with pytest.raises(AssertionError):
        await store.read("MATCH (c:Conversation)", {"limit": 2, "excluded": [], **request_params})


@pytest.mark.parametrize("timestamp,identifier,error", [
    (None, "one", "startedAt"), ("", "one", "startedAt"), (T.isoformat(), "one", "startedAt"),
    (T.replace(tzinfo=None), "one", "startedAt"), (T, "", "id must not be empty"),
])
async def test_criteria_rejects_invalid_page_boundary(timestamp, identifier, error):
    from neo4j_agent_memory.namespaces._run_read import CriteriaPage, select_runs

    memory = AsyncMock()
    memory._forget.excluded_users.return_value = set()
    memory._read.return_value = [{"runs": [{"id": identifier, "agentId": "a"}], "startedAt": timestamp}]
    with pytest.raises(ValueError, match=error):
        await select_runs(memory, A, CriteriaPage(1))


async def test_criteria_page_uses_one_query_and_the_last_packed_boundary():
    from neo4j_agent_memory.namespaces._run_read import CriteriaPage, RunCursor, select_runs

    memory = AsyncMock()
    memory._forget.excluded_users.return_value = set()
    runs = [{"id": name, "agentId": "a"} for name in ("x", "y", "a")]
    memory._read.side_effect = [
        [{"runs": runs[:2], "startedAt": T}],
        [{"runs": runs[2:], "startedAt": T - timedelta(days=1)}],
    ]
    first = await select_runs(memory, A, CriteriaPage(2))
    assert first.rows == runs[:2] and first.next_cursor == RunCursor(T, "y")
    last = await select_runs(memory, A, CriteriaPage(2, first.next_cursor))
    assert last.rows == runs[2:] and last.next_cursor is None

    initial, following = memory._read.await_args_list
    query, params = initial.args
    assert "$cursor.time" in query and " AS runs" in query and "$afterTime" not in query
    assert params == {"agentId": "a", "excluded": [], "limit": 2, "cursor": {}}
    assert following.args == (query, {**params, "cursor": {"time": T, "id": "y"}})


async def test_mixed_grants_and_report_windows_are_disjoint():
    from neo4j_agent_memory.namespaces._run_read import DailyWindow, ReportPage, RunPage, select_runs

    grants = dict(exact=False, wildcard=True, agent="a")
    listing = RunPage(1)
    query, params = listing.request(**grants, mixed=True)
    assert "$exactUsers" in query and "$since" not in query and "$end" not in query
    assert params == {"limit": 2}
    with pytest.raises(TypeError, match="unexpected keyword argument 'since'"):
        listing.request(**grants, mixed=True, since=T)
    with pytest.raises(TypeError, match="unexpected keyword argument 'since'"):
        await select_runs(AsyncMock(), A, listing, since=T)

    end = T + timedelta(days=1)
    daily = ReportPage(1, "metrics", DailyWindow(T, end))
    query, params = daily.request(**grants)
    assert "$exactUsers" not in query and "$since" in query and "$end" in query
    assert params == {"since": T, "prev": T - timedelta.resolution, "end": end, "limit": 1}
    with pytest.raises(TypeError, match="unexpected keyword argument 'mixed'"):
        daily.request(**grants, mixed=True)
    with pytest.raises(TypeError, match="unexpected keyword argument 'end'"):
        ReportPage(1, "metrics", end=end)
    for incomplete in (DailyWindow(None, end), DailyWindow(T, None)):
        with pytest.raises(ValueError, match="timezone-aware datetime"):
            ReportPage(1, "metrics", incomplete).request(**grants)


async def test_incompatible_criteria_page_shapes_are_rejected():
    from neo4j_agent_memory.namespaces._run_read import CriteriaPage, ReportPage, select_runs

    memory = AsyncMock()
    memory._forget.excluded_users.return_value = set()
    with pytest.raises(ValueError, match="flat run projection"):
        await select_runs(memory, A, ReportPage(1, "criteria"))
    with pytest.raises(TypeError, match="unexpected keyword argument 'end'"):
        await select_runs(memory, A, CriteriaPage(1, since=T), end=T + timedelta(days=1))
    with pytest.raises(TypeError, match="unexpected keyword argument 'end'"):
        CriteriaPage(1, end=T + timedelta(days=1))
    memory._read.assert_not_awaited()

    memory._read.return_value = [{"id": "x", "startedAt": T}]
    with pytest.raises(ValueError, match="packed criteria page"):
        await select_runs(memory, A, CriteriaPage(1))


async def test_run_selection_seeks_only_the_requested_agent(report_memory):
    from neo4j_agent_memory._scope_filter import run_page_query
    from support.scale_metrics import profile

    m = report_memory
    meter = m.store

    async def reports():
        return [await meter.measure(method(A)) for method in (m.runs.stats, m.runs.tool_usage, m.runs.tool_gaps)] + [
            await meter.measure(m.runs.daily(A, 7, "UTC"))]

    before = await reports()
    await seed_runs(meter.inner, "b", "other", 2000, T)
    assert await reports() == before
    query = run_page_query(fields="metrics", exact=False, wildcard=True, agent="a")
    rows, plan = await profile(meter.inner, query, {"agentId": "a", "excluded": [], "limit": BATCH_SIZE})
    assert len(rows) == 6
    while plan.get("children"):
        [plan] = plan["children"]
    assert (plan.get("operator") or plan["operatorType"].split("@")[0]) == "NodeIndexSeek"
    assert "agentId" in (plan.get("details") or plan["args"]["Details"])
    assert plan.get("actual", plan)["rows"] == 6


async def test_run_reports_release_completed_pages(report_memory):
    m = report_memory
    meter = m.store
    before = await meter.measure(m.runs.daily(A, 7, "UTC"))
    await seed_runs(meter.inner, "a", "past", 2000, T - timedelta(days=40))
    assert await meter.measure(m.runs.daily(A, 7, "UTC")) == before

    stats, _ = await meter.measure(m.runs.stats(A))
    assert stats.runs == 2006
    assert meter.pages == [BATCH_SIZE, BATCH_SIZE, 6]
    assert meter.list_lengths["ids"] == [n for n in meter.pages for _ in range(4)]
    days, _ = await meter.measure(m.runs.daily(A, 41, "UTC"))
    assert days[0].runs == 2000
    assert meter.pages == [BATCH_SIZE, BATCH_SIZE, 6]
    assert meter.list_lengths["ids"] == [n for n in meter.pages for _ in range(3)]
    # Similar deliberately retains the best summaries across pages.
    best, _ = await meter.measure(m.runs.similar(W, "test", agent_id="a"), check_release=False)
    assert len(best) == 5


async def test_run_reports_project_only_needed_fields(report_memory, monkeypatch):
    from neo4j_agent_memory.namespaces import aggregates

    m = report_memory
    meter = m.store
    await seed_runs(meter.inner, "a", "past", 2000, T - timedelta(days=40))

    async def no_summaries(*args):
        pytest.fail("this aggregate should not fetch full summaries")

    monkeypatch.setattr(aggregates, "summaries", no_summaries)
    recent, rows = await meter.measure(m.runs.stats(A, since=T))
    assert recent.runs == 4 and rows == 8
    days, rows = await meter.measure(m.runs.daily(A, 7, "UTC"))
    assert days[-1].runs == 4 and rows == 8
    for method in ("unmet_criteria", "step_vocabulary", "observations", "tool_usage", "tool_gaps"):
        result, _ = await meter.measure(getattr(m.runs, method)(W, agent_id="a"))
        assert result == []
        assert sum(meter.pages) == 2006
    for method in (m.runs.tool_usage, m.runs.tool_gaps):
        assert await meter.measure(method(A, since=T)) == ([], 4)


@pytest.mark.parametrize("count", [1, 1000])
async def test_verdict_projection_on_one_run(store, config, count):
    from support.verdict_projection import NOW, seeded

    m, ids = await seeded(store, config, count=count)
    with m.store.projection(ids):
        [summary] = (await m.runs.list(W, limit=1)).items
    assert (summary.verdict_count, summary.effective_verdict, summary.verdict_score) == (count, "success", .8)
    with m.store.projection(ids):
        assert (await m.runs.stats(A, since=NOW)).judged == 1
    with m.store.projection([]):
        assert not (await m.runs.stats(A, since=NOW + timedelta.resolution)).runs
    records = await m.verdicts.list(W, conversation_id=ids[0])
    assert [v.id for v in records] == [f"{ids[0]}-{i:04d}" for i in reversed(range(count))]
    assert all(v.rationale == "private" for v in records)


async def test_verdict_projection_grants_and_history(store, config):
    from neo4j_agent_memory import queries as Q
    from neo4j_agent_memory._verdict_read import choose
    from support.verdict_projection import mixed_histories

    m, records = await mixed_histories(store, config)
    visible = [cid for cid, entries in records.items() if entries]
    await m.runs.start(Scope("other", "denied", agent_id="b"))
    await m.verdicts.record(W, conversation_id="denied", value="failure")
    await m.runs.start(Scope("erasing", "hidden", agent_id="a"))
    await m.verdicts.record(W, conversation_id="hidden", value="success")
    await store.write(Q.FORGET_JOB_START, {"jobId": "forget:erasing"})
    mixed = session(m, (*grants_agent_wide("a"), *grants_user_agent("u", "a")))
    with m.store.projection(records, returned=visible):
        page = await m.runs.list(Scope("u"))
    with m.store.projection(records, returned=visible):
        assert await mixed.runs.list() == page
    assert len(page.items) == len(records)
    for run in page.items:
        entries = records[run.id]
        expected = choose(entries)
        assert run.verdict_count == len(entries)
        assert run.effective_verdict == (expected.value if expected else None)
        assert run.verdict_score == (expected.score if expected else None)
    with m.store.projection([]), pytest.raises(VisibilityError):
        await mixed.runs.list(agent_id="b")


async def test_verdict_projection_stops_at_page_boundary(store, config):
    from support.verdict_projection import NOW, seeded

    m, ids = await seeded(store, config, runs=1001)
    mixed = session(m, (*grants_agent_wide("a"), *grants_user_agent("u", "a")))
    with m.store.projection(ids[:1000]):
        page = await mixed.runs.list(limit=1000)
    assert page.next
    with m.store.projection(ids[1000:]):
        last = await mixed.runs.list(limit=1000, after=page.next)
    assert [s.id for s in (*page.items, *last.items)] == ids
    with m.store.projection(ids):
        stats = await mixed.runs.stats(since=NOW)
        assert (stats.judged, stats.average_score) == (1001, .8)
