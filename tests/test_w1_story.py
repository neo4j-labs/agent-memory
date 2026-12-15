"""Independent arithmetic over the seeded returns workspace."""

import json
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import timedelta
from statistics import mean

import pytest

from fixtures.workbench_story import (
    A, CATALOG, COMPLETED, CRITERIA, DRILLS, MARKERS, NOW, OPEN, RUNS, SUPPORT, TOOLS, UNASSIGNED, W, WORKED, seed,
)
from neo4j_agent_memory import Memory, Principal, Scope, ScopeError, SessionContext
from neo4j_agent_memory.attribution import attributed
from neo4j_agent_memory.spaces import grants_user_agent
from support.recording import dump


def calls(runs):
    return [c for run in runs for step in run.steps for c in step]


def totals(runs):
    completed = [r for r in runs if r.success is not None]
    succeeded = sum(r.success for r in completed)
    tools = calls(runs)
    scores = [r.score for r in runs if r.judge and not r.human]
    return dict(
        runs=len(runs), completed=len(completed), succeeded=succeeded, failed=len(completed) - succeeded,
        success_rate=succeeded / len(completed) if completed else None,
        average_steps=mean(len(r.steps) for r in runs) if runs else 0,
        average_tool_calls=len(tools) / len(runs) if runs else 0,
        tool_failure_rate=mean(t.status != "success" for t in tools) if tools else None,
        judged=sum(bool(r.judge or r.human) for r in runs), average_score=mean(scores) if scores else None,
    )


def check_fields(actual, expected):
    for name, value in expected.items():
        assert getattr(actual, name) == (pytest.approx(value) if isinstance(value, float) else value), name


def check_stats(stats, runs):
    opened = [r for r in runs if r.success is None]
    extraction = dict(done=len(runs) - len(opened), pending=len(opened), partial=0, error=0, processing=0)
    check_fields(stats, dict(**totals(runs), in_progress=len(opened), open_run=bool(opened), extraction_counts=extraction,
                             last_started_at=max((r.start for r in runs), default=None)))


def check_daily(points, runs):
    assert len(points) == 14
    for ago, point in enumerate(reversed(points)):
        day = [r for r in runs if r.days_ago == ago]
        numbers = totals(day)
        trailing = [r.success for r in runs if ago <= r.days_ago < ago + 3 and r.success is not None]
        check_fields(point, dict(day=NOW.date() - timedelta(days=ago), runs=len(day),
                                 succeeded=numbers["succeeded"], failed=numbers["failed"],
                                 average_steps=numbers["average_steps"], tool_failure_rate=numbers["tool_failure_rate"],
                                 tokens=sum(sum(r.tokens) for r in day), success_rate=mean(trailing) if trailing else None))


def check_tools(usage, gaps, runs):
    groups = defaultdict(list)
    for run in runs:
        for call in calls([run]):
            groups[call.name].append((run.id, call))
    assert {t.name for t in usage} == set(groups)
    expected = {}
    for tool in usage:
        entries = groups[tool.name]
        failed = sum(call.status != "success" for _, call in entries)
        check_fields(tool, dict(calls=len(entries), failures=failed, failure_share=failed / len(entries),
                                average_duration_ms=mean(c.duration for _, c in entries), expected=tool.name in TOOLS))
        problems = []
        timeout = empty = 0
        for cid, call in entries:
            if call.status == "timeout":
                timeout += 1
            elif call.status == "success":
                data = json.loads(call.output)
                if data.get("found") is not False and "error" not in data:
                    continue
                empty += 1
            problems.append(cid)
        if problems:
            expected[tool.name] = dict(successes=len(entries) - failed, failures=failed - timeout,
                                       timeouts=timeout, empty_answers=empty, run_ids=tuple(sorted(set(problems))),
                                       diagnosis="unreliable" if failed > empty else "missing_or_unspecific", snippets=())
    assert {g.name for g in gaps} == set(expected)
    for gap in gaps:
        check_fields(gap, expected[gap.name])


def comparison(runs):
    distribution = Counter(r.human or r.judge or "none" for r in runs)
    return dict(**totals(runs), average_tokens=mean(sum(r.tokens) for r in runs), average_duration_ms=30_000,
                held_elsewhere=0, erased=0,
                verdicts={name: distribution[name] for name in ("success", "partial", "failure", "cannot_tell", "none")})


async def test_story(store, config):
    m = await seed(store, config)
    for agent in (SUPPORT, CATALOG, ""):
        scope = Scope.agent(agent)
        runs = [r for r in RUNS if r.agent == agent]
        check_stats(await m.runs.stats(scope), runs)
        check_daily(await m.runs.daily(scope, 14, "UTC"), runs)

    runs = [*COMPLETED, OPEN]
    check_tools(await m.runs.tool_usage(A), await m.runs.tool_gaps(A), runs)
    criteria = defaultdict(set)
    for case in runs:
        if case.judge and not case.human:
            for index in case.unmet:
                criteria[CRITERIA[index - 1]].add(case.id)
    assert {c.criterion: (c.runs, set(c.run_ids)) for c in await m.runs.unmet_criteria(A)} == {
        name: (len(ids), ids) for name, ids in criteria.items()}
    markers = [(marker.kind, marker.label, marker.at) for marker in await m.runs.markers(A)]
    assert markers == [("criteria_changed", "Criteria changed", NOW - timedelta(days=14)),
                       *((kind, name, NOW - timedelta(days=age)) for kind, name, age in MARKERS)]
    worked = await m.runs.get(W, conversation_id=WORKED.id)
    assert (worked.message_count, worked.step_count, worked.tool_call_count) == (len(WORKED.tokens),
        len(WORKED.steps), len(calls([WORKED])))
    assert worked.verdict_score == WORKED.score and worked.effective_verdict == WORKED.judge
    assert all(c.met for c in (await m.verdicts.effective(W, conversation_id=WORKED.id)).criteria)
    assert (await m.runs.get(W, conversation_id=OPEN.id)).extraction_state["extract"] == "pending"

    sets = {s.name: s for s in await m.run_sets.list(A)}
    assert sets["held out"].held_out and set(sets["held out"].conversation_ids) == {r.id for r in COMPLETED[4::5]}
    compared = await m.run_sets.compare(A, sets["before"].id, sets["after"].id)
    before = comparison([r for r in COMPLETED if r.days_ago > 4])
    after = comparison([r for r in COMPLETED if r.days_ago <= 4])
    check_fields(compared.left, before)
    check_fields(compared.right, after)
    delta = {name: value - before[name] for name, value in after.items() if name != "verdicts"}
    delta["verdicts"] = {k: v - before["verdicts"][k] for k, v in after["verdicts"].items()}
    check_fields(compared.delta, delta)
    assert set(asdict(compared.delta)) == set(delta)

    pending, rejected = await m.review.pending(W), await m.review.history(W)
    assert sorted(i.similarity for i in pending) == [.79, .83, .88, .91]
    assert [(i.status, i.similarity) for i in rejected] == [("rejected", .42)]
    assert await m.review.counts(W) == dict(pending=len(pending), rejected=len(rejected), auto_merged=0, confirmed=0)
    expected = {name.replace("_", "-"): ("stale" if any(
        c.name == name and c.status == "timeout" for c in calls(runs)) else "fresh") for name in DRILLS}
    assert {s.name: (await m.skills.check_drift(W, s.id)).drift_status for s in await m.skills.list(W)} == expected

    await _reassign_and_retire(m)


async def _reassign_and_retire(m):
    catalog = Scope.agent(CATALOG)
    empty = Scope.agent("")
    unassigned = [r.id for r in UNASSIGNED]
    assert await m.runs.assign(W, unassigned, CATALOG) == len(unassigned)
    assert not (await m.runs.list(empty)).items
    assert {r.id for r in (await m.runs.list(catalog)).items} == set(unassigned)

    # Move one of two sources of a skill, and one judged run with a single-source fact.
    skill = next(s for s in await m.skills.list(W) if s.name == "get-order")
    await m.skills.publish(W, skill.id, audience="agent")
    old = Scope("cust-07", "case-07", agent_id=SUPPORT)
    new = Scope("cust-07", "case-07", agent_id=CATALOG)
    other = Scope("cust-02", "case-02", agent_id=SUPPORT)
    moved = await m.long_term.add_fact(old, "Desk", "uses", "tokMovablePolicy", level="agent")
    kept = await m.long_term.add_fact(other, "Desk", "uses", "tokPrivatePolicy", level="agent")
    verdict = await m.verdicts.effective(old)
    assert verdict.criteria_revision_id and any(not c.met for c in verdict.criteria)
    sets = {s.name: s for s in await m.run_sets.list(A)}
    assert await m.runs.assign(W, ["case-01", old.conversation_id], CATALOG) == 2
    assert await m.verdicts.effective(new) == verdict
    assert not await m.runs.unmet_criteria(catalog)
    assert (await m.runs.get(new)).agent_id == CATALOG
    assert all(r.task is None and r.outcome is None for r in (await m.runs.list(catalog)).items)
    assert {r.id for r in (await m.runs.list(W, agent_id=CATALOG)).items} == {*unassigned, "case-01", "case-07"}
    assert {r.id for r in (await m.runs.list(new)).items} == {"case-07"}
    refs = {item["id"]: item for item in await attributed(m, catalog, CATALOG)}
    assert refs[skill.id]["heldElsewhere"] and "text" not in refs[skill.id]
    assert (await m.skills.get(W, skill.id)).agent_id == SUPPORT
    assert all(s.id != skill.id for s in await m.skills.list(catalog))
    assert not (await m.recall_procedures("get order", new)).text
    assert (await m.run_sets.get(A, sets["before"].id)).conversation_ids == sets["before"].conversation_ids
    comparison = await m.run_sets.compare(W, sets["before"].id, sets["after"].id)
    assert comparison.left.held_elsewhere == 2 and not comparison.right.held_elsewhere

    async def facts(scope):
        result = await m.search("tokMovablePolicy tokPrivatePolicy", scope, kinds=("fact",))
        return {h.id for h in result.hits}

    assert await facts(new) == {moved.id}
    assert await facts(old) == set()
    assert await facts(catalog) == set()
    assert await facts(W) == {moved.id, kept.id}
    owner = Memory(m.store, config=m.config)
    await owner.setup()
    assert (await owner.agents.delete(W, SUPPORT)).status == "deleted"
    former = {r["id"] for r in await m.store.read(
        "MATCH (c:Conversation {formerAgentId:$agent}) WHERE c.agentId IS NULL RETURN c.id AS id", {"agent": SUPPORT})}
    assert former == {r.id for r in (*COMPLETED, OPEN)} - {"case-01", "case-07"}
    assert {r.id for r in (await m.runs.list(empty)).items} == former
    assert not (await m.runs.list(A)).items
    assert (await m.runs.get(other)).agent_id == ""
    assert await facts(W) == {kept.id, moved.id}
    for scope in (other, Scope("cust-02"), Scope("cust-02", agent_id=CATALOG), empty, catalog):
        assert kept.id not in await facts(scope)
    before = await dump(m.store)
    with pytest.raises(ScopeError):
        await m.session(SessionContext("case-02", "cust-02", SUPPORT, m.origin, Principal(SUPPORT, "agent"),
                                       grants_user_agent("cust-02", SUPPORT))).runs.get()
    with pytest.raises(ScopeError):
        await m.runs.start(other, task="retry")
    assert before == await dump(m.store)
