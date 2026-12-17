"""Workbench selections, including the arms Relate hides inside CALL, for the plan gate."""
from datetime import UTC, datetime, timedelta

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory._levels import filters
from neo4j_agent_memory._scope_filter import observation_query, run_lookup_query, run_sets_query, skill_ids
from neo4j_agent_memory._verdict_read import verdict_query
from neo4j_agent_memory.namespaces import _run_read, aggregates
from neo4j_agent_memory.scope import Scope
from neo4j_agent_memory.spaces import readable


def run_targets():
    now = datetime(2026, 1, 1, tzinfo=UTC)
    cursors = (("", None), (" after", _run_read.RunCursor(now, "u7-c1")))

    def lookup(**grants):
        return run_lookup_query(**grants), {"conversationId": "u7-c1"}

    def flat(report, *, end=None):
        # Keep the plan limit at 50 including the public list's lookahead.
        limit = 49 if report is None else 50
        return [(suffix, _run_read.RunPage(limit, after, report, end).request) for suffix, after in cursors]

    yield from _grant_plans("runs.get", "", [("", lookup)])
    yield from _grant_plans("runs.daily", " metrics", flat("metrics", end=now + timedelta(days=7)), since=now)
    yield from _grant_plans("runs.list", "", flat(None), mixed=True)
    yield from _grant_plans("runs.since.list", "", flat("summary"), since=now)
    for projection, requests in (
        (" ids", flat("ids")),
        (" metrics", flat("metrics")),
        (" criteria", [(suffix, _run_read.CriteriaPage(50, after).request) for suffix, after in cursors]),
        (" outcome", flat("outcome")),
    ):
        yield from _grant_plans("runs.list", projection, requests)
        yield from _grant_plans("runs.since.list", projection, requests, since=now)

    ids = {"ids": ["u7-c1"]}
    for name, statement in (
        ("skills", Q.WorkbenchSkills.SKILLS), ("summary", _run_read._SUMMARY_COUNTS),
        ("stats", _run_read._STATS_COUNTS), ("daily", _run_read._DAILY_COUNTS),
        ("trace", _run_read.trace_query(True)), ("success", _run_read.trace_query(False)), ("cursors", _run_read._CURSORS),
        ("failures", aggregates._FAILURES), ("actions", aggregates._ACTIONS), ("criteria", aggregates._CRITERIA),
    ):
        yield "runs.details", name, statement, ids
    for field in ("stats", "summary", "outcome", "criteria"):
        yield "runs.verdict", field, verdict_query(field), ids
    for workspace in (False, True):
        yield "run_sets.list", "workspace" if workspace else "agent", run_sets_query(workspace), {
            "agents": ["a"], "excluded": [],
        }
    yield "CONTRIBUTION_REFRESH", "as written", Q.CONTRIBUTION_REFRESH, {"runId": "u7-c1"}
    for name, scope in (("user", Scope("u7", agent_id="a")), ("agent", Scope.agent("a")),
                        ("org", Scope("")), ("workspace", Scope.workspace()), ("pending", Scope.workspace())):
        f = filters(readable(scope), {"u2"} if name == "pending" else set(), None)
        query = skill_ids(f)
        yield "skills.list", name, query, {**f.params, "limit": 20}
        if name in ("agent", "org"):
            continue  # No text grant.
        for shape, linked, since in (("linked", True, False), ("unlinked", False, False), ("since", False, True)):
            query = observation_query(f, linked=linked, since=since)
            yield "runs.observations", name + " " + shape, query, {**ids, **f.params, "agentId": "a", "since": now}


def _grant_plans(name, projection, requests, *, since=None, mixed=False):
    user = {"userId": "u7"}
    users = {"users": ["u7", "u8"]}
    shapes = [("user", user), ("users", users), ("workspace", {})]
    for label, agent in (("agent", "agent"), ("unassigned", "")):
        shapes.extend([
            (label, {"agentId": agent}),
            (label + "-user", {**user, "agentId": agent}),
            (label + "-users", {**users, "agentId": agent}),
        ])
    if mixed:
        shapes.extend([
            ("mixed", {"agentId": "agent", "exactUsers": ["u7"]}),
            ("mixed-unassigned", {"agentId": "", "exactUsers": ["u7"]}),
        ])

    for shape, grant in shapes:
        params = {"excluded": [], **grant}
        options = dict(exact="userId" in grant, wildcard="userId" not in grant and "users" not in grant,
                       agent=grant.get("agentId"))
        if "exactUsers" in grant:
            options["mixed"] = True
        if since is not None:
            options["since"] = True
            params.update(since=since, prev=since - timedelta.resolution)
        for suffix, request in requests:
            query, paging = request(**options)
            bound = {**params, **paging}
            yield name, shape + projection + suffix, query, bound
            if query.startswith("CALL () { ") and not suffix:
                yield name, shape + projection + " union", query.removeprefix("CALL () { ").split(" } WITH c")[0], bound
