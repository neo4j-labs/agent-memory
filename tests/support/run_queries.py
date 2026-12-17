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
    cursors = (None, _run_read.RunCursor(now, "u7-c1"))

    def lookup(**grants):
        return run_lookup_query(**grants), {"conversationId": "u7-c1"}

    def reports(name, fields, window=None):
        if fields == "criteria":
            requests = [(after, _run_read.CriteriaPage(50, after, since=window).request) for after in cursors]
        else:
            requests = [(after, _run_read.ReportPage(50, fields, window, after).request) for after in cursors]
        since = window.start if isinstance(window, _run_read.DailyWindow) else window
        projection = "" if fields == "summary" else " " + fields
        return _grant_plans(name, projection, requests, since=since)

    yield from _grant_plans("runs.get", "", [(None, lookup)])
    yield from reports("runs.daily", "metrics", _run_read.DailyWindow(now, now + timedelta(days=7)))
    # Keep the plan limit at 50 including the public list's lookahead.
    pages = [(after, _run_read.RunPage(49, after).request) for after in cursors]
    yield from _grant_plans("runs.list", "", pages, mixed=True)
    yield from reports("runs.since.list", "summary", now)
    for fields in ("ids", "metrics", "criteria", "outcome"):
        yield from reports("runs.list", fields)
        yield from reports("runs.since.list", fields, now)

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
        if since is not None and not grant.get("agentId"):
            # Keep the sample prev even on grants that do not seek by agent.
            params["prev"] = since - timedelta.resolution
        requires_union = "exactUsers" in grant or (since is not None and bool(grant.get("agentId")))
        for after, request in requests:
            query, paging = request(**options)
            bound = {**params, **paging}
            suffix = " after" if after is not None else ""
            yield name, shape + projection + suffix, query, bound
            if requires_union and after is None:
                body, closing, _ = query.removeprefix("CALL () { ").partition(" } WITH c")
                if not query.startswith("CALL () { ") or not closing or " UNION " not in body:
                    raise AssertionError(f"missing required union in {name} {shape}{projection}")
                yield name, shape + projection + " union", body, bound
