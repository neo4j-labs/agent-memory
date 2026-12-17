"""Workbench selections, including the arms Relate hides inside CALL, for the plan gate."""
from datetime import UTC, datetime, timedelta

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory._levels import filters
from neo4j_agent_memory._scope_filter import observation_query, run_query, run_sets_query, skill_ids
from neo4j_agent_memory._verdict_read import verdict_query
from neo4j_agent_memory.namespaces import _run_read, aggregates
from neo4j_agent_memory.scope import Scope
from neo4j_agent_memory.spaces import readable


def run_targets():
    now = datetime(2026, 1, 1, tzinfo=UTC)
    for mode, fields, bound in (
        ("get", "summary", ""), ("list", "metrics", "daily"),
        *(("list", projection, date) for projection in ("summary", "ids", "metrics", "criteria", "outcome")
          for date in ("", "since")),
    ):
        name = "runs." + (bound or mode)
        if bound == "since":
            name += ".list"
        projection = "" if fields == "summary" else " " + fields
        for shape, users, agent in (
            ("user", 1, None), ("users", 2, None), ("workspace", 0, None),
            ("agent", 0, "agent"), ("agent-user", 1, "agent"), ("agent-users", 2, "agent"),
            ("unassigned", 0, ""), ("unassigned-user", 1, ""), ("unassigned-users", 2, ""),
            ("mixed", 0, "agent"), ("mixed-unassigned", 0, ""),
        ):
            mixed = shape.startswith("mixed")
            if mixed and (name != "runs.list" or fields != "summary"):
                continue
            for after in ((False, True) if mode == "list" else (False,)):
                params = {"excluded": []}
                if users == 1:
                    params["userId"] = "u7"
                elif users:
                    params["users"] = ["u7", "u8"]
                if agent is not None:
                    params["agentId"] = agent
                if mixed:
                    params["exactUsers"] = ["u7"]
                if bound:
                    params.update(since=now, prev=now - timedelta.resolution)
                if bound == "daily":
                    params["end"] = now + timedelta(days=7)
                grants = dict(exact=users == 1, wildcard=not users, agent=agent, since=bool(bound))
                if fields == "criteria":
                    page = _run_read.CriteriaPage(50, _run_read.RunCursor(now, "u7-c1") if after else None)
                    query, paging = page.request(**grants)
                    params.update(paging)
                else:
                    if mode == "list":
                        params["limit"] = 50
                    else:
                        params["conversationId"] = "u7-c1"
                    if after:
                        params.update(afterTime=now, afterId="u7-c1")
                    query = run_query(mode=mode, fields=fields, after=after, mixed=mixed, daily=bound == "daily", **grants)
                yield name, shape + projection + (" after" if after else ""), query, params
                if query.startswith("CALL () { ") and not after:
                    yield name, shape + projection + " union", query.removeprefix("CALL () { ").split(" } WITH c")[0], params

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
