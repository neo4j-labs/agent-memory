"""Read-time workbench statistics. Every content query starts from grant-filtered run ids."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, Iterable
from zoneinfo import ZoneInfo

from neo4j_agent_memory import keys
from neo4j_agent_memory.checks import check_count
from neo4j_agent_memory.context import excerpt
from neo4j_agent_memory.errors import VisibilityError
from neo4j_agent_memory.models import AgentStats, DayPoint, Marker, RunObservation, RunSummary, ToolGap, ToolUsage, UnmetCriterion
from neo4j_agent_memory.namespaces._args import _aware, _text_arg
from neo4j_agent_memory.namespaces.agents import workspace
from neo4j_agent_memory.queries import Workbench
from neo4j_agent_memory.scope import Scope
from neo4j_agent_memory.spaces import readable

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory


def target(scope: Scope, agent_id: str | None, *, required: bool = False) -> str | None:
    """Check an explicit target, or infer one when only a single agent is readable."""
    agents = {s.space[6:] for s in readable(scope) if s.space.startswith("agent:")}
    if not agents:
        raise VisibilityError("read permission required on agent space")
    if agent_id is None and "*" not in agents:
        agent_id = scope.agent_id if scope.agent_id is not None else next(iter(agents)) if len(agents) == 1 else None
    if agent_id is not None and not isinstance(agent_id, str):
        raise TypeError("agent_id must be a string")
    if agent_id == "*" or ("*" not in agents and agent_id not in agents):
        raise VisibilityError("read permission required on agent space")
    if required and agent_id is None:
        raise ValueError("agent_id is required")
    return agent_id


def mean(values: Iterable[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return sum(present) / len(present) if present else None


def measure(runs: list[RunSummary], failed_calls: Counter) -> AgentStats:
    """Also used for each side of a frozen comparison."""
    completed = [r for r in runs if r.completed_at]
    succeeded = sum(r.success is True for r in completed)
    failed = sum(r.success is False for r in completed)
    calls = sum(r.tool_call_count for r in runs)
    counts = dict.fromkeys(("error", "partial", "processing", "pending", "done"), 0)
    for run in runs:
        state = next((s for s in counts if s in run.extraction_state.values()), "done")
        counts[state] += 1
    return AgentStats(
        len(runs), len(runs) - len(completed), len(completed), succeeded, failed,
        succeeded / (succeeded + failed) if succeeded + failed else None,
        mean(r.step_count for r in runs) or 0.0, calls / len(runs) if runs else 0.0,
        sum(failed_calls[r.id] for r in runs) / calls if calls else None,
        sum(bool(r.verdict_count) for r in runs), mean(r.verdict_score for r in runs), counts,
        len(runs) != len(completed), max((r.started_at for r in runs), default=None),
    )


_STEPS = ("UNWIND $ids AS id MATCH (c:Conversation {id: id})-[:HAS_TRACE]->(rt:ReasoningTrace)"
          "-[:HAS_STEP]->(step:AgentStep)")
_VISIBLE_STEPS = " WHERE rt.space = c.space AND step.space = c.space "
# An imported tool payload can inherit its step's space. An explicit space always wins.
_CALLS = _STEPS + "-[:USED_TOOL]->(t:ToolCall)" + _VISIBLE_STEPS + "AND coalesce(t.space, step.space) = c.space "


async def failures(memory: Memory, runs: list[RunSummary]) -> Counter:
    if not runs:
        return Counter()
    rows = await memory._read(
        _CALLS + "AND coalesce(t.status, '') <> 'success' RETURN c.id AS id, count(t) AS failures",
        {"ids": [r.id for r in runs]},
    )
    return Counter({row["id"]: row["failures"] for row in rows})


def _empty(output: str | None, keys: tuple[str, ...]) -> bool:
    if output is None:
        return False
    try:
        result = json.loads(output)
    except ValueError:
        return not output
    if isinstance(result, dict):
        return not result or any(result.get(k) is False if k == "found" else k in result for k in keys)
    return result == ""


class RunAggregates:
    """Methods of the runs namespace sharing the same selection and denominators."""

    _m: Memory

    async def _runs(self, scope: Scope, agent_id: str | None, *, text: bool = False) -> list[RunSummary]:
        from neo4j_agent_memory.namespaces.runs import _select, _summaries

        agent = target(scope, agent_id)
        rows = await _select(self._m, scope, agent_id=agent, aggregate=True, text_only=text)
        return await _summaries(self._m, scope, rows)

    async def stats(self, scope: Scope, *, agent_id: str | None = None) -> AgentStats:
        """Count all runs. Success rate covers completed runs with a known outcome."""
        runs = await self._runs(scope, agent_id)
        return measure(runs, await failures(self._m, runs))

    async def daily(self, scope: Scope, days: int, tz: str, window: int | None = None,
                    *, agent_id: str | None = None) -> list[DayPoint]:
        """Calendar days, oldest first. The trailing rate includes days before the displayed range."""
        check_count(days, "days")
        if window is None:
            window = self._m.config.runs.daily_window
        check_count(window, "window")
        zone = ZoneInfo(tz)
        today = self._m._now().astimezone(zone).date()
        runs = await self._runs(scope, agent_id)
        failed = await failures(self._m, runs)
        groups = defaultdict(list)
        for run in runs:
            groups[run.started_at.astimezone(zone).date()].append(run)
        points = []
        successes = known = 0
        values = {}
        for ago in reversed(range(days + window - 1)):
            day = today - timedelta(days=ago)
            stats = measure(groups[day], failed)
            values[ago] = stats
            successes += stats.succeeded
            known += stats.succeeded + stats.failed
            previous = values.pop(ago + window, None)
            if previous:
                successes -= previous.succeeded
                known -= previous.succeeded + previous.failed
            if ago < days:
                points.append(DayPoint(day, stats.runs, stats.succeeded, stats.failed, stats.average_steps,
                                       stats.tool_failure_rate, sum(r.token_count for r in groups[day]),
                                       successes / known if known else None))
        return points

    async def markers(self, scope: Scope, *, agent_id: str | None = None) -> list[Marker]:
        """The publication, ontology and criteria milestones on an agent's timeline."""
        from neo4j_agent_memory.namespaces.runs import _user_reads

        _user_reads(scope, numbers=True)
        agent = target(scope, agent_id)
        rows = await self._m._read(
            "MATCH (m:Marker) WHERE $agentId IS NULL OR m.agentId = $agentId "
            "RETURN properties(m) AS marker ORDER BY m.at, m.id", {"agentId": agent})
        return [Marker(m["id"], m["agentId"], m["kind"], m["label"], m["at"]) for m in (r["marker"] for r in rows)]

    async def add_marker(self, scope: Scope, kind: str, label: str, at: datetime,
                         *, agent_id: str | None = None) -> Marker:
        """Record a publication or ontology activation. Criteria updates write their own markers."""
        workspace(scope)
        if kind not in ("skill_published", "ontology_activated"):
            raise ValueError("invalid marker kind")
        _aware(at, "at")
        if at is None or not _text_arg(label, "label"):
            raise ValueError("at and label are required")
        agent = target(scope, agent_id, required=True)
        self._m._writable()
        marker = Marker(keys.new_id(), agent, kind, label, at)
        props = dict(agentId=agent, kind=kind, label=label, at=at, createdAt=self._m._now())
        await self._m._write_metadata([(Workbench.MARKER, {"id": marker.id, "props": props})])
        return marker

    async def _calls(self, scope: Scope, agent_id: str | None) -> dict[str, list[dict]]:
        from neo4j_agent_memory.namespaces.runs import _user_reads

        runs = await self._runs(scope, agent_id)
        users = _user_reads(scope, numbers=True)
        groups = defaultdict(list)
        for row in await self._m._read(
            _CALLS + "RETURN c.id AS runId, c.userId AS userId, coalesce(c.agentId, '') AS agent, "
            "t.toolName AS name, t.output AS output, t.status AS status, t.durationMs AS duration "
            "ORDER BY name, runId, t.id", {"ids": [r.id for r in runs]},
        ):
            row["text"] = users.get(row["userId"], users.get("*")) != "numbers"
            groups[row["name"]].append(row)
        return groups

    async def tool_usage(self, scope: Scope, *, agent_id: str | None = None) -> list[ToolUsage]:
        """Count every non-success status as failed, including pending and cancelled calls."""
        groups = await self._calls(scope, agent_id)
        agents = {t["agent"] for group in groups.values() for t in group if t["agent"]}
        rows = await self._m._read("UNWIND $ids AS id MATCH (a:Agent {id: id}) "
                                   "RETURN a.id AS id, a.expectedTools AS tools", {"ids": sorted(agents)})
        expected = {row["id"]: row["tools"] or [] for row in rows}
        result = []
        for name, calls in groups.items():
            failed = sum(t["status"] != "success" for t in calls)
            planned = all(not t["agent"] or name in expected.get(t["agent"], ()) for t in calls)
            result.append(ToolUsage(name, len(calls), failed, failed / len(calls),
                                    mean(t["duration"] for t in calls), planned))
        return result

    async def tool_gaps(self, scope: Scope, *, agent_id: str | None = None) -> list[ToolGap]:
        """Diagnose problem tools and include short output excerpts only on a readable text grant."""
        gaps = []
        for name, calls in (await self._calls(scope, agent_id)).items():
            statuses = Counter(t["status"] for t in calls)
            failed, timeouts = statuses["failure"] + statuses["error"], statuses["timeout"]
            problems = [t for t in calls if t["status"] in ("failure", "error", "timeout")
                        or (t["status"] == "success" and _empty(t["output"], self._m.config.runs.empty_answer_keys))]
            if problems:
                empty = len(problems) - failed - timeouts
                diagnosis = "missing_or_unspecific" if empty >= failed + timeouts else "unreliable"
                gaps.append(ToolGap(name, statuses["success"], failed, timeouts, empty, diagnosis,
                                    tuple(sorted({t["runId"] for t in problems})),
                                    tuple(excerpt(t["output"], 240, ())[0] for t in problems
                                          if t["text"] and t["output"] is not None)))
        return sorted(gaps, key=lambda g: (-(g.failures + g.timeouts + g.empty_answers), g.name))

    async def unmet_criteria(self, scope: Scope, *, agent_id: str | None = None) -> list[UnmetCriterion]:
        """Count a criterion only while its revision belongs to the run's current agent."""
        from neo4j_agent_memory.namespaces.verdicts import choose, history

        runs = await self._runs(scope, agent_id)
        verdicts = await history(self._m, [r.id for r in runs])
        rows = await self._m._read(
            "UNWIND $ids AS id MATCH (a:Agent {id: id})-[:HAS_CRITERIA]->(r:CriteriaRevision) "
            "RETURN a.id AS agent, r.id AS revision", {"ids": sorted({r.agent_id for r in runs if r.agent_id})})
        owners = {row["revision"]: row["agent"] for row in rows}
        unmet = defaultdict(set)
        for run in runs:
            verdict = choose(verdicts[run.id])
            if verdict and owners.get(verdict.criteria_revision_id) == run.agent_id:
                for result in verdict.criteria:
                    if not result.met:
                        unmet[result.criterion].add(run.id)
        return [UnmetCriterion(k, len(v), tuple(sorted(v))) for k, v in sorted(unmet.items(), key=lambda p: (-len(p[1]), p[0]))]

    async def step_vocabulary(self, scope: Scope, limit: int = 8, *, agent_id: str | None = None) -> list[tuple[str, int]]:
        """Most frequent recorded step actions."""
        check_count(limit, "limit")
        runs = await self._runs(scope, agent_id, text=True)
        rows = await self._m._read(
            _STEPS + _VISIBLE_STEPS + "AND step.actionTaken IS NOT NULL RETURN step.actionTaken AS action, count(*) AS n "
            "ORDER BY n DESC, action LIMIT $limit", {"ids": [r.id for r in runs], "limit": limit})
        return [(r["action"], r["n"]) for r in rows]

    async def similar(self, scope: Scope, query: str, *, agent_id: str, k: int = 5) -> list[RunSummary]:
        """Rank task (or first user message), kind and workspace entity names by token overlap."""
        from neo4j_agent_memory.write.linking import tokens

        check_count(k, "k")
        if not _text_arg(query, "query"):
            raise ValueError("query is required")
        runs = await self._runs(scope, target(scope, agent_id, required=True), text=True)
        entities = defaultdict(set)
        if any(s.space == "org:" for s in readable(scope)):
            for row in await self._m._read(
                "UNWIND $ids AS id MATCH (c:Conversation {id: id})-[:HAS_MESSAGE]->(m:Message)-[:MENTIONS]->"
                "(e:Entity {space: 'org:'}) WHERE m.space = c.space RETURN c.id AS id, e.name AS name",
                {"ids": [r.id for r in runs]}):
                entities[row["id"]].update(tokens(row["name"]))
        terms = set(tokens(query))

        def rank(run: RunSummary) -> tuple[float, str]:
            words = set(tokens(run.task or run.first_user_message)) | set(tokens(run.kind)) | entities[run.id]
            return -len(terms & words) / max(1, len(terms | words)), run.id

        return sorted(runs, key=rank)[:k]

    async def observations(self, scope: Scope, *, classify: bool = True,
                           agent_id: str | None = None) -> list[RunObservation]:
        """Classify observations by run outcome and effective verdict when requested."""
        from neo4j_agent_memory._levels import filters

        agent = target(scope, agent_id)
        runs = {r.id: r for r in await self._runs(scope, agent, text=True)}
        # A free-standing observation has no run through which to check access.
        # Apply the same user bindings and retired-agent policy as search.
        visibility = filters(self._m._reader(scope).store.spaces, await self._m._forget.excluded_users(), None)
        query = (
            "MATCH (o:Observation) WHERE " + visibility.visible("o", "Observation") +
            " AND ($agentId IS NULL OR o.agentId = $agentId) "
            "AND (o.conversationId IS NULL OR o.conversationId IN $ids) AND o.supersededById IS NULL "
            "RETURN properties(o) AS item ORDER BY o.createdAt, o.id"
        )
        rows = await self._m._read(query, {**visibility.params, "agentId": agent, "ids": list(runs)})
        result = []
        for row in rows:
            o = row["item"]
            run = runs.get(o.get("conversationId"))
            bad = run and (run.success is False or run.effective_verdict not in (None, "success"))
            rating = ("bad" if bad else "good") if classify else None
            result.append(RunObservation(o["id"], o.get("conversationId"), o["content"], rating))
        return result
