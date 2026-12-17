"""Read-time workbench statistics. Every content query starts from grant-filtered run ids."""

from __future__ import annotations

import json
from bisect import insort
from dataclasses import dataclass, field
from heapq import nsmallest
from collections import Counter, defaultdict
from datetime import UTC, datetime, time, timedelta
from typing import TYPE_CHECKING, Any, AsyncIterator, Iterable, Sequence
from zoneinfo import ZoneInfo

from neo4j_agent_memory._local_policy import local_read, local_unsupported
from neo4j_agent_memory import keys
from neo4j_agent_memory._scope_filter import scoped
from neo4j_agent_memory.checks import check_count
from neo4j_agent_memory.context import excerpt
from neo4j_agent_memory.errors import VisibilityError
from neo4j_agent_memory.models import AgentStats, DayPoint, Marker, RunObservation, RunSummary, ToolGap, ToolUsage, UnmetCriterion
from neo4j_agent_memory.namespaces._args import _aware, _text_arg
from neo4j_agent_memory.namespaces._run_read import RunPage, batches, select_runs, user_reads
from neo4j_agent_memory.namespaces.agents import workspace
from neo4j_agent_memory.queries import Workbench
from neo4j_agent_memory.scope import Scope, _literal_id
from neo4j_agent_memory.spaces import ReadableSpace, readable

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory


def target(scope: Scope, agent_id: str | None, *, required: bool = False,
           spaces: tuple[ReadableSpace, ...] | None = None) -> str | None:
    """Check an explicit target, or infer one when only a single agent is readable."""
    _literal_id(agent_id)
    if spaces is None:
        spaces = readable(scope)
    agents = {s.space[6:] for s in spaces if s.space.startswith("agent:")}
    if not agents:
        raise VisibilityError("read permission required on agent space")
    if agent_id is None and "*" not in agents:
        agent_id = scope.agent_id if scope.agent_id is not None else next(iter(agents)) if len(agents) == 1 else None
    if agent_id is not None and not isinstance(agent_id, str):
        raise TypeError("agent_id must be a string")
    if "*" not in agents and agent_id not in agents:
        raise VisibilityError("read permission required on agent space")
    if required and agent_id is None:
        raise ValueError("agent_id is required")
    return agent_id


def mean(values: Iterable[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return sum(present) / len(present) if present else None


@dataclass
class _Metrics:
    id: str
    started_at: datetime
    completed_at: datetime | None
    success: bool | None
    step_count: int
    tool_call_count: int
    token_count: int = 0
    extraction_state: dict[str, str] = field(default_factory=dict)
    verdict_count: int = 0
    verdict_score: float | None = None


def measure(runs: Sequence[RunSummary | _Metrics], failed_calls: Counter) -> AgentStats:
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


_FAILURES = _CALLS + "AND coalesce(t.status, '') <> 'success' RETURN c.id AS id, count(t) AS failures"
_ACTIONS = _STEPS + _VISIBLE_STEPS + "AND step.actionTaken IS NOT NULL RETURN step.actionTaken AS action, count(*) AS n"
_CRITERIA = (
    "UNWIND $ids AS id MATCH (a:Agent {id: id})-[:HAS_CRITERIA]->(r:CriteriaRevision) "
    "RETURN a.id AS agent, r.id AS revision"
)


def verdict_query(field: str) -> str:
    # Same priority as choose(). An inconclusive judge counts as a verdict
    # even if there is no effective verdict.
    value = {"stats": "v.score", "outcome": "v.value",
             "summary": "{value:v.value, score:v.score, source:v.source}",
             "criteria": "{revision:v.criteriaRevisionId, criteria:v.criteria}"}[field]
    count = ", count(v) AS n" if field in ("stats", "summary") else ""
    return scoped(
        "UNWIND $ids AS id MATCH (c:Conversation {id:id})-[:HAS_VERDICT]->(v:Verdict) "
        "WITH c, v ORDER BY v.source, v.createdAt DESC, v.id DESC "
        "RETURN c.id AS id, head(collect(CASE WHEN v.source = 'human' OR v.value <> 'cannot_tell' "
        f"THEN {{value:{value}}} END)).value AS effective" + count, exact=True
    )


async def failures(memory: Memory, runs: Sequence[RunSummary | _Metrics]) -> Counter:
    result = Counter()
    for ids in batches(r.id for r in runs):
        for row in await memory._read(_FAILURES, {"ids": ids}):
            result[row["id"]] = row["failures"]
    return result


def _tool_answer(output: str | None) -> tuple[Any, str | None]:
    """Decode the storage wrapper and at most one JSON answer, keeping its text for excerpts."""
    value: Any = output
    for _ in range(2):
        if not isinstance(value, str):
            break
        try:
            value, output = json.loads(value), value
        except (ValueError, RecursionError):
            break
    return value, output


def _empty(result: Any, keys: tuple[str, ...]) -> bool:
    if isinstance(result, dict):
        return not result or any(result.get(k) is False if k == "found" else k in result for k in keys)
    return result == ""


_PAGE_SIZE = 128
_GAP_EXCERPTS = 20


@dataclass
class _Usage:
    calls: int = 0
    failed: int = 0
    duration_total: float = 0
    durations: int = 0
    expected: bool = True


async def _entity_overlap(memory: Memory, base: dict[str, set[str]], terms: set[str]) -> dict[str, tuple[int, int]]:
    """Compute exact token counts without holding a run's entity vocabulary in memory."""
    from contextlib import closing
    import sqlite3

    from neo4j_agent_memory.write.linking import tokens

    after_run = after_name = ""
    with closing(sqlite3.connect("")) as distinct:
        distinct.execute("PRAGMA cache_size=-512")
        distinct.execute("CREATE TABLE word (run TEXT, term TEXT, PRIMARY KEY (run, term)) WITHOUT ROWID")
        distinct.execute("CREATE TABLE query_term (term TEXT PRIMARY KEY) WITHOUT ROWID")
        distinct.executemany("INSERT INTO query_term VALUES (?)", ((term,) for term in terms))
        distinct.executemany("INSERT OR IGNORE INTO word VALUES (?,?)",
                             ((run, term) for run, words in base.items() for term in words))
        while True:
            rows = await memory._read(
                "UNWIND $ids AS id MATCH (c:Conversation {id:id})-[:HAS_MESSAGE]->(m:Message)-[:MENTIONS]->"
                "(e:Entity {space:'org:'}) WHERE m.space=c.space "
                "AND (c.id > $run OR (c.id=$run AND e.name > $name)) "
                "RETURN DISTINCT c.id AS runId, e.name AS name ORDER BY runId, name LIMIT $limit",
                {"ids": list(base), "run": after_run, "name": after_name, "limit": _PAGE_SIZE},
            )
            if not rows:
                break
            distinct.executemany("INSERT OR IGNORE INTO word VALUES (?,?)",
                                 ((row["runId"], term) for row in rows for term in tokens(row["name"])))
            after_run, after_name = rows[-1]["runId"], rows[-1]["name"]
        return {run: (overlap, n) for run, overlap, n in distinct.execute(
            "SELECT w.run, count(q.term), count(*) FROM word AS w "
            "LEFT JOIN query_term AS q ON q.term = w.term GROUP BY w.run"
        )}


@dataclass
class _Gap:
    statuses: Counter = field(default_factory=Counter)
    empty: int = 0
    runs: set[str] = field(default_factory=set)
    excerpts: list[tuple[str, str, str]] = field(default_factory=list)

    def example(self, run_id: str, call_id: str, output: str) -> None:
        example = (run_id, call_id, excerpt(output, 240, ())[0])
        if len(self.excerpts) < _GAP_EXCERPTS or example < self.excerpts[-1]:
            insort(self.excerpts, example)
            if len(self.excerpts) > _GAP_EXCERPTS:
                self.excerpts.pop()


class RunAggregates:
    """Methods of the runs namespace sharing the same selection and denominators."""

    _m: Memory

    async def _metrics(self, scope: Scope, agent_id: str | None, since: datetime | None,
                       end: datetime | None = None) -> list[_Metrics]:
        from neo4j_agent_memory.namespaces.runs import (
            _DAILY_COUNTS, _STATS_COUNTS, _states, completed_traces, cursors_for,
        )

        agent = target(scope, agent_id)
        selection = await select_runs(self._m, scope, agent_id=agent, aggregate=True, fields="metrics",
                                      since=since, end=end)
        result = []
        for group in batches(selection.rows):
            ids = [r["id"] for r in group]
            query = _DAILY_COUNTS if end else _STATS_COUNTS
            counts = {r["id"]: r for r in await self._m._read(query, {"ids": ids})}
            traces = await completed_traces(self._m, ids)
            if end is None:
                cursors = await cursors_for(self._m, ids)
                verdicts = {r["id"]: r for r in await self._m._read(verdict_query("stats"), {"ids": ids})}
            for row in group:
                cid = row["id"]
                count = counts[cid]
                success = row.get("success", traces.get(cid, {}).get("success"))
                run = _Metrics(cid, row["startedAt"], row.get("completedAt"), success,
                               count["steps"], count["tools"], count.get("tokens", 0))
                if end is None:
                    run.extraction_state = _states(self._m.config, cursors[cid], count["last"])
                    if cid in verdicts:
                        run.verdict_count = verdicts[cid]["n"]
                        run.verdict_score = verdicts[cid]["effective"]
                result.append(run)
        return result

    @local_read
    async def stats(self, scope: Scope, *, agent_id: str | None = None, since: datetime | None = None) -> AgentStats:
        """Count selected runs. Success rate covers completed runs with a known outcome."""
        runs = await self._metrics(scope, agent_id, since)
        return measure(runs, await failures(self._m, runs))

    @local_read
    async def daily(self, scope: Scope, days: int, tz: str, window: int | None = None,
                    *, agent_id: str | None = None) -> list[DayPoint]:
        """Calendar days, oldest first. The trailing rate includes days before the displayed range."""
        check_count(days, "days")
        if window is None:
            window = self._m.config.runs.daily_window
        check_count(window, "window")
        zone = ZoneInfo(tz)
        today = self._m._now().astimezone(zone).date()
        first = datetime.combine(today - timedelta(days=days + window - 2), time.min, zone)
        end = datetime.combine(today + timedelta(days=1), time.min, zone)
        runs = await self._metrics(scope, agent_id, first, end)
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

    @local_read
    async def markers(self, scope: Scope, *, agent_id: str | None = None) -> list[Marker]:
        """The publication, ontology and criteria milestones on an agent's timeline."""
        _literal_id(agent_id)
        user_reads(scope, numbers=True)
        spaces = await self._m._reader(scope).store.spaces()
        agent = target(scope, agent_id, spaces=spaces)
        rows = await self._m._read(
            "MATCH (m:Marker) WHERE $agentId IS NULL OR m.agentId = $agentId "
            "RETURN properties(m) AS marker ORDER BY m.at, m.id", {"agentId": agent})
        return [Marker(m["id"], m["agentId"], m["kind"], m["label"], m["at"]) for m in (r["marker"] for r in rows)]

    @local_unsupported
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

    async def _run_pages(self, scope: Scope, agent_id: str | None, since: datetime | None,
                         *, text: bool = False) -> AsyncIterator[list[dict]]:
        agent = target(scope, agent_id)
        after = None
        while True:
            selection = await select_runs(self._m, scope, RunPage(_PAGE_SIZE, after),
                                          agent_id=agent, aggregate=True, text_only=text, since=since,
                                          fields="summary" if text else "ids")
            if selection.rows:
                yield selection.rows
            if selection.next_cursor is None:
                return
            after = selection.next_cursor

    @local_read
    async def tool_usage(self, scope: Scope, *, agent_id: str | None = None,
                         since: datetime | None = None) -> list[ToolUsage]:
        """Count every non-success status as failed, including pending and cancelled calls."""
        groups: dict[str, _Usage] = defaultdict(_Usage)
        async for page in self._run_pages(scope, agent_id, since):
            rows = await self._m._read(
                _CALLS + "OPTIONAL MATCH (a:Agent {id:c.agentId}) RETURN t.toolName AS name, count(t) AS calls, "
                "sum(CASE WHEN t.status = 'success' THEN 0 ELSE 1 END) AS failed, "
                "sum(t.durationMs) AS duration, count(t.durationMs) AS durations, "
                "min(CASE WHEN coalesce(c.agentId,'')='' OR t.toolName IN coalesce(a.expectedTools,[]) "
                "THEN 1 ELSE 0 END) AS expected", {"ids": [r["id"] for r in page]},
            )
            for row in rows:
                usage = groups[row["name"]]
                usage.calls += row["calls"]
                usage.failed += row["failed"]
                usage.duration_total += row["duration"] or 0
                usage.durations += row["durations"]
                usage.expected &= bool(row["expected"])
        return [
            ToolUsage(name, group.calls, group.failed, group.failed / group.calls,
                      group.duration_total / group.durations if group.durations else None,
                      group.expected)
            for name, group in sorted(groups.items())
        ]

    async def _call_pages(self, ids: list[str]) -> AsyncIterator[list[dict]]:
        run_id = call_id = ""
        while True:
            page = await self._m._read(
                _CALLS + "AND (c.id > $run OR (c.id = $run AND t.id > $call)) "
                "RETURN c.id AS runId, t.id AS id, c.userId AS userId, "
                "t.toolName AS name, t.status AS status, t.output AS output "
                "ORDER BY runId, id LIMIT $limit",
                {"ids": ids, "run": run_id, "call": call_id, "limit": _PAGE_SIZE},
            )
            if page:
                yield page
            if len(page) < _PAGE_SIZE:
                return
            run_id, call_id = page[-1]["runId"], page[-1]["id"]

    @local_read
    async def tool_gaps(self, scope: Scope, *, agent_id: str | None = None,
                        since: datetime | None = None) -> list[ToolGap]:
        """Diagnose problem tools and include up to 20 short excerpts per tool on a readable text grant."""
        users = user_reads(scope, numbers=True)
        empty_keys = self._m.config.runs.empty_answer_keys
        groups: dict[str, _Gap] = defaultdict(_Gap)
        async for runs in self._run_pages(scope, agent_id, since):
            async for page in self._call_pages([r["id"] for r in runs]):
                for row in page:
                    gap = groups[row["name"]]
                    status = row["status"]
                    gap.statuses[status] += 1
                    answer, output = _tool_answer(row["output"])
                    empty = status == "success" and _empty(answer, empty_keys)
                    if not empty and status not in ("failure", "error", "timeout"):
                        continue
                    gap.empty += empty
                    gap.runs.add(row["runId"])
                    if output is not None and users.get(row["userId"], users.get("*")) != "numbers":
                        gap.example(row["runId"], row["id"], output)
        gaps = []
        for name, gap in groups.items():
            if not gap.runs:
                continue
            failed = gap.statuses["failure"] + gap.statuses["error"]
            timeouts = gap.statuses["timeout"]
            diagnosis = "missing_or_unspecific" if gap.empty >= failed + timeouts else "unreliable"
            gaps.append(ToolGap(name, gap.statuses["success"], failed, timeouts, gap.empty, diagnosis,
                                tuple(sorted(gap.runs)), tuple(text for _, _, text in gap.excerpts)))
        return sorted(gaps, key=lambda g: (-(g.failures + g.timeouts + g.empty_answers), g.name))

    @local_read
    async def unmet_criteria(self, scope: Scope, *, agent_id: str | None = None,
                             since: datetime | None = None) -> list[UnmetCriterion]:
        """Count a criterion only while its revision belongs to the run's current agent."""
        selection = await select_runs(self._m, scope, agent_id=target(scope, agent_id), aggregate=True,
                                      fields="criteria", since=since)
        unmet = defaultdict(set)
        for group in batches(selection.rows):
            agents = {r["id"]: r.get("agentId") or "" for r in group}
            rows = await self._m._read(_CRITERIA, {"ids": sorted(set(agents.values()) - {""})})
            owners = {row["revision"]: row["agent"] for row in rows}
            for row in await self._m._read(verdict_query("criteria"), {"ids": list(agents)}):
                verdict = row["effective"]
                if verdict and owners.get(verdict["revision"]) == agents[row["id"]]:
                    for result in json.loads(verdict["criteria"] or "[]"):
                        if not result["met"]:
                            unmet[result["criterion"]].add(row["id"])
        return [UnmetCriterion(k, len(v), tuple(sorted(v))) for k, v in sorted(unmet.items(), key=lambda p: (-len(p[1]), p[0]))]

    @local_read
    async def step_vocabulary(self, scope: Scope, limit: int = 8, *, agent_id: str | None = None,
                              since: datetime | None = None) -> list[tuple[str, int]]:
        """Most frequent recorded step actions."""
        check_count(limit, "limit")
        selection = await select_runs(self._m, scope, agent_id=target(scope, agent_id), aggregate=True,
                                      text_only=True, fields="ids", since=since)
        counts = Counter()
        for ids in batches(r["id"] for r in selection.rows):
            for row in await self._m._read(_ACTIONS, {"ids": ids}):
                counts[row["action"]] += row["n"]
        return nsmallest(limit, counts.items(), key=lambda pair: (-pair[1], pair[0]))

    @local_read
    async def similar(self, scope: Scope, query: str, *, agent_id: str, k: int = 5,
                      since: datetime | None = None) -> list[RunSummary]:
        """Rank task (or first user message), kind and workspace entity names by token overlap."""
        from neo4j_agent_memory.write.linking import tokens

        check_count(k, "k")
        if not _text_arg(query, "query"):
            raise ValueError("query is required")
        from neo4j_agent_memory.namespaces.runs import _summaries

        agent = target(scope, agent_id, required=True)
        terms = set(tokens(query))
        with_entities = any(s.space == "org:" for s in readable(scope))
        best: list[tuple[float, str, RunSummary]] = []

        async for page in self._run_pages(scope, agent, since, text=True):
            runs = await _summaries(self._m, scope, page)
            base = {run.id: set(tokens(run.task or run.first_user_message)) | set(tokens(run.kind)) for run in runs}
            counts = (await _entity_overlap(self._m, base, terms) if with_entities else
                      {cid: (len(terms & words), len(words)) for cid, words in base.items()})
            for run in runs:
                overlap, vocabulary = counts.get(run.id, (0, 0))
                score = -overlap / max(1, len(terms) + vocabulary - overlap)
                best.append((score, run.id, run))
            best = nsmallest(k, best, key=lambda item: item[:2])
        return [run for _, _, run in best]

    @local_read
    async def observations(self, scope: Scope, *, classify: bool = True,
                           agent_id: str | None = None, since: datetime | None = None) -> list[RunObservation]:
        """Classify observations by run outcome and effective verdict when requested."""
        from neo4j_agent_memory._levels import filters
        from neo4j_agent_memory._scope_filter import observation_query
        from neo4j_agent_memory.namespaces.runs import completed_traces

        agent = target(scope, agent_id)
        spaces = await self._m._reader(scope).store.spaces()
        selection = await select_runs(self._m, scope, agent_id=agent, aggregate=True, text_only=True,
                                      fields="outcome" if classify else "ids", since=since)
        visibility = filters(spaces, await self._m._forget.excluded_users(), None)
        query = observation_query(visibility, linked=True)
        standalone = observation_query(visibility, linked=False, since=since is not None)
        params = {**visibility.params, "agentId": agent}
        if since is not None:
            params["since"] = since.astimezone(UTC)
        # Free-standing observations have their own bindings and no run start.
        rows = await self._m._read(standalone, params)
        bad = set()
        for group in batches(selection.rows):
            ids = [r["id"] for r in group]
            rows.extend(await self._m._read(query, {**params, "ids": ids}))
            if classify:
                traces = await completed_traces(self._m, ids)
                bad.update(r["id"] for r in group if r.get("success", traces.get(r["id"], {}).get("success")) is False)
                verdicts = await self._m._read(verdict_query("outcome"), {"ids": ids})
                bad.update(r["id"] for r in verdicts if r["effective"] not in (None, "success"))
        rows.sort(key=lambda o: (o["at"] is None, o["at"], o["id"]))
        return [RunObservation(o["id"], o["run"], o["content"],
                               ("bad" if o["run"] in bad else "good") if classify else None) for o in rows]
