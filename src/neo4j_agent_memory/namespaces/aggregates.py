"""Read-time workbench statistics. Every content query starts from grant-filtered run ids."""

from __future__ import annotations

import json
from bisect import insort
from contextlib import closing, contextmanager
from dataclasses import dataclass, field, replace
from heapq import nsmallest
from math import fsum
from collections import Counter, defaultdict
from datetime import UTC, date, datetime, time, timedelta
from typing import TYPE_CHECKING, Any, AsyncIterator, Iterable, Iterator, Sequence
from zoneinfo import ZoneInfo

from neo4j_agent_memory._local_policy import local_read, local_unsupported
from neo4j_agent_memory import keys
from neo4j_agent_memory._batching import BATCH_SIZE, batches, read_group
from neo4j_agent_memory._verdict_read import outcomes, verdict_query
from neo4j_agent_memory.checks import check_count
from neo4j_agent_memory.context import excerpt
from neo4j_agent_memory.errors import VisibilityError
from neo4j_agent_memory.models import AgentStats, DayPoint, Marker, RunObservation, RunSummary, ToolGap, ToolUsage, UnmetCriterion
from neo4j_agent_memory.namespaces._args import _aware, _text_arg
from neo4j_agent_memory.namespaces._run_read import (
    _DAILY_COUNTS, _STATS_COUNTS, CriteriaPage, RunPage, completed_traces, cursors_for, extraction_state,
    select_runs, summaries, user_reads,
)
from neo4j_agent_memory.namespaces.agents import workspace
from neo4j_agent_memory.queries import Workbench
from neo4j_agent_memory.scope import Scope, _literal_id
from neo4j_agent_memory.spaces import ReadableSpace, readable

if TYPE_CHECKING:
    import sqlite3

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
    step_count: int = 0
    tool_call_count: int = 0
    token_count: int = 0
    last_message_index: int | None = None
    extraction_state: dict[str, str] = field(default_factory=dict)
    verdict_count: int = 0
    verdict_score: float | None = None


@dataclass
class _Totals:
    """One accumulator per report or local calendar day."""

    runs: int = 0
    completed: int = 0
    succeeded: int = 0
    failed: int = 0
    steps: int = 0
    calls: int = 0
    failed_calls: int = 0
    tokens: int = 0
    judged: int = 0
    scored: int = 0
    score: float = 0.0
    correction: float = 0.0
    last: datetime | None = None
    states: dict[str, int] = field(default_factory=lambda: dict.fromkeys(
        ("error", "partial", "processing", "pending", "done"), 0))

    def add(self, run: RunSummary | _Metrics, failures: int) -> None:
        self.runs += 1
        if run.completed_at:
            self.completed += 1
            self.succeeded += run.success is True
            self.failed += run.success is False
        self.steps += run.step_count
        self.calls += run.tool_call_count
        self.failed_calls += failures
        self.tokens += run.token_count
        self.judged += bool(run.verdict_count)
        if run.verdict_score is not None:
            self.scored += 1
            # Retain the low-order bits lost by addition, as sum() does
            # for a single sequence of floats, across page boundaries.
            total = self.score + run.verdict_score
            self.correction += fsum((self.score, run.verdict_score, -total))
            self.score = total
        if self.last is None or run.started_at > self.last:
            self.last = run.started_at
        state = next((s for s in self.states if s in run.extraction_state.values()), "done")
        self.states[state] += 1

    def stats(self) -> AgentStats:
        known = self.succeeded + self.failed
        return AgentStats(
            self.runs, self.runs - self.completed, self.completed, self.succeeded, self.failed,
            self.succeeded / known if known else None,
            self.steps / self.runs if self.runs else 0.0, self.calls / self.runs if self.runs else 0.0,
            self.failed_calls / self.calls if self.calls else None,
            self.judged, (self.score + self.correction) / self.scored if self.scored else None, self.states,
            self.runs != self.completed, self.last,
        )


def measure(runs: Sequence[RunSummary], failed_calls: Counter) -> AgentStats:
    """Use the same denominators on both sides of a frozen comparison."""
    totals = _Totals()
    for run in runs:
        totals.add(run, failed_calls[run.id])
    return totals.stats()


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


_PAGE_SIZE = BATCH_SIZE
_CONTENT_PAGE_SIZE = 128
_GAP_EXCERPTS = 20


@dataclass
class _Usage:
    calls: int = 0
    failed: int = 0
    duration_total: float = 0
    durations: int = 0
    expected: bool = True


@contextmanager
def _vocabulary() -> Iterator[sqlite3.Connection]:
    """Keep exact counts with a bounded cache even when every term is distinct."""
    import sqlite3

    with closing(sqlite3.connect("")) as db:
        db.execute("PRAGMA cache_size=-512")
        yield db


async def _entity_overlap(memory: Memory, base: dict[str, set[str]], terms: set[str]) -> dict[str, tuple[int, int]]:
    """Compute exact token counts without holding a run's entity vocabulary in memory."""
    from neo4j_agent_memory.write.linking import tokens

    after_run = after_name = ""
    with _vocabulary() as distinct:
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
                {"ids": list(base), "run": after_run, "name": after_name, "limit": _CONTENT_PAGE_SIZE},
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

    async def _metrics(self, page: list[dict], count_query: str) -> list[tuple[_Metrics, int]]:
        """Join the independent reads for one already-authorized page."""
        runs = [_Metrics(r["id"], r["startedAt"], r.get("completedAt"), r.get("success")) for r in page]
        ids = [r.id for r in runs]
        async with read_group() as group:
            counts = group.create_task(self._m._read(count_query, {"ids": ids}))
            traces = group.create_task(completed_traces(self._m, ids))
            failed = group.create_task(failures(self._m, runs))

        by_id = {r["id"]: r for r in counts.result()}
        for run in runs:
            count = by_id[run.id]
            if run.success is None:
                run.success = traces.result().get(run.id, {}).get("success")
            run.step_count = count["steps"]
            run.tool_call_count = count["tools"]
            run.token_count = count.get("tokens", 0)
            run.last_message_index = count.get("last")
        return [(run, failed.result()[run.id]) for run in runs]

    async def _stats_metrics(self, page: list[dict]) -> list[tuple[_Metrics, int]]:
        """Enrich one page with extraction states and effective verdicts for stats."""
        ids = [row["id"] for row in page]
        async with read_group() as group:
            metrics = group.create_task(self._metrics(page, _STATS_COUNTS))
            stages = group.create_task(cursors_for(self._m, ids))
            verdicts = group.create_task(self._m._read(verdict_query("stats"), {"ids": ids}))

        cursors = stages.result()
        votes = {r["id"]: r for r in verdicts.result()}
        for run, _ in metrics.result():
            run.extraction_state = extraction_state(self._m.config, cursors[run.id], run.last_message_index)
            if run.id in votes:
                run.verdict_count = votes[run.id]["n"]
                run.verdict_score = votes[run.id]["effective"]
        return metrics.result()

    @local_read
    async def stats(self, scope: Scope, *, agent_id: str | None = None, since: datetime | None = None) -> AgentStats:
        """Count selected runs. Success rate covers completed runs with a known outcome."""
        totals = _Totals()
        async for page in self._run_pages(scope, agent_id, since, RunPage(_PAGE_SIZE, report="metrics")):
            for run, failed in await self._stats_metrics(page):
                totals.add(run, failed)
        return totals.stats()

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
        groups: dict[date, _Totals] = defaultdict(_Totals)
        async for page in self._run_pages(scope, agent_id, first, RunPage(_PAGE_SIZE, report="metrics"), end=end):
            for run, failed in await self._metrics(page, _DAILY_COUNTS):
                groups[run.started_at.astimezone(zone).date()].add(run, failed)
        points = []
        successes = known = 0
        values = {}
        for ago in reversed(range(days + window - 1)):
            day = today - timedelta(days=ago)
            stats = groups[day].stats()
            values[ago] = stats
            successes += stats.succeeded
            known += stats.succeeded + stats.failed
            previous = values.pop(ago + window, None)
            if previous:
                successes -= previous.succeeded
                known -= previous.succeeded + previous.failed
            if ago < days:
                points.append(DayPoint(day, stats.runs, stats.succeeded, stats.failed, stats.average_steps,
                                       stats.tool_failure_rate, groups[day].tokens,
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
                         page: RunPage | CriteriaPage, *, text: bool = False,
                         end: datetime | None = None) -> AsyncIterator[list[dict]]:
        agent = target(scope, agent_id)
        while True:
            selection = await select_runs(self._m, scope, page, agent_id=agent, text_only=text, since=since, end=end)
            if selection.rows:
                yield selection.rows
            if selection.next_cursor is None:
                return
            page = replace(page, after=selection.next_cursor)

    @local_read
    async def tool_usage(self, scope: Scope, *, agent_id: str | None = None,
                         since: datetime | None = None) -> list[ToolUsage]:
        """Count every non-success status as failed, including pending and cancelled calls."""
        groups: dict[str, _Usage] = defaultdict(_Usage)
        async for page in self._run_pages(scope, agent_id, since, RunPage(_CONTENT_PAGE_SIZE, report="ids")):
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
                {"ids": ids, "run": run_id, "call": call_id, "limit": _CONTENT_PAGE_SIZE},
            )
            if page:
                yield page
            if len(page) < _CONTENT_PAGE_SIZE:
                return
            run_id, call_id = page[-1]["runId"], page[-1]["id"]

    @local_read
    async def tool_gaps(self, scope: Scope, *, agent_id: str | None = None,
                        since: datetime | None = None) -> list[ToolGap]:
        """Diagnose problem tools and include up to 20 short excerpts per tool on a readable text grant."""
        users = user_reads(scope, numbers=True)
        empty_keys = self._m.config.runs.empty_answer_keys
        groups: dict[str, _Gap] = defaultdict(_Gap)
        async for runs in self._run_pages(scope, agent_id, since, RunPage(_CONTENT_PAGE_SIZE, report="ids")):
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
        unmet = defaultdict(set)
        async for page in self._run_pages(scope, agent_id, since, CriteriaPage(_PAGE_SIZE)):
            agents = {r["id"]: r.get("agentId") or "" for r in page}
            async with read_group() as group:
                revisions = group.create_task(self._m._read(_CRITERIA, {"ids": sorted(set(agents.values()) - {""})}))
                verdicts = group.create_task(self._m._read(verdict_query("criteria"), {"ids": list(agents)}))
            owners = {row["revision"]: row["agent"] for row in revisions.result()}
            for row in verdicts.result():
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
        with _vocabulary() as counts:
            counts.execute("CREATE TABLE action (name TEXT PRIMARY KEY, n INTEGER) WITHOUT ROWID")
            async for page in self._run_pages(scope, agent_id, since, RunPage(_PAGE_SIZE, report="ids"), text=True):
                rows = await self._m._read(_ACTIONS, {"ids": [r["id"] for r in page]})
                counts.executemany(
                    "INSERT INTO action VALUES (?, ?) ON CONFLICT(name) DO UPDATE SET n = n + excluded.n",
                    ((r["action"], r["n"]) for r in rows),
                )
            return nsmallest(limit, counts.execute("SELECT name, n FROM action"), key=lambda pair: (-pair[1], pair[0]))

    @local_read
    async def similar(self, scope: Scope, query: str, *, agent_id: str, k: int = 5,
                      since: datetime | None = None) -> list[RunSummary]:
        """Rank task (or first user message), kind and workspace entity names by token overlap."""
        from neo4j_agent_memory.write.linking import tokens

        check_count(k, "k")
        if not _text_arg(query, "query"):
            raise ValueError("query is required")

        agent = target(scope, agent_id, required=True)
        terms = set(tokens(query))
        with_entities = any(s.space == "org:" for s in readable(scope))
        best: list[tuple[float, str, RunSummary]] = []

        async for page in self._run_pages(scope, agent, since, RunPage(_CONTENT_PAGE_SIZE, report="summary"), text=True):
            runs = await summaries(self._m, scope, page)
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

        agent = target(scope, agent_id)
        spaces = await self._m._reader(scope).store.spaces()
        visibility = filters(spaces, await self._m._forget.excluded_users(), None)
        query = observation_query(visibility, linked=True)
        params = {**visibility.params, "agentId": agent}
        rows = []
        report = RunPage(_PAGE_SIZE, report="outcome" if classify else "ids")
        async for page in self._run_pages(scope, agent, since, report, text=True):
            ids = [r["id"] for r in page]
            async with read_group() as group:
                linked = group.create_task(self._m._read(query, {**params, "ids": ids}))
                if classify:
                    traces = group.create_task(completed_traces(self._m, ids))
                    verdicts = group.create_task(outcomes(self._m, ids))
            if classify:
                bad = {r["id"] for r in page if r.get("success", traces.result().get(r["id"], {}).get("success")) is False}
                bad.update(cid for cid, value in verdicts.result().items() if value not in (None, "success"))
                for row in linked.result():
                    row["bad"] = row["run"] in bad
            rows.extend(linked.result())

        # Free-standing observations have their own bindings and no run start.
        standalone = observation_query(visibility, linked=False, since=since is not None)
        if since is not None:
            params["since"] = since.astimezone(UTC)
        rows.extend(await self._m._read(standalone, params))
        rows.sort(key=lambda o: (o["at"] is None, o["at"], o["id"]))
        return [RunObservation(o["id"], o["run"], o["content"],
                               ("bad" if o.get("bad") else "good") if classify else None) for o in rows]
