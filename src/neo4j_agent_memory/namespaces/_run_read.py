"""Grant-filtered run selection, projections and summary assembly."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from neo4j_agent_memory._batching import batches, read_group
from neo4j_agent_memory._scope_filter import RunFields, RunSeek, criteria_query, run_lookup_query, run_page_query
from neo4j_agent_memory._verdict_read import verdict_query
from neo4j_agent_memory.config import WRITE_STAGES
from neo4j_agent_memory.errors import VisibilityError
from neo4j_agent_memory.models import RunSummary
from neo4j_agent_memory.namespaces._args import _aware, _conversation
from neo4j_agent_memory.namespaces._ids import required_id
from neo4j_agent_memory.scope import Scope, _SessionScope, _literal_id
from neo4j_agent_memory.spaces import check, readable

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory


def started_at(row: dict) -> datetime:
    return row.get("startedAt") or row["createdAt"]


@dataclass(frozen=True)
class RunCursor:
    time: datetime
    id: str

    @classmethod
    def decode(cls, after: str) -> RunCursor:
        try:
            timestamp, identifier = after.split("|", 1)
            start = datetime.fromisoformat(timestamp)
            _aware(start, "after")
            return cls(start, required_id(identifier, "after"))
        except (AttributeError, TypeError, ValueError):
            raise ValueError("invalid after cursor") from None

    def encode(self) -> str:
        return f"{self.time.isoformat()}|{self.id}"


_FlatParams = dict[str, int | datetime | str]
_CriteriaParams = dict[str, int | datetime | dict[str, datetime | str]]
_ReadParams = Mapping[str, int | datetime | str | list[str]]


def _flat_params(limit: int, after: RunCursor | None) -> _FlatParams:
    params: _FlatParams = {"limit": limit}
    if after is not None:
        params.update(afterTime=after.time, afterId=after.id)
    return params


def _utc_bound(value: datetime, name: str) -> datetime:
    _aware(value, name)
    if value is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be a timezone-aware datetime")
    return value.astimezone(UTC)


def _since_params(since: datetime, agent: str | None) -> dict[str, datetime]:
    start = _utc_bound(since, "since")
    params = {"since": start}
    if agent:
        # Raw zoned comparisons break instant ties by offset. Widen the
        # index range slightly, then check the exact UTC instant in Cypher.
        params["prev"] = start - timedelta.resolution if start > datetime.min.replace(tzinfo=UTC) else start
    return params


@dataclass(frozen=True)
class RunPage:
    """Only the public list needs lookahead and can combine grants across agents."""

    limit: int
    after: RunCursor | None = None

    def request(self, *, exact: bool, wildcard: bool, agent: str | None, mixed: bool = False) -> tuple[str, _FlatParams]:
        query = run_page_query(exact=exact, wildcard=wildcard, agent=agent, after=self.after is not None,
                               seek="mixed" if mixed else "all")
        return query, _flat_params(self.limit + 1, self.after)


@dataclass(frozen=True)
class DailyWindow:
    start: datetime
    end: datetime


@dataclass(frozen=True)
class ReportPage:
    """A report covers all runs, runs since an instant, or the daily half-open interval."""

    limit: int
    fields: RunFields
    window: datetime | DailyWindow | None = None
    after: RunCursor | None = None

    def request(self, *, exact: bool, wildcard: bool, agent: str | None) -> tuple[str, _FlatParams]:
        params = _flat_params(self.limit, self.after)
        seek: RunSeek = "all"
        if isinstance(self.window, DailyWindow):
            seek = "daily"
            params.update(_since_params(self.window.start, agent), end=_utc_bound(self.window.end, "end"))
        elif self.window is not None:
            seek = "since"
            params.update(_since_params(self.window, agent))
        query = run_page_query(exact=exact, wildcard=wildcard, agent=agent, after=self.after is not None,
                               fields=self.fields, seek=seek)
        return query, params


@dataclass(frozen=True)
class RunSelection:
    rows: list[dict]
    next_cursor: RunCursor | None = None


@dataclass(frozen=True)
class CriteriaPage:
    """A report page consumes every run because only the last timestamp is projected."""

    limit: int
    after: RunCursor | None = None
    since: datetime | None = None

    def request(self, *, exact: bool, wildcard: bool, agent: str | None) -> tuple[str, _CriteriaParams]:
        query = criteria_query(exact=exact, wildcard=wildcard, agent=agent, since=self.since is not None)
        cursor: dict[str, datetime | str] = {"time": self.after.time, "id": self.after.id} if self.after else {}
        bounds = _since_params(self.since, agent) if self.since is not None else {}
        return query, {"limit": self.limit, "cursor": cursor, **bounds}

    def decode(self, result: list[dict]) -> RunSelection:
        [packed] = result
        rows = packed.get("runs")
        if packed.keys() != {"runs", "startedAt"} or not isinstance(rows, list) or len(rows) > self.limit:
            raise ValueError("invalid packed criteria page")
        timestamp = packed["startedAt"]
        if not rows and timestamp is None:
            return RunSelection(rows)
        if not rows or not isinstance(timestamp, datetime) or timestamp.utcoffset() is None:
            raise ValueError("invalid startedAt on packed criteria page")
        if len(rows) == self.limit:
            return RunSelection(rows, RunCursor(timestamp, required_id(rows[-1]["id"], "id")))
        return RunSelection(rows)


def user_reads(scope: Scope, *, numbers: bool) -> dict[str, str | None]:
    result = {s.space[5:]: s.part for s in readable(scope)
              if s.space.startswith("user:") and (numbers or s.part != "numbers")}
    if not result:
        raise VisibilityError("read permission required on user run content")
    return result


async def select_runs(memory: Memory, scope: Scope, selection: str | RunPage | ReportPage | CriteriaPage, *,
                      agent_id: str | None = None, text_only: bool = False) -> RunSelection:
    """Select by id or page using the same grant policy."""
    _literal_id(agent_id)
    listing = not isinstance(selection, str)
    report = isinstance(selection, (ReportPage, CriteriaPage))
    users = user_reads(scope, numbers=listing and not text_only)
    wildcard = "*" in users
    if agent_id is not None and not isinstance(agent_id, str):
        raise TypeError("agent_id must be a string")
    exact_users = []
    if isinstance(scope, _SessionScope):
        if listing and wildcard and agent_id is None:
            agents = {s.space[6:] for s in readable(scope) if s.space.startswith("agent:")}
            if "*" not in agents:
                agent_id = scope.agent_id
                if agent_id is None and len(agents) == 1:
                    agent_id = next(iter(agents))
                # A separate, exact user grant reaches that user's runs with
                # every agent. An explicit agent filter still narrows them.
                if isinstance(selection, RunPage):
                    exact_users = [user for user in users if user != "*"]
        if agent_id is not None:
            check(scope, "read", "agent:" + agent_id)
        elif listing and wildcard:
            check(scope, "read", "agent:*")
    elif scope._wide == "agent":
        if agent_id is not None and scope.agent_id != agent_id:
            raise VisibilityError("read permission required on agent space")
        agent_id = scope.agent_id
    elif scope._wide != "workspace" and agent_id is not None and not report:
        raise ValueError("agent_id filter requires a workspace scope")
    values: dict[str, str | list[str]] = {"excluded": sorted(await memory._forget.excluded_users())}
    if not wildcard:
        values.update({"userId": next(iter(users))} if len(users) == 1 else {"users": list(users)})
    if agent_id is not None:
        values["agentId"] = agent_id
    if exact_users:
        values["exactUsers"] = exact_users
    if isinstance(selection, str):
        query = run_lookup_query(exact=len(users) == 1, wildcard=wildcard, agent=agent_id)
        values["conversationId"] = selection
        return RunSelection(await _flat_rows(memory, query, values))
    if isinstance(selection, CriteriaPage):
        query, packed = selection.request(exact=len(users) == 1, wildcard=wildcard, agent=agent_id)
        return selection.decode(await memory._read(query, {**values, **packed}))
    if isinstance(selection, RunPage):
        query, params = selection.request(exact=len(users) == 1, wildcard=wildcard, agent=agent_id, mixed=bool(exact_users))
    else:
        query, params = selection.request(exact=len(users) == 1, wildcard=wildcard, agent=agent_id)
    return await _flat_page(memory, query, {**values, **params}, selection)


async def _flat_rows(memory: Memory, query: str, values: _ReadParams) -> list[dict]:
    # Like properties(c), omit absent values so trace fallbacks still apply.
    rows = await memory._read(query, values)
    return [{k: v for k, v in row.items() if v is not None} for row in rows]


async def _flat_page(memory: Memory, query: str, values: _ReadParams, page: RunPage | ReportPage) -> RunSelection:
    rows = await _flat_rows(memory, query, values)
    if len(rows) == values["limit"]:
        rows = rows[:page.limit]
        last = rows[-1]
        return RunSelection(rows, RunCursor(started_at(last), last["id"]))
    return RunSelection(rows)


def run_id(scope: Scope, conversation_id: str | None) -> str:
    if isinstance(scope, _SessionScope):
        return _conversation(scope) if conversation_id is None else required_id(conversation_id, "conversation_id")
    if scope._wide == "workspace":
        if not conversation_id:
            raise ValueError("a workspace read needs conversation_id")
        return required_id(conversation_id, "conversation_id")
    if not scope.user_id:
        raise VisibilityError("read permission required on user run content")
    if conversation_id is not None:
        raise ValueError("a user scope already selects the conversation_id")
    return _conversation(scope)


def extraction_state(config: Any, cursors: Sequence[dict], last: int | None) -> dict[str, str]:
    by_stage = {p["stage"]: p for p in cursors}
    result = {}
    for stage in WRITE_STAGES:
        if not getattr(config, stage).enabled:
            continue
        row = by_stage.get(stage, {})
        if row.get("failures") and row.get("lastError"):
            state = "error"
        elif row.get("skipped"):
            state = "partial"
        elif row.get("throughIndex") is None or (last is not None and row["throughIndex"] < last):
            state = "pending"
        else:
            state = "done"
        result[stage] = state
    return result


_STEP_COUNTS = (
    "COUNT { (c)-[:HAS_TRACE]->(rt:ReasoningTrace)-[:HAS_STEP]->(s:AgentStep) "
    "WHERE rt.space = c.space AND s.space = c.space } AS steps, "
    "COUNT { (c)-[:HAS_TRACE]->(rt:ReasoningTrace)-[:HAS_STEP]->(s:AgentStep)-[:USED_TOOL]->(tc:ToolCall) "
    "WHERE rt.space = c.space AND s.space = c.space AND coalesce(tc.space, s.space) = c.space } AS tools"
)
_RUN_COUNTS = (
    "UNWIND $ids AS id MATCH (c:Conversation {id: id}) OPTIONAL MATCH (c)-[:HAS_MESSAGE]->(m:Message) "
    "WHERE m.space = c.space "
)
_SUMMARY_COUNTS = (
    _RUN_COUNTS + "WITH c, m ORDER BY m.index, m.id "
    "WITH c, count(m) AS messages, max(m.index) AS last, sum(coalesce(m.tokenCount, 0)) AS tokens, "
    "head(collect(CASE WHEN m.role = 'user' THEN m.content END)) AS firstMessage "
    "RETURN c.id AS id, messages, last, tokens, firstMessage, " + _STEP_COUNTS
)
_STATS_COUNTS = _RUN_COUNTS + "WITH c, max(m.index) AS last RETURN c.id AS id, last, " + _STEP_COUNTS
_DAILY_COUNTS = (_RUN_COUNTS + "WITH c, sum(coalesce(m.tokenCount, 0)) AS tokens "
                 "RETURN c.id AS id, tokens, " + _STEP_COUNTS)
_CURSORS = (
    "MATCH (p:PipelineMeta) WHERE p.conversationId IN $ids AND p.stage IS NOT NULL "
    "RETURN p.conversationId AS id, p.stage AS stage, p.failures AS failures, p.lastError AS lastError, "
    "p.skipped AS skipped, p.throughIndex AS throughIndex"
)


def trace_query(text: bool) -> str:
    return (
        "UNWIND $ids AS id MATCH (c:Conversation {id: id})-[:HAS_TRACE]->(t:ReasoningTrace) "
        "WHERE t.space = c.space AND t.completedAt IS NOT NULL "
        "RETURN c.id AS id, t.success AS success" + (", t.task AS task, t.outcome AS outcome" if text else "") +
        " ORDER BY t.completedAt DESC, t.id DESC"
    )


async def completed_traces(memory: Memory, ids: list[str], *, text: bool = False) -> dict[str, dict]:
    fallback: dict[str, dict] = {}
    for row in await memory._read(trace_query(text), {"ids": ids}):
        fallback.setdefault(row["id"], row)
    return fallback


async def cursors_for(memory: Memory, ids: list[str]) -> dict[str, list[dict]]:
    cursors: dict[str, list[dict]] = defaultdict(list)
    if any(getattr(memory.config, stage).enabled for stage in WRITE_STAGES):
        for row in await memory._read(_CURSORS, {"ids": ids}):
            cursors[row["id"]].append(row)
    return cursors


async def summaries(memory: Memory, scope: Scope, runs: list[dict]) -> list[RunSummary]:
    return [summary for summary, _ in await summary_rows(memory, scope, runs)]


async def summary_rows(memory: Memory, scope: Scope, runs: list[dict]) -> list[tuple[RunSummary, dict | None]]:
    """Keep the effective verdict with its summary for run-set export."""
    result = []
    for group in batches(runs):
        result.extend(await _summary_batch(memory, scope, group))
    return result


async def _summary_batch(memory: Memory, scope: Scope, runs: list[dict]) -> list[tuple[RunSummary, dict | None]]:
    users = user_reads(scope, numbers=True)
    ids = [run["id"] for run in runs]
    # A rejected append stays attached for retry. Its parent may still be
    # readable, so check each child's current space before counting or quoting it.
    async with read_group() as group:
        counts = group.create_task(memory._read(_SUMMARY_COUNTS, {"ids": ids}))
        traces = group.create_task(completed_traces(memory, ids, text=True))
        stages = group.create_task(cursors_for(memory, ids))
        verdicts = group.create_task(memory._read(verdict_query("summary"), {"ids": ids}))

    stats = {r["id"]: r for r in counts.result()}
    fallback = traces.result()
    cursors = stages.result()
    batch = {r["id"]: r for r in verdicts.result()}
    result = []
    for c in runs:
        identifier = c["id"]
        count = stats[identifier]
        row = batch.get(identifier, {})
        verdict = row.get("effective")
        text = users.get(c["userId"], users.get("*")) != "numbers"
        trace = fallback.get(identifier, {})
        summary = RunSummary(
            id=identifier, user_id=c["userId"], agent_id=c.get("agentId") or "",
            started_at=started_at(c), completed_at=c.get("completedAt"),
            duration_ms=c.get("durationMs"), token_count=count["tokens"], message_count=count["messages"],
            step_count=count["steps"], tool_call_count=count["tools"],
            success=c.get("success", trace.get("success")),
            extraction_state=extraction_state(memory.config, cursors[identifier], count["last"]),
            kind=c.get("kind") if text else None, subject=c.get("subject") if text else None,
            task=c.get("task", trace.get("task")) if text else None, outcome=c.get("outcome", trace.get("outcome")) if text else None,
            first_user_message=count["firstMessage"] if text else None,
            effective_verdict=verdict["value"] if verdict else None, verdict_score=verdict["score"] if verdict else None,
            verdict_count=row.get("n", 0),
        )
        result.append((summary, verdict))
    return result
