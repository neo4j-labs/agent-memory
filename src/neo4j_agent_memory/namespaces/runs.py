"""Conversation-backed runs, transcripts and workbench paging."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from neo4j_agent_memory._write_batch import WriteEffects
from neo4j_agent_memory._local_policy import (
    ConversationTarget, GeneratedFields, local_read, local_unsupported, local_write,
)
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.checks import check_count
from neo4j_agent_memory.config import WRITE_STAGES
from neo4j_agent_memory.models import Message, Page, Run, RunSummary, Step, TranscriptItem
from neo4j_agent_memory.namespaces._run_read import RunCursor, RunPage, batches, select_runs, started_at, user_reads
from neo4j_agent_memory.namespaces._ids import required_id
from neo4j_agent_memory.namespaces.aggregates import RunAggregates, verdict_query
from neo4j_agent_memory.errors import ConflictError, NotFoundError, ScopeError, VisibilityError
from neo4j_agent_memory.namespaces._args import _aware, _conversation, _text_arg
from neo4j_agent_memory.namespaces._conversations import ensure_conversation
from neo4j_agent_memory.scope import Scope, _SessionScope
from neo4j_agent_memory.spaces import check

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory


async def influence_ops(memory: Memory, conversation_id: str, keyed: Sequence[Any]) -> list[tuple[str, dict]]:
    """Match extracted names and aliases against tool data in every step of this conversation."""
    from neo4j_agent_memory.write.linking import attribute, tokens

    if not keyed:
        return []
    steps = await memory._read(
        "MATCH (c:Conversation {id: $conversationId})-[:HAS_TRACE]->(:ReasoningTrace)-[:HAS_STEP]->"
        "(s:AgentStep)-[:USED_TOOL]->(t:ToolCall) RETURN s.id AS id, t.input AS args, t.output AS result",
        {"conversationId": conversation_id},
    )
    targets = [(s["id"], tokens(f"{s['args'] or ''} {s['result'] or ''}")) for s in steps]
    pairs = set()
    for item in keyed:
        stored = item.existing or {}
        names = [item.candidate.name, *(stored.get("aliases") or [])]
        if stored.get("name"):
            names.append(stored["name"])
        for name in names:
            pairs.update((step, item.live) for step in attribute(name, targets).mentions)
    links = [{"stepId": step, "entityId": entity} for step, entity in sorted(pairs)]
    return [(Q.Workbench.INFLUENCE, {"links": links, "source": "extract", "now": memory._now()})] if links else []


async def successful_runs(memory: Memory, run_ids: Sequence[str]) -> set[str]:
    """Only the newest human or, failing that, conclusive judge verdict counts."""
    successes = set()
    for ids in batches(run_ids):
        rows = await memory._read(verdict_query("outcome"), {"ids": ids})
        successes.update(row["id"] for row in rows if row["effective"] == "success")
    return successes


async def validate_influenced(memory: Memory, scope: Scope, ids: Sequence[str]) -> list[str]:
    """The same entity visibility as the public reader, before the first write."""
    if isinstance(ids, str):
        raise TypeError("influenced must be a sequence of ids")
    missing = []
    for entity_id in dict.fromkeys(ids):
        try:
            await memory.long_term.get_entity(scope, entity_id)
        except (NotFoundError, VisibilityError):
            missing.append(entity_id)
    if missing:
        raise NotFoundError(f"unknown influenced entities {missing}")
    return list(dict.fromkeys(ids))


async def validate_messages(memory: Memory, scope: Scope, messages: Sequence[Any]) -> None:
    ids = set()
    for message in messages:
        if message.token_count is not None:
            check_count(message.token_count, "token_count", minimum=0)
        if message.after_step_id is not None:
            ids.add(required_id(message.after_step_id, "after_step_id"))
    if ids:
        rows = await memory._read(
            "MATCH (c:Conversation {id: $conversationId})-[:HAS_TRACE]->(:ReasoningTrace)-[:HAS_STEP]->(s:AgentStep) "
            "WHERE s.id IN $ids AND c.space = $space RETURN s.id AS id",
            {"conversationId": scope.conversation_id, "space": "user:" + scope.user_id, "ids": sorted(ids)},
        )
        missing = ids.difference(row["id"] for row in rows)
        if missing:
            raise NotFoundError(f"steps not in the conversation: {sorted(missing)}")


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




def _states(config: Any, cursors: Sequence[dict], last: int | None) -> dict[str, str]:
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
    fallback = {}
    for row in await memory._read(trace_query(text), {"ids": ids}):
        fallback.setdefault(row["id"], row)
    return fallback


async def cursors_for(memory: Memory, ids: list[str]) -> dict[str, list[dict]]:
    cursors = defaultdict(list)
    if any(getattr(memory.config, stage).enabled for stage in WRITE_STAGES):
        for row in await memory._read(_CURSORS, {"ids": ids}):
            cursors[row["id"]].append(row)
    return cursors


async def _summaries(memory: Memory, scope: Scope, runs: list[dict]) -> list[RunSummary]:
    return [summary for summary, _ in await _summary_rows(memory, scope, runs)]


async def _summary_rows(memory: Memory, scope: Scope, runs: list[dict]) -> list[tuple[RunSummary, dict | None]]:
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
    stats = {r["id"]: r for r in await memory._read(_SUMMARY_COUNTS, {"ids": ids})}
    fallback = await completed_traces(memory, ids, text=True)
    cursors = await cursors_for(memory, ids)
    batch = {r["id"]: r for r in await memory._read(verdict_query("summary"), {"ids": ids})}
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
            success=c.get("success", trace.get("success")), extraction_state=_states(memory.config, cursors[identifier], count["last"]),
            kind=c.get("kind") if text else None, subject=c.get("subject") if text else None,
            task=c.get("task", trace.get("task")) if text else None, outcome=c.get("outcome", trace.get("outcome")) if text else None,
            first_user_message=count["firstMessage"] if text else None,
            effective_verdict=verdict["value"] if verdict else None, verdict_score=verdict["score"] if verdict else None,
            verdict_count=row.get("n", 0),
        )
        result.append((summary, verdict))
    return result


async def _transcript(memory: Memory, conversation_id: str) -> tuple[TranscriptItem, ...]:
    params = {"conversationId": conversation_id}
    messages = await memory._read(Q.Workbench.RUN_MESSAGES, params)
    steps = {}
    for row in await memory._read(Q.Workbench.RUN_STEPS, params):
        entry = steps.setdefault(row["id"], {**row, "toolCalls": []})
        if row.get("toolId") is not None:
            call = row["tool"]
            entry["toolCalls"].append({prop: call.get(prop) for prop in (
                "id", "stepId", "toolName", "input", "output", "status", "durationMs", "error", "createdAt", "payloadFormat",
            )})
    anchors = {}
    for i, message in enumerate(messages):
        anchors.setdefault(message.get("afterStepId"), i)
    before = defaultdict(list)
    for row in steps.values():
        step = Step.from_row(row)
        index = anchors.get(step.id)
        if index is None:
            index = next((i for i, msg in enumerate(messages) if msg["createdAt"] >= step.created_at), len(messages))
        before[index].append(TranscriptItem("step", step.created_at, step=step))
    result = []
    for i, row in enumerate(messages):
        result.extend(before[i])
        result.append(TranscriptItem("message", row["createdAt"], message=Message.from_row(row)))
    result.extend(before[len(messages)])
    return tuple(result)


_RUN_FIELDS = ("task", "kind", "subject", "outcome", "success")
RUN_EDIT_FIELDS = (*_RUN_FIELDS, "startedAt", "completedAt", "durationMs")


def run_edit(fields: Mapping, started: datetime | None, completed: datetime | None,
             *, previous: Mapping | None = None) -> dict:
    """Apply public edits to a run and derive duration from the resulting times."""
    props = dict(previous or {})
    props.update({k: fields[k] if k == "success" else _text_arg(fields[k], k)
                  for k in _RUN_FIELDS if fields.get(k) is not None})
    if started is not None:
        props["startedAt"] = started
    if completed is not None:
        props["completedAt"] = completed
    if props.get("startedAt") and props.get("completedAt"):
        props["durationMs"] = (props["completedAt"] - props["startedAt"]) // timedelta(milliseconds=1)
    return props


class RunsMemory(RunAggregates):
    """Record, inspect and assign one run per conversation."""

    def __init__(self, memory: Memory) -> None:
        self._m = memory

    @local_write(target=ConversationTarget(), defaults=GeneratedFields(time="started_at"))
    async def start(self, scope: Scope, *, task: str | None = None, kind: str | None = None,
                    subject: str | None = None, started_at: datetime | None = None) -> Run:
        """Create or update a run without closing its conversation."""
        return await self._save(scope, started_at, None, False, dict(task=task, kind=kind, subject=subject))

    @local_write(target=ConversationTarget(), defaults=GeneratedFields(time="completed_at"))
    async def complete(self, scope: Scope, *, task: str | None = None, outcome: str | None = None,
                       success: bool | None = None, started_at: datetime | None = None,
                       completed_at: datetime | None = None) -> Run:
        """Complete a run, also creating it if needed."""
        if success is not None and not isinstance(success, bool):
            raise TypeError("success must be a bool or None")
        return await self._save(scope, started_at, completed_at, True, dict(task=task, outcome=outcome, success=success))

    async def _save(self, scope: Scope, started: datetime | None, completed: datetime | None,
                    finish: bool, fields: dict) -> Run:
        if not scope.user_id:
            raise VisibilityError("write permission required on user space")
        if isinstance(scope, _SessionScope):
            check(scope, "write", "user:" + scope.user_id)
        cid = _conversation(scope)
        _aware(started, "started_at")
        _aware(completed, "completed_at")
        fields = run_edit(fields, None, None)
        earliest = min((v for v in (started, completed) if v is not None), default=None)
        async with self._m._serial("conversation:" + cid), self._m._scoped_write(scope, earliest) as commit:
            now = self._m._now()
            ops = await ensure_conversation(self._m._read, scope, now, agents=True)
            visible_child = "WHERE m.space = c.space " if self._m.config.local.enabled else ""
            rows = await self._m._read(
                "MATCH (c:Conversation {id: $conversationId}) OPTIONAL MATCH (c)-[:HAS_MESSAGE]->(m:Message) "
                + visible_child + "RETURN c.agentId AS agent, coalesce(c.startedAt, c.createdAt) AS start, c.completedAt AS finish, "
                "min(m.createdAt) AS firstAt, max(m.createdAt) AS lastAt, sum(coalesce(m.tokenCount, 0)) AS tokens",
                {"conversationId": cid},
            )
            stored = rows[0] if rows else {}
            start = started or stored.get("start") or now
            end = (completed or now) if finish else stored.get("finish")
            if finish and started is None and self._m.config.outbox.enabled:
                # The journal captured the finish before the first database read.
                # A caller-timed first message can precede conversation creation.
                start = stored.get("start") or end
                if stored.get("firstAt"):
                    start = min(start, stored["firstAt"])
            if started and stored.get("firstAt") and started > stored["firstAt"]:
                raise ConflictError("started_at is after the first message")
            if end and (end < start or (stored.get("lastAt") and end < stored["lastAt"])):
                raise ConflictError("completed_at is before the start or last message")
            props = run_edit({}, start, end, previous=fields)
            props.update(updatedAt=now, tokenCount=stored.get("tokens", 0))
            if finish:
                props["summarizeRequestedAt"] = now
                from neo4j_agent_memory.namespaces.agents import agent_record
                from neo4j_agent_memory.namespaces.verdicts import requested

                agent = scope.agent_id or stored.get("agent")
                record = await agent_record(self._m, agent) if agent else None
                if record and record.get("judgeOnComplete"):
                    props.update(await requested(self._m, cid, now))
            ops.append((Q.Workbench.RUN_UPDATE, {"conversationId": cid, "props": props}))
            effects = WriteEffects(completed_run_start=start) if finish else None
            await commit(ops, effects=effects)
        result = await self.get(scope)
        if result is None:
            raise ScopeError("run is no longer available")
        return result

    @local_read
    async def get(self, scope: Scope, *, conversation_id: str | None = None) -> Run | None:
        """Return the run and its transcript in conversation order."""
        cid = run_id(scope, conversation_id)
        rows = (await select_runs(self._m, scope, cid)).rows
        if not rows:
            if isinstance(scope, _SessionScope):
                raise NotFoundError("run not found")
            return None
        [summary] = await _summaries(self._m, scope, rows)
        return Run(**asdict(summary), transcript=await _transcript(self._m, cid))

    @local_read
    async def list(self, scope: Scope, *, limit: int = 50, after: str | None = None,
                   agent_id: str | None = None) -> Page[RunSummary]:
        """List newest first with id breaking ties. The cursor contains no authority."""
        check_count(limit, "limit", maximum=1000)
        page = RunPage(limit, RunCursor.decode(after) if after is not None else None)
        selected = await select_runs(self._m, scope, page, agent_id=agent_id)
        items = await _summaries(self._m, scope, selected.rows)
        cursor = selected.next_cursor.encode() if selected.next_cursor is not None else None
        return Page(tuple(items), cursor)

    @local_unsupported
    async def assign(self, scope: Scope, conversation_ids: Sequence[str], agent_id: str) -> int:
        """Move runs to an active agent in one transaction."""
        from neo4j_agent_memory.namespaces._assign import assign
        return await assign(self._m, scope, conversation_ids, agent_id)
