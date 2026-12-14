"""Conversation-backed runs, transcripts and workbench paging."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from neo4j_agent_memory._write_batch import WriteEffects
from neo4j_agent_memory._local_policy import local_read, local_unsupported, local_write
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory._scope_filter import run_query
from neo4j_agent_memory.checks import check_count
from neo4j_agent_memory.config import WRITE_STAGES
from neo4j_agent_memory.models import Message, Page, Run, RunSummary, Step, TranscriptItem
from neo4j_agent_memory.namespaces._ids import required_id
from neo4j_agent_memory.namespaces.aggregates import RunAggregates
from neo4j_agent_memory.errors import NotFoundError, ScopeError, VisibilityError
from neo4j_agent_memory.namespaces._args import _aware, _conversation, _text_arg
from neo4j_agent_memory.namespaces._conversations import ensure_conversation
from neo4j_agent_memory.scope import Scope, _SessionScope
from neo4j_agent_memory.spaces import check, readable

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
    if not run_ids:
        return set()
    rows = await memory._read(
        "UNWIND $ids AS id MATCH (c:Conversation {id: id})-[:HAS_VERDICT]->(v:Verdict) "
        "WHERE v.source = 'human' OR v.value <> 'cannot_tell' "
        "RETURN c.id AS id, v.value AS value ORDER BY v.source, v.createdAt DESC, v.id DESC",
        {"ids": list(run_ids)},
    )
    effective = {}
    for row in rows:
        effective.setdefault(row["id"], row["value"])
    return {key for key, value in effective.items() if value == "success"}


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


def _cursor(after: str) -> dict[str, Any]:
    try:
        timestamp, identifier = after.split("|", 1)
        start = datetime.fromisoformat(timestamp)
        _aware(start, "after")
        return {"afterTime": start, "afterId": required_id(identifier, "after")}
    except (AttributeError, TypeError, ValueError):
        raise ValueError("invalid after cursor") from None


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


def _user_reads(scope: Scope, *, numbers: bool) -> dict[str, str | None]:
    result = {s.space[5:]: s.part for s in readable(scope)
              if s.space.startswith("user:") and (numbers or s.part != "numbers")}
    if not result:
        raise VisibilityError("read permission required on user run content")
    return result


async def _select(memory: Memory, scope: Scope, *, conversation_id: str | None = None,
                  limit: int = 1, after: str | None = None, agent_id: str | None = None,
                  aggregate: bool = False, text_only: bool = False, paged: bool = False) -> list[dict]:
    """Grant-derived user and agent filters run before the keyset limit."""
    listing = conversation_id is None
    users = _user_reads(scope, numbers=listing and not text_only)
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
                if not aggregate:
                    exact_users = [user for user in users if user != "*"]
        if agent_id is not None:
            check(scope, "read", "agent:" + agent_id)
        elif listing and wildcard:
            check(scope, "read", "agent:*")
    elif scope._wide == "agent":
        if agent_id is not None and scope.agent_id != agent_id:
            raise VisibilityError("read permission required on agent space")
        agent_id = scope.agent_id
    elif scope._wide != "workspace" and agent_id is not None and not aggregate:
        raise ValueError("agent_id filter requires a workspace scope")
    values: dict[str, Any] = {"excluded": sorted(await memory._forget.excluded_users())}
    if not wildcard:
        values.update({"userId": next(iter(users))} if len(users) == 1 else {"users": list(users)})
    if agent_id is not None:
        values["agentId"] = agent_id
        values["exactUsers"] = exact_users
    if listing and (not aggregate or paged):
        values["limit"] = limit
    elif not listing:
        values["conversationId"] = conversation_id
    if after is not None:
        values.update(_cursor(after))
    text = run_query(mode="get" if not listing else "aggregate" if aggregate and not paged else "list", exact=len(users) == 1, wildcard=wildcard,
                     agent=agent_id is not None, after=after is not None)
    return [row["run"] for row in await memory._read(text, values)]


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


async def _summaries(memory: Memory, scope: Scope, runs: list[dict]) -> list[RunSummary]:
    if not runs:
        return []
    users = _user_reads(scope, numbers=True)
    params = {"ids": [run["id"] for run in runs]}
    # A rejected append stays attached for retry. Its parent may still be
    # readable, so check each child's current space before counting or quoting it.
    counts = await memory._read(
        "UNWIND $ids AS id MATCH (c:Conversation {id: id}) OPTIONAL MATCH (c)-[:HAS_MESSAGE]->(m:Message) "
        "WHERE m.space = c.space WITH c, m ORDER BY m.index, m.id "
        "WITH c, count(m) AS messages, max(m.index) AS last, sum(coalesce(m.tokenCount, 0)) AS tokens, "
        "head(collect(CASE WHEN m.role = 'user' THEN m.content END)) AS firstMessage "
        "RETURN c.id AS id, messages, last, tokens, firstMessage, "
        "COUNT { (c)-[:HAS_TRACE]->(rt:ReasoningTrace)-[:HAS_STEP]->(s:AgentStep) "
        "WHERE rt.space = c.space AND s.space = c.space } AS steps, "
        "COUNT { (c)-[:HAS_TRACE]->(rt:ReasoningTrace)-[:HAS_STEP]->(s:AgentStep)-[:USED_TOOL]->(tc:ToolCall) "
        "WHERE rt.space = c.space AND s.space = c.space AND coalesce(tc.space, s.space) = c.space } AS tools",
        params,
    )
    stats = {row["id"]: row for row in counts}
    fallback = {}
    for row in await memory._read(
        "UNWIND $ids AS id MATCH (c:Conversation {id: id})-[:HAS_TRACE]->(t:ReasoningTrace) "
        "WHERE t.space = c.space AND t.completedAt IS NOT NULL "
        "RETURN c.id AS id, t.task AS task, t.outcome AS outcome, t.success AS success "
        "ORDER BY t.completedAt DESC, t.id DESC", params,
    ):
        fallback.setdefault(row["id"], row)
    cursors = defaultdict(list)
    if any(getattr(memory.config, stage).enabled for stage in WRITE_STAGES):
        for row in await memory._read(
            "MATCH (p:PipelineMeta) WHERE p.conversationId IN $ids AND p.stage IS NOT NULL "
            "RETURN p.conversationId AS id, properties(p) AS cursor", params,
        ):
            cursors[row["id"]].append(row["cursor"])
    from neo4j_agent_memory.namespaces.verdicts import choose, history

    batch = await history(memory, params["ids"])
    result = []
    for c in runs:
        identifier = c["id"]
        count = stats[identifier]
        verdict = choose(batch[identifier])
        text = users.get(c["userId"], users.get("*")) != "numbers"
        trace = fallback.get(identifier, {})
        result.append(RunSummary(
            id=identifier, user_id=c["userId"], agent_id=c.get("agentId") or "",
            started_at=c.get("startedAt") or c["createdAt"], completed_at=c.get("completedAt"),
            duration_ms=c.get("durationMs"), token_count=count["tokens"], message_count=count["messages"],
            step_count=count["steps"], tool_call_count=count["tools"],
            success=c.get("success", trace.get("success")), extraction_state=_states(memory.config, cursors[identifier], count["last"]),
            kind=c.get("kind") if text else None, subject=c.get("subject") if text else None,
            task=c.get("task", trace.get("task")) if text else None, outcome=c.get("outcome", trace.get("outcome")) if text else None,
            first_user_message=count["firstMessage"] if text else None,
            effective_verdict=verdict.value if verdict else None, verdict_score=verdict.score if verdict else None,
            verdict_count=len(batch[identifier]),
        ))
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

    @local_write(target=("Conversation", "conversation_id"), generated=(None, "started_at"))
    async def start(self, scope: Scope, *, task: str | None = None, kind: str | None = None,
                    subject: str | None = None, started_at: datetime | None = None) -> Run:
        """Create or update a run without closing its conversation."""
        return await self._save(scope, started_at, None, False, dict(task=task, kind=kind, subject=subject))

    @local_write(target=("Conversation", "conversation_id"), generated=(None, "completed_at"))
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
                raise ValueError("started_at is after the first message")
            if end and (end < start or (stored.get("lastAt") and end < stored["lastAt"])):
                raise ValueError("completed_at is before the start or last message")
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
            effects = WriteEffects(journal_args={"started_at": start}) if finish else None
            await commit(ops, effects=effects)
        result = await self.get(scope)
        if result is None:
            raise ScopeError("run is no longer available")
        return result

    @local_read
    async def get(self, scope: Scope, *, conversation_id: str | None = None) -> Run | None:
        """Return the run and its transcript in conversation order."""
        cid = run_id(scope, conversation_id)
        rows = await _select(self._m, scope, conversation_id=cid)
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
        rows = await _select(self._m, scope, limit=limit + 1, after=after, agent_id=agent_id)
        items = await _summaries(self._m, scope, rows[:limit])
        cursor = f"{items[-1].started_at.isoformat()}|{items[-1].id}" if len(rows) > limit else None
        return Page(tuple(items), cursor)

    @local_unsupported
    async def assign(self, scope: Scope, conversation_ids: Sequence[str], agent_id: str) -> int:
        """Move runs to an active agent in one transaction."""
        from neo4j_agent_memory.namespaces._assign import assign
        return await assign(self._m, scope, conversation_ids, agent_id)
