"""`memory.reasoning`: traces, steps, tool calls and decisions (moved from `neo4j_agent_memory.memory`)."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from typing import TYPE_CHECKING, Any, Mapping, Protocol, Sequence

from neo4j_agent_memory._write_batch import WriteEffects
from neo4j_agent_memory._local_policy import local_read, local_unsupported, local_write
from neo4j_agent_memory import keys
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.checks import check_count
from neo4j_agent_memory.errors import NotFoundError, ScopeError
from neo4j_agent_memory.models import (
    Decision,
    SearchResult,
    Step,
    TOOL_CALL_STATUSES,
    ToolCall,
    ToolCallStatus,
    ToolStats,
    Trace,
    PAYLOAD_JSON,
    encode_json,
)
from neo4j_agent_memory.namespaces._args import _aware, _conversation, _list_arg, _text_arg
from neo4j_agent_memory.namespaces._conversations import check_agent, ensure_conversation, refuse_foreign_conversation
from neo4j_agent_memory.namespaces._ids import (
    STEP, TOOL_CALL, TRACE, IdKind, RecordIO, Values, caller_id, check_held, required_id, write_once,
)
from neo4j_agent_memory.schema.v1 import RULE_LABEL
from neo4j_agent_memory.scope import Scope, _SessionScope

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory


class _Valued(Protocol):
    """A member of another enumeration, or anything else that carries its status as `value`."""

    @property
    def value(self) -> object: ...


def _status(status: ToolCallStatus | str | _Valued) -> str:
    """The one place a tool call's status becomes the value stored: a ToolCallStatus, its value, or
    an object whose `value` is one (a member of another enumeration), which is accepted too."""
    value = getattr(status, "value", status)
    if value not in TOOL_CALL_STATUSES:
        raise ValueError(f"status must be one of {sorted(TOOL_CALL_STATUSES)}, got {value!r}")
    return ToolCallStatus(value).value


class ReasoningMemory:
    """Reasoning traces, their steps and tool calls, and the decisions an agent makes in them."""

    def __init__(self, memory: Memory) -> None:
        self._m = memory
        self._io = RecordIO(memory._read, memory._serial)

    @local_write(target=("ReasoningTrace", "trace_id"), generated=("trace_id", "started_at"))
    async def start_trace(
        self,
        scope: Scope,
        task: str,
        *,
        session_id: str | None = None,
        trace_id: str | None = None,
        started_at: datetime | None = None,
    ) -> Trace:
        """Start a trace in the scope's conversation, creating it on first use.

        With `trace_id`, a trace of the scope with that id, task, conversation and (when given)
        `started_at` is returned as stored and nothing is written; one with other values raises
        IdConflictError, and an id another scope holds raises ScopeError, before anything is
        written. `session_id` belongs to the conversation, not to the trace: on a replay it is
        compared too, when one is given, and a different one raises IdConflictError (`None` is
        compared with nothing, and leaves the conversation's as it is).
        `started_at` is when the trace started (now by default)."""
        self._m._writable()
        scope._check_write(self._m.config)
        _conversation(scope)
        _aware(started_at, "started_at")
        trace_id = caller_id(trace_id, "trace_id")
        # The trace stores no session_id of its own: the conversation's is what a replay compares,
        # when the caller gave one (`None` is not "clear it", so it is compared with nothing).
        given = {"conversationId": scope.conversation_id, "task": task}
        if session_id is not None:
            given["sessionId"] = session_id
        values = Values(given, {"startedAt": started_at})
        async with self._m._scoped_write(scope, started_at) as commit:

            async def send(statement: str, new_id: str) -> None:
                # Another user's conversation is refused before the task is embedded; the write's own
                # guard still refuses one another user created meanwhile (nothing written; ScopeError below).
                await refuse_foreign_conversation(self._m._read, scope)
                now = self._m._now()
                trace = {
                    "task": task,
                    "taskEmbedding": (await self._m._embed([task]))[0],
                    "workspaceId": scope.workspace_id,
                    "startedAt": started_at or now,
                    "updatedAt": now,
                }
                params = {**scope.params(), "sessionId": session_id, "now": now, "traceId": new_id, "trace": trace}
                if self._m.config.agents.enabled:
                    statement = Q.TRACE_CREATE_AGENT if statement == Q.TRACE_CREATE else Q.TRACE_WRITE_AGENT
                    params["agentId"] = scope.agent_id or ""
                async with self._m._serial(f"conversation:{scope.conversation_id}"):  # the write may create it
                    await commit([(statement, params)])

            _, row = await write_once(self._io, scope, TRACE, trace_id, values, send,
                                      lambda new_id: self._row(Q.TRACE_GET, {**scope.params(), "traceId": new_id}))
            if row is None:
                raise ScopeError(f"conversation {scope.conversation_id} belongs to another scope")
            return Trace.from_row(row)

    @local_write(target=("AgentStep", "step_id"), generated=("step_id", "created_at"))
    async def add_step(
        self,
        scope: Scope,
        trace_id: str,
        *,
        thought: str | None = None,
        action: str | None = None,
        observation: str | None = None,
        step_id: str | None = None,
        created_at: datetime | None = None,
        influenced: Sequence[str] = (),
    ) -> Step:
        """Add the next step; step numbers increase from 1 within a trace.

        With `step_id`, a step of the scope with that id, trace, `thought`, `action`,
        `observation` and (when given) `created_at` is returned as stored and nothing is written;
        one with other values raises IdConflictError, and an id another scope holds raises
        ScopeError, before anything is written. `created_at` is when the step was taken (now by
        default)."""
        self._m._writable()
        _aware(created_at, "created_at")
        if influenced:
            if not self._m.config.agents.enabled:
                from neo4j_agent_memory.errors import ConfigError
                raise ConfigError("influenced requires agents.enabled")
            from neo4j_agent_memory.namespaces.runs import validate_influenced
            influenced = await validate_influenced(self._m, scope, influenced)
        step_id = caller_id(step_id, "step_id")
        step = {"reasoning": thought, "actionTaken": action, "result": observation}
        values = Values({"traceId": trace_id, **step}, {"createdAt": created_at})
        async with self._m._scoped_write(scope, created_at) as commit:

            async def send(statement: str, new_id: str) -> None:
                now = self._m._now()
                params = {**scope.params(), "traceId": trace_id, "stepId": new_id, "now": now,
                          "step": {**step, "createdAt": created_at or now}}
                async with self._m._serial(f"trace:{trace_id}"):  # the write reads the highest step number, then writes
                    ops = [(statement, params)]
                    if influenced:
                        links = [{"stepId": new_id, "entityId": entity} for entity in influenced]
                        ops.append((Q.Workbench.INFLUENCE, {"links": links, "source": "caller", "now": now}))
                    written = ("MATCH (:AgentStep {id:$writtenId, traceId:$parentId})",
                               {"writtenId": new_id, "parentId": trace_id})
                    await commit(ops, effects=WriteEffects(success=written))

            await check_agent(self._m._read, scope, Q.TRACE_AGENT, {**scope.params(), "traceId": trace_id})
            _, row = await write_once(self._io, scope, STEP, step_id, values, send,
                                      lambda new_id: self._row(Q.STEP_GET, {**scope.params(), "stepId": new_id}))
            if row is None:
                raise NotFoundError(f"no trace {trace_id} in this scope")
            return Step.from_row(row)

    @local_write(target=("ToolCall", "tool_call_id"), generated=("tool_call_id", "created_at"))
    async def record_tool_call(
        self,
        scope: Scope,
        step_id: str,
        tool_name: str,
        arguments: Any,
        *,
        result: Any = None,
        status: ToolCallStatus | str | _Valued = "success",
        duration_ms: int | None = None,
        error: str | None = None,
        tool_call_id: str | None = None,
        created_at: datetime | None = None,
    ) -> ToolCall:
        """Record a tool call on a step. Arguments and result are stored as JSON; `status` is a
        `ToolCallStatus` or its value (a member of another enumeration is read by its value).

        With `tool_call_id`, a tool call of the scope with that id, step, tool name, arguments,
        result, status, duration, error and (when given) `created_at` is returned as stored and
        nothing is written; one with other values raises IdConflictError, and an id another scope
        holds raises ScopeError, before anything is written. `created_at` is when the call was
        made (now by default)."""
        self._m._writable()
        status = _status(status)
        _aware(created_at, "created_at")
        tool_call_id = caller_id(tool_call_id, "tool_call_id")
        call = {
            "toolName": tool_name,
            "input": encode_json(arguments),
            "output": encode_json(result),
            "payloadFormat": PAYLOAD_JSON,
            "status": status,
            "durationMs": duration_ms,
            "error": error,
        }
        values = Values({"stepId": step_id, **call}, {"createdAt": created_at})
        async with self._m._scoped_write(scope, created_at) as commit:

            async def send(statement: str, new_id: str) -> None:
                now = self._m._now()
                params = {**scope.params(), "stepId": step_id, "toolCallId": new_id, "now": now,
                          "toolCall": {**call, "createdAt": created_at or now}}
                async with self._m._serial(f"tool:{tool_name}"):  # the write may create the shared Tool node
                    written = ("MATCH (:ToolCall {id:$writtenId, stepId:$parentId})",
                               {"writtenId": new_id, "parentId": step_id})
                    await commit([(statement, params)], effects=WriteEffects(success=written))

            await check_agent(self._m._read, scope, Q.STEP_AGENT, {**scope.params(), "stepId": step_id})
            _, row = await write_once(self._io, scope, TOOL_CALL, tool_call_id, values, send,
                                      lambda new_id: self._row(Q.TOOL_CALL_GET, {**scope.params(), "toolCallId": new_id}))
            if row is None:
                raise NotFoundError(f"no step {step_id} in this scope")
            return ToolCall.from_row(row)

    @local_write(target=("ReasoningTrace", "trace_id"), generated=(None, "completed_at"))
    async def complete_trace(
        self,
        scope: Scope,
        trace_id: str,
        *,
        outcome: str | None = None,
        success: bool | None = None,
        completed_at: datetime | None = None,
    ) -> Trace:
        """Record that the trace ended. The trace must be the scope user's: like every id that
        names a record to act on (`add_step`'s trace, `record_tool_call`'s step), another user's
        is "no trace in this scope", NotFoundError.

        Without `completed_at` (now), a trace completed before is completed again with these
        values. With it the completion is replayable: a trace completed with the same outcome,
        success and time is returned as stored and nothing is written; one completed with other
        values raises IdConflictError before anything is written. The write is conditional, so
        of two programs completing one trace at the same moment exactly one wins: the other
        reads the winner's values back and raises IdConflictError."""
        self._m._writable()
        _aware(completed_at, "completed_at")
        replay = Values({"outcome": outcome, "success": success}, {"completedAt": completed_at})
        async with self._m._scoped_write(scope, completed_at) as commit:
            missing = NotFoundError(f"no trace {trace_id} in this scope")
            params = {**scope.params(), "traceId": trace_id}
            await check_agent(self._m._read, scope, Q.TRACE_AGENT, params)
            async with self._m._serial(f"trace:{trace_id}"):
                if completed_at is not None:
                    found = await self._row(Q.TRACE_GET, params)
                    if found is None:
                        raise missing
                    if found["completedAt"] is not None:
                        check_held(replay, IdKind.TRACE, trace_id, found)
                        return Trace.from_row(found)
                # The caller's time, when given, is the time of this write: the trace's updatedAt too.
                # Then the write takes the trace's lock first (TRACE_COMPLETE_LOCK) and re-checks
                # under it (TRACE_COMPLETE_REPLAY): only a trace that is not completed, or completed
                # with these values, is written, so of two writers completing one trace at the same
                # moment exactly one wins. Without a `completed_at` the write is the replace it was.
                now = completed_at or self._m._now()
                completion = {**params, "outcome": outcome, "success": success, "now": now}
                statements = [(Q.TRACE_COMPLETE, completion)]
                if completed_at is not None:
                    statements = [(Q.TRACE_COMPLETE_LOCK, params), (Q.TRACE_COMPLETE_REPLAY, completion)]
                written = (
                    "MATCH (written:ReasoningTrace {id:$writtenId, completedAt:$writtenAt}) "
                    "WHERE (written.success=$ok OR (written.success IS NULL AND $ok IS NULL)) "
                    "AND (written.outcome=$outcome OR (written.outcome IS NULL AND $outcome IS NULL))",
                    {"writtenId": trace_id, "writtenAt": now, "ok": success, "outcome": outcome},
                )
                await commit(statements, effects=WriteEffects(success=written))
            row = await self._row(Q.TRACE_GET, params)
            if row is None:
                raise missing
            if completed_at is not None:
                check_held(replay, IdKind.TRACE, trace_id, row)
            return Trace.from_row(row)

    @local_read
    async def get_trace_with_steps(self, scope: Scope, trace_id: str) -> Trace | None:
        reader = ReasoningMemory(self._m._reader(scope, ("trace",)))
        return await self._m._read_scope(scope, lambda: reader._trace_with_steps(scope, trace_id), hidden=None)

    async def _trace_with_steps(self, scope: Scope, trace_id: str) -> Trace | None:
        found = await self._get(scope, trace_id)
        if found is None:
            return None
        rows = await self._m._read(Q.TRACE_STEPS, {**scope.params(), "traceId": trace_id})
        return replace(found, steps=tuple(Step.from_row(row) for row in rows))

    @local_read
    async def list_traces(self, scope: Scope, *, limit: int = 100) -> list[Trace]:
        """The user's traces, newest first; only the conversation's when the scope has one."""
        check_count(limit, "limit", minimum=0)
        rows = await self._m._read_scoped(scope, Q.TRACES_LIST, {**scope.params(), "limit": limit})
        return [Trace.from_row(row) for row in rows]

    @local_read
    async def get_tool_stats(self, scope: Scope, tool_name: str | None = None) -> list[ToolStats]:
        """Usage per tool, counted from the scope's tool calls: the user's, and only the
        conversation's when the scope has one."""
        rows = await self._m._read_scoped(scope, Q.TOOL_STATS, {**scope.params(), "toolName": tool_name})
        return [ToolStats.from_row(row) for row in rows]

    @local_read
    async def get_similar_traces(
        self, scope: Scope, task: str, *, limit: int = 5, success_only: bool = True
    ) -> SearchResult:
        """Traces whose task matches this one by keywords or embedding. Without an
        embedder the vector leg is skipped and the fulltext leg still runs."""
        return await self._m._search("trace", task, scope, limit=limit, success_only=success_only)

    @local_write(target=("Statement", "decision_id"), generated=("decision_id", None))
    async def record_decision(
        self,
        scope: Scope,
        *,
        chosen: str,
        alternatives: Sequence[str] = (),
        reason: str | None = None,
        text: str | None = None,
        outcome: str | None = None,
        based_on: Sequence[str] = (),
        entities: Sequence[str] = (),
        rules: Sequence[str] = (),
        precedent: str | None = None,
        trace_id: str | None = None,
        decision_id: str | None = None,
        level: str | None = None, by: str | None = None,
    ) -> Decision:
        """Record a decision of the scope's user (ADR 0098), with what it was based on
        (`based_on`: ids of the user's messages, statements, agent steps or tool calls),
        the entities it is about, the policy rules that governed it and the precedent it
        followed, in one transaction, after checking every id belongs to the scope's user.
        Recording again with the same `decision_id` replaces the decision: fields left out are
        cleared and its links replaced, so pass every field again (`set_decision_outcome`
        changes the outcome alone). Without a `trace_id`, a conversation in the scope is created
        on first use, and one of another scope is refused before anything is written."""
        self._m._writable()
        space = scope._statement_space(self._m.config, level)
        placement = scope._statement_properties(space) if self._m.config.agents.enabled else {}
        chosen = _text_arg(chosen, "chosen")
        if not chosen:
            raise ValueError("chosen must be a non-empty string")
        reason, text, outcome = (_text_arg(v, n) for v, n in ((reason, "reason"), (text, "text"), (outcome, "outcome")))
        precedent, trace_id = _text_arg(precedent, "precedent"), _text_arg(trace_id, "trace_id")
        decision_id = caller_id(decision_id, "decision_id")
        alternatives = _list_arg(alternatives, "alternatives", fold=True)
        based_on, entities, rules = (_list_arg(v, n) for v, n in ((based_on, "based_on"), (entities, "entities"), (rules, "rules")))
        if precedent is not None and precedent == decision_id:
            raise ValueError("a decision cannot be its own precedent")
        supplied_id = decision_id is not None
        decision_id = decision_id or keys.new_id()
        placed = self._m.config.agents.enabled
        async with self._m._serial(f"statement:{decision_id}"), self._m._scoped_write(scope) as commit:
            if text is None:
                text = "Chose " + chosen
                if alternatives:
                    text += " over " + ", ".join(alternatives)
                if reason:
                    text += " because " + reason
                text += "."

            held = await self._recorded_decision(scope, decision_id, space) if supplied_id else None
            grounding = await self._owned_sources(scope, decision_id, based_on)
            await self._owned_entities(Scope("") if self._m.config.agents.enabled else scope, entities)
            await self._owned_statements(scope, rules, RULE_LABEL, "is not a policy rule")
            if precedent is not None:
                await self._owned_statements(scope, [precedent], "Decision", "is not a decision")
            conversation_id = scope.conversation_id
            if trace_id is not None:
                await check_agent(self._m._read, scope, Q.TRACE_AGENT, {**scope.params(), "traceId": trace_id})
                trace = await self._get(scope, trace_id)
                if trace is None:
                    raise ScopeError(f"no trace {trace_id} in this scope")
                if scope.conversation_id is not None and trace.conversation_id != scope.conversation_id:
                    raise ScopeError(f"trace {trace_id} is not in this scope's conversation")
                conversation_id = trace.conversation_id

            now = self._m._now()
            conversation = await ensure_conversation(
                self._m._read, scope, now, agents=self._m.config.agents.enabled,
            ) if trace_id is None else []
            embedding = (await self._m._embed([text]))[0]
            props = {
                **placement, "text": text, "chosen": chosen, "alternatives": list(alternatives), "reason": reason, "outcome": outcome,
                "status": "decided", "conversationId": conversation_id, "traceId": trace_id, "embedding": embedding,
                "precedentCheckedAt": now if precedent is not None else None,
            }
            user = scope.params()
            if placement:
                user["userId"] = None
            one = {**user, "id": decision_id}
            candidate = keys.mint("explicit", scope=scope, by=by)
            if placed:
                candidate["space"] = space
                if held:
                    candidate["identifier"] = held["identifier"]
            record = Q.PlacedDecision.RECORD if placed else Q.DECISION_RECORD
            # A replay binds its local identity to this same candidate before
            # commit. Read back the identifier that was actually written.
            candidate.update(one, now=now, props=props)
            ops: list[tuple[str, Mapping[str, Any]]] = [
                *conversation,
                (record, candidate),
                (Q.DECISION_UNLINK_OWN, one),
                (Q.DECISION_UNLINK_FOLLOWERS, one),
            ]
            for label, ids in grounding.items():
                links = [{"sourceId": decision_id, "targetId": i, "props": {"sourceType": label, "role": "based_on"}} for i in ids]
                ops.append((Q.RECORDED_DECISION_GROUNDING_WRITE[label], {"links": links}))
            if entities:
                ops.append((Q.ABOUT_WRITE, {"links": [{"statementId": decision_id, "entityId": e} for e in entities]}))
            if rules:
                ops.append((Q.DECISION_RULES_WRITE, {"links": [{"decisionId": decision_id, "ruleId": r} for r in rules]}))
            if precedent is not None:
                ops.append((Q.DECISION_EXPLICIT_PRECEDENT_WRITE, {**user, "id": decision_id, "precedentId": precedent}))
            try:
                await commit(ops, effects=WriteEffects(revision=("Statement", candidate)))
            except Exception:
                if placed and supplied_id:
                    # Recheck a concurrent claim under the ordinary ownership
                    # rules. Never return a driver's constraint detail to the loser.
                    winner = await self._recorded_decision(scope, decision_id, space)
                    if winner and winner["identifier"] != candidate["identifier"]:
                        raise ScopeError(f"decision id {decision_id} was claimed concurrently") from None
                raise
            found = await self._decisions(scope, [decision_id], space, candidate["identifier"] if placed else None)
            if not found:
                raise ScopeError(f"decision {decision_id} was not written")
            return found[0]

    @local_unsupported
    async def set_decision_outcome(self, scope: Scope, decision_id: str, outcome: str | None, *, by: str | None = None) -> Decision:
        """Set the outcome of a decision the scope recorded with `record_decision`, and nothing
        else of it; `None` clears it. A decision a write stage wrote is refused, as
        `record_decision` refuses it. An id another user's decision holds is not told from an
        unknown one: both raise NotFoundError."""
        self._m._writable()
        decision_id, outcome = required_id(decision_id, "decision_id"), _text_arg(outcome, "outcome")
        async with self._m._serial(f"statement:{decision_id}"), self._m._scoped_write(scope) as commit:
            missing = NotFoundError(f"no decision {decision_id} in this scope")
            try:
                found = await self._recorded_decision(scope, decision_id)
            except ScopeError:  # another user's decision: not told from an unknown one here
                raise missing from None
            if found is None:
                raise missing
            params = {**scope.params(), **keys.mint("explicit", scope=scope, by=by), "id": decision_id, "outcome": outcome, "now": self._m._now()}
            if found["space"] and scope._statement_properties(found["space"]):
                params["userId"] = None
            if found["space"] and found["space"].startswith("agent:"):
                params["quotaAgent"] = scope.agent_id
            identifier = found.get("identifier")
            if identifier:
                params.update(identifier=identifier, space=found["space"])
            await commit([(Q.PlacedDecision.OUTCOME if identifier else Q.DECISION_OUTCOME_SET, params)])
            result = await self._decisions(scope, [decision_id], found["space"], identifier)
            if not result:
                raise missing
            return result[0]

    @local_read
    async def get_precedents(self, scope: Scope, situation: str, *, k: int = 5) -> SearchResult:
        """Past decisions of the scope's user near this situation (ADR 0098): the
        statement legs over decisions, run by the namespaces' one search seam (`Memory._search`),
        at most `k` hits of kind `decision` with `Decision` items. Superseded decisions are not
        left out. Each hit's decision comes from the search itself, so every hit it found is
        returned and nothing is read after it (ADR 0256)."""
        if not isinstance(situation, str):
            raise TypeError(f"situation must be a string, got {type(situation).__name__}")
        check_count(k, "k")
        return await self._m._search("decision", situation, scope, limit=k)

    async def _decisions(self, scope: Scope, ids: Sequence[str], space: str | None = None,
                         identifier: str | None = None) -> list[Decision]:
        if identifier is not None:
            params = {"id": ids[0], "identifier": identifier, "space": space, "boundUserId": scope.user_id}
            rows = await self._m._read(Q.PlacedDecision.READ, params)
            personal = "user:" + scope.user_id
            if isinstance(scope, _SessionScope):
                from neo4j_agent_memory.spaces import readable

                if not any(s.space in (personal, "user:*") and s.part is None for s in readable(scope)):
                    return [Decision.from_row(row) for row in rows]
            query = Q.PlacedDecision.LINKS
            params["personalSpace"] = personal
        else:
            params = {**scope.params(), "ids": list(ids)}
            rows = await self._m._read(Q.DECISIONS_BY_ID, params)
            query = Q.DECISION_LINKS
        links: dict[str, list[dict[str, Any]]] = {}
        for link in await self._m._read(query, params):
            links.setdefault(link["decisionId"], []).append(link)
        return [Decision.from_row(row, links.get(row["id"], ())) for row in rows]

    async def _recorded_decision(
        self, scope: Scope, decision_id: str, space: str | None = None,
    ) -> dict[str, Any] | None:
        """The stored row of the decision this scope recorded under `decision_id`, or None when
        the id is free. Raises for an id that names anything else: another user's statement, a
        statement of another kind, or a decision a write stage wrote."""
        query = Q.PlacedDecision.EXISTING if self._m.config.agents.enabled else Q.DECISION_EXISTING
        rows = await self._m._read(query, {"id": decision_id})
        if not rows:
            return None
        row = rows[0]
        owner = row["space"] or ("user:" + row["userId"] if row["userId"] else "org:")
        if row["boundUserId"] not in (None, scope.user_id):
            raise ScopeError(f"decision id {decision_id} cannot be recorded in this scope")
        if space is not None:
            permitted = (space,)
        elif self._m.config.agents.enabled:
            from neo4j_agent_memory.session import _decision_spaces

            permitted = _decision_spaces(scope, owner=owner)
        else:
            permitted = (scope._statement_space(self._m.config, None),)
        if owner not in permitted:
            raise ScopeError(f"decision id {decision_id} cannot be recorded in this scope")
        if "Decision" not in (row["labels"] or ()):
            raise ValueError(f"{decision_id} is a statement of another kind, not a decision")
        if row["origin"] is not None or row["distilled"]:
            raise ValueError(f"decision {decision_id} was written by a write stage; "
                             "only decisions record_decision recorded can be changed")
        return row

    async def _owned_sources(self, scope: Scope, decision_id: str, ids: Sequence[str]) -> dict[str, list[str]]:
        """`based_on` ids by their label, every one the scope user's."""
        if not ids:
            return {}
        if decision_id in ids:
            raise ValueError("a decision cannot be based on itself")
        params = {**scope.params(), "ids": list(ids)}
        found: dict[str, str] = {}
        for label, cypher in (("Message", Q.OWNED_MESSAGES), ("Statement", Q.OWNED_STATEMENTS),
                              ("AgentStep", Q.OWNED_AGENT_STEPS), ("ToolCall", Q.OWNED_TOOL_CALLS)):
            for row in await self._m._read(cypher, params):
                if row["id"] in found:
                    raise ValueError(f"id {row['id']} names both a {found[row['id']]} and a {label}; give another id")
                found[row["id"]] = label
        missing = [i for i in ids if i not in found]
        if missing:
            raise ScopeError(f"no message, statement, agent step or tool call {missing} in this scope")
        out: dict[str, list[str]] = {}
        for i in ids:
            out.setdefault(found[i], []).append(i)
        return out

    async def _owned_rows(self, scope: Scope, ids: Sequence[str], cypher: str, noun: str) -> dict[str, dict[str, Any]]:
        """The scope's rows for `ids`, by id, read with `cypher`; ScopeError naming `noun` for any
        id the scope does not own. Nothing is read for no ids."""
        if not ids:
            return {}
        rows = {row["id"]: row for row in await self._m._read(cypher, {**scope.params(), "ids": list(ids)})}
        missing = [i for i in ids if i not in rows]
        if missing:
            raise ScopeError(f"no {noun} {missing} in this scope")
        return rows

    async def _owned_entities(self, scope: Scope, ids: Sequence[str]) -> None:
        rows = await self._owned_rows(scope, ids, Q.OWNED_ENTITIES, "entity")
        for i in ids:
            merged = rows[i]["mergedInto"]
            if merged:
                raise ValueError(f"entity {i} was merged into {merged}; record {merged} instead")

    async def _owned_statements(self, scope: Scope, ids: Sequence[str], label: str, wrong: str) -> None:
        rows = await self._owned_rows(scope, ids, Q.OWNED_STATEMENTS, "statement")
        for i in ids:
            if label not in (rows[i]["labels"] or ()):
                raise ValueError(f"{i} {wrong}")

    async def _row(self, query: str, params: Mapping[str, Any]) -> dict[str, Any] | None:
        """The first row the read finds in the scope, or None."""
        rows = await self._m._read(query, params)
        return rows[0] if rows else None

    async def _get(self, scope: Scope, trace_id: str) -> Trace | None:
        row = await self._row(Q.TRACE_GET, {**scope.params(), "traceId": trace_id})
        return Trace.from_row(row) if row is not None else None
