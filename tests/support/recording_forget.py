"""Predict bounded whole-user forget calls in the committed compatibility recordings."""

from __future__ import annotations

from typing import Any

from neo4j_agent_memory import queries as Q


_DIRECT_WRITES = frozenset({
    Q.MESSAGES_WRITE, Q.ENTITIES_WRITE, Q.RELATIONSHIPS_WRITE, Q.RELATED_TO_WRITE, Q.FACTS_WRITE,
    Q.PREFERENCES_WRITE, Q.TRACE_WRITE, Q.STEP_WRITE, Q.TOOL_CALL_WRITE, Q.TRACE_COMPLETE,
})


_STEPS_BY_STATEMENT = {step.statement: step for step in Q.user_forget_steps()}


def bounded_forget_statement(statement: str, *, remaining: bool = False) -> str:
    step = _STEPS_BY_STATEMENT[statement]
    return step.remaining if remaining else step.bounded


def job_lookup(user: str | None) -> list[Any]:
    return ["read", Q.FORGET_JOB, {"jobId": f"forget:{user or ''}"}]


def write_guard(ops: list[tuple[str, dict[str, Any]]]) -> list[Any]:
    queries = {cypher for cypher, _ in ops}
    if Q.CURSOR_WRITE in queries:
        cursor = next(params["cursor"] for cypher, params in ops if cypher == Q.CURSOR_WRITE)
        return [job_lookup(cursor["userId"])]
    for cypher, params in ops:
        if cypher in (Q.RELATIONSHIPS_WRITE, Q.RELATED_TO_WRITE) and Q.SAME_AS_UPDATE in queries:
            continue  # the existing resolver guard is already in the historical statement table
        if cypher in _DIRECT_WRITES or (cypher == Q.DELETE_SCOPE_SKILL_STEPS and params.get("conversationId") is not None):
            return [job_lookup(params["userId"])]
    return []


def outcome_admission(calls: list[Any]) -> list[Any]:
    """An outcome pass with work loads pending erase jobs before its first unit."""
    from support.recording_flush import _recorded_call

    out = []
    selecting = False
    for item in calls:
        call = _recorded_call(item)
        if call is not None:
            _, ops = call
            queries = {cypher for cypher, _ in ops}
            if Q.OUTCOME_TRACES in queries:
                selecting = True
            elif selecting and queries.intersection({Q.OUTCOME_TRACE_STEPS, Q.PENDING_MESSAGES,
                                                       Q.OUTCOME_TRACE_WRITE, Q.OUTCOME_CONVERSATION_WRITE}):
                # Recheck the four outcome selection queries under the claims.
                selected = out[-4:]
                assert [item[1] for item in selected] == [Q.OUTCOME_TRACES, Q.OUTCOME_CONVERSATION_COUNTS,
                                                          Q.OUTCOME_CONVERSATIONS, Q.OUTCOME_CONVERSATIONS_THROUGH]
                out.append(["read", Q.FORGET_JOBS, {}])
                out.extend(selected)
                selecting = False
        out.append(item)
    return out
