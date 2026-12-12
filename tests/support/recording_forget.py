"""Predict bounded whole-user forget calls in the committed compatibility recordings."""

from __future__ import annotations

from typing import Any

from neo4j_agent_memory import queries as Q

# The statements with rows left when each recording forgets its whole user. Each gets a second
# bounded execution, the zero-delete one that ends its loop; all the others get only that zero one.
_FORGET_NONEMPTY = {
    "default": {Q.DELETE_SCOPE_MESSAGES, Q.DELETE_SCOPE_ENTITIES, Q.DELETE_SCOPE_CONVERSATIONS},
    "reasoning": {Q.DELETE_SCOPE_TRACES, Q.DELETE_SCOPE_CONVERSATIONS},
}


# The reviewed deletion sequence is independent of the production plan.
_USER_STEPS = (
    Q.DELETE_SCOPE_SKILL_STEPS, Q.DELETE_SCOPE_SKILL_COMPONENTS, Q.DELETE_SCOPE_SKILLS,
    Q.DELETE_SCOPE_TOOL_CALLS, Q.DELETE_SCOPE_STEPS, Q.DELETE_SCOPE_TRACES, Q.DELETE_SCOPE_MESSAGES,
    Q.DELETE_SCOPE_STATEMENTS, Q.DELETE_SCOPE_ALIASES, Q.DELETE_USER_ALIASES, Q.DELETE_SCOPE_ENTITIES,
    Q.DELETE_SCOPE_SUMMARIES, Q.DELETE_SCOPE_USER_REFLECTIONS, Q.DELETE_SCOPE_CONVERSATIONS,
    Q.DELETE_SCOPE_CURSORS, Q.DELETE_SCOPE_COMMUNITIES, Q.DELETE_SCOPE_ANALYSIS_RECORDS,
    Q.FORGET_USER_SALIENCE, Q.FORGET_USER_STRUCT_EDGES, Q.FORGET_USER_STRUCT_VECTORS, Q.DELETE_SCOPE_PATHS,
    Q.FORGET_USER_SUGGESTIONS, Q.FORGET_USER_NEIGHBOURHOOD, Q.FORGET_USER_BETWEENNESS,
)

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


def legacy_forget(ops: list[tuple[str, dict[str, Any]]], recording: str) -> list[Any] | None:
    """The reviewed replacements for the original forget batches in the oldest recordings."""
    if (recording not in _FORGET_NONEMPTY or not ops or ops[0][0] != Q.DELETE_SCOPE_TOOL_CALLS):
        return None
    recorded = ops[0][1]
    if recorded.get("conversationId") is None:
        return batched_user_forget([(Q.DELETE_SCOPE_SKILL_STEPS, recorded)], recording)
    user = recorded["userId"]
    params = {**recorded, "conversationFound": True}
    mention_counts = Q.FORGET_MENTION_COUNTS_USER if user else Q.FORGET_MENTION_COUNTS_SHARED
    repair = Q.RECONCILE_UNTIL_REPAIR_USER if user else Q.RECONCILE_UNTIL_REPAIR_SHARED
    steps = (
        Q.DELETE_SCOPE_SKILL_STEPS, Q.DELETE_SCOPE_SKILL_COMPONENTS, Q.DELETE_SCOPE_SKILLS,
        Q.FORGET_RELATION_SOURCES, mention_counts, Q.FORGET_CONVERSATION_RULES, Q.DELETE_SCOPE_TOOL_CALLS,
        Q.DELETE_SCOPE_STEPS, Q.DELETE_SCOPE_TRACES, Q.DELETE_SCOPE_MESSAGES, Q.DELETE_SCOPE_STATEMENTS,
        Q.DELETE_SCOPE_ALIASES, Q.DELETE_USER_ALIASES, Q.DELETE_SCOPE_ENTITIES,
        Q.FORGET_DRAWN_USER_REFLECTIONS, Q.DELETE_SCOPE_SUMMARIES, Q.DELETE_SCOPE_CONVERSATIONS, repair,
        Q.FORGET_RETENTION_COVERS, Q.DELETE_SCOPE_CURSORS, Q.CLEAR_SCOPE_COMMUNITY_SUMMARIES, *_USER_STEPS[16:],
    )
    return [job_lookup(user), ["read", Q.FORGET_CONVERSATION_FOUND, recorded], job_lookup(user),
            ["write_batch", [[query, params] for query in steps]]]


def batched_user_forget(ops: list[tuple[str, dict[str, Any]]], recording: str) -> list[Any] | None:
    """The deterministic two quiet-pass call sequence replacing a recorded whole-user forget."""
    if not ops or ops[0][0] != Q.DELETE_SCOPE_SKILL_STEPS or ops[0][1].get("conversationId") is not None:
        return None
    recorded = ops[0][1]
    params = {**recorded, "conversationId": None, "conversationFound": True, "batchNodes": 10_000}
    lookup = job_lookup(recorded["userId"])
    job = lookup[2]
    out: list[Any] = [["write_batch", [[Q.FORGET_JOB_START, job]]], lookup]
    for pass_index in range(2):
        for index, statement in enumerate(_USER_STEPS):
            nonempty = pass_index == 0 and statement in _FORGET_NONEMPTY.get(recording, set())
            for _ in range(2 if nonempty else 1):
                out.append(["read", bounded_forget_statement(statement, remaining=True), params])
                out.append(["write_batch", [[bounded_forget_statement(statement), params]]])
            out.append(["write_batch", [[Q.FORGET_JOB_ADVANCE, {**job, "nextStatement": index + 1}]]])
    out.append(["write_batch", [[Q.FORGET_JOB_DELETE, job]]])
    return out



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
                out.append(["read", Q.FORGET_JOBS, {}])
                selecting = False
        out.append(item)
    return out
