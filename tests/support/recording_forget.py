"""Predict bounded whole-user forget calls in the committed compatibility recordings."""

from __future__ import annotations

from typing import Any

from neo4j_agent_memory import _erase_levels as E
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.forgetting import transaction_target_queries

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
                # Recheck the four outcome selection queries under the claims.
                selected = out[-4:]
                assert [item[1] for item in selected] == [Q.OUTCOME_TRACES, Q.OUTCOME_CONVERSATION_COUNTS,
                                                          Q.OUTCOME_CONVERSATIONS, Q.OUTCOME_CONVERSATIONS_THROUGH]
                out.append(["read", Q.FORGET_JOBS, {}])
                out.extend(selected)
                selecting = False
        out.append(item)
    return out

def _marks(user: str, at: str) -> list[Any]:
    return [Q.TOMBSTONE_RECORD, {"at": {"$datetime": at}, "reason": "user_request", "origin": "store:recorded",
                    "by": None, "byKind": None,
                    "rows": [{"identifier": "<identifier>", "rev": "<rev>", "tombstoneId": "<tombstoneId>",
                              "space": "user:" + user} for _ in range(2)]}]


def _dependencies(user: str, conversation: str | None):
    scope = {"userId": user, "workspaceId": None, "conversationId": conversation}
    run = conversation or "c2"
    section = {"message": None, "runs": [run], "user": user, "whole": not conversation}
    reads = [["read", Q.ERASE_LEVEL_RUNS, {**scope, "message": None}], ["read", E._ENTITIES, section],
             ["read", E._support("Statement", "[:GROUNDED_IN|EXTRACTED_FROM]"), {}],
             ["read", E._support("Reflection", "[:GROUNDED_IN*1..2]"), {}],
             ["read", E._support("Skill", "[:HAS_VERSION|DISTILLED_FROM*2]"), {}],
             ["read", E._EMPTY_HEADS, {"runs": [run], "whole": not conversation, "space": "user:" + user, "user": user}]]
    writes = [[E._TRIM_RELATION_SOURCES, section], [E._SETS, {"id": run}], [E._VERDICTS, {"id": run}]]
    return reads, writes


def erasure_calls(calls: list[Any], recording: str, variant: str) -> list[Any]:
    """The two explicitly dated message batches and fixed erasure workloads in W0."""
    if recording not in {"default", "reasoning", "key_scope"}:
        return calls
    out = []
    entities_deleted = False
    for item in calls:
        if not isinstance(item, list) or not item:
            out.append(item)
            continue
        if item[0] == "read" and item[1] == Q.FORGET_JOB and len(out) < 6:
            # The first message write supplies a timestamp, as do both in the key-scope fixture.
            if len(out) == 0 and variant in {"calls", "properties/judge-on/flush-1", "schema-free/judge-on/flush-1",
                                            "schema-free/judge-off/flush-1"} or (
                recording == "key_scope" and variant.endswith("/flush-1") and len(out) == 5
            ):
                item = ["read", Q.FORGET_ADMISSION, item[2]]
        if item[0] != "write_batch" or not item[1]:
            out.append(item)
            continue
        ops = item[1]
        query, params = ops[0]
        if query == Q.DELETE_SCOPE_SKILL_STEPS and params.get("conversationId"):
            user = params["userId"]
            reads, writes = _dependencies(user, params["conversationId"])
            guard = out.pop()
            assert guard == job_lookup(user)
            out.extend(reads)
            out.extend(["read", q, p] for q, p in transaction_target_queries(ops))
            out.append(guard)
            ops = writes + ops
            if recording == "default":
                ops.append(_marks(user, "2026-11-26T09:00:08+00:00"))
            if variant == "properties/judge-on/forget":
                ops.append(_marks(user, "2026-04-06T09:00:15+00:00"))
        elif query == Q.FORGET_JOB_START:
            reads, writes = _dependencies("alice", None)
            out.extend([item, ["read", Q.FLUSH_USER_LEASES, {"userId": "alice"}],
                        *reads, ["write_batch", writes[:1]], ["write_batch", writes[1:]]])
            continue
        elif recording == "default" and not entities_deleted and query == bounded_forget_statement(Q.DELETE_SCOPE_ENTITIES):
            ops = [*ops, _marks("alice", "2026-11-26T09:00:09+00:00")]
            entities_deleted = True
        elif query == Q.FORGET_JOB_DELETE:
            at = "2026-11-26T09:00:09+00:00" if recording == "default" else "2026-11-26T09:00:10+00:00"
            ops = [[query, {**params, "at": {"$datetime": at}, "reason": "user_request", "by": None, "byKind": None}]]
        out.append(["write_batch", ops])
    return out


def generation_guards(calls: list[Any], recording: str) -> list[Any]:
    """Update the older recordings for generation-checked direct and erasure transactions."""
    from neo4j_agent_memory.stores.base import abort_on_refusal
    from support.recording_flush import _recorded_call

    if not calls or any(_recorded_call(call) is None for call in calls):
        return calls

    direct = abort_on_refusal(Q.FORGET_WRITE_GUARD)
    guarded = abort_on_refusal(Q.FORGET_JOB_GUARD)
    revision_batches = {step.bounded for step in Q.user_forget_steps() if step.revisions}
    entity_batch = bounded_forget_statement(Q.DELETE_SCOPE_ENTITIES)
    completion = next((params for call in calls if call[0] == "write_batch"
                       for query, params in call[1] if query == Q.FORGET_JOB_DELETE), None)
    out: list[Any] = []
    job = None
    for call in calls:
        if call[0] != "write_batch":
            out.append(call)
            continue
        ops = call[1]
        if ops[0][0] == Q.FORGET_JOB_START:
            assert completion is not None
            key = ops[0][1]
            job = {**key, "jobGeneration": 1}
            out.extend([
                ["read", Q.FORGET_WRITE_ADMISSION, key],
                ["write_batch", [[Q.FORGET_JOB_START_REQUEST, {**completion, **job}]]],
                ["read", Q.FORGET_JOB_REQUEST, job],
            ])
            continue
        if job is not None:
            exact = []
            for query, params in ops:
                if query in revision_batches:
                    ids = []
                    if recording == "default" and query == entity_batch and any(q == Q.TOMBSTONE_RECORD for q, _ in ops):
                        ids = ["6ed57a23-2dbd-5dee-96f3-7ac0d6ac40ca", "cdc7a7c9-1259-5ef2-a680-5c93e7d4d058"]
                    params = {**params, "batchRows": [dict(id=id_, labels=["Entity"], identifier=None, rev=None) for id_ in ids]}
                exact.append([query, params])
            out.append(["write_batch", [[guarded, job], *exact]])
            if any(query == Q.FORGET_JOB_DELETE for query, _ in ops):
                job = None
            continue
        stage_write = any(query in (Q.SAME_AS_UPDATE, Q.CURSOR_WRITE) for query, _ in ops)
        direct_operation = next((params for query, params in ops if
                                 (query in _DIRECT_WRITES and not stage_write)
                                 or (query == Q.DELETE_SCOPE_SKILL_STEPS and params.get("conversationId") is not None)), None)
        if direct_operation is not None:
            pending = job_lookup(direct_operation["userId"])
            assert out[-1] == pending
            out.pop()
            for i in range(len(out) - 1, -1, -1):
                if out[i] == pending or out[i] == ["read", Q.FORGET_ADMISSION, pending[2]]:
                    out[i] = ["read", Q.FORGET_WRITE_ADMISSION, pending[2]]
                    break
            else:
                raise AssertionError(f"missing caller admission in {recording}")
            ops = [[direct, {**pending[2], "priorErasure": None, "jobGeneration": 0}], *ops]
        out.append(["write_batch", ops])
    return out
