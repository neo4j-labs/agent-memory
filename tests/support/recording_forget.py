"""Predict bounded whole-user forget calls in the committed compatibility recordings."""

from __future__ import annotations

from typing import Any

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.scope import Scope

# The statements with rows left when each recording forgets its whole user. Each gets a second
# bounded execution, the zero-delete one that ends its loop; all the others get only that zero one.
_FORGET_NONEMPTY = {
    "default": {Q.DELETE_SCOPE_MESSAGES, Q.DELETE_SCOPE_ENTITIES, Q.DELETE_SCOPE_CONVERSATIONS},
    "reasoning": {Q.DELETE_SCOPE_TRACES, Q.DELETE_SCOPE_CONVERSATIONS},
}


def batched_user_forget(ops: list[tuple[str, dict[str, Any]]], recording: str = "default") -> list[Any] | None:
    """The deterministic two quiet-pass call sequence replacing a recorded whole-user forget."""
    if not ops or ops[0][0] != Q.DELETE_SCOPE_SKILL_STEPS or ops[0][1].get("conversationId") is not None:
        return None
    recorded = ops[0][1]
    scope = Scope(recorded["userId"] or "")
    params = {**recorded, "conversationId": None, "conversationFound": True, "batchNodes": 10_000}
    job = {"jobId": f"forget:{scope.user_id}"}
    out: list[Any] = [["write_batch", [[Q.FORGET_JOB_START, job]]], ["read", Q.FORGET_JOB, job]]
    for pass_index in range(2):
        for index, statement in enumerate(Q.forget_statements(scope)):
            nonempty = pass_index == 0 and statement in _FORGET_NONEMPTY.get(recording, set())
            for _ in range(2 if nonempty else 1):
                out.append(["read", Q.bounded_forget_statement(statement, remaining=True), params])
                out.append(["write_batch", [[Q.bounded_forget_statement(statement), params]]])
            out.append(["write_batch", [[Q.FORGET_JOB_ADVANCE, {**job, "nextStatement": index + 1}]]])
    out.append(["write_batch", [[Q.FORGET_JOB_DELETE, job]]])
    return out
