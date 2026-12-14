"""Append-only run assessments. Human decisions take priority over the judge."""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, Sequence

from neo4j_agent_memory._local_policy import local_read, local_unsupported
from neo4j_agent_memory import keys
from neo4j_agent_memory._scope_filter import RUN_SPACE
from neo4j_agent_memory.errors import IdConflictError, NotFoundError, VisibilityError
from neo4j_agent_memory.models import Verdict
from neo4j_agent_memory.namespaces._args import _text_arg
from neo4j_agent_memory.namespaces._ids import caller_id, required_id
from neo4j_agent_memory.namespaces.runs import run_id
from neo4j_agent_memory.namespaces._run_read import user_reads
from neo4j_agent_memory.queries import Workbench
from neo4j_agent_memory.scope import Scope, _SessionScope
from neo4j_agent_memory.spaces import check

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory


_VALUES = ("success", "partial", "failure", "cannot_tell")
_HISTORY = (
    "UNWIND $ids AS cid MATCH (c:Conversation {id: cid})-[:HAS_VERDICT]->(v:Verdict) "
    "RETURN c.id AS id, properties(v) AS verdict ORDER BY v.createdAt DESC, v.id DESC"
)


def choose(verdicts: Sequence[Verdict]) -> Verdict | None:
    """The records are newest first. A human may deliberately choose cannot_tell."""
    human = next((v for v in verdicts if v.source == "human"), None)
    return human or next((v for v in verdicts if v.value != "cannot_tell"), None)


async def history(memory: Memory, ids: Sequence[str]) -> dict[str, list[Verdict]]:
    """Bulk read for conversation ids already selected through the caller's grants."""
    result: dict[str, list[Verdict]] = {cid: [] for cid in ids}
    if ids:
        for row in await memory._read(_HISTORY, {"ids": list(ids)}):
            result[row["id"]].append(Verdict.from_row(row["verdict"]))
    return result


async def requested(memory: Memory, cid: str, now: datetime) -> dict[str, Any]:
    """A repeated request must be newer than the last assessment even with a fixed clock."""
    rows = await memory._read(
        "MATCH (:Conversation {id: $cid})-[:HAS_VERDICT]->(v:Verdict {source: 'judge'}) "
        "RETURN max(v.createdAt) AS latest", {"cid": cid},
    )
    latest = rows[0].get("latest") if rows else None
    if latest is not None and now <= latest:
        now = latest + timedelta(microseconds=1)
    return {"judgeRequestedAt": now, "judgeFailures": None, "judgeError": None}


def judge_op(cid: str, request: str, props: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    return Workbench.VERDICT_JUDGE, {"conversationId": cid, "request": request, "props": props}


async def _run(memory: Memory, scope: Scope, cid: str | None, *, action: str) -> dict:
    numbers = action == "state"
    users = user_reads(scope, numbers=numbers)
    if isinstance(scope, _SessionScope):
        if action in ("share", "write") and not any(
            g.permission == action and g.space.startswith("user:") for g in scope._session.grants
        ):
            raise VisibilityError(f"{action} permission required on user space")
    elif scope._wide == "workspace" and action == "write":
        raise VisibilityError("write permission required on user space")
    if scope._wide == "agent" and numbers:
        cid = required_id(cid, "conversation_id")
    else:
        cid = run_id(scope, cid)
    rows = await memory._read(
        "MATCH (c:Conversation {id: $cid}) WHERE " + RUN_SPACE + " RETURN c.id AS id, c.userId AS userId, "
        "c.agentId AS agentId, c.judgeRequestedAt AS request, c.judgeError AS error", {"cid": cid},
    )
    if not rows:
        raise NotFoundError("run not found")
    row = rows[0]
    user = row["userId"]
    if not user or (user not in users and "*" not in users) or await memory._forget.hidden(user):
        raise NotFoundError("run not found")
    if numbers and user not in users and users.get("*") == "numbers":
        if isinstance(scope, _SessionScope):
            check(scope, "read", "agent:" + (row["agentId"] or ""))
        elif (row["agentId"] or "") != scope.agent_id:
            raise NotFoundError("run not found")
    if isinstance(scope, _SessionScope) and action in ("share", "write"):
        check(scope, action, "user:" + user)
    return row


class VerdictsMemory:
    """Record, request and inspect judgements of runs."""

    def __init__(self, memory: Memory) -> None:
        self._m = memory

    @local_unsupported
    async def record(
        self, scope: Scope, *, value: str, score: float | None = None,
        rationale: str | None = None, verdict_id: str | None = None,
        by: str | None = None, conversation_id: str | None = None,
    ) -> Verdict:
        """Append one human verdict, or replay an identical caller-supplied id."""
        self._m._writable()
        run = await _run(self._m, scope, conversation_id, action="share")
        if value not in _VALUES:
            raise ValueError(f"value must be one of {_VALUES}")
        if score is not None:
            if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("score must be a finite number between 0 and 1")
            score = float(score)
        actor = scope._session.principal if isinstance(scope, _SessionScope) else None
        props = dict(id=caller_id(verdict_id, "verdict_id") or keys.new_id(), source="human", value=value,
                     score=score, rationale=_text_arg(rationale, "rationale"), by=actor.id if actor else _text_arg(by, "by"),
                     byKind=actor.kind if actor else None)
        async with self._m._serial("verdict:" + props["id"]):
            if verdict_id is not None:
                rows = await self._m._read(
                    "MATCH (c:Conversation)-[:HAS_VERDICT]->(v:Verdict {id: $id}) "
                    "RETURN c.id AS cid, properties(v) AS verdict", {"id": verdict_id},
                )
                if rows:
                    held = rows[0]
                    if held["cid"] != run["id"] or any(held["verdict"].get(k) != v for k, v in props.items()):
                        raise IdConflictError("verdict id is already in use")
                    return Verdict.from_row(held["verdict"])
            async with self._m._serial("conversation:" + run["id"]):
                latest = (await history(self._m, [run["id"]]))[run["id"]]
                now = self._m._now()
                if latest and now <= latest[0].created_at:
                    now = latest[0].created_at + timedelta(microseconds=1)
                props["createdAt"] = now
                async with self._m._scoped_write(Scope(run["userId"], run["id"])) as commit:
                    await commit([(Workbench.VERDICT_APPEND, {"conversationId": run["id"], "props": props})])
                from neo4j_agent_memory.write.contributions import refresh

                await refresh(self._m, run["id"])
        return Verdict.from_row(props)

    @local_unsupported
    async def request_judge(self, scope: Scope, *, conversation_id: str | None = None) -> None:
        """Queue a fresh assessment by the next enabled outcome stage."""
        self._m._writable()
        run = await _run(self._m, scope, conversation_id, action="write")
        async with self._m._serial("conversation:" + run["id"]):
            async with self._m._scoped_write(Scope(run["userId"], run["id"])) as commit:
                props = await requested(self._m, run["id"], self._m._now())
                await commit([("MATCH (c:Conversation {id: $cid}) SET c += $props",
                               {"cid": run["id"], "props": props})])

    @local_read
    async def list(self, scope: Scope, *, conversation_id: str | None = None) -> list[Verdict]:
        """Return all verdicts, newest first."""
        run = await _run(self._m, scope, conversation_id, action="read")
        return (await history(self._m, [run["id"]]))[run["id"]]

    @local_read
    async def effective(self, scope: Scope, *, conversation_id: str | None = None) -> Verdict | None:
        """Return the newest human verdict, otherwise the newest conclusive judge verdict."""
        return choose(await self.list(scope, conversation_id=conversation_id))

    @local_read
    async def state(self, scope: Scope, *, conversation_id: str | None = None) -> str:
        """Return none, waiting, failed or done for the latest judge request."""
        run = await _run(self._m, scope, conversation_id, action="state")
        if not run["request"]:
            return "none"
        if run["error"]:
            return "failed"
        rows = await self._m._read(
            "MATCH (c:Conversation {id: $cid})-[:HAS_VERDICT]->(v:Verdict {source:'judge'}) "
            "WHERE v.createdAt >= c.judgeRequestedAt RETURN v.id AS id LIMIT 1",
            {"cid": run["id"]},
        )
        return "done" if rows else "waiting"
