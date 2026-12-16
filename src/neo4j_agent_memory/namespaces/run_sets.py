"""Frozen membership and grant-aware, live measurements of the surviving runs."""

from __future__ import annotations

import asyncio
import json
import os
from collections import Counter
from dataclasses import asdict
from typing import TYPE_CHECKING, Any, Sequence

from neo4j_agent_memory._local_policy import local_read, local_unsupported
from neo4j_agent_memory import keys
from neo4j_agent_memory._scope_filter import run_sets_query
from neo4j_agent_memory.errors import ConflictError, NotFoundError, VisibilityError
from neo4j_agent_memory.models import RunSet, RunSetComparison, RunSetMetrics, RunSummary
from neo4j_agent_memory.namespaces._ids import required_id
from neo4j_agent_memory.namespaces.aggregates import failures, mean, measure, target
from neo4j_agent_memory.namespaces.runs import _summaries
from neo4j_agent_memory.namespaces._run_read import user_reads
from neo4j_agent_memory.namespaces.verdicts import choose, history
from neo4j_agent_memory.queries import Workbench
from neo4j_agent_memory.scope import Scope

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory


_MEMBERS = (
    "MATCH (s:RunSet {id: $id})-[:INCLUDES]->(c:Conversation) "
    "RETURN properties(c) AS run ORDER BY c.id"
)


def _run_set(row: dict, runs: list[dict]) -> RunSet:
    held = sum((c.get("agentId") or "") != row["agentId"] for c in runs)
    return RunSet(row["id"], row["agentId"], row["name"], row.get("description"), row["createdAt"],
                  row.get("filter"), row["heldOut"], tuple(c["id"] for c in runs), held, row["erasedMembers"])


def _delta(left: RunSetMetrics, right: RunSetMetrics) -> RunSetMetrics:
    values: dict[str, Any] = {}
    for name, old in asdict(left).items():
        new = getattr(right, name)
        if isinstance(old, dict):
            values[name] = {k: new[k] - v for k, v in old.items()}
        else:
            values[name] = None if old is None or new is None else new - old
    return RunSetMetrics(**values)


class RunSetsMemory:
    """Create sets once and resolve them by run id, even after reassignment."""

    def __init__(self, memory: Memory) -> None:
        self._m = memory

    async def _readers(self, scope: Scope) -> set[str]:
        spaces = await self._m._reader(scope).store.spaces()
        agents = {s.space[6:] for s in spaces if s.space.startswith("agent:")}
        if not agents:
            raise VisibilityError("read permission required on agent space")
        return agents

    @local_unsupported
    async def create(
        self, scope: Scope, *, name: str, conversation_ids: Sequence[str], description: str | None = None,
        filter: str | None = None, held_out: bool = False, agent_id: str | None = None,
    ) -> RunSet:
        """Store only verified, same-agent ids. The filter is descriptive text."""
        agent = target(scope, agent_id, required=True)
        if isinstance(conversation_ids, (str, bytes)) or not isinstance(conversation_ids, Sequence):
            raise TypeError("conversation_ids must be a sequence of ids")
        ids = sorted({required_id(i, "conversation id") for i in conversation_ids})
        if not isinstance(name, str) or not name.strip():
            raise ValueError("a name is required")
        if not isinstance(held_out, bool):
            raise TypeError("held_out must be a bool")
        if any(x is not None and not isinstance(x, str) for x in (description, filter)):
            raise TypeError("description and filter must be strings")
        self._m._writable()
        async with self._m._serial("workbench:agents"):
            agents = await self._readers(scope)
            if "*" not in agents and agent not in agents:
                raise VisibilityError("read permission required on agent space")
            rows = await self._m._read(
                "UNWIND $ids AS id MATCH (c:Conversation {id: id}) WHERE coalesce(c.agentId, '') = $agent "
                "AND c.userId IS NOT NULL AND NOT c.userId IN $excluded RETURN c.id AS id",
                {"ids": ids, "agent": agent, "excluded": sorted(await self._m._forget.excluded_users())})
            missing = set(ids) - {row["id"] for row in rows}
            if missing:
                raise ConflictError(f"runs absent from agent: {sorted(missing)}")
            props = dict(id=keys.new_id(), agentId=agent, name=name, description=description, filter=filter,
                         heldOut=held_out, erasedMembers=0, createdAt=self._m._now())
            members = [{"id": i, "key": keys.new_id()} for i in ids]
            await self._m._write_metadata([(Workbench.RUN_SET_CREATE, {"props": props}), (Workbench.RUN_SET_INCLUDE, {"id": props["id"], "members": members})])
            return (await self._find(agents, props["id"]))[0]

    async def _resolve(self, row: dict) -> tuple[RunSet, list[dict]]:
        members = await self._m._read(_MEMBERS, {"id": row["id"]})
        excluded = await self._m._forget.excluded_users()
        runs = [r["run"] for r in members if r["run"]["userId"] not in excluded]
        return _run_set(row, runs), runs

    @local_read
    async def list(self, scope: Scope) -> list[RunSet]:
        """All sets in the caller's readable agent spaces."""
        agents = await self._readers(scope)
        rows = await self._m._read(run_sets_query("*" in agents), {
            "agents": sorted(agents), "excluded": sorted(await self._m._forget.excluded_users()),
        })
        return [_run_set(r["item"], r["runs"]) for r in rows]

    async def _find(self, agents: set[str] | None, identifier: str) -> tuple[RunSet, list[dict]]:
        rows = await self._m._read("MATCH (s:RunSet {id: $id}) RETURN properties(s) AS item",
                                   {"id": required_id(identifier, "run_set_id")})
        if not rows or (agents is not None and "*" not in agents and rows[0]["item"]["agentId"] not in agents):
            raise NotFoundError("run set not found")
        return await self._resolve(rows[0]["item"])

    @local_read
    async def get(self, scope: Scope, run_set_id: str) -> RunSet:
        """Current surviving members and counts of members moved or erased."""
        agents = await self._readers(scope)
        return (await self._find(agents, run_set_id))[0]

    async def _members(self, scope: Scope, identifier: str, *, agents: set[str] | None) -> tuple[RunSet, list[RunSummary]]:
        # Export is authorized by text access to every user, independently of agent grants.
        users = user_reads(scope, numbers=agents is not None)
        item, runs = await self._find(agents, identifier)
        if "*" not in users and (not runs or any(c["userId"] not in users for c in runs)):
            raise VisibilityError("read permission required on every member's user space")
        return item, await _summaries(self._m, scope, runs)

    async def _metrics(self, scope: Scope, identifier: str, agents: set[str]) -> RunSetMetrics:
        item, runs = await self._members(scope, identifier, agents=agents)
        stats = measure(runs, await failures(self._m, runs))
        distribution = Counter(run.effective_verdict or "none" for run in runs)
        return RunSetMetrics(
            stats.runs, stats.completed, stats.succeeded, stats.failed, stats.success_rate,
            stats.average_steps, stats.average_tool_calls, stats.tool_failure_rate,
            mean(r.duration_ms for r in runs if r.completed_at), mean(r.token_count for r in runs) or 0.0,
            stats.judged, stats.average_score,
            {name: distribution[name] for name in ("success", "partial", "failure", "cannot_tell", "none")},
            item.held_elsewhere, item.erased_members,
        )

    @local_read
    async def compare(self, scope: Scope, left_id: str, right_id: str) -> RunSetComparison:
        """Report both sides and right minus left. Undefined rates have no delta."""
        agents = await self._readers(scope)
        left = await self._metrics(scope, left_id, agents)
        right = await self._metrics(scope, right_id, agents)
        return RunSetComparison(left, right, _delta(left, right))

    @local_read
    async def export(self, scope: Scope, run_set_id: str, path: str | os.PathLike[str]) -> int:
        """Create a private JSON Lines file, refusing existing paths and numbers-only reads."""
        item, runs = await self._members(scope, run_set_id, agents=None)
        verdicts = await history(self._m, item.conversation_ids)

        def write() -> int:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                for run in runs:
                    v = choose(verdicts[run.id])
                    record = dict(run_id=run.id, task=run.task, first_user_message=run.first_user_message,
                                  outcome=run.outcome, success=run.success,
                                  effective_verdict=dict(value=v.value, score=v.score, source=v.source) if v else None)
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            return len(runs)

        return await asyncio.to_thread(write)
