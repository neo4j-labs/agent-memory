"""Exact partitions for reconciliation and graph analysis when agents are enabled."""

from __future__ import annotations

from typing import Any, Mapping

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory._scope_filter import stage_space
from neo4j_agent_memory.scope import Scope


class SpaceGraph:
    """One stage's view of a partition, including its GDS reads and delayed writes.

    The adapter keeps the scheduler, budgets and model calls on the original
    memory. A work unit supplies an exact space via the existing userId slot.
    Analysis records keep the space key. Application-level user ids never
    become storage owners of a workspace result.
    """

    def __init__(self, memory: Any, *, statements: bool = False):
        self.memory = memory
        self.statements = statements
        self.store = _StageStore(self)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.memory, name)

    def bind(self, query: str, params: Mapping[str, Any]) -> str:
        if "PipelineMeta" in query:
            return query
        if query in (Q.COMMUNITY_USER_SIZES, Q.COMMUNITY_RUNS, Q.COMMUNITY_SUMMARY_TARGETS):
            return (query.replace(".userId IS NOT NULL", ".space = 'org:'")
                    .replace("(c:Community) RETURN", "(c:Community) WHERE c.space = 'org:' RETURN")
                    .replace(".userId AS userId", ".space AS userId"))
        if query == Q.COMMUNITY_MENTION_LINKS:
            return query.replace("x.userId = $userId AND m.userId = $userId", "x.space = $userId")
        if query == Q.COMMUNITY_ABOUT_LINKS:
            return query.replace("x.userId = $userId AND s.userId = $userId", "x.space = $userId")
        if query == Q.COMMUNITY_SUMMARY_CANDIDATES:
            query = query.replace(".userId AS userId", ".space AS userId")
        return stage_space(query, statements=self.statements or str(params.get("userId")).startswith("agent:"))

    async def _read(self, query: str, params: Mapping[str, Any]):
        return await self.memory._read(self.bind(query, params), params)

    def ops(self, operations):
        return [(self.bind(query, params), params) for query, params in operations]

    async def _write_for_user(self, user_id, operations, **kwargs):
        return await self.memory._write_for_user(user_id, self.ops(operations), **kwargs)


class _StageStore:
    """Named projections use the store directly, with or without a timeout."""

    def __init__(self, graph: SpaceGraph):
        self.graph = graph

    def __getattr__(self, name: str) -> Any:
        return getattr(self.graph.memory.store, name)

    async def read(self, query: str, params):
        return await self.graph._read(query, params)

    async def _read_bounded(self, query: str, params, timeout):
        bounded = getattr(self.graph.memory.store, "_read_bounded", None)
        if callable(bounded):
            return await bounded(self.graph.bind(query, params), params, timeout)
        return await self.read(query, params)


class StatementRun:
    """The original run's reporting, cancellation and session, in a single space."""

    def __init__(self, run, user_id: str):
        self.run = run
        self.user_id = user_id
        self.memory = SpaceGraph(run.memory, statements=True)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.run, name)

    async def write_in_scope(self, scope, ops, **kwargs):
        return await self.run.write_in_scope(Scope(self.user_id), self.memory.ops(ops), **kwargs)
