"""Retrieve completed traces in rank order, before rendering any context lines."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.models import LegReport
from neo4j_agent_memory.scope import Scope
from neo4j_agent_memory.search import FULLTEXT, VECTOR, _interleaved_ids, _used, fulltext_leg, lookup_fetch

if TYPE_CHECKING:
    from neo4j_agent_memory.config import ContextConfig
    from neo4j_agent_memory.memory import Memory

TRACE = "trace"


async def ranked_traces(memory: Memory, query: str, scope: Scope, config: ContextConfig,
                        embedding: list[float] | None, judged: bool
                        ) -> tuple[list[dict[str, Any]], list[LegReport]]:
    fulltext_cypher = Q.CONTEXT_TRACES_FULLTEXT_JUDGED_PAGED if judged else Q.CONTEXT_TRACES_FULLTEXT_PAGED
    (vector_rows, vector_report), (fulltext_rows, fulltext_report) = await asyncio.gather(
        _vector_leg(memory, scope, config.traces_pool, embedding, judged),
        fulltext_leg(memory.store, memory.config, TRACE, fulltext_cypher, scope.params(), query, config.traces_pool),
    )
    legs = [(VECTOR, vector_rows)] if vector_report.status == "ran" else []
    if fulltext_report.status == "ran":
        legs.append((FULLTEXT, fulltext_rows))
    by_id = {row["id"]: row for _, rows in legs for row in rows}
    rows = [by_id[id_] for id_ in _interleaved_ids(legs)][:config.traces_pool]
    return rows, [vector_report, fulltext_report]


async def _vector_leg(memory: Memory, scope: Scope, pool: int, embedding: list[float] | None,
                      judged: bool) -> tuple[list[dict[str, Any]], LegReport]:
    if not memory.config.search.vector:
        return [], LegReport(TRACE, VECTOR, "off", reason="search.vector is off")
    if embedding is None:
        return [], LegReport(TRACE, VECTOR, "skipped", reason="no embedder is configured")
    if judged:
        cypher = Q.for_user(scope, user=Q.CONTEXT_TRACES_JUDGED_USER, shared=Q.CONTEXT_TRACES_JUDGED_SHARED)
    else:
        cypher = Q.for_user(scope, user=Q.CONTEXT_TRACES_USER, shared=Q.CONTEXT_TRACES_SHARED)
    params = {**scope.params(), "embedding": embedding, "k": pool, "fetch": lookup_fetch(pool, memory.config)}
    rows = await memory._read(cypher, _used(cypher, params))
    return rows, LegReport(TRACE, VECTOR, "ran", len(rows))
