"""Reconciliation's candidate pairs from GDS KNN over one user's statement embeddings
(DESIGN.md 5.2), in one job per user per flush. Neo4j with the Graph Data Science plugin only, called through
the store's own connection with `CALL gds.*`; the `graphdatascience` client is never
imported. The similarity is GDS's cosine on the (1 + cosine) / 2 scale, the vector
index's, so one floor serves both lanes. Nothing is written: no SIMILAR_TO edge.

Imported only while `reconcile.candidates` is "knn".
"""

from __future__ import annotations

from typing import Any

from neo4j_agent_memory.analytics import DEFAULT_GRACE, projected_named
from neo4j_agent_memory.queries import ReconcileGds


async def neighbours(store: Any, user_id: str, top_k: int, cutoff: float, seed: int, *,
                     timeout: float | None = None, grace: float = DEFAULT_GRACE) -> dict[str, dict[str, float]]:
    """Each of the user's embedded statements (property facts left out) to its KNN
    neighbours above `cutoff`, in both directions. Fewer than two statements: no job.
    With `timeout`, each GDS statement, the projection and the drop included, is bounded
    (`analytics.gds_read`) and a timeout raises `GdsTimeout`; with None, nothing is bounded."""
    params = {"userId": user_id}
    count = int((await store.read(ReconcileGds.COUNT_STATEMENT_EMBEDDINGS, params))[0]["n"])
    if count < 2:
        return {}
    knn = {"topK": top_k, "cutoff": float(cutoff), "seed": seed}
    async with projected_named(store, ReconcileGds.PROJECT_STATEMENT_EMBEDDINGS, params, timeout=timeout,
                               grace=grace) as graph:
        rows = [] if graph is None else await graph.read(ReconcileGds.KNN_STREAM, knn)
    out: dict[str, dict[str, float]] = {}
    for row in rows:
        a, b, similarity = row["a"], row["b"], float(row["similarity"])
        out.setdefault(a, {})[b] = max(similarity, out.get(a, {}).get(b, 0.0))
        out.setdefault(b, {})[a] = max(similarity, out.get(b, {}).get(a, 0.0))
    return out
