"""Personalized PageRank in process: the fallback for stores with no GDS (DESIGN.md D10).

One user's Statement, Entity and Message nodes and the edges among them are
fetched through the GraphStore (`USER_EDGE_QUERIES`) and ranked with scipy.
Edges are treated as undirected and unweighted, as in the GDS projection
(`Gds.PROJECT_TOPOLOGY`). numpy and scipy are imported when a ranking runs.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, replace
from typing import Iterable, Mapping, Sequence

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.checks import check_count
from neo4j_agent_memory.errors import NotFoundError
from neo4j_agent_memory.queries import primary_label
from neo4j_agent_memory.scope import Scope
from neo4j_agent_memory.stores.base import GraphStore

Edge = tuple[str, str]


@dataclass(frozen=True, slots=True)
class UserGraph:
    """Edges between node ids, and each node's primary label."""

    edges: tuple[Edge, ...]
    labels: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class PageRankResult:
    ranked: tuple[tuple[str, float], ...]  # (node id, score), best first
    nodes: int
    edges: int
    iterations: int
    missing_seeds: tuple[str, ...]  # seeds with no edge to another of the user's nodes
    fetch_seconds: float
    compute_seconds: float


async def fetch_user_graph(store: GraphStore, scope: Scope) -> UserGraph:
    """The user's edges. Each pair is kept once, whatever its type or direction."""
    if scope.shared:
        raise ValueError("a shared scope (user_id='') has no per-user graph to rank")
    batches = await asyncio.gather(*(store.read(q, {"userId": scope.user_id}) for q in Q.USER_EDGE_QUERIES))
    edges: dict[Edge, None] = {}
    labels: dict[str, str] = {}
    for rows in batches:
        for row in rows:
            source, target = row["source"], row["target"]
            if source is None or target is None:
                raise ValueError(f"a node of the user's graph has no id: {row}")
            labels[source] = primary_label(row["sourceLabels"])
            labels[target] = primary_label(row["targetLabels"])
            edges[(source, target) if source <= target else (target, source)] = None
    return UserGraph(tuple(edges), labels)


def personalized_pagerank(
    graph: UserGraph,
    seeds: Sequence[str],
    *,
    damping: float = 0.85,
    max_iterations: int = 20,
    tolerance: float = 1e-8,
    label: str | None = "Statement",
    limit: int = 20,
) -> PageRankResult:
    """Rank the graph's nodes by random walks that restart at `seeds`.

    `label` keeps only nodes of that primary label in the result (None keeps all).
    Seeds that are not in the graph are reported in `missing_seeds`; if none of
    them is, a ranking is meaningless and `NotFoundError` is raised.
    """
    if not seeds:
        raise ValueError("seeds must name at least one node")
    if not 0.0 < damping < 1.0:
        raise ValueError(f"damping must be between 0 and 1, got {damping}")
    check_count(max_iterations, "max_iterations")
    check_count(limit, "limit")
    import numpy as np
    from scipy.sparse import coo_matrix, diags

    begin = time.perf_counter()
    index: dict[str, int] = {}
    for a, b in graph.edges:
        index.setdefault(a, len(index))
        index.setdefault(b, len(index))
    seeds = tuple(dict.fromkeys(seeds))
    present = [s for s in seeds if s in index]
    missing = tuple(s for s in seeds if s not in index)
    if not present:
        raise NotFoundError(f"none of the seeds {list(seeds)} has an edge in this user's graph")

    n = len(index)
    src = np.fromiter((index[a] for a, _ in graph.edges), dtype=np.int64, count=len(graph.edges))
    dst = np.fromiter((index[b] for _, b in graph.edges), dtype=np.int64, count=len(graph.edges))
    adjacency = coo_matrix((np.ones(2 * len(src)), (np.r_[src, dst], np.r_[dst, src])), shape=(n, n)).tocsr()
    adjacency.data[:] = 1.0  # duplicates and self-loops count once
    degree = np.asarray(adjacency.sum(axis=0)).ravel()
    transition = adjacency @ diags(1.0 / degree)  # every node here has an edge, so degree >= 1
    restart = np.zeros(n)
    restart[[index[s] for s in present]] = 1.0 / len(present)
    scores = restart.copy()
    iterations = 0
    for iterations in range(1, max_iterations + 1):
        updated = (1.0 - damping) * restart + damping * (transition @ scores)
        change = float(np.abs(updated - scores).sum())
        scores = updated
        if change < tolerance:
            break

    names = list(index)
    ranked = []
    for i in np.argsort(-scores, kind="stable"):
        if label is None or graph.labels[names[i]] == label:
            ranked.append((names[i], float(scores[i])))
            if len(ranked) == limit:
                break
    return PageRankResult(
        tuple(ranked), n, len(graph.edges), iterations, missing, 0.0, time.perf_counter() - begin
    )


async def rank_for_user(
    store: GraphStore, scope: Scope, seeds: Iterable[str], **options: object
) -> PageRankResult:
    """Fetch the user's graph and rank it, timing the two steps separately."""
    start = time.perf_counter()
    graph = await fetch_user_graph(store, scope)
    fetch = time.perf_counter() - start
    result = await asyncio.to_thread(lambda: personalized_pagerank(graph, list(seeds), **options))
    return replace(result, fetch_seconds=fetch)
