"""The in-process personalized PageRank, on both backends and against GDS."""

from __future__ import annotations

import numpy as np
import pytest

from graphgen import create_indexes, load_user
from neo4j_agent_memory import Scope
from neo4j_agent_memory.analytics import AnalyticsJob, GdsAnalytics
from neo4j_agent_memory.errors import NotFoundError
from neo4j_agent_memory.pagerank import UserGraph, fetch_user_graph, personalized_pagerank, rank_for_user


def chain() -> UserGraph:
    # s1 - e1 - s2 - e2 - s3, and s4 - e3 apart from them
    edges = (("e1", "s1"), ("e1", "s2"), ("e2", "s2"), ("e2", "s3"), ("e3", "s4"))
    labels = {n: ("Entity" if n.startswith("e") else "Statement") for n in "e1 e2 e3 s1 s2 s3 s4".split()}
    return UserGraph(edges, labels)


def test_scores_fall_with_distance_from_the_seed_and_stay_in_its_component():
    result = personalized_pagerank(chain(), ["s1"], max_iterations=200)
    ids = [node for node, _ in result.ranked]
    assert ids[:3] == ["s1", "s2", "s3"]
    assert "s4" not in ids or dict(result.ranked)["s4"] == 0.0
    scores = [score for _, score in result.ranked]
    assert scores == sorted(scores, reverse=True)
    assert result.nodes == 7 and result.edges == 5 and result.missing_seeds == ()


def test_the_scores_of_all_nodes_sum_to_one():
    result = personalized_pagerank(chain(), ["s1", "s4"], label=None, max_iterations=500, limit=100)
    assert sum(score for _, score in result.ranked) == pytest.approx(1.0, abs=1e-6)


def test_it_converges_before_the_iteration_limit_when_it_can():
    assert personalized_pagerank(chain(), ["s2"], max_iterations=500).iterations < 500


def test_label_filter_and_limit():
    assert all(node.startswith("e") for node, _ in personalized_pagerank(chain(), ["s1"], label="Entity").ranked)
    assert len(personalized_pagerank(chain(), ["s1"], label=None, limit=2).ranked) == 2


def test_missing_seeds_are_reported_and_all_missing_raises():
    result = personalized_pagerank(chain(), ["s1", "ghost"])
    assert result.missing_seeds == ("ghost",)
    with pytest.raises(NotFoundError):
        personalized_pagerank(chain(), ["ghost"])


@pytest.mark.parametrize("seeds, damping", [([], 0.85), (["s1"], 1.0), (["s1"], 0.0)])
def test_bad_arguments_raise(seeds, damping):
    with pytest.raises(ValueError):
        personalized_pagerank(chain(), seeds, damping=damping)


@pytest.mark.parametrize("bad", [0, -1, True, 2.5, "3", None])
@pytest.mark.parametrize("name", ["limit", "max_iterations"])
def test_counts_follow_the_one_rule(name, bad):
    """Issue 13: the counts are checked like every other `limit` and `k`; a bool or a float is refused."""
    with pytest.raises(ValueError, match=rf"^{name} must be a positive integer, got {bad!r}$"):
        personalized_pagerank(chain(), ["s1"], **{name: bad})


async def test_fetch_reads_one_users_edges_and_nothing_of_anothers(store):
    rng = np.random.default_rng(5)
    await create_indexes(store)
    await load_user(store, "alice", 50, rng)
    await load_user(store, "bob", 50, rng)
    graph = await fetch_user_graph(store, Scope("alice"))
    stored = await store.read("MATCH (a {userId: 'alice'})-[]->(b) RETURN a.id AS a, b.id AS b", {})
    # Each pair once, whatever its direction: two entities can be related both ways.
    assert set(graph.edges) == {tuple(sorted((row["a"], row["b"]))) for row in stored}
    assert all(n.startswith("alice-") for edge in graph.edges for n in edge)
    assert set(graph.labels.values()) == {"Statement", "Entity", "Message"}
    with pytest.raises(ValueError, match="shared"):
        await fetch_user_graph(store, Scope(""))


async def test_rank_for_user_times_fetch_and_compute_separately(store):
    await create_indexes(store)
    await load_user(store, "alice", 50, np.random.default_rng(5))
    result = await rank_for_user(store, Scope("alice"), ["alice-s0", "alice-s1"])
    assert result.ranked[0][0] in {"alice-s0", "alice-s1"}
    assert len(result.ranked) == 20 and all(n.startswith("alice-s") for n, _ in result.ranked)
    assert result.fetch_seconds > 0 and result.compute_seconds > 0


async def test_it_ranks_like_gds_pagerank_on_the_same_graph(neo4j_store):
    await create_indexes(neo4j_store)
    await load_user(neo4j_store, "alice", 300, np.random.default_rng(9))
    seeds = [f"alice-s{i}" for i in range(5)]
    mine = await rank_for_user(neo4j_store, Scope("alice"), seeds, max_iterations=20, limit=20)

    async def body(graph):
        return await graph.read(
            "MATCH (seed:Statement) WHERE seed.id IN $seeds WITH collect(seed) AS seeds "
            "CALL gds.pageRank.stream($name, {sourceNodes: seeds, maxIterations: 20, dampingFactor: 0.85}) "
            "YIELD nodeId, score WITH gds.util.asNode(nodeId) AS node, score WHERE node:Statement "
            "RETURN node.id AS id, score ORDER BY score DESC LIMIT 20",
            {"seeds": seeds},
        )

    gds = (await (await GdsAnalytics.detect(neo4j_store)).run(AnalyticsJob("pagerank", body), Scope("alice"))).value
    overlap = len({n for n, _ in mine.ranked} & {row["id"] for row in gds})
    # The two differ only in treatment of duplicate edges and convergence; the top-20 sets should be nearly the same.
    assert overlap >= 18, f"top-20 overlap with GDS was {overlap}"
