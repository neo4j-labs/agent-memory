"""The GDS connection: detection, the per-user projection, and the guard on missing GDS."""

from __future__ import annotations

import numpy as np
import pytest

from graphgen import create_indexes, load_user
from neo4j_agent_memory import Scope
from neo4j_agent_memory.analytics import AnalyticsJob, GdsAnalytics, GraphAnalytics, projected_user_graph
from neo4j_agent_memory.errors import AnalyticsUnavailableError, NotFoundError


from neo4j_agent_memory import queries as Q


class NoGdsStore:
    """A store whose database has no gds.version(), worded as Neo4j words it."""

    async def read(self, cypher, params):
        if cypher == Q.FORGET_JOB:
            return []
        raise RuntimeError("Unknown function 'gds.version' (line 1, column 8)")

    async def write(self, cypher, params): ...
    async def write_batch(self, ops): ...
    async def close(self): ...


class BrokenStore(NoGdsStore):
    async def read(self, cypher, params):
        raise ConnectionError("server went away")


async def test_detect_on_embedded_relate_reports_gds_absent(tmp_path):
    from neo4j_agent_memory.stores import RelateStore

    store = await RelateStore.open(tmp_path / "s.rl")
    try:
        analytics = await GdsAnalytics.detect(store)
    finally:
        await store.close()
    assert not analytics.available and analytics.version is None
    assert "not installed" in analytics.reason
    assert not analytics.supports("gds")
    with pytest.raises(AnalyticsUnavailableError, match="not installed"):
        analytics.require()


async def test_detect_reports_absent_gds_and_run_raises():
    analytics = await GdsAnalytics.detect(NoGdsStore())
    assert not analytics.available and not analytics.supports("gds")

    async def body(graph):
        raise AssertionError("must not run")

    with pytest.raises(AnalyticsUnavailableError):
        await analytics.run(AnalyticsJob("job", body), Scope("alice"))


async def test_detect_does_not_swallow_other_errors():
    with pytest.raises(ConnectionError):
        await GdsAnalytics.detect(BrokenStore())


async def test_detect_finds_the_plugin_on_neo4j(neo4j_store):
    analytics = await GdsAnalytics.detect(neo4j_store)
    assert analytics.available and analytics.version.startswith("2026.")
    assert analytics.supports("gds") and not analytics.supports("quantum")
    assert isinstance(analytics, GraphAnalytics)


async def test_a_job_runs_on_one_users_projection_and_the_projection_is_dropped(neo4j_store):
    rng = np.random.default_rng(3)
    await create_indexes(neo4j_store)
    shape = await load_user(neo4j_store, "alice", 60, rng)
    await load_user(neo4j_store, "bob", 40, rng)
    analytics = await GdsAnalytics.detect(neo4j_store)
    seen = {}

    async def body(graph):
        seen["name"] = graph.name
        rows = await graph.read(
            "CALL gds.wcc.stats($name) YIELD componentCount RETURN componentCount"
        )
        return rows[0]["componentCount"]

    result = await analytics.run(AnalyticsJob("components", body), Scope("alice"))
    assert result.nodes == shape["statements"] * 2 + shape["entities"]  # Alice's nodes, none of Bob's
    assert result.relationships == 2 * shape["relationships"]  # undirected: both directions
    assert result.value >= 1 and result.seconds > 0
    assert await neo4j_store.read("CALL gds.graph.list() YIELD graphName RETURN graphName", {}) == []


async def test_the_projection_is_dropped_when_the_job_raises(neo4j_store):
    await create_indexes(neo4j_store)
    await load_user(neo4j_store, "alice", 20, np.random.default_rng(1))
    analytics = await GdsAnalytics.detect(neo4j_store)

    async def body(graph):
        raise RuntimeError("job failed")

    with pytest.raises(RuntimeError, match="job failed"):
        await analytics.run(AnalyticsJob("bad", body), Scope("alice"))
    assert await neo4j_store.read("CALL gds.graph.list() YIELD graphName RETURN graphName", {}) == []


async def test_a_node_only_projection_carries_properties(neo4j_store):
    await create_indexes(neo4j_store)
    await load_user(neo4j_store, "alice", 25, np.random.default_rng(1))
    async with projected_user_graph(neo4j_store, Scope("alice"), label="Statement", properties=("topic",)) as graph:
        assert (graph.node_count, graph.relationship_count) == (25, 0)
        rows = await graph.read(
            "CALL gds.graph.nodeProperties.stream($name, ['topic']) YIELD nodeId, propertyValue RETURN count(*) AS n"
        )
        assert rows[0]["n"] == 25
    async with projected_user_graph(neo4j_store, Scope("alice"), label="Entity") as graph:  # no properties: explicit NULL keys
        assert graph.node_count == 20  # max(20, 25 // 10)


async def test_a_shared_scope_is_refused(neo4j_store):
    with pytest.raises(ValueError, match="shared"):
        async with projected_user_graph(neo4j_store, Scope("")):
            pass


async def test_a_property_name_that_is_not_an_identifier_is_refused(neo4j_store):
    with pytest.raises(ValueError):
        async with projected_user_graph(neo4j_store, Scope("alice"), label="Statement", properties=("a}) DETACH DELETE n //",)):
            pass


async def test_a_user_with_nothing_to_project_is_a_named_error(neo4j_store):
    await neo4j_store.write("CREATE (:Entity {id: 'e', userId: 'bob'})", {})
    with pytest.raises(NotFoundError, match="'alice' has no"):
        async with projected_user_graph(neo4j_store, Scope("alice")):
            pass
    with pytest.raises(NotFoundError, match="no Statement nodes"):
        async with projected_user_graph(neo4j_store, Scope("alice"), label="Statement"):
            pass
    assert await neo4j_store.read("CALL gds.graph.list() YIELD graphName RETURN graphName", {}) == []


# The graph-analytics steps' own outputs (`STRUCT_SIMILAR` and `SUGGESTED_RELATION`) are not
# edges of the memory: neither the GDS topology projection nor the in-process fallback's edge
# reads count them, as the spreading projection does not.


async def small_user_graph(store) -> None:
    await store.write(
        "CREATE (a:Entity {id: 'a', userId: 'alice'}), (b:Entity {id: 'b', userId: 'alice'}), "
        "(c:Entity {id: 'c', userId: 'alice'}), (s:Statement:Fact {id: 's', userId: 'alice'}), "
        "(m:Message {id: 'm', userId: 'alice'}), (s)-[:ABOUT]->(a), (s)-[:EXTRACTED_FROM]->(m), "
        "(a)-[:RELATED_TO]->(b)", {})


async def add_own_outputs(store) -> None:
    for kind, a, b in (("STRUCT_SIMILAR", "m", "s"), ("SUGGESTED_RELATION", "b", "c"), ("SUGGESTED_RELATION", "a", "c")):
        await store.write("MATCH (a {id: $a}), (b {id: $b}) CREATE (a)-[:%s {score: 0.9}]->(b)" % kind, {"a": a, "b": b})


async def test_the_topology_projection_leaves_out_the_graph_analytics_outputs(neo4j_store):
    await small_user_graph(neo4j_store)

    async def counts():
        async with projected_user_graph(neo4j_store, Scope("alice")) as graph:
            return graph.node_count, graph.relationship_count

    before = await counts()
    assert before == (5, 6)  # three edges, both directions; c is isolated
    await add_own_outputs(neo4j_store)
    assert await counts() == before
    await neo4j_store.write("MATCH (b {id: 'b'}), (c {id: 'c'}) CREATE (b)-[:RELATED_TO]->(c)", {})
    assert (await counts())[1] == 8  # an edge of a memory type added the same way is projected


async def test_the_fallback_edge_reads_leave_out_the_graph_analytics_outputs(store):
    from neo4j_agent_memory.pagerank import fetch_user_graph

    await small_user_graph(store)
    before = await fetch_user_graph(store, Scope("alice"))
    assert sorted(before.edges) == [("a", "b"), ("a", "s"), ("m", "s")]
    await add_own_outputs(store)
    assert sorted((await fetch_user_graph(store, Scope("alice"))).edges) == sorted(before.edges)
