"""What the graph-analytics steps share (ADR 0105): the after-pass that schedules each user, the
projection's bounds, the values' checks, and the per-user analysis lock that closes the
duplicate-communities race. GDS parts on Neo4j."""

from __future__ import annotations

import asyncio
import time
from typing import Any, Mapping

import pytest

from conftest import NEO4J_AUTH, NEO4J_DATABASE, NEO4J_URI
from graph_seed import CONFIG, RecordingStore, entity, groups, say
from neo4j_agent_memory import Memory, ProcessingError, Scope
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.analytics import GdsTimeout, gds_read
from neo4j_agent_memory.stores import Neo4jStore
from neo4j_agent_memory.write import communities as C

# A projection the server takes seconds to build, generated server side (no large parameter list).
SLOW_PROJECTION = "CYPHER 25 UNWIND range(0, 30000000) AS i RETURN gds.graph.project($name, i, null) AS g"
# A projection the server works on for minutes in constant memory (ten distinct nodes), so only
# a bound ends it, whatever the bound; the server stops it soon after (measured 0.1 s past a 25 s
# bound at full speed). SLOW_PROJECTION suits a bound of about a second only: unbounded, it runs
# out of a 1 GB heap after about 4 s. Both measured on 2026-12-02, Neo4j 2026.10.2 with GDS.
ENDLESS_PROJECTION = "CYPHER 25 UNWIND range(0, 3000000000) AS i RETURN gds.graph.project($name, i % 10, null) AS g"


class Substituting(RecordingStore):
    """Replaces one statement by another for the users `when` picks, through the bounded read too."""

    def __init__(self, inner: Any, original: str, replacement: str, when: Any = lambda params: True) -> None:
        super().__init__(inner)
        self.original, self.replacement, self.when = original, replacement, when

    def _swap(self, cypher: str, params: Mapping[str, Any]) -> str:
        return self.replacement if cypher == self.original and self.when(params) else cypher

    async def read(self, cypher, params):
        return await super().read(self._swap(cypher, params), params)

    async def _read_bounded(self, cypher, params, timeout):
        return await super()._read_bounded(self._swap(cypher, params), params, timeout)


class Sleeping:
    """A store whose reads never come back in time and that has no server-side bound."""

    async def read(self, cypher, params):
        await asyncio.sleep(30)
        return []


async def projections(store) -> list[str]:
    return [row["graphName"] for row in await store.read("CALL gds.graph.list() YIELD graphName RETURN graphName", {})]


@pytest.mark.parametrize("outcome", ["success", "error", "cancel"])
async def test_analysis_discovery_joins_reads(store, monkeypatch, outcome):
    from neo4j_agent_memory import StoreError
    from neo4j_agent_memory.write import analyse, salience
    from neo4j_agent_memory.write.stage_run import StageRun

    memory = Memory(store, config=CONFIG.with_values({"agents.enabled": True, "salience.enabled": True}))
    run = StageRun(memory, salience.SalienceStep(memory), asyncio.Semaphore(1))
    rows = {
        Q.COMMUNITY_USER_SIZES: [dict(userId="org:", live=1, mentions=1, about=0, relations=0)],
        Q.ANALYSIS_AGENT_SIZES: [{"space": "agent:a", "size": 3}],
        Q.ANALYSIS_RECORDS: [dict(userId="org:", runConfig="current", runSize=2)],
    }
    started, finished, visited = set(), set(), []
    ready = asyncio.Event()
    failure = StoreError("record read failed")

    async def read(query, params):
        started.add(query)
        if started == rows.keys():
            ready.set()
        try:
            await ready.wait()
            if outcome == "success":
                return rows[query]
            if outcome == "error" and query == Q.ANALYSIS_RECORDS:
                raise failure
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            finished.add(query)

    async def prepare(user, size):
        visited.append((user, size))
        return analyse.PreparedAnalysis({})

    monkeypatch.setattr(memory, "_read", read)
    async with asyncio.timeout(5):
        task = asyncio.create_task(analyse.each_user(run, "salience", "current", 0.1, prepare))
        try:
            await ready.wait()
        finally:
            if outcome == "cancel" or not ready.is_set():
                task.cancel()
        if outcome == "success":
            await task
            assert run.written == {"users_current": 1, "users_run": 1}
        else:
            with pytest.raises(StoreError if outcome == "error" else asyncio.CancelledError) as caught:
                await task
            if outcome == "error":
                assert caught.value is failure
    assert finished == rows.keys()
    assert visited == ([("agent:a", 3)] if outcome == "success" else [])


async def test_client_bound_when_the_server_does_not_stop():
    start = time.monotonic()
    with pytest.raises(GdsTimeout, match="timed out after 0.2 s"):
        await gds_read(Sleeping(), "CALL gds.something()", {}, timeout=0.2, grace=0.2)
    assert time.monotonic() - start < 0.2 + 0.2 + 1


async def test_an_unbounded_read_is_the_stores_own_read(store):
    assert await gds_read(store, "RETURN 1 AS one", {}) == [{"one": 1}]


async def test_the_recording_wrapper_forwards_the_server_bound(neo4j_store):
    recording = RecordingStore(neo4j_store)
    start = time.monotonic()
    with pytest.raises(GdsTimeout):
        await gds_read(recording, SLOW_PROJECTION, {"name": "nam-bound-test"}, timeout=1, grace=30)
    assert time.monotonic() - start < 20  # the server ended it, long before the client's 31 s
    assert "nam-bound-test" not in await projections(neo4j_store)


async def test_gds_call_timeout_fails_the_user_cleanly(neo4j_store):
    """u1's projection never finishes and is ended by the bound; u2's real one must finish inside
    the same bound, since `analytics.timeout_seconds` holds for every user, and it runs while the
    server is still stopping u1's. With a bound of 1 s it sometimes did not on a GitHub runner
    (u2 timed out too, so two users failed: 1 run in 2 on 2026-12-02). Locally, with the
    container held to a quarter of a CPU, u2 timed out in 2 runs of 5 with the bound at 1 s; a
    real projection took up to 3.5 s with nothing else running, and u2's up to 4.1 s with u1's
    ENDLESS_PROJECTION stopping at a 5 s bound and up to 2.3 s at a 10 s bound. 10 s is over
    twice the slowest measured, and ENDLESS_PROJECTION outlasts it in constant memory."""
    store = Substituting(neo4j_store, Q.GdsGraph.PROJECT_USER_ANALYSIS, ENDLESS_PROJECTION,
                         when=lambda params: params.get("userId") == "u1")
    memory = Memory(store, config=CONFIG.with_values({"salience.enabled": True, "salience.method": "pagerank",
                                                      "analytics.timeout_seconds": 10}))
    await memory.setup()
    for user in ("u1", "u2"):
        ana = await entity(memory, user, "Ana")
        await say(memory, user, "Ana here", [ana])
    with pytest.raises(ProcessingError) as raised:
        await memory.flush()
    report = raised.value.result.stage("salience")
    assert len(report.failed) == 1, report.failed
    assert report.failed[0].startswith("user u1: GdsTimeout: the GDS call timed out after 10 s"), report.failed
    assert report.written["users_run"] == 1  # u2
    assert await projections(neo4j_store) == []
    rows = await neo4j_store.read("MATCH (n) WHERE n.salience IS NOT NULL RETURN DISTINCT n.userId AS u", {})
    assert [row["u"] for row in rows] == ["u2"]


async def test_pagerank_timeout_skips_the_leg(neo4j_store):
    store = Substituting(neo4j_store, Q.GdsGraph.PROJECT_USER_GRAPH, SLOW_PROJECTION)
    memory = Memory(store, config=CONFIG.with_values({"context.pagerank_leg": True, "context.expansion_min_entities": 1,
                                                      "analytics.query_timeout_seconds": 1}))
    await memory.setup()
    ana = await entity(memory, "u1", "Ana")
    await say(memory, "u1", "Ana budget", [ana])
    context = await memory.context("Ana budget", Scope("u1"))
    assert [(r.status, r.reason) for r in context.legs if r.leg == "pagerank"] == [
        ("skipped", "the GDS call timed out after 1 s")]
    assert context.section("excerpts") is not None
    assert await projections(neo4j_store) == []


async def test_stale_projections_are_swept(neo4j_store):
    await neo4j_store.read("CYPHER 25 UNWIND [0, 1] AS i RETURN gds.graph.project('nam-left-behind', i, null) AS g", {})
    await neo4j_store.read("CYPHER 25 UNWIND [0, 1] AS i RETURN gds.graph.project('probe-kept', i, null) AS g", {})
    try:
        await asyncio.sleep(3.5)
        memory = Memory(neo4j_store, config=CONFIG.with_values({"salience.enabled": True, "salience.method": "pagerank",
                                                                "analytics.timeout_seconds": 2,
                                                                "analytics.query_timeout_seconds": 2,
                                                                "analytics.grace_seconds": 0,
                                                                "analytics.stale_projection_seconds": 3}))
        await memory.setup()
        await memory.flush()
        assert await projections(neo4j_store) == ["probe-kept"]
    finally:
        await neo4j_store.read("CALL gds.graph.drop('probe-kept', false) YIELD graphName RETURN graphName", {})


async def test_after_pass_order(neo4j_store):
    memory = Memory(neo4j_store, config=CONFIG.with_values({"communities.enabled": True, "salience.enabled": True}))
    await memory.setup()
    await groups(memory, "u1", [["Ana", "Bruno", "Carla"]])
    result = await memory.flush()
    assert [report.stage for report in result.stages] == ["communities", "salience"]


async def test_second_flush_makes_no_projection_and_no_write(neo4j_store):
    recording = RecordingStore(neo4j_store)
    memory = Memory(recording, config=CONFIG.with_values({"salience.enabled": True, "salience.method": "articlerank"}))
    await memory.setup()
    await groups(memory, "u1", [["Ana", "Bruno"]])
    await memory.flush()
    recording.reset()
    assert (await memory.flush()).stage("salience").written == {"users_current": 1}
    assert recording.writes == []
    assert not any("gds.graph.project" in call or "articleRank" in call for call in recording.gds)


async def test_the_communities_batch_takes_the_lock(neo4j_store):
    recording = RecordingStore(neo4j_store)
    memory = Memory(recording, config=CONFIG.with_values({"communities.enabled": True}))
    await memory.setup()
    await groups(memory, "u1", [["Ana", "Bruno", "Carla"]])
    await memory.flush()
    batches = [call[1] for call in recording.writes if call[0] == "write_batch"]
    written = [batch for batch in batches if Q.COMMUNITIES_WRITE in batch]
    # Revalidate the claim and lock the analysis before any community mutation.
    assert written and all(batch[:2] == [Q.FLUSH_GUARD, Q.ANALYSIS_LOCK] for batch in written)
    rows = await neo4j_store.read("MATCH (p:PipelineMeta {id: 'analysis:communities:u1', workspaceId: ''}) "
                                  "RETURN p.step AS step, p.userId AS u, p.runConfig AS c", {})
    assert rows == [{"step": "communities", "u": "u1", "c": None}]  # communities keep their run state on their nodes


async def test_two_processes_write_one_users_communities_once(neo4j_store):
    config = CONFIG.with_values({"communities.enabled": True})
    setup_memory = Memory(neo4j_store, config=config)
    await setup_memory.setup()
    await groups(setup_memory, "u1", [["Ana", "Bruno", "Carla"], ["Dmitri", "Eva", "Femi"]])
    other = Neo4jStore.connect(NEO4J_URI, NEO4J_AUTH, NEO4J_DATABASE)
    try:
        for _ in range(5):
            await neo4j_store.write("MATCH (c:Community) DETACH DELETE c", {})
            first, second = Memory(neo4j_store, config=config), Memory(other, config=config)
            await asyncio.gather(C.run_user_communities(first, "u1", force=True),
                                 C.run_user_communities(second, "u1", force=True))
            rows = await neo4j_store.read("MATCH (c:Community) RETURN c.id AS id, count(*) AS n", {})
            assert len(rows) == 2 and all(row["n"] == 1 for row in rows), rows
    finally:
        await other.close()


# --- After the second review: the sweep's age against the bounds, and the calls bounded since -----------


def test_the_sweep_age_must_be_above_every_bound():
    from neo4j_agent_memory import ConfigError

    for change in ({"analytics.stale_projection_seconds": 305}, {"analytics.timeout_seconds": 4000},
                   {"analytics.query_timeout_seconds": 3596}, {"analytics.grace_seconds": 3300}):
        with pytest.raises(ConfigError, match="stale_projection_seconds must be above the longest bound"):
            CONFIG.with_values(change)
    assert CONFIG.with_values({"analytics.stale_projection_seconds": 306}).analytics.stale_projection_seconds == 306


class SlowProjection:
    """A store on which a projection never comes back in time; every other read is answered."""

    def __init__(self, count: int = 5) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.count = count

    async def read(self, cypher, params):
        self.calls.append((cypher, dict(params)))
        if "gds.graph.project" in cypher:
            await asyncio.sleep(30)
        if cypher == Q.ReconcileGds.COUNT_STATEMENT_EMBEDDINGS:
            return [{"n": self.count}]
        return []


def _dropped_after_projection(store: SlowProjection) -> None:
    projected = [params["name"] for cypher, params in store.calls if "gds.graph.project" in cypher]
    dropped = [params["name"] for cypher, params in store.calls if cypher == Q.Gds.DROP]
    assert len(projected) == 1 and projected[0].startswith("nam-") and dropped == projected


async def test_a_projection_timeout_drops_the_projection_by_name():
    from neo4j_agent_memory.analytics import projected_named

    store = SlowProjection()
    with pytest.raises(GdsTimeout):
        async with projected_named(store, Q.GdsGraph.PROJECT_USER_ANALYSIS, {"userId": "u1", "types": []},
                                   timeout=0.2, grace=0.2):
            pass
    _dropped_after_projection(store)


async def test_the_knn_candidate_source_is_bounded():
    from neo4j_agent_memory.write.reconcile_knn import neighbours

    store = SlowProjection()
    start = time.monotonic()
    with pytest.raises(GdsTimeout):
        await neighbours(store, "u1", 5, 0.5, 42, timeout=0.2, grace=0.2)
    assert time.monotonic() - start < 5
    _dropped_after_projection(store)


async def test_gds_analytics_run_uses_the_bound_detect_was_given():
    from neo4j_agent_memory.analytics import AnalyticsJob, GdsAnalytics

    store = SlowProjection()
    analytics = GdsAnalytics(store, "test", timeout=0.2, grace=0.2)

    async def body(graph):
        return None

    with pytest.raises(GdsTimeout):
        await analytics.run(AnalyticsJob("probe", body), Scope("u1"))
    _dropped_after_projection(store)


# --- ProjectedGraph.write, bounded like the reads (the last wave's review) -----------------------


class SleepingWrites:
    """A store whose writes never come back in time and that has no server-side bound."""

    def __init__(self) -> None:
        self.written: list[str] = []

    async def write(self, cypher, params):
        self.written.append(cypher)
        await asyncio.sleep(30)


async def test_a_projections_write_is_bounded_by_the_client():
    from neo4j_agent_memory.analytics import ProjectedGraph

    store = SleepingWrites()
    graph = ProjectedGraph("nam-write-test", 1, 0, store, timeout=0.2, grace=0.2)  # type: ignore[arg-type]
    start = time.monotonic()
    with pytest.raises(GdsTimeout, match="timed out after 0.2 s"):
        await graph.write("CALL gds.wcc.write($name, {writeProperty: 'c'})")
    assert time.monotonic() - start < 0.2 + 0.2 + 1 and store.written == ["CALL gds.wcc.write($name, {writeProperty: 'c'})"]


async def test_a_bounded_write_is_ended_by_the_server(neo4j_store):
    from neo4j_agent_memory.analytics import gds_write

    start = time.monotonic()
    with pytest.raises(GdsTimeout):
        await gds_write(neo4j_store, "UNWIND range(0, 300000000) AS i WITH i WHERE i < 0 CREATE (:NeverWritten)", {},
                        timeout=1, grace=30)
    assert time.monotonic() - start < 20  # the server ended it, long before the client's 31 s
    assert await neo4j_store.read("MATCH (n:NeverWritten) RETURN count(n) AS n", {}) == [{"n": 0}]
    await gds_write(neo4j_store, "CREATE (:Written)", {})  # without a bound it is the store's own write
    assert await neo4j_store.read("MATCH (n:Written) RETURN count(n) AS n", {}) == [{"n": 1}]
