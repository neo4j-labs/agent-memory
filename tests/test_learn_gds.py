"""G2 (docs/candidates/09-procedural-memory.md section 24): task-family clustering with Graph Data
Science for `learn`, behind `learn.grouping = "gds"`. KNN over the traces' task embeddings, edges
weighted by task and tool overlap, Leiden. Neo4j with GDS for the clustering; the refusals on
both. Fake traces with chosen embeddings, scripted fake models; no model is called."""

from __future__ import annotations

import asyncio

import pytest

from conftest import DIM, axis
from graph_seed import RecordingStore
from neo4j_agent_memory import ConfigError, Memory, Scope
from neo4j_agent_memory.stores import RelateStore
from neo4j_agent_memory.write.families import LearnTrace, by_gds, by_signature, gds_families
from test_learn import BASE, ON, Embedder, make, record
from write_fakes import LearnLLM

GDS = ON.with_values({"learn.grouping": "gds"})


def trace(i: int, tools: list[str], embedding: list[float] | None) -> LearnTrace:
    steps = [{"id": f"s{i}-{n}", "stepNumber": n + 1, "toolCalls": [{"id": f"c{i}-{n}", "toolName": t}]}
             for n, t in enumerate(tools)]
    return LearnTrace(f"t{i:02d}", "c", f"task {i}", embedding, True, None, None, None, steps)


def two_groups() -> list[LearnTrace]:
    """Twelve traces with one tool set, interleaved in time: six near axis 0, six near axis 3, the
    second group's first trace weakly like the first group (cosine 0.6 to axis 0)."""
    out = []
    for i in range(12):
        if i % 2 == 0:
            vector = axis(0, tilt=0.1 * (i % 3))
        elif i == 1:
            vector = [0.6, 0.0, 0.0, 0.8, 0.0, 0.0, 0.0, 0.0]
        else:
            vector = axis(3, tilt=0.1 * (i % 3))
        out.append(trace(i, ["lookup", "change"], vector))
    return out


def test_gds_values_are_checked():
    for bad in ({"learn.gds_top_k": 0}, {"learn.gds_top_k": 51}, {"learn.gds_similarity_cutoff": 2},
                {"learn.gds_gamma": 0}, {"learn.gds_task_weight": 0, "learn.gds_tool_weight": 0}, {"learn.gds_seed": "x"}):
        with pytest.raises(ConfigError):
            BASE.with_values(bad)


def test_families_are_cut_to_size_in_learns_order():
    traces = [trace(i, ["a"], axis(0)) for i in range(10)]
    families = gds_families(traces, [[0, 2, 4, 6, 8, 1, 3, 5, 7]], ON.learn)
    assert [f.ids for f in families] == [["t00", "t01", "t02", "t03", "t04", "t05"], ["t06", "t07", "t08"], ["t09"]]


async def test_gds_grouping_needs_an_embedder_before_any_store_access(store):
    recording = RecordingStore(store)
    with pytest.raises(ConfigError, match="needs an embedder"):
        await Memory(recording, None, GDS, llm=LearnLLM()).learn(Scope("u1"))
    assert recording.calls == []


async def test_gds_grouping_on_relate_reads_only_the_gds_version(tmp_path):
    store = await RelateStore.open(tmp_path / "learn.rl")
    try:
        recording = RecordingStore(store)
        memory = Memory(recording, Embedder(), GDS, llm=LearnLLM())
        await memory.setup()
        recording.reset()
        with pytest.raises(ConfigError, match="learn.grouping 'gds' needs Graph Data Science"):
            await memory.learn(Scope("u1"))
        assert recording.calls == [("read", "RETURN gds.version() AS version")]
    finally:
        await store.close()


async def test_gds_grouping_finds_task_families(neo4j_store):
    memory = Memory(neo4j_store, Embedder(), GDS, llm=LearnLLM())
    traces = two_groups()
    found = await by_gds(memory, traces, GDS.learn)
    assert [f.ids for f in found] == [["t00", "t02", "t04", "t06", "t08", "t10"], ["t01", "t03", "t05", "t07", "t09", "t11"]]
    leader = by_signature(traces, GDS.learn)  # the leader rule, whose tools agree everywhere, mixes the groups
    assert [f.ids for f in leader] != [f.ids for f in found]
    assert await by_gds(memory, traces, GDS.learn) == found  # repeatable: seeded, one thread
    assert await neo4j_store.read("CALL gds.graph.list() YIELD graphName RETURN graphName", {}) == []


async def test_gds_grouping_respects_tool_overlap_and_size(neo4j_store):
    config = GDS.with_values({"learn.gds_top_k": 9})  # every trace a neighbour of every other: one community of nine
    memory = Memory(neo4j_store, Embedder(), config, llm=LearnLLM())
    nine = [trace(i, ["lookup"], axis(0, tilt=0.01 * i)) for i in range(9)]
    apart = trace(9, ["refund"], axis(0))  # the same task, no tool in common: no edge
    found = await by_gds(memory, [*nine, apart], config.learn)
    assert [f.ids for f in found] == [["t00", "t01", "t02", "t03", "t04", "t05"], ["t06", "t07", "t08"], ["t09"]]
    unembedded = trace(10, ["lookup"], None)
    assert (await by_gds(memory, [*nine[:2], unembedded], config.learn))[-1].ids == ["t10"]  # a family of its own


async def test_a_second_learn_with_gds_grouping_makes_no_call(neo4j_store):
    llm = LearnLLM()
    memory = await make(neo4j_store, GDS, llm=llm)
    booking = [("find_booking", {"ok": True}, "success"), ("change_booking", {"ok": True}, "success")]
    for i in range(4):
        await record(memory, "u1", f"c{i}", "change the date of a booking", booking)
    first = await memory.learn(Scope("u1"))
    assert first.stage("learn").model_calls >= 1
    calls = len(llm.calls)
    second = await memory.learn(Scope("u1"))
    assert len(llm.calls) == calls and second.stage("learn").model_calls == 0
    assert await neo4j_store.read("CALL gds.graph.list() YIELD graphName RETURN graphName", {}) == []


async def test_gds_grouping_timeout_fails_cleanly_and_writes_nothing(neo4j_store):
    class Slow(RecordingStore):
        async def _read_bounded(self, cypher, params, timeout):
            if "knn" in cypher:
                await asyncio.sleep(timeout + 3)
            return await super()._read_bounded(cypher, params, timeout)

    seed = await make(neo4j_store, ON, llm=LearnLLM())
    for i in range(3):
        await record(seed, "u1", f"c{i}", "change the date of a booking", [("find_booking", {"ok": True}, "success")])
    slow = Slow(neo4j_store)
    memory = Memory(slow, Embedder(), GDS.with_values({"analytics.timeout_seconds": 0.5, "analytics.grace_seconds": 0.0}),
                    llm=LearnLLM())
    from neo4j_agent_memory.analytics import GdsTimeout

    with pytest.raises(GdsTimeout):
        await memory.learn(Scope("u1"))
    assert slow.writes == []
    assert await neo4j_store.read("CALL gds.graph.list() YIELD graphName RETURN graphName", {}) == []


async def test_gds_grouping_clusters_one_embedding_length_and_leaves_another_alone(neo4j_store):
    # After the fifth wave's review: KNN needs one length for every vector. A trace whose task
    # embedding has another length is a family of its own, as the leader rule's cosine gives it 0.
    # Without the filter, GDS 2026.10.2 raised nothing and put the short trace in a family.
    config = GDS.with_values({"learn.gds_top_k": 9})
    memory = Memory(neo4j_store, Embedder(), config, llm=LearnLLM())
    nine = [trace(i, ["lookup"], axis(0, tilt=0.01 * i)) for i in range(9)]
    short = trace(9, ["lookup"], [1.0, 0.0, 0.0])
    found = await by_gds(memory, [*nine, short], config.learn)
    assert [f.ids for f in found] == [["t00", "t01", "t02", "t03", "t04", "t05"], ["t06", "t07", "t08"], ["t09"]]
    assert await neo4j_store.read("CALL gds.graph.list() YIELD graphName RETURN graphName", {}) == []
