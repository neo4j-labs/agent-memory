"""Entity resolution's graph-analytics parts (ADR 0105): structural neighbourhood vectors and node
similarity, both GDS on Neo4j, and the portable scoring over what they write. No model is
called."""

from __future__ import annotations

import asyncio
import json
import math
from typing import Any

import pytest

from conftest import DIM, axis
from graph_seed import RecordingStore, say
from neo4j_agent_memory import ConfigError, EmbeddingConfig, Memory, MemoryConfig, ProcessingError, Scope
from neo4j_agent_memory.stores import RelateStore
from neo4j_agent_memory.write import analyse, runner
from neo4j_agent_memory.write.entity_structure import write_neighbourhoods
from neo4j_agent_memory.write.resolve import ResolveStage, Scored, with_structure
from neo4j_agent_memory.write.resolve_structure import ResolveStructureStep
from write_fakes import ScriptedLLM, judge_reply

BASE = MemoryConfig(embedding=EmbeddingConfig(model="test-embedder", dimensions=DIM))
RESOLVE = BASE.with_values({"resolve.enabled": True})
STRUCTURE = RESOLVE.with_values({"resolve.structure": True})
OTHER = axis(DIM - 1)


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(runner, "RETRY_BACKOFF_SECONDS", 0.0)


def tilted(i: int, cos: float) -> list[float]:
    vector = [0.0] * DIM
    vector[i], vector[i + 1] = cos, math.sqrt(1 - cos * cos)
    return vector


class Names:
    """Each named text its chosen vector; every other text OTHER (07's tests' embedder)."""

    def __init__(self, table: dict[str, list[float]]) -> None:
        self.table = table

    def embed_query(self, text: str) -> list[float]:
        return self.table.get(text, OTHER)


# Lisbon and Lisboa score 0.6 * 0.85 + 0.4 * 0.833 = 0.843 by name: the review band [0.78, 0.92).
NAMES = Names({"Lisbon": axis(2), "Lisboa": tilted(2, 0.7), "Porto": axis(4), "Maria": axis(5), "Dr. Lopez": axis(6)})
SAME = [1.0, 0.0, 0.0, 0.0]
APART = [0.0, 1.0, 0.0, 0.0]


async def place(memory: Memory, user: str, name: str, kind: str = "location", **props: Any) -> str:
    stored = await memory.long_term.add_entity(Scope(user), name, kind)
    if props:
        await memory.store.write("MATCH (e:Entity {id: $id}) SET e += $props", {"id": stored.id, "props": props})
    return stored.id


async def pending(memory: Memory, a: str, b: str, evidence: list[dict[str, Any]] | None = None) -> None:
    await memory.store.write(
        "MATCH (a:Entity {id: $a}), (b:Entity {id: $b}) CREATE (a)-[:SAME_AS {status: 'pending', confidence: 0.84, "
        "method: 'semantic', evidence: $evidence}]->(b)", {"a": a, "b": b, "evidence": json.dumps(evidence or [])})


async def links(memory: Memory) -> list[tuple[str, str, str]]:
    rows = await memory.store.read("MATCH (a:Entity)-[r:SAME_AS]->(b:Entity) RETURN a.name AS a, b.name AS b, "
                                   "r.status AS status ORDER BY a, b, status", {})
    return sorted((*sorted((row["a"], row["b"])), row["status"]) for row in rows)  # either direction


async def merged(memory: Memory) -> dict[str, str]:
    rows = await memory.store.read("MATCH (e:Entity) WHERE e.mergedInto IS NOT NULL RETURN e.name AS name, "
                                   "e.mergedInto AS into", {})
    return {row["name"]: row["into"] for row in rows}


async def step(memory: Memory, pairs: dict[str, list] | None = None):
    """resolve_structure as flush() runs it, without the after-pass preflight (so on both backends)."""
    s = ResolveStructureStep(memory)
    run = runner.StageRun(memory, s, asyncio.Semaphore(1))
    after = analyse.AfterPass()
    after.pairs.update(pairs or {})
    await s.run(run, after)
    return run.report()


async def lisbon(store: Any, cfg: MemoryConfig, llm: Any = None, neighbourhoods: tuple = (SAME, SAME)
                 ) -> tuple[Memory, str, str]:
    memory = Memory(store, NAMES, cfg, llm=llm)
    await memory.setup()
    a = await place(memory, "u1", "Lisbon")
    b = await place(memory, "u1", "Lisboa")
    await pending(memory, a, b)
    if neighbourhoods:
        await write_neighbourhoods(memory, "u1", {a: neighbourhoods[0], b: neighbourhoods[1]})
    return memory, a, b


# --- Values -----------------------------------------------------------------------------------


def test_graph_values_need_resolve_enabled_and_are_checked():
    for name in ("structure", "clusters", "node_similarity"):
        with pytest.raises(ConfigError, match=f"resolve.{name} needs resolve.enabled"):
            BASE.with_values({f"resolve.{name}": True})
    for bad in ({"resolve.structure_dimension": 1024}, {"resolve.cluster_max_size": 1}, {"resolve.structure_floor": 1.0},
                {"resolve.structure_merge": 1.5}, {"resolve.node_similarity_top_k": 0}, {"resolve.structure_pairs": 0}):
        with pytest.raises(ConfigError):
            RESOLVE.with_values(bad)
    assert RESOLVE.with_values({"resolve.structure_merge": 1}).resolve.structure_merge == 1.0


class NoStore:
    """A GraphStore that is never called."""

    async def read(self, cypher, params):
        raise AssertionError("no read expected")

    async def write(self, cypher, params):
        raise AssertionError("no write expected")

    async def write_batch(self, ops):
        raise AssertionError("no write expected")

    async def close(self):
        return None


def test_the_values_off_add_no_step():
    from neo4j_agent_memory.write.analyse import after_pass_steps

    memory = Memory(NoStore(), None, RESOLVE)
    assert runner._after_pass_steps(memory) == []
    every = RESOLVE.with_values({"resolve.structure": True, "resolve.clusters": True, "resolve.node_similarity": True,
                                 "link_prediction.enabled": True, "betweenness.enabled": True,
                                 "communities.enabled": True, "salience.enabled": True, "structural.enabled": True})
    names = [s.name for s in after_pass_steps(Memory(NoStore(), None, every))]
    assert names == ["entity_structure", "node_similarity", "resolve_structure", "communities", "salience", "structural",
                     "link_prediction", "betweenness"]


def test_the_structural_terms():
    config = STRUCTURE.resolve
    band = Scored({"id": "x"}, 0.843, "semantic", [])
    assert with_structure(config, band, 1.0, None).combined == pytest.approx(0.943)  # lifted by the weight
    assert with_structure(config, band, 0.0, None).combined == pytest.approx(0.743)  # pushed below the band
    assert with_structure(config, band, None, 1.0).combined == pytest.approx(0.993)  # node similarity's weight
    below = Scored({"id": "x"}, 0.6, "fuzzy", [])
    assert with_structure(config, below, 1.0, 1.0).combined == 0.6  # never into the band on structure alone
    exact = Scored({"id": "x"}, 1.0, "exact", [])
    assert with_structure(config, exact, 0.0, None).combined == 1.0
    items = with_structure(config, band, 0.9, 0.4).evidence
    assert items == [{"method": "structure", "score": 0.9}, {"method": "node_similarity", "score": 0.4}]


# --- The decisions, both backends ------------------------------------------------------------


async def test_structure_lifts_a_band_pair_only_to_review_by_default(store):
    memory, a, b = await lisbon(store, STRUCTURE)
    report = await step(memory)
    assert await merged(memory) == {}  # 0.943 >= auto_merge, but the names differ in a word: held
    assert await links(memory) == [("Lisboa", "Lisbon", "pending")]  # the open edge is left as it is
    assert report.written["pairs"] == 1 and report.written["unchanged"] == 1


async def test_structure_merge_lets_strong_structure_stand_in_for_the_name_rule(store):
    memory, a, b = await lisbon(store, STRUCTURE.with_values({"resolve.structure_merge": 0.95}))
    report = await step(memory)
    assert list((await merged(memory)).values()) in ([a], [b])
    assert report.written["merges"] == 1
    rows = await memory.store.read("MATCH ()-[r:SAME_AS {status: 'confirmed'}]->() RETURN r.method AS method, "
                                   "r.evidence AS evidence, r.reviewedBy AS by", {})
    assert rows[0]["method"] in ("exact", "fuzzy", "semantic", "llm") and rows[0]["by"] == "resolver"  # NAMS's values
    assert {"method": "structure", "score": 1.0} in json.loads(rows[0]["evidence"])


async def test_disjoint_neighbourhoods_push_a_pair_below_the_band(store):
    llm = ScriptedLLM(judge_reply("yes", 0.95))
    memory, a, b = await lisbon(store, STRUCTURE.with_values({"resolve.judge": True}), llm=llm, neighbourhoods=(SAME, APART))
    report = await step(memory)
    assert llm.calls == [] and await merged(memory) == {}  # 0.743: below the band, so not put to the judge
    assert report.written["unchanged"] == 1


async def test_with_the_judge_a_lifted_pair_is_judged_and_a_judged_one_is_not_again(store):
    llm = ScriptedLLM(judge_reply("no", 0.5))
    memory, a, b = await lisbon(store, STRUCTURE.with_values({"resolve.judge": True}), llm=llm)
    report = await step(memory)
    assert len(llm.calls) == 1 and report.model_calls == 1  # the judge's call, under stage resolve
    assert ("Lisboa", "Lisbon", "pending") in await links(memory)  # unsure: pending with the verdict
    await memory.store.write("MATCH (p:PipelineMeta) WHERE p.id STARTS WITH 'analysis:' DETACH DELETE p", {})
    again = await step(memory)  # source 1 takes the judged edge (14.10); it is not judged twice
    assert len(llm.calls) == 1 and again.written.get("unchanged") == 1


async def test_with_the_judge_off_an_edge_the_judge_left_pending_is_not_reconsidered(store):
    # 14.11: with resolve.judge off, source 1 takes only pending edges with no judge's verdict, so a
    # judged-unsure edge left by an earlier run with the judge on is not decided on structure, even
    # where structure_merge would merge the pair. An arm run with the judge off from its start has none.
    cfg = STRUCTURE.with_values({"resolve.structure_merge": 0.95})
    memory = Memory(store, NAMES, cfg)
    await memory.setup()
    a, b = await place(memory, "u1", "Lisbon"), await place(memory, "u1", "Lisboa")
    await pending(memory, a, b, [{"method": "llm", "same": "unsure", "confidence": 0.5}])
    await write_neighbourhoods(memory, "u1", {a: SAME, b: SAME})
    report = await step(memory)
    assert await merged(memory) == {} and report.written.get("pairs", 0) == 0
    assert await links(memory) == [("Lisboa", "Lisbon", "pending")]


async def test_a_pair_below_the_band_is_never_decided(store):
    memory = Memory(store, NAMES, STRUCTURE)
    await memory.setup()
    a, b = await place(memory, "u1", "Lisbon"), await place(memory, "u1", "Porto")
    await pending(memory, a, b)
    await write_neighbourhoods(memory, "u1", {a: SAME, b: SAME})
    report = await step(memory)
    assert await merged(memory) == {} and report.written["unchanged"] == 1


async def test_pending_edge_on_a_tombstone_is_examined_for_its_survivor(store):
    memory = Memory(store, NAMES, STRUCTURE)
    await memory.setup()
    a = await place(memory, "u1", "Lisbon")
    c = await place(memory, "u1", "Lisboa")
    b = await place(memory, "u1", "Lisboa (old)", mergedInto=c)
    await pending(memory, a, b)
    report = await step(memory)
    assert ("Lisboa", "Lisbon", "pending") in await links(memory)  # a review edge between the live two
    assert report.written["reviews"] == 1


async def test_node_similarity_pairs_are_decided_by_the_cascade_rule(store):
    memory = Memory(store, NAMES, RESOLVE.with_values({"resolve.node_similarity": True}))
    await memory.setup()
    a, b = await place(memory, "u1", "Lisbon"), await place(memory, "u1", "Lisboa")
    m, d = await place(memory, "u1", "Maria", "person"), await place(memory, "u1", "Dr. Lopez", "person")
    handed = [(min(a, b), max(a, b), {"method": "node_similarity", "score": 0.6}),
              (min(m, d), max(m, d), {"method": "node_similarity", "score": 0.9})]
    report = await step(memory, {"u1": handed})
    assert await links(memory) == [("Lisboa", "Lisbon", "pending")]  # 0.843 + 0.15 * 0.6: reviewed, not merged
    assert report.written["pairs"] == 2 and report.written["reviews"] == 1 and report.written["unchanged"] == 1
    evidence = (await memory.store.read("MATCH ()-[r:SAME_AS]->() RETURN r.evidence AS e", {}))[0]["e"]
    assert {"method": "node_similarity", "score": 0.6} in json.loads(evidence)


async def test_resolve_structure_is_idempotent_and_scoped(store):
    memory, a, b = await lisbon(store, STRUCTURE.with_values({"resolve.structure_merge": 0.95}))
    other = await place(memory, "u2", "Lisbon")
    other_b = await place(memory, "u2", "Lisboa")
    await pending(memory, other, other_b)
    recording = RecordingStore(store)
    reader = Memory(recording, NAMES, memory.config)
    first = await step(reader)
    assert first.written["merges"] == 1 and first.written["users_run"] == 2  # u2 has no neighbourhoods: held
    assert ("Lisboa", "Lisbon", "pending") in await links(memory)  # u2's pair, untouched by u1's structure
    recording.reset()
    second = await step(reader)
    assert recording.writes == [] and second.written == {"users_current": 2}


async def test_with_every_value_off_resolution_decides_as_before(store):
    # The cascade's own examination is unchanged with the values off (test_write_resolve.py passes as it
    # was); here the structural term reaches it only with resolve.structure on.
    memory, a, b = await lisbon(store, RESOLVE)
    resolver = ResolveStage(memory)
    run = runner.StageRun(memory, resolver, asyncio.Semaphore(1))
    e = (await memory._read("MATCH (x:Entity {id: $id}) RETURN x.id AS id", {"id": a}))[0]
    from neo4j_agent_memory import queries as Q

    rows = {i: (await memory._read(Q.RESOLVE_ENTITY, {**Scope("u1").params(), "entityId": i}))[0] for i in (a, b)}
    scored, semantic = await resolver.score_pair(run, Scope("u1"), rows[a], rows[b])
    assert semantic and scored.combined == pytest.approx(0.6 * 0.85 + 0.4 * 0.8333, abs=1e-3)  # the review band pair
    assert e["id"] == a
    lifted = await resolver._structured(memory, Scope("u1"), a, [scored])
    assert lifted[0].combined == scored.combined and lifted[0].structure is None  # resolve.structure off: no term


async def test_judge_pairs_defer_and_resume_to_the_unbounded_state(store, tmp_path, monkeypatch):
    from conftest import wipe_neo4j
    from graph_seed import T0
    from support.recording import dump
    from test_flush_limits import other_store

    async def seed(memory: Memory) -> None:
        for kind in ("location", "person"):
            a, b = await place(memory, "u1", "Lisbon", kind), await place(memory, "u1", "Lisboa", kind)
            await pending(memory, a, b)
            await write_neighbourhoods(memory, "u1", {a: SAME, b: SAME})

    cfg = STRUCTURE.with_values({"resolve.judge": True, "flush.max_model_calls": 1})
    limited = Memory(store, NAMES, cfg, llm=ScriptedLLM(judge_reply("no", 0.5)), clock=lambda: T0)
    await limited.setup()
    await seed(limited)
    monkeypatch.setattr(runner, "_after_pass_steps", lambda m: [ResolveStructureStep(m)])

    first = await limited.flush()
    report = first.stage("resolve_structure")
    assert first.deferred and report is not None and report.model_calls == 1
    assert any("flush.max_model_calls" in note for note in report.notes)
    second = await limited.flush()
    assert second.complete and not second.deferred and second.stage("resolve_structure").model_calls == 1
    assert len(limited.llm.calls) == 2
    expected = await dump(store)

    async with other_store(store, tmp_path, "resolve-structure-budget") as other:
        if other is store:
            await wipe_neo4j(other)
        unbounded = Memory(other, NAMES, cfg.with_values({"flush.max_model_calls": None}),
                           llm=ScriptedLLM(judge_reply("no", 0.5)), clock=lambda: T0)
        await unbounded.setup()
        await seed(unbounded)
        assert (await unbounded.flush()).complete
        assert len(unbounded.llm.calls) == 2
        assert expected == await dump(other)


# --- The GDS steps, Neo4j --------------------------------------------------------------------


async def test_neighbourhood_embeddings_written(neo4j_store):
    memory = Memory(neo4j_store, NAMES, STRUCTURE)
    await memory.setup()
    a, b = await place(memory, "u1", "Lisbon"), await place(memory, "u1", "Lisboa")
    porto = await place(memory, "u1", "Porto")
    tomb = await place(memory, "u1", "Lisbonne", mergedInto=a)
    user = await place(memory, "u1", "user", "person")
    for i in range(3):
        await say(memory, "u1", f"day {i} in Lisbon", [a, porto, user], message_id=f"m{i}")
    await say(memory, "u1", "Lisboa again", [b, tomb], message_id="m9")
    result = await memory.flush()
    report = result.stage("entity_structure")
    assert report.written["vectors"] == 3 and report.written["users_run"] == 1
    rows = await neo4j_store.read("MATCH (e:Entity) WHERE e.neighbourhoodEmbedding IS NOT NULL RETURN e.id AS id, "
                                  "e.neighbourhoodEmbedding AS v ORDER BY id", {})
    assert {row["id"] for row in rows} == {a, b, porto}  # live entities only: no tombstone, not the user's own
    assert all(len(row["v"]) == 64 for row in rows)
    await pending(memory, a, b)  # a review edge is not projected, so the vectors do not move
    await neo4j_store.write("MATCH (p:PipelineMeta) WHERE p.id STARTS WITH 'analysis:' DETACH DELETE p", {})
    await memory.flush()
    again = await neo4j_store.read("MATCH (e:Entity) WHERE e.neighbourhoodEmbedding IS NOT NULL RETURN e.id AS id, "
                                   "e.neighbourhoodEmbedding AS v ORDER BY id", {})
    assert again == rows
    assert await neo4j_store.read("CALL gds.graph.list() YIELD graphName RETURN graphName", {}) == []


async def test_clusters_examine_transitive_pairs_and_never_merge_a_component_whole(neo4j_store):
    memory = Memory(neo4j_store, NAMES, RESOLVE.with_values({"resolve.clusters": True}))
    await memory.setup()
    a = await place(memory, "u1", "Lisbon")
    c = await place(memory, "u1", "Lisboa")
    b = await place(memory, "u1", "Lisboa (old)", mergedInto=c)
    await pending(memory, a, b)
    group = [await place(memory, "u1", f"Porto {i}") for i in range(7)]
    for x, y in zip(group, group[1:]):
        await pending(memory, x, y)
    result = await memory.flush()
    report = result.stage("resolve_structure")
    assert report.written["components"] == 1 and report.written["components_too_large"] == 1
    assert any("above resolve.cluster_max_size" in note for note in report.notes)
    assert ("Lisboa", "Lisbon", "pending") in await links(memory)
    assert set(await merged(memory)) == {"Lisboa (old)"}  # nothing merged by the step
    assert await neo4j_store.read("CALL gds.graph.list() YIELD graphName RETURN graphName", {}) == []


async def test_node_similarity_offers_shared_neighbourhood_pairs(neo4j_store):
    from neo4j_agent_memory.write.node_similarity import offered_pairs

    memory = Memory(neo4j_store, NAMES, RESOLVE.with_values({"resolve.node_similarity": True}))
    await memory.setup()
    lopez, maria = await place(memory, "u1", "Dr. Lopez", "person"), await place(memory, "u1", "Maria", "person")
    clinic = await place(memory, "u1", "Clinic", "organization")
    ana, bea = await place(memory, "u1", "Ana", "person"), await place(memory, "u1", "Bea", "person")
    for i in range(6):
        await say(memory, "u1", f"turn {i}", [lopez, clinic] + ([maria] if i < 5 else []), message_id=f"t{i}")
    for i in range(3):
        await say(memory, "u1", f"other {i}", [ana, bea], message_id=f"o{i}")
    await pending(memory, ana, bea, [{"method": "llm", "answer": "no", "confidence": 0.5}])  # decided by a judge
    pairs = await offered_pairs(memory, "u1", memory.config.resolve)
    assert pairs == [(min(lopez, maria), max(lopez, maria), {"method": "node_similarity", "score": round(5 / 6, 6)})]
    result = await memory.flush()
    assert result.stage("node_similarity").written["pairs"] == 1
    assert result.stage("resolve_structure").written["unchanged"] == 1  # unrelated names: offered, never merged
    again = await memory.flush()
    assert again.stage("node_similarity").written == {"users_current": 1}


async def test_the_gds_values_on_relate_raise_before_any_write(tmp_path):
    for value in ("structure", "clusters", "node_similarity"):
        store = await RelateStore.open(tmp_path / f"{value}.rl")
        try:
            recording = RecordingStore(store)
            memory = Memory(recording, NAMES, RESOLVE.with_values({f"resolve.{value}": True}))
            await memory.setup()
            await memory.remember(Scope("u1", conversation_id="c1"), [{"role": "user", "content": "Lisbon"}])
            recording.reset()
            with pytest.raises(ConfigError, match=f"resolve.{value} needs Graph Data Science"):
                await memory.flush()
            assert recording.writes == [] and recording.gds == ["RETURN gds.version() AS version"]
        finally:
            await store.close()


async def test_a_timeout_fails_the_user_cleanly(neo4j_store):
    class Slow(RecordingStore):
        async def _read_bounded(self, cypher, params, timeout):
            if "fastRP" in cypher:
                await asyncio.sleep(timeout + 3)
            return await super()._read_bounded(cypher, params, timeout)

    memory = Memory(Slow(neo4j_store), NAMES, STRUCTURE.with_values({"analytics.timeout_seconds": 0.5,
                                                                      "analytics.grace_seconds": 0.0}))
    await memory.setup()
    a = await place(memory, "u1", "Lisbon")
    await say(memory, "u1", "Lisbon", [a])
    with pytest.raises(ProcessingError) as raised:
        await memory.flush()
    report = raised.value.result.stage("entity_structure")
    assert report.failed and "timed out" in report.failed[0]
    assert await neo4j_store.read("MATCH (e:Entity) WHERE e.neighbourhoodEmbedding IS NOT NULL RETURN e.id", {}) == []


async def test_a_rejected_edge_beside_a_pending_one_settles_the_pair(store):
    memory, a, b = await lisbon(store, STRUCTURE.with_values({"resolve.structure_merge": 0.95}))
    await memory.store.write("MATCH (a:Entity {id: $a}), (b:Entity {id: $b}) CREATE (b)-[:SAME_AS {status: 'rejected'}]->(a)",
                             {"a": a, "b": b})
    report = await step(memory)
    assert await merged(memory) == {} and "pairs" not in report.written  # not examined at all
