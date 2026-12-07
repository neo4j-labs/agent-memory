"""Queue row 19 (docs/candidates/19-structural-node-embeddings.md): structural node embeddings,
an after-pass step on Neo4j with Graph Data Science, read by the `structural` leg and the
`structural_feature` feature leg on both backends. No model is called."""

from __future__ import annotations

import pytest

from conftest import DIM, axis
from graph_seed import CONFIG, RecordingStore, entity, fact, say
from neo4j_agent_memory import ConfigError, FlushResult, Memory, ProcessingError, Scope
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.write.structural import write_structure

ON = CONFIG.with_values({"structural.enabled": True, "structural.dimension": 16, "structural.neighbours": 3,
                         "structural.similarity_cutoff": 0.0})


class Embedder:
    """Two groups of words, two directions: deterministic, no model."""

    def embed_query(self, text: str) -> list[float]:
        return axis(0, tilt=0.2) if "garden" in text.lower() or "rose" in text.lower() else axis(4, tilt=0.2)


async def two_groups(memory: Memory, user: str = "u1") -> dict[str, str]:
    """Turns about two groups of entities: Rose and Tulip in the garden, Volvo and Saab in the garage."""
    ids: dict[str, str] = {"user": await entity(memory, user, "user", "person")}
    for name in ("Rose", "Tulip", "Volvo", "Saab"):
        ids[name] = await entity(memory, user, name, "object")
    for i in range(3):
        ids[f"g{i}"] = await say(memory, user, f"garden day {i}: Rose and Tulip", [ids["Rose"], ids["Tulip"], ids["user"]],
                                 message_id=f"{user}-g{i}")
        ids[f"c{i}"] = await say(memory, user, f"garage day {i}: Volvo and Saab", [ids["Volvo"], ids["Saab"]],
                                 message_id=f"{user}-c{i}")
    ids["gs"] = await fact(memory, user, "the garden has roses", [ids["Rose"]], source=ids["g0"])
    ids["tomb"] = await entity(memory, user, "Rosa", "object", mergedInto=ids["Rose"])
    return ids


async def vectors(store, user: str) -> dict[str, list[float]]:
    rows = await store.read("MATCH (n) WHERE (n:Message OR n:Statement OR n:Entity) AND n.userId = $u "
                            "AND n.structEmbedding IS NOT NULL RETURN n.id AS id, n.structEmbedding AS v", {"u": user})
    return {row["id"]: row["v"] for row in rows}


async def edges(store, user: str) -> list[tuple[str, str]]:
    rows = await store.read("MATCH (a)-[r:STRUCT_SIMILAR]->(b) WHERE a.userId = $u RETURN a.id AS a, b.id AS b, "
                            "b.userId AS bu ORDER BY a, b", {"u": user})
    assert all(row["bu"] == user for row in rows)
    return [(row["a"], row["b"]) for row in rows]


def test_values_are_checked():
    for change in ({"structural.algorithm": "gcn"}, {"structural.dimension": 1024}, {"structural.neighbours": 0},
                   {"structural.iteration_weights": [0.0]}, {"structural.similarity_cutoff": 2},
                   {"context.structural_feature": True}):
        with pytest.raises(ConfigError):
            CONFIG.with_values(change)
    assert CONFIG.with_values({"structural.iteration_weights": [0, 1, 1]}).structural.iteration_weights == (0.0, 1.0, 1.0)


async def test_structural_off_changes_nothing(store):
    recording = RecordingStore(store)
    memory = Memory(recording, Embedder(), config=CONFIG)
    await memory.setup()
    await two_groups(memory)
    recording.reset()
    assert await memory.flush() == FlushResult((), 0, 0)
    assert recording.calls == []


async def test_structural_on_relate_raises_before_any_write(tmp_path):
    from neo4j_agent_memory.stores import RelateStore

    recording = RecordingStore(await RelateStore.open(tmp_path / "s.rl"))
    memory = Memory(recording, config=ON)
    try:
        await memory.setup()
        await two_groups(memory)
        recording.reset()
        with pytest.raises(ConfigError, match="structural.enabled needs Graph Data Science"):
            await memory.flush()
        assert recording.calls == [("read", Q.Gds.VERSION)]
    finally:
        await memory.close()


@pytest.mark.parametrize("algorithm", ["fastrp", "node2vec", "hashgnn"])
async def test_each_algorithm_writes_vectors_and_neighbours(neo4j_store, algorithm):
    config = ON.with_values({"structural.algorithm": algorithm, "structural.walks_per_node": 4, "structural.walk_length": 6,
                             "structural.window_size": 3, "structural.embedding_density": 16,
                             "structural.binarize_dimension": 16})
    memory = Memory(neo4j_store, Embedder(), config=config)
    await memory.setup()
    ids = await two_groups(memory)
    other = await two_groups(memory, "u2")
    result = await memory.flush()
    assert result.complete, result
    got = await vectors(neo4j_store, "u1")
    live = {ids[k] for k in ("Rose", "Tulip", "Volvo", "Saab", "g0", "g1", "g2", "c0", "c1", "c2", "gs")}
    assert set(got) == live  # not the tombstone, not the user's own entity
    assert all(len(v) == 16 for v in got.values())
    found = await edges(neo4j_store, "u1")
    assert found and {a for a, _ in found} <= live and {b for _, b in found} <= live
    assert max(sum(1 for a, _ in found if a == node) for node in live) <= 3
    assert set(await vectors(neo4j_store, "u2")).isdisjoint(got)
    assert not {other["Rose"]} & {b for _, b in found}
    assert await neo4j_store.read("CALL gds.graph.list() YIELD graphName RETURN graphName", {}) == []
    # Deterministic: a fresh run over a fresh projection writes the same vectors.
    await neo4j_store.write("MATCH (p:PipelineMeta) WHERE p.id STARTS WITH 'analysis:' DELETE p", {})
    await memory.flush()
    again = await vectors(neo4j_store, "u1")
    assert {k: [round(x, 6) for x in v] for k, v in again.items()} == {k: [round(x, 6) for x in v] for k, v in got.items()}
    assert await edges(neo4j_store, "u1") == found  # rewritten, none left from the earlier run


async def test_the_groups_are_nearest_to_each_other(neo4j_store):
    memory = Memory(neo4j_store, Embedder(), config=ON.with_values({"structural.neighbours": 2}))
    await memory.setup()
    ids = await two_groups(memory)
    await memory.flush()
    found = await edges(neo4j_store, "u1")
    garden = {ids[k] for k in ("g0", "g1", "g2")}
    garage = {ids[k] for k in ("c0", "c1", "c2")}
    for a, b in found:
        if a in garden and (b in garden or b in garage):
            assert b in garden
        if a in garage and (b in garden or b in garage):
            assert b in garage


async def test_text_features_change_the_vectors_and_no_embedder_is_noted(neo4j_store):
    memory = Memory(neo4j_store, Embedder(), config=ON)
    await memory.setup()
    await two_groups(memory)
    await memory.flush()
    with_text = await vectors(neo4j_store, "u1")
    plain = Memory(neo4j_store, Embedder(), config=ON.with_values({"structural.text_features": False}))
    await plain.flush()
    assert await vectors(neo4j_store, "u1") != with_text
    bare = Memory(neo4j_store, config=ON.with_values({"structural.seed": 7}))
    result = await bare.flush()
    assert "no embedder: the structural embeddings are computed from the graph alone" in result.stage("structural").notes


async def test_second_flush_makes_no_projection_and_max_nodes_clears(neo4j_store):
    recording = RecordingStore(neo4j_store)
    memory = Memory(recording, Embedder(), config=ON)
    await memory.setup()
    await two_groups(memory)
    await memory.flush()
    recording.reset()
    assert (await memory.flush()).stage("structural").written == {"users_current": 1}
    assert recording.writes == [] and not any("gds.graph.project" in c for c in recording.gds)
    small = Memory(neo4j_store, Embedder(), config=ON.with_values({"structural.max_nodes": 3}))
    result = await small.flush()
    assert any("above structural.max_nodes" in note for note in result.stage("structural").notes)
    assert await vectors(neo4j_store, "u1") == {} and await edges(neo4j_store, "u1") == []


async def test_a_timeout_fails_the_user_and_leaves_its_earlier_results(neo4j_store):
    from test_analysis_bounds import SLOW_PROJECTION, Substituting

    memory = Memory(neo4j_store, Embedder(), config=ON)
    await memory.setup()
    await two_groups(memory)
    await memory.flush()
    before = await vectors(neo4j_store, "u1")
    slow = Substituting(neo4j_store, Q.GdsGraph.PROJECT_USER_ANALYSIS_FEATURES, SLOW_PROJECTION)
    rerun = Memory(slow, Embedder(), config=ON.with_values({"structural.seed": 9, "analytics.timeout_seconds": 1}))
    with pytest.raises(ProcessingError):
        await rerun.flush()
    assert await vectors(neo4j_store, "u1") == before


async def test_forget_of_a_conversation_removes_the_users_structure(neo4j_store):
    memory = Memory(neo4j_store, Embedder(), config=ON)
    await memory.setup()
    await two_groups(memory)
    await memory.flush()
    await memory.forget(Scope("u1", conversation_id="c-u1"))
    assert await vectors(neo4j_store, "u1") == {} and await edges(neo4j_store, "u1") == []
    assert await neo4j_store.read("MATCH (p:PipelineMeta) WHERE p.id STARTS WITH 'analysis:' RETURN p.id", {}) == []



@pytest.mark.parametrize("features", [False, True], ids=["structure", "text-features"])
async def test_the_projection_leaves_out_review_edges_and_the_tracks_own_outputs(neo4j_store, features):
    """Section 4 (10-salience-and-paths.md B1.1): SAME_AS, MERGED_REL, STRUCT_SIMILAR and
    SUGGESTED_RELATION are not projected; a MENTIONS edge added the same way is. Both of row
    19's projections: the one with text features is what `structural.enabled` projects by default
    (section 9's `test_projection_leaves_out_review_edges_and_own_outputs`)."""
    from neo4j_agent_memory.analytics import projected_named
    from neo4j_agent_memory.write.salience import analysis_types

    memory = Memory(neo4j_store, Embedder(), config=ON)
    await memory.setup()
    ids = await two_groups(memory)
    cypher = Q.GdsGraph.PROJECT_USER_ANALYSIS_FEATURES if features else Q.GdsGraph.PROJECT_USER_ANALYSIS
    params = {"userId": "u1", "types": analysis_types(memory), **({"zeros": [0.0] * DIM} if features else {})}

    async def relationships() -> int:
        async with projected_named(neo4j_store, cypher, params) as graph:
            return graph.relationship_count

    before = await relationships()
    link = "MATCH (a {id: $a}), (b {id: $b}) CALL (a, b) { CREATE (a)-[:%s {status: 'pending'}]->(b) }"
    for kind, a, b in (("SAME_AS", "Volvo", "Rose"), ("MERGED_REL", "Saab", "Tulip"),
                       ("STRUCT_SIMILAR", "c0", "g1"), ("SUGGESTED_RELATION", "Volvo", "Tulip")):
        await neo4j_store.write(link % kind, {"a": ids[a], "b": ids[b]})
    assert await relationships() == before
    await neo4j_store.write(link % "MENTIONS", {"a": ids["c0"], "b": ids["Rose"]})
    assert await relationships() > before  # the count does see an edge of a projected type


# --- The readers, both backends, over what write_structure writes -----------------------------


async def readers_seed(memory: Memory) -> dict[str, str]:
    ids = {"ana": await entity(memory, "u1", "Ana")}
    ids["top"] = await say(memory, "u1", "budget for the trip", [ids["ana"]], message_id="top")
    ids["near"] = await say(memory, "u1", "the hotel in Porto", [], message_id="near")
    ids["far"] = await say(memory, "u1", "budget again, later", [], message_id="far")
    ids["other_conv"] = await say(memory, "u1", "the hotel again", [], conversation="c-two", message_id="elsewhere")
    ids["stranger"] = await say(memory, "u2", "the hotel of u2", [], message_id="stranger")
    unit = [1.0] + [0.0] * 3
    await write_structure(memory, "u1", {"top": ("Message", unit), "near": ("Message", [0.9, 0.1, 0, 0]),
                                         "far": ("Message", [0.0, 1.0, 0, 0]), "elsewhere": ("Message", unit),
                                         ids["ana"]: ("Entity", unit)},
                          [("top", "Message", "near", "Message", 0.9), ("top", "Message", "elsewhere", "Message", 0.95),
                           (ids["ana"], "Entity", "near", "Message", 0.8)])
    await write_structure(memory, "u2", {"stranger": ("Message", unit)}, [])
    return ids


async def test_structural_leg_reaches_neighbours(store):
    memory = Memory(store, config=CONFIG.with_values({"context.structural_leg": True}))
    await memory.setup()
    await readers_seed(memory)
    context = await memory.context("budget", Scope("u1", conversation_id="c-u1"))
    excerpts = context.section("excerpts").sources
    assert "near" in excerpts  # shares no word with the query: reached through the leg
    assert "elsewhere" not in excerpts and "stranger" not in excerpts
    assert [(r.kind, r.status) for r in context.legs if r.leg == "structural"] == [("message", "ran")]
    without = await Memory(store, config=CONFIG).context("budget", Scope("u1", conversation_id="c-u1"))
    assert "near" not in without.section("excerpts").sources


async def test_structural_feature_only_reorders(store):
    base = CONFIG.with_values({"context.fusion": "rrf", "context.structural_from_hits": 1})
    memory = Memory(store, config=base)
    await memory.setup()
    await readers_seed(memory)
    without = await memory.context("budget", Scope("u1"))
    reading = Memory(store, config=base.with_values({"context.structural_feature": True,
                                                     "context.structural_feature_weight": 5.0}))
    with_leg = await reading.context("budget", Scope("u1"))
    assert sorted(without.section("excerpts").sources) == sorted(with_leg.section("excerpts").sources)
    assert [(r.kind, r.status) for r in with_leg.legs if r.leg == "structural_feature"] == [("message", "ran")]


async def test_structural_readers_skip_a_user_never_analysed(store):
    memory = Memory(store, config=CONFIG.with_values({"context.structural_leg": True, "context.fusion": "rrf",
                                                      "context.structural_feature": True}))
    await memory.setup()
    await say(memory, "u1", "budget note", [])
    context = await memory.context("budget", Scope("u1"))
    assert {(r.leg, r.reason) for r in context.legs if r.status == "skipped"} >= {
        ("structural", "the seeds have no structural neighbours"),
        ("structural_feature", "no seed has a structural embedding")}


async def test_the_statement_leg_seeds_include_the_statements_own_first_round(store):
    """Section 6.1, step 1: for the statement leg, the first `structural_from_hits` of the
    Statements section's own first-round fusion are seeds too. A statement reached only from
    a statement hit (no entity, no message seed reaches it) is found only so."""
    config = CONFIG.with_values({"context.assemble": True, "context.statements": True, "context.structural_leg": True})
    memory = Memory(store, config=config)
    await memory.setup()
    hit = await fact(memory, "u1", "the budget is 6200", [])
    near = await fact(memory, "u1", "the hotel in Porto", [])
    await write_structure(memory, "u1", {hit: ("Fact", [1.0, 0.0]), near: ("Fact", [0.9, 0.1])},
                          [(hit, "Fact", near, "Fact", 0.9)])
    context = await memory.context("budget", Scope("u1"))
    assert near in context.section("statements").sources
    assert ("statement", "ran") in [(r.kind, r.status) for r in context.legs if r.leg == "structural"]
    without = await Memory(store, config=CONFIG.with_values({"context.assemble": True, "context.statements": True})
                           ).context("budget", Scope("u1"))
    assert near not in without.section("statements").sources
