"""Queue rows 21a and 21b (docs/candidates/21-gds-experiments.md parts A and B): suggested
relations from link prediction, read only by row 8's spreading; and betweenness over the
user's entities and conversations, read by a feature leg. The steps run on Neo4j with GDS;
the readers on both backends over what the internal writers wrote. No model is called."""

from __future__ import annotations

import pytest

from graph_seed import CONFIG, RecordingStore, entity, fact, say
from neo4j_agent_memory import ConfigError, Memory, Scope
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.stores import RelateStore
from neo4j_agent_memory.write.betweenness import write_betweenness
from neo4j_agent_memory.write.entity_structure import write_neighbourhoods
from neo4j_agent_memory.write.link_prediction import write_suggestions

LINKS = CONFIG.with_values({"link_prediction.enabled": True, "link_prediction.similarity_cutoff": 0.5})
BRIDGES = CONFIG.with_values({"betweenness.enabled": True})
SPREAD = CONFIG.with_values({"context.spread_leg": True, "context.expansion_min_entities": 1,
                             "context.expansion_from_hits": 0})


def test_values_are_checked():
    for bad in ({"context.spread_suggested": True}, {"context.betweenness_feature": True},
                {"link_prediction.dimension": 1024}, {"link_prediction.top_k": 0}, {"link_prediction.min_common": -1},
                {"betweenness.sampling_size": 0}, {"context.betweenness_weight": 0}):
        with pytest.raises(ConfigError):
            CONFIG.with_values(bad)
    with pytest.raises(ConfigError, match="context.spread_suggested needs context.spread_leg"):
        CONFIG.with_values({"context.spread_suggested": True})
    with pytest.raises(ConfigError, match="context.betweenness_feature needs context.fusion = 'rrf'"):
        CONFIG.with_values({"context.betweenness_feature": True})


async def suggestions(store) -> list[tuple[str, str, int]]:
    rows = await store.read("MATCH (a:Entity)-[r:SUGGESTED_RELATION]->(b:Entity) RETURN a.name AS a, b.name AS b, "
                            "r.commonNeighbours AS common, a.id < b.id AS ordered ORDER BY a, b", {})
    assert all(row["ordered"] for row in rows)
    return [(row["a"], row["b"], row["common"]) for row in rows]


# --- 21a: link prediction ------------------------------------------------------------------


async def test_suggestions_only_where_no_relation(neo4j_store):
    memory = Memory(neo4j_store, None, LINKS)
    await memory.setup()
    ids = {name: await entity(memory, "u1", name) for name in ("Ana", "Bea", "Cid", "Dan", "Eva", "Fay", "Gus")}
    ids["user"] = await entity(memory, "u1", "user", "person")
    # Ana and Bea share Cid, Dan and Eva and are never related; Fay and Gus share them too but KNOW each other.
    for who in ("Ana", "Bea", "Fay", "Gus"):
        for hub in ("Cid", "Dan", "Eva"):
            await say(memory, "u1", f"{who} with {hub}", [ids[who], ids[hub], ids["user"]], message_id=f"{who}-{hub}")
    await memory.long_term.add_relationship(Scope("u1"), ids["Fay"], ids["Gus"], "KNOWS")
    stranger = await entity(memory, "u2", "Ana")
    await say(memory, "u2", "Ana alone", [stranger], message_id="u2-m")
    result = await memory.flush()
    report = result.stage("link_prediction")
    found = await suggestions(neo4j_store)
    pairs = {frozenset((a, b)) for a, b, _ in found}
    assert frozenset(("Ana", "Bea")) in pairs and frozenset(("Fay", "Gus")) not in pairs
    assert all("user" not in pair for pair in pairs)
    per: dict[str, int] = {}
    for a, b, common in found:
        assert common >= 1
        per[a], per[b] = per.get(a, 0) + 1, per.get(b, 0) + 1
    assert max(per.values()) <= 3 and report.written["suggestions"] == len(found)
    rows = await neo4j_store.read("MATCH (a:Entity)-[r:SUGGESTED_RELATION]->(b:Entity) RETURN DISTINCT a.userId AS u, "
                                  "b.userId AS v", {})
    assert rows == [{"u": "u1", "v": "u1"}]
    first = found
    recording = RecordingStore(neo4j_store)
    again = await Memory(recording, None, LINKS).flush()  # nothing new: no GDS call, no write
    assert recording.writes == [] and recording.gds == ["RETURN gds.version() AS version",
                                                        Q.GdsGraph.STALE_PROJECTIONS]
    assert again.stage("link_prediction").written == {"users_current": 2} and await suggestions(neo4j_store) == first
    await neo4j_store.write("MATCH (p:PipelineMeta) WHERE p.id STARTS WITH 'analysis:' DETACH DELETE p", {})
    await memory.flush()
    assert await suggestions(neo4j_store) == first  # deterministic
    # A SAME_AS of any status between two keeps them from being suggested.
    await neo4j_store.write("MATCH (a:Entity {id: $a}), (b:Entity {id: $b}) CREATE (a)-[:SAME_AS {status: 'rejected'}]->(b)",
                            {"a": ids["Ana"], "b": ids["Bea"]})
    await neo4j_store.write("MATCH (p:PipelineMeta) WHERE p.id STARTS WITH 'analysis:' DETACH DELETE p", {})
    await memory.flush()
    assert frozenset(("Ana", "Bea")) not in {frozenset((a, b)) for a, b, _ in await suggestions(neo4j_store)}


async def seeded(memory: Memory) -> dict[str, str]:
    ids = {"ana": await entity(memory, "u1", "Ana"), "bea": await entity(memory, "u1", "Bea")}
    ids["about_bea"] = await say(memory, "u1", "the hotel booking", [ids["bea"]], message_id="about-bea")
    ids["about_ana"] = await say(memory, "u1", "Ana called", [ids["ana"]], message_id="about-ana")
    await write_suggestions(memory, "u1", [{"a": min(ids["ana"], ids["bea"]), "b": max(ids["ana"], ids["bea"]),
                                            "score": 0.9, "common": 2}])
    return ids


async def test_suggestions_are_never_relations(store):
    memory = Memory(store, None, CONFIG.with_values({"context.assemble": True, "context.entities": True}))
    await memory.setup()
    ids = await seeded(memory)
    assert await memory.long_term.get_related_entities(Scope("u1"), ids["ana"]) == []
    rows = await memory._read(Q.ENTITY_RELATIONSHIPS, {**Scope("u1").params(), "entityId": ids["ana"],
                                                         "relationTypes": [*memory.config.long_term.allowed_relations,
                                                                           "RELATED_TO"]})
    assert rows == []  # what a merge copies (07 section 6.2): a merged entity's suggestions are not copied
    context = await memory.context("Ana", Scope("u1"))
    section = context.section("entities")
    assert section is not None and "Bea" not in section.text
    community = await memory._read(Q.COMMUNITY_RELATIONS, {"userId": "u1", "relationTypes": ["KNOWS", "RELATED_TO"]})
    assert community == []  # row 14's graph, row 10's paths and the summaries read typed relations only


async def test_spread_suggested(store):
    memory = Memory(store, None, SPREAD)
    await memory.setup()
    ids = await seeded(memory)
    without = await memory.context("Ana", Scope("u1"))
    assert ids["about_bea"] not in without.section("excerpts").sources
    reading = Memory(store, None, SPREAD.with_values({"context.spread_suggested": True}))
    with_suggested = await reading.context("Ana", Scope("u1"))
    assert ids["about_bea"] in with_suggested.section("excerpts").sources  # over the suggestion, a turn about Bea
    other = await reading.context("Ana", Scope("u2"))
    assert other.section("excerpts") is None  # another user's suggestion reaches nothing of u1's


# --- 21b: betweenness ----------------------------------------------------------------------


async def test_bridge_entity_scores_highest(neo4j_store):
    memory = Memory(neo4j_store, None, BRIDGES)
    await memory.setup()
    paris = await entity(memory, "u1", "Paris", "location")
    locals_ = []
    for c in ("trip", "job", "move"):
        own = await entity(memory, "u1", f"{c} friend")
        locals_.append(own)
        await say(memory, "u1", f"{c}: Paris", [paris, own], conversation=f"c-{c}", message_id=f"{c}-1")
        await say(memory, "u1", f"{c} again", [own], conversation=f"c-{c}", message_id=f"{c}-2")
    tomb = await entity(memory, "u1", "Paname", "location", mergedInto=paris)
    await say(memory, "u1", "Paname", [tomb], conversation="c-other", message_id="other-1")
    result = await memory.flush()
    assert result.stage("betweenness").written["users_run"] == 1
    rows = {row["id"]: row["b"] for row in await neo4j_store.read(
        "MATCH (e:Entity) WHERE e.betweenness IS NOT NULL RETURN e.id AS id, e.betweenness AS b", {})}
    assert rows[paris] == 1.0 and all(rows[own] < 1.0 for own in locals_) and tomb not in rows
    assert await neo4j_store.read("CALL gds.graph.list() YIELD graphName RETURN graphName", {}) == []
    sampled = Memory(neo4j_store, None, BRIDGES.with_values({"betweenness.sampling_size": 3, "betweenness.sampling_seed": 7}))
    assert (await sampled.flush()).stage("betweenness").written["users_run"] == 1  # a changed value runs the user again
    scores = await neo4j_store.read("MATCH (e:Entity) WHERE e.betweenness IS NOT NULL RETURN e.betweenness AS b", {})
    assert len(scores) == len(rows) and all(0.0 <= row["b"] <= 1.0 for row in scores)


async def test_betweenness_feature_only_reorders(store):
    base = CONFIG.with_values({"context.fusion": "rrf"})
    memory = Memory(store, None, base)
    await memory.setup()
    a, b = await entity(memory, "u1", "Ana"), await entity(memory, "u1", "Bea")
    for i in range(3):
        await say(memory, "u1", f"budget note {i}", [a if i else b], message_id=f"n{i}")
    await write_betweenness(memory, "u1", {a: 0.2, b: 1.0})
    without = await memory.context("budget", Scope("u1"))
    reading = Memory(store, None, base.with_values({"context.betweenness_feature": True, "context.betweenness_weight": 5.0}))
    with_leg = await reading.context("budget", Scope("u1"))
    assert sorted(without.section("excerpts").sources) == sorted(with_leg.section("excerpts").sources)
    assert with_leg.section("excerpts").sources[0] == "n0"  # the turn about the bridge first
    assert [(r.kind, r.status) for r in with_leg.legs if r.leg == "betweenness"] == [("message", "ran")]
    shared = await reading.context("budget", Scope(""))
    assert [(r.status, r.reason) for r in shared.legs if r.leg == "betweenness"] == [
        ("skipped", "a shared scope has no per-user analysis")]


async def test_row21_values_on_relate_raise_before_any_write(tmp_path):
    for value in ("link_prediction.enabled", "betweenness.enabled"):
        store = await RelateStore.open(tmp_path / f"{value}.rl")
        try:
            recording = RecordingStore(store)
            memory = Memory(recording, None, CONFIG.with_values({value: True}))
            await memory.setup()
            await say(memory, "u1", "Ana", [])
            recording.reset()
            with pytest.raises(ConfigError, match=f"{value} needs Graph Data Science"):
                await memory.flush()
            assert recording.writes == [] and recording.gds == ["RETURN gds.version() AS version"]
        finally:
            await store.close()


# --- forget (ADR 0100) ------------------------------------------------------------------------


async def test_forget_removes_the_rows_results_with_every_value_off(store):
    memory = Memory(store, None, CONFIG)
    await memory.setup()
    results = {}
    for user in ("u1", "u2"):
        a, b = await entity(memory, user, "Ana"), await entity(memory, user, "Bea")
        await say(memory, user, "Ana and Bea", [a, b], conversation=f"c-{user}")
        await fact(memory, user, "Ana knows Bea", [a, b])
        await write_suggestions(memory, user, [{"a": min(a, b), "b": max(a, b), "score": 0.9, "common": 1}])
        await write_betweenness(memory, user, {a: 1.0, b: 0.5})
        await write_neighbourhoods(memory, user, {a: [1.0, 0.0], b: [0.0, 1.0]})
        results[user] = (a, b)

    async def left(user: str) -> dict[str, int]:
        params = {"u": user}
        return {
            "suggestions": len(await store.read("MATCH (a:Entity)-[r:SUGGESTED_RELATION]->() WHERE a.userId = $u RETURN r", params)),
            "betweenness": len(await store.read("MATCH (e:Entity) WHERE e.userId = $u AND e.betweenness IS NOT NULL RETURN e", params)),
            "neighbourhood": len(await store.read(
                "MATCH (e:Entity) WHERE e.userId = $u AND e.neighbourhoodEmbedding IS NOT NULL RETURN e", params)),
            "records": len(await store.read("MATCH (p:PipelineMeta) WHERE p.userId = $u AND p.id STARTS WITH 'analysis:' "
                                            "RETURN p", params)),
            "entities": len(await store.read("MATCH (e:Entity) WHERE e.userId = $u RETURN e", params)),
        }

    assert await left("u1") == {"suggestions": 1, "betweenness": 2, "neighbourhood": 2, "records": 3, "entities": 2}
    await memory.forget(Scope("u1", conversation_id="c-u1"))
    assert await left("u1") == {"suggestions": 0, "betweenness": 0, "neighbourhood": 0, "records": 0, "entities": 2}
    assert await left("u2") == {"suggestions": 1, "betweenness": 2, "neighbourhood": 2, "records": 3, "entities": 2}
    await memory.forget(Scope("u2"))
    assert await left("u2") == {"suggestions": 0, "betweenness": 0, "neighbourhood": 0, "records": 0, "entities": 0}
