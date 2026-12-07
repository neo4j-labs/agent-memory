"""Queue row 20 (docs/candidates/20-path-embeddings.md): path embeddings, an after-pass step
(`random_walk` on Neo4j with GDS, `shortest` on both backends) read by the `path` leg on both
backends. The embedder is a deterministic fake; no model is called."""

from __future__ import annotations

import pytest

from conftest import DIM, axis
from graph_seed import CONFIG, RecordingStore, entity, say
from neo4j_agent_memory import ConfigError, FlushResult, Memory, Scope
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.write import path_embeddings as P

ON = CONFIG.with_values({"path_embeddings.enabled": True})
SHORTEST = ON.with_values({"path_embeddings.method": "shortest"})


class Embedder:
    def __init__(self) -> None:
        self.texts: list[str] = []

    def embed_query(self, text: str) -> list[float]:
        self.texts.append(text)
        return axis(1, tilt=0.3) if "Lisbon" in text else axis(5, tilt=0.3)


async def graph(memory: Memory, user: str = "u1") -> dict[str, str]:
    """Ana LIVES_IN Lisbon, Marco WORKS_AT Lisbon Tech, Lisbon Tech LOCATED_IN Lisbon; turns naming
    pairs of them; the user's own entity in every turn."""
    scope = Scope(user)
    ids = {name: await entity(memory, user, name, kind) for name, kind in (
        ("Ana", "person"), ("Lisbon", "location"), ("Marco", "person"), ("Lisbon Tech", "organization"),
        ("user", "person"))}
    await memory.long_term.add_relationship(scope, ids["Ana"], ids["Lisbon"], "LIVES_IN")
    await memory.long_term.add_relationship(scope, ids["Marco"], ids["Lisbon Tech"], "WORKS_AT")
    await memory.long_term.add_relationship(scope, ids["Lisbon Tech"], ids["Lisbon"], "LOCATED_IN")
    ids["t1"] = await say(memory, user, "Ana moved to Lisbon", [ids["Ana"], ids["Lisbon"], ids["user"]], message_id=f"{user}-t1")
    ids["t2"] = await say(memory, user, "Marco started at the institute", [ids["Marco"], ids["Lisbon Tech"], ids["user"]],
                          message_id=f"{user}-t2")
    ids["t3"] = await say(memory, user, "the institute is downtown", [ids["Lisbon Tech"], ids["Lisbon"]], message_id=f"{user}-t3")
    ids["t4"] = await say(memory, user, "unrelated note", [], message_id=f"{user}-t4")
    ids["t5"] = await say(memory, user, "Ana and Marco met once", [ids["Ana"], ids["Marco"]], message_id=f"{user}-t5")
    return ids


async def stored(store, user: str) -> list[dict]:
    return await store.read("MATCH (p:EntityPath) WHERE p.userId = $u RETURN p.id AS id, p.text AS text, "
                            "p.entityIds AS ids, p.embedding AS embedding, COUNT { (p)-[:THROUGH]->() } AS through "
                            "ORDER BY id", {"u": user})


def test_simple_choose_and_text():
    assert P.simple(["b", "a", "b", "c"]) == ("a", "b")
    assert P.simple(["c", "b", "a"]) == ("a", "b", "c")
    weights = {("a", "b"): 2.0, ("b", "c"): 1.0, ("c", "d"): 0.5}
    kept = P.choose([("a", "b"), ("a", "b", "c"), ("c", "d"), ("b", "c")], weights, max_paths=3, max_per_entity=2)
    assert [path for path, _ in kept] == [("a", "b", "c"), ("a", "b"), ("c", "d")]
    entities = {"a": {"name": "Ana", "type": "PERSON"}, "b": {"name": "Lisbon", "type": "location"},
                "c": {"name": "Alfama flat", "type": "location"}}
    relations = {("a", "b"): [{"source": "a", "target": "b", "type": "LIVES_IN", "predicate": None, "lastSeenAt": None}],
                 ("b", "c"): [{"source": "c", "target": "b", "type": "RELATED_TO", "predicate": "near", "lastSeenAt": None}]}
    assert P.path_text(["a", "b", "c"], entities, relations, 600) == \
        "Ana (person) LIVES_IN Lisbon (location); Alfama flat (location) NEAR Lisbon."
    assert P.path_text(["a", "c"], entities, {}, 600) == "Ana (person) is mentioned with Alfama flat (location)."
    assert P.path_text(["a", "c"], entities, {}, 20).endswith(" […]") and len(P.path_text(["a", "c"], entities, {}, 20)) <= 20


async def test_path_embeddings_off_changes_nothing(store):
    recording = RecordingStore(store)
    memory = Memory(recording, Embedder(), config=CONFIG)
    await memory.setup()
    await graph(memory)
    recording.reset()
    assert await memory.flush() == FlushResult((), 0, 0)
    assert recording.calls == []


async def test_path_embeddings_need_an_embedder(store):
    recording = RecordingStore(store)
    memory = Memory(recording, config=SHORTEST)
    await memory.setup()
    recording.reset()
    with pytest.raises(ConfigError, match="path_embeddings.enabled needs an embedder"):
        await memory.flush()
    assert recording.writes == []


async def test_random_walk_on_relate_is_refused(tmp_path):
    from neo4j_agent_memory.stores import RelateStore

    memory = Memory(await RelateStore.open(tmp_path / "s.rl"), Embedder(), config=ON)
    try:
        await memory.setup()
        with pytest.raises(ConfigError, match="path_embeddings.enabled needs Graph Data Science.*'shortest'"):
            await memory.flush()
    finally:
        await memory.close()


async def test_shortest_paths(store):
    embedder = Embedder()
    memory = Memory(store, embedder, config=SHORTEST)
    await memory.setup()
    ids = await graph(memory)
    other = await graph(memory, "u2")
    result = await memory.flush()
    assert result.complete, result
    paths = await stored(store, "u1")
    texts = sorted(p["text"] for p in paths)
    # Typed chains between related or co-mentioned pairs; never the user's own entity.
    assert "Ana (person) LIVES_IN Lisbon (location)." in texts
    assert "Lisbon Tech (organization) LOCATED_IN Lisbon (location)." in texts
    assert all("user" not in t for t in texts)
    for p in paths:
        assert len(p["embedding"]) == DIM and p["through"] == len(p["ids"])
        assert not set(p["ids"]) & {other[k] for k in ("Ana", "Lisbon", "Marco", "Lisbon Tech")}
    assert ids["user"] not in {e for p in paths for e in p["ids"]}
    # Ana and Marco are co-mentioned but not related: their pair gives the typed chain through Lisbon.
    assert "Ana (person) LIVES_IN Lisbon (location); Lisbon Tech (organization) LOCATED_IN Lisbon; " \
           "Marco (person) WORKS_AT Lisbon Tech." in texts or \
           "Marco (person) WORKS_AT Lisbon Tech (organization); Lisbon Tech LOCATED_IN Lisbon (location); " \
           "Ana (person) LIVES_IN Lisbon." in texts
    report = result.stage("path_embeddings")
    assert report.written["users_run"] == 2
    assert report.written["embedded"] == report.written["paths"] == len(paths) + len(await stored(store, "u2"))


async def test_paths_are_embedded_once(store):
    embedder = Embedder()
    recording = RecordingStore(store)
    memory = Memory(recording, embedder, config=SHORTEST)
    await memory.setup()
    await graph(memory)
    await memory.flush()
    first = len(embedder.texts)
    recording.reset()
    second = await memory.flush()
    assert second.stage("path_embeddings").written == {"users_current": 1}
    assert len(embedder.texts) == first and recording.writes == []
    # A changed value runs the user again; unchanged texts are not embedded again.
    again = Memory(store, embedder, config=SHORTEST.with_values({"path_embeddings.max_paths": 299}))
    assert (await again.flush()).stage("path_embeddings").written.get("embedded") is None
    assert len(embedder.texts) == first


async def test_random_walk_paths(neo4j_store):
    memory = Memory(neo4j_store, Embedder(), config=ON.with_values({"path_embeddings.max_per_entity": 3}))
    await memory.setup()
    ids = await graph(memory)
    await graph(memory, "u2")
    result = await memory.flush()
    assert result.complete, result
    paths = await stored(neo4j_store, "u1")
    assert paths
    for p in paths:
        assert 2 <= len(p["ids"]) <= 4 and len(set(p["ids"])) == len(p["ids"]) and p["ids"][0] <= p["ids"][-1]
        assert ids["user"] not in p["ids"]
    through = {}
    for p in paths:
        for e in p["ids"]:
            through[e] = through.get(e, 0) + 1
    assert max(through.values()) <= 3
    assert any("is mentioned with" in p["text"] for p in paths) or any("LIVES_IN" in p["text"] for p in paths)
    assert await neo4j_store.read("CALL gds.graph.list() YIELD graphName RETURN graphName", {}) == []
    # Deterministic.
    await neo4j_store.write("MATCH (p:PipelineMeta) WHERE p.id STARTS WITH 'analysis:' DELETE p", {})
    await memory.flush()
    assert [(p["id"], p["text"]) for p in await stored(neo4j_store, "u1")] == [(p["id"], p["text"]) for p in paths]


async def test_path_leg_retrieves_supporting_turns(store):
    from neo4j_agent_memory import graph_legs

    memory = Memory(store, Embedder(), config=SHORTEST.with_values({"path_embeddings.max_hops": 3}))
    await memory.setup()
    ids = await graph(memory)
    await memory.flush()
    reading = Memory(store, Embedder(), config=CONFIG.with_values({"context.path_leg": True}))
    context = await reading.context("Ana and Marco", Scope("u1"))
    assert [(r.kind, r.status) for r in context.legs if r.leg == "path"] == [("message", "ran")]
    # The leg's own rows: the turns naming both ends of a step of the path Ana - Lisbon - Lisbon Tech - Marco.
    rows, reason = await graph_legs.path_leg(reading, Scope("u1"), reading.config.context, "message",
                                             [ids["Ana"], ids["Marco"]], axis(5))
    assert reason is None
    found = {row["id"] for row in rows}
    assert {ids["t1"], ids["t2"], ids["t3"]} <= found and ids["t4"] not in found


async def test_path_leg_gates(store):
    memory = Memory(store, Embedder(), config=SHORTEST)
    await memory.setup()
    await graph(memory)
    reading = Memory(store, Embedder(), config=CONFIG.with_values({"context.path_leg": True}))
    one = await reading.context("Where is Ana?", Scope("u1"))
    assert [r.reason for r in one.legs if r.leg == "path"] == ["the query names 1 entity; the path leg needs 2"]
    none = await reading.context("Ana and Marco", Scope("u1"))  # nothing flushed yet
    assert [r.reason for r in none.legs if r.leg == "path"] == ["no stored path passes through 2 of the named entities"]
    bare = Memory(store, config=CONFIG.with_values({"context.path_leg": True}))
    assert [r.reason for r in (await bare.context("Ana and Marco", Scope("u1"))).legs if r.leg == "path"] == [
        "no query embedding"]


async def test_path_leg_scope(store):
    memory = Memory(store, Embedder(), config=SHORTEST)
    await memory.setup()
    ids = await graph(memory)
    other = await graph(memory, "u2")
    await say(memory, "u1", "Ana and Lisbon again", [ids["Ana"], ids["Lisbon"]], conversation="c-two", message_id="u1-elsewhere")
    await memory.flush()
    reading = Memory(store, Embedder(), config=CONFIG.with_values({"context.path_leg": True}))
    context = await reading.context("Ana and Marco", Scope("u1", conversation_id="c-u1"))
    shown = context.section("excerpts").sources
    assert "u1-elsewhere" not in shown and not {other["t1"], other["t2"]} & set(shown)


async def test_forget_of_a_conversation_removes_the_users_paths(store):
    memory = Memory(store, Embedder(), config=SHORTEST)
    await memory.setup()
    await graph(memory)
    await memory.flush()
    assert await stored(store, "u1")
    await memory.forget(Scope("u1", conversation_id="c-u1"))
    assert await stored(store, "u1") == []


async def test_snapshot_keeps_paths(neo4j_store, tmp_path):
    from neo4j_agent_memory.snapshot import restore_graph, snapshot_graph
    from neo4j_agent_memory.stores import RelateStore

    memory = Memory(neo4j_store, Embedder(), config=SHORTEST)
    await memory.setup()
    await graph(memory)
    await memory.flush()
    await snapshot_graph(neo4j_store, tmp_path / "snap.jsonl")
    relate = await RelateStore.open(tmp_path / "copy.rl")
    try:
        await Memory(relate, Embedder(), config=CONFIG).setup()
        await restore_graph(relate, tmp_path / "snap.jsonl")
        assert [(p["id"], p["text"], p["through"]) for p in await stored(relate, "u1")] == \
            [(p["id"], p["text"], p["through"]) for p in await stored(neo4j_store, "u1")]
    finally:
        await relate.close()
