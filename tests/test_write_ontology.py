"""Ontology-driven extraction, on both backends: neo4j-graphrag's extractor and pruning, then the
pipeline schema-free extraction shares. Every model is a scripted fake (`write_fakes`); no real
model is called."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from conftest import DIM, wipe_neo4j
from neo4j_agent_memory import ConfigError, EmbeddingConfig, Memory, MemoryConfig, ProcessingError, Scope
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.model_calls import MemoryCache, ModelCaller
from neo4j_agent_memory.schema.v1 import NAMS_DEFAULT_ALLOWED_RELATIONS
from neo4j_agent_memory.stores import Neo4jStore, RelateStore
from neo4j_agent_memory import engine
from neo4j_agent_memory.write import runner
from support.comparison import equivalent
from support.recording import RecordingStore
from write_fakes import store_without_evidence as dump  # the cache-served run writes no evidence record
from write_fakes import ScriptedLLM, edge, graph_reply, node

T0 = datetime(2023, 5, 10, 9, 0, tzinfo=timezone.utc)
CLOCK = datetime(2030, 1, 1, tzinfo=timezone.utc)
BASE = MemoryConfig(embedding=EmbeddingConfig(model="test-embedder", dimensions=DIM))
ON = BASE.with_values({"extract.enabled": True, "extract.schema": "general"})


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(runner, "RETRY_BACKOFF_SECONDS", 0.0)


async def make(store: Any, *, cfg: MemoryConfig = ON, llm: Any = None, **kwargs: Any) -> Memory:
    memory = Memory(store, kwargs.pop("embedder", None), cfg, llm=llm if llm is not None else ScriptedLLM(graph_reply()),
                    clock=lambda: CLOCK, **kwargs)
    await memory.setup()
    return memory


def said(*texts: str, prefix: str = "m") -> list[dict[str, Any]]:
    return [{"id": f"{prefix}{i + 1}", "role": "user", "content": text, "created_at": T0 + timedelta(hours=i)}
            for i, text in enumerate(texts)]


async def graph(memory: Memory) -> tuple[dict[str, str], list[tuple[str, str, str | None, str]]]:
    entities = {r["name"]: r["type"] for r in await memory.store.read("MATCH (e:Entity) RETURN e.name AS name, e.type AS type", {})}
    rows = await memory.store.read(
        "MATCH (s:Entity)-[r]->(t:Entity) RETURN s.name AS s, type(r) AS type, r.predicate AS p, t.name AS t", {})
    return entities, sorted((r["s"], r["type"], r["p"], r["t"]) for r in rows)


LIVES = graph_reply([node("0", "Person", name="user"), node("1", "Location", name="Lisbon")], [edge("0", "1", "LIVES_IN")])


def test_general_ontology_shape():
    from neo4j_agent_memory.write.graphrag_extract import load_schema

    schema = load_schema("general")
    assert [node.label for node in schema.node_types] == ["Person", "Organization", "Location", "Event", "Object"]
    assert [relationship.label for relationship in schema.relationship_types] == [
        "WORKS_AT", "FOUNDED_BY", "LIVES_IN", "LOCATED_IN", "MEMBER_OF", "SUBSIDIARY_OF", "PARTICIPATED_IN", "KNOWS", "OWNS",
    ]
    assert len(schema.patterns) == 13
    assert [[prop.name for prop in node.properties] for node in schema.node_types] == [["name", "description"]] * 5


async def test_bad_schema_is_a_config_error_at_flush(store):
    cfg = BASE.with_values({"extract.enabled": True, "extract.schema": '{"node_types": 5}'})  # builds without error
    recording = RecordingStore(store)
    with pytest.raises(ConfigError, match="not a valid GraphSchema"):
        await Memory(recording, config=cfg, llm=ScriptedLLM()).flush()
    assert recording.calls == []
    with pytest.raises(ConfigError, match="not JSON"):
        BASE.with_values({"extract.schema": "not json"})


async def test_schema_path_writes_through_the_shared_pipeline(store):
    memory = await make(store, llm=ScriptedLLM(LIVES))
    await memory.remember(Scope("u1", conversation_id="c1"), said("I live in Lisbon."))
    result = await memory.flush()
    report = result.stage("extract")
    assert result.complete and report.written == {"entities_created": 2, "mentions": 1, "unattributed": 1,
                                                  "relations_typed": 1}
    entities, relations = await graph(memory)
    assert entities == {"user": "person", "Lisbon": "location"}
    assert relations == [("user", "LIVES_IN", None, "Lisbon")]
    rows = await store.read("MATCH (s:Entity)-[r:LIVES_IN]->(:Entity) RETURN properties(r) AS p", {})
    assert {k: rows[0]["p"][k] for k in ("method", "firstSeenAt", "sourceMessages")} == {
        "method": "llm", "firstSeenAt": T0, "sourceMessages": ["m1"]}
    keys = sorted(r["key"] for r in await store.read("MATCH (e:Entity) RETURN e.key AS key", {}))
    assert keys == ["u1|location|lisbon", "u1|person|user"]


async def test_pruning_is_applied_and_counted(store):
    reply = graph_reply(
        [node("0", "Person", name="user", age=41), node("1", "Animal", name="Rex"),
         node("2", "Location", description="A city."), node("3", "Location", name="Lisbon")],
        [edge("0", "3", "LIVES_IN"), edge("0", "3", "LIKES"), edge("0", "1", "OWNS")],
    )
    memory = await make(store, llm=ScriptedLLM(reply))
    await memory.remember(Scope("u1", conversation_id="c1"), said("I like Lisbon, and Rex the dog."))
    report = (await memory.flush()).stage("extract")
    assert report.dropped == {"pruned_not_in_schema": 2,               # the Animal node and the LIKES relationship
                              "pruned_missing_required_property": 1,   # the Location without a name
                              "pruned_invalid_start_or_end_node": 1,   # OWNS, to the pruned Animal
                              "pruned_property": 1}                    # age
    entities, relations = await graph(memory)
    assert entities == {"user": "person", "Lisbon": "location"} and relations == [("user", "LIVES_IN", None, "Lisbon")]
    assert "age" not in (await store.read("MATCH (e:Entity {name: 'user'}) RETURN properties(e) AS p", {}))[0]["p"]


async def test_pruning_fixes_direction(store):
    reply = graph_reply([node("0", "Person", name="user"), node("1", "Location", name="Lisbon")], [edge("1", "0", "LIVES_IN")])
    memory = await make(store, llm=ScriptedLLM(reply))
    await memory.remember(Scope("u1", conversation_id="c1"), said("I live in Lisbon."))
    await memory.flush()
    assert (await graph(memory))[1] == [("user", "LIVES_IN", None, "Lisbon")]


async def test_owns_is_related_to_unless_allowlisted(store):
    reply = graph_reply([node("0", "Person", name="user"), node("1", "Object", name="Bike")], [edge("0", "1", "OWNS")])
    memory = await make(store, llm=ScriptedLLM(reply))
    await memory.remember(Scope("u1", conversation_id="c1"), said("My bike is red."))
    await memory.flush()
    assert (await graph(memory))[1] == [("user", "RELATED_TO", "owns", "Bike")]
    allowed = ON.with_values({"long_term.allowed_relations": (*NAMS_DEFAULT_ALLOWED_RELATIONS, "OWNS")})
    memory = await make(store, cfg=allowed, llm=ScriptedLLM(reply))
    await memory.remember(Scope("u2", conversation_id="c2"), said("My bike is red.", prefix="x"))
    await memory.flush()
    rows = await store.read("MATCH (s:Entity {userId: 'u2'})-[r]->(t:Entity) RETURN type(r) AS type", {})
    assert [r["type"] for r in rows] == ["OWNS"]


async def test_template_is_the_core_template(store, tmp_path):
    from neo4j_graphrag.generation.prompts import ERExtractionTemplate

    from neo4j_agent_memory.write.graphrag_extract import CORE_TEMPLATE, load_schema

    llm = ScriptedLLM(graph_reply())
    memory = await make(store, llm=llm)
    await memory.remember(Scope("u1", conversation_id="c1"), said("I live in Lisbon."))
    await memory.flush()
    (prompt,) = llm.calls
    window = "[1] TARGET 2023-05-10 (Wednesday) user: I live in Lisbon."
    schema = load_schema("general")
    assert isinstance(prompt, str) and llm.formats == [None]  # text mode, the default
    assert prompt.startswith(CORE_TEMPLATE.split("\n", 1)[0])
    assert str(schema.model_dump(exclude_none=True)) in prompt  # the repr, as neo4j-graphrag formats it
    assert prompt.endswith("Messages:\n\n" + window)
    assert '{"nodes": [{"id": "0", "label": "Person", "properties": {"name": "user"}}' in prompt
    # neo4j-graphrag's own template, by name.
    other = ScriptedLLM(graph_reply())
    memory = await make(store, cfg=ON.with_values({"extract.graphrag_prompt": "graphrag"}), llm=other)
    await engine.reset_stage(memory, "extract", Scope("u1"))
    await memory.flush()
    assert other.calls == [ERExtractionTemplate().format(text=window, schema=schema.model_dump(exclude_none=True), examples="")]


async def test_invalid_json_fails_the_window(store):
    calls = ModelCaller(MemoryCache())
    llm = ScriptedLLM(lambda text: "sorry")
    memory = await make(store, cfg=ON.with_values({"flush.attempts": 2}), llm=llm, calls=calls)
    await memory.remember(Scope("u1", conversation_id="c1"), said("I live in Lisbon."))
    with pytest.raises(ProcessingError, match="not a valid Neo4jGraph"):
        await memory.flush()
    assert len(llm.calls) == 2  # asked again, never served the unreadable reply from the cache
    assert await store.read("MATCH (e:Entity) RETURN count(e) AS n", {}) == [{"n": 0}]
    (cursor,) = await store.read(Q.STAGE_CURSORS, {"stage": "extract"})
    assert cursor["throughIndex"] is None and cursor["failures"] == 1


async def test_calls_are_metered_under_extract(store, tmp_path):
    cache = MemoryCache()
    calls = ModelCaller(cache)
    memory = await make(store, llm=ScriptedLLM(LIVES), calls=calls)
    await memory.remember(Scope("u1", conversation_id="c1"), said("I live in Lisbon."))
    await memory.flush()
    rows = {(r.stage, r.model): r for r in calls.ledger.rows()}
    assert rows[("extract", "fake-model")].requests == 1
    first = await dump(store)
    # The same ingest on a fresh store is served from the cache and writes the same.
    if isinstance(store, Neo4jStore):
        await wipe_neo4j(store)
        target = store
    else:
        target = await RelateStore.open(tmp_path / "again.rl")
    try:
        again = ModelCaller(cache)
        llm = ScriptedLLM(LIVES)
        memory = await make(target, llm=llm, calls=again)
        await memory.remember(Scope("u1", conversation_id="c1"), said("I live in Lisbon."))
        await memory.flush()
        assert llm.calls == [] and [(r.stage, r.requests, r.cache_hits) for r in again.ledger.rows()] == [("extract", 0, 1)]
        assert equivalent(await dump(target)) == equivalent(first)
    finally:
        if target is not store:
            await target.close()


async def test_structured_output_mode_sends_the_graph_model(store):
    from neo4j_graphrag.components.types import Neo4jGraph

    llm = ScriptedLLM(LIVES)
    memory = await make(store, cfg=ON.with_values({"extract.graphrag_structured_output": True}), llm=llm)
    await memory.remember(Scope("u1", conversation_id="c1"), said("I live in Lisbon."))
    await memory.flush()
    assert llm.formats == [Neo4jGraph] and isinstance(llm.calls[0], list)
    assert (await graph(memory))[1] == [("user", "LIVES_IN", None, "Lisbon")]
    plain = type("Plain", (ScriptedLLM,), {"supports_structured_output": False})(LIVES)
    with pytest.raises(ConfigError, match="structured output"):
        await Memory(store, config=ON.with_values({"extract.graphrag_structured_output": True}), llm=plain).flush()
    # Text mode needs no structured output from the LLM.
    memory = await make(store, llm=type("Plain", (ScriptedLLM,), {"supports_structured_output": False})(LIVES))
    await memory.remember(Scope("u2", conversation_id="c2"), said("I live in Lisbon.", prefix="x"))
    assert (await memory.flush()).complete
    assert json.loads(LIVES(""))["relationships"][0]["type"] == "LIVES_IN"
