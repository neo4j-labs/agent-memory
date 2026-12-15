"""The database ontology describes the store independently of agent extraction."""

import json
import os

import pytest

from conftest import DIM
from neo4j_agent_memory import (
    EmbeddingMismatchError, Memory, SchemaError, UpgradeRequiredError, database_ontology, migrate, setup,
)
from neo4j_agent_memory.stores import RelateStore
from support.schema_stores import make_version_1_store


async def test_setup_publishes_the_configured_graph_before_any_memories(store, config):
    assert await database_ontology(store) is None
    custom = config.with_values({"long_term.allowed_relations": ["KNOWS", "REPORTS_TO"]})
    memory = Memory(store, config=custom)
    await memory.setup()
    doc = await database_ontology(store)
    assert doc["id"] == "neo4j-agent-memory" and doc["version"] == "2"
    assert {"Message", "Statement", "Skill", "SkillVersion", "OntologyRevision"} <= doc["nodes"].keys()
    assert doc["nodes"]["Fact"]["labels"]["implied"] == ["Statement"]
    vectors = [index for node in doc["nodes"].values()
               for index in node.get("extensions", {}).get("indexes", {}).values() if index["type"] == "VECTOR"]
    assert {index["options"]["vector.dimensions"] for index in vectors} == {DIM}
    edges = doc["relationships"]
    assert "Entity_WORKS_AT_Entity" not in edges
    assert {"Entity_KNOWS_Entity", "Entity_RELATED_TO_Entity", "SkillVersion_HAS_STEP_SkillStep"} <= edges.keys()
    custom_edge = edges["Entity_REPORTS_TO_Entity"]
    assert custom_edge["type"] == "REPORTS_TO"
    assert custom_edge["constraints"]["rel_reports_to_id"]["properties"] == ["id"]
    assert custom_edge["from"] == custom_edge["to"] == {"node": "Entity"}

    if isinstance(store, RelateStore):
        [row] = await store.read("CALL db.ontology.get('json')", {})
    else:
        [row] = await store.read("MATCH (m:PipelineMeta {id:'schema'}) RETURN m.graphOntology AS ontology", {})
    assert json.loads(row["ontology"]) == doc
    # A different configuration cannot silently replace a document.
    await setup(store, config)
    assert await database_ontology(store) == doc


async def test_only_a_successful_writable_setup_fills_an_empty_catalog(store, config):
    await setup(store, config)
    if isinstance(store, RelateStore):
        await store.write("CALL db.ontology.drop()", {})
    else:
        await store.write("MATCH (m:PipelineMeta {id:'schema'}) REMOVE m.graphOntology", {})
    await Memory(store, config=config, read_only=True).setup()
    with pytest.raises(EmbeddingMismatchError):
        await setup(store, config.with_values({"embedding.dimensions": DIM * 2}))
    assert await database_ontology(store) is None
    assert (await setup(store, config)).action == "verified"
    assert (await database_ontology(store))["id"] == "neo4j-agent-memory"


async def test_migration_installs_the_ontology_only_after_upgrade(store, config):
    await make_version_1_store(store)
    with pytest.raises(UpgradeRequiredError):
        await setup(store, config)
    assert await database_ontology(store) is None
    await migrate(store, config)
    assert (await database_ontology(store))["version"] == "2"


async def test_operator_ontology_survives_setup_and_migrate(store, config):
    await setup(store, config)
    custom = await database_ontology(store)
    custom["name"] = "Operator's graph"
    if isinstance(store, RelateStore):
        await store.write("CALL db.ontology.set($doc)", {"doc": json.dumps(custom)})
    else:
        await store.write("MATCH (m:PipelineMeta {id:'schema'}) SET m.graphOntology = $doc", {"doc": json.dumps(custom)})
    await setup(store, config)
    await migrate(store, config)
    assert (await database_ontology(store))["name"] == custom["name"]


async def test_both_relate_constructors_enable_preview_and_the_catalog_persists(tmp_path, config, monkeypatch):
    monkeypatch.delenv("RELATE_PREVIEW", raising=False)
    path = tmp_path / "memory.rl"
    store = RelateStore(path)
    try:
        assert await database_ontology(store) is None
        await setup(store, config)
        doc = await database_ontology(store)
    finally:
        await store.close()

    reader = await RelateStore.open(path, read_only=True)
    try:
        await setup(reader, config)
        assert doc is not None and await database_ontology(reader) == doc
        assert "RELATE_PREVIEW" not in os.environ
    finally:
        await reader.close()


async def test_invalid_neo4j_ontology_is_preserved_and_reported_on_read(neo4j_store, config):
    await setup(neo4j_store, config)
    for invalid in ("{", "[]"):
        await neo4j_store.write("MATCH (m:PipelineMeta {id:'schema'}) SET m.graphOntology = $value", {"value": invalid})
        await setup(neo4j_store, config)
        with pytest.raises(SchemaError, match="database ontology"):
            await database_ontology(neo4j_store)


async def test_an_existing_relate_catalog_is_preserved_even_on_first_setup(config):
    store = await RelateStore.open(":memory:")
    try:
        operator = {
            "schema": "https://neo4j.com/docs/ontology-graph-spec/1.1.0/schema.json",
            "id": "operator", "version": "1",
            "nodes": {"Example": {"labels": {"identifier": "Example"}}},
            "relationships": {},
        }
        await store.write("CALL db.ontology.set($doc)", {"doc": json.dumps(operator)})
        await setup(store, config)
        assert (await database_ontology(store))["id"] == "operator"
    finally:
        await store.close()


async def test_basic_graph_store_needs_no_catalog_protocol(config):
    from support.recording import RecordingStore

    store = RecordingStore(await RelateStore.open(":memory:"))
    try:
        await setup(store, config)
        assert await database_ontology(store) is None
        assert await database_ontology(store.inner) is None
        assert not any("graphOntology" in str(call) for call in store.calls)
    finally:
        await store.close()
