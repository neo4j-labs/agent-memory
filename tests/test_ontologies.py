"""An ontology's latest revision, pinned assignments and extraction per conversation."""

import json

import pytest

from neo4j_agent_memory import (
    IdConflictError, Memory, NotFoundError, Principal, Scope, SessionContext, VisibilityError, queries,
)
from neo4j_agent_memory.namespaces.ontologies import RESERVED
from neo4j_agent_memory.schema import v1, v2
from neo4j_agent_memory.spaces import grants_agent_wide, grants_user_agent, grants_workspace
from neo4j_agent_memory.write.graphrag_extract import schema_text
from support.recording import dump
from write_fakes import ScriptedLLM, edge, ent, extract_reply, graph_reply, node

W = Scope.workspace()
A = Scope.agent("a")
PERSON = schema_text("general")
CUSTOMER = PERSON.replace("Person", "Customer")


def session(memory, grants):
    return memory.session(SessionContext("s", "u", "a", memory.origin, Principal("member", "human"), grants))


async def test_revisions_assignments_and_grants(store, config):
    memory = Memory(store, config=config.with_values({"agents.enabled": True}))
    await memory.setup()
    await memory.agents.create(W, "a", name="Agent A")
    admin = session(memory, grants_workspace()).ontologies
    ontologies = memory.ontologies
    ontology = await admin.create("travel", name="Travel", schema=PERSON, source="template")
    first = ontology.latest_revision
    assert (first.revision, first.created_by, first.created_by_kind) == (1, "member", "human")
    assert not await ontologies.list(A)
    await admin.assign("a", first.id)
    second = await ontologies.revise(W, "travel", CUSTOMER, by="editor")
    assert (second.revision, second.created_by, second.created_by_kind) == (2, "editor", None)
    assert await admin.revisions("travel") == [first, second]
    assert await session(memory, grants_agent_wide("a")).ontologies.revisions("travel") == [first]
    assert await ontologies.get(A, "travel") == ontology
    await admin.assign("a", second.id)
    assert await ontologies.revisions(A, "travel") == [second]
    await admin.set_default("travel")
    assert (await admin.get("travel")).workspace_default
    await admin.set_default(None)
    assert not (await admin.get("travel")).workspace_default
    before = await dump(store)
    with pytest.raises(IdConflictError):
        await admin.create("travel", name="New", schema=PERSON, source="test")
    with pytest.raises(NotFoundError):
        await admin.assign("unknown", first.id)
    with pytest.raises(NotFoundError):
        await admin.assign("a", "unknown")
    with pytest.raises(ValueError, match="by"):
        await admin.revise("travel", CUSTOMER, by="someone")
    for grants in (grants_user_agent("u", "a"), grants_agent_wide("a")):
        with pytest.raises(VisibilityError):
            await session(memory, grants).ontologies.set_default("travel")
    with pytest.raises(VisibilityError):
        await session(memory, grants_user_agent("u", "a")).ontologies.list()
    with pytest.raises(VisibilityError):
        await ontologies.get(Scope("u", agent_id="a"), "travel")
    assert await dump(store) == before


async def test_every_schema_label_is_reserved(store, config):
    memory = Memory(store, config=config.with_values({"agents.enabled": True}))
    await memory.setup()
    assert {v1.META_LABEL, v2.MEMORY_REVISION_LABEL, *v2.WORKBENCH_LABELS, *queries.SNAPSHOT_LABELS} <= RESERVED
    for label in RESERVED:
        schema = json.dumps({"node_types": [{"label": label}]})
        with pytest.raises(ValueError, match=label):
            await memory.ontologies.create(W, "test", name="Test", schema=schema, source="test")
    with pytest.raises(ValueError):
        await memory.ontologies.create(W, "test", name="Test", schema="bad", source="test")
    assert not await memory.ontologies.list(W)


async def test_extraction_pins_default_and_untyped(store, config, caplog):
    def reply(text):
        if "untyped" in text:
            return extract_reply([ent("Dublin", "location")])(text)
        label = "Customer" if "Customer" in llm.calls[-1] else "Person"
        city = next(city for city in ("Paris", "Oslo", "Rome") if city in text)
        return graph_reply([node("0", label, name="Anne"), node("1", "Location", name=city)],
                           [edge("0", "1", "LIVES_IN")])(text)

    cfg = config.with_values({"agents.enabled": True, "extract.enabled": True, "extract.schema": "general"})
    llm = ScriptedLLM(reply)
    memory = Memory(store, config=cfg, llm=llm)
    await memory.setup()
    ns = memory.ontologies
    first = (await ns.create(W, "t", name="Travel", schema=PERSON, source="template")).latest_revision
    second = await ns.revise(W, "t", CUSTOMER)
    await ns.set_default(W, "t")
    for agent, rev in (("a", first), ("b", second)):
        await memory.agents.create(W, agent, name=agent)
        await ns.assign(W, agent, rev.id)
    for agent, city in (("a", "Paris"), ("b", "Oslo"), (None, "Rome")):
        await memory.remember(Scope("u", city, agent_id=agent), [{"role": "user", "content": f"Anne lives in {city}."}])
    assert (await memory.flush()).complete
    await ns.assign(W, "a", second.id)
    await ns.set_default(W, None)
    await memory.remember(Scope("u", "c"), [{"role": "user", "content": "Dublin is untyped."}])
    assert (await memory.flush()).complete
    rows = await store.read("MATCH (e:Entity) RETURN e.name AS name, e.type AS kind, e.ontologyRevision AS rev", {})
    assert {(r["name"], r["kind"], r["rev"]) for r in rows} == {
        ("Anne", "person", first.id), ("Anne", "customer", second.id), ("Paris", "location", first.id),
        ("Oslo", "location", second.id), ("Rome", "location", second.id), ("Dublin", "location", None),
    }
    rels = await store.read("MATCH ()-[r:LIVES_IN]->(e) RETURN e.name AS city, r.ontologyRevision AS rev", {})
    assert {r["city"]: r["rev"] for r in rels} == {"Paris": first.id, "Oslo": second.id, "Rome": second.id}
    assert len([r for r in caplog.records if "ignores extract.schema" in r.message]) == 1
    assert len(llm.calls) == 4


async def test_property_resolution_uses_the_extracting_revision(store, config):
    from conftest import axis
    from test_write_properties import Names, script

    schema = json.loads(schema_text("general", True))
    reply = script(("Northwind", "Organization", "Northwind Traders", {"website": "northwind.example"}),
                   ("Contoso", "Organization", "Contoso Ltd", {"website": "northwind.example"}))
    cfg = config.with_values({"agents.enabled": True, "extract.enabled": True, "extract.properties": True,
                              "resolve.enabled": True, "resolve.properties": True})
    memory = Memory(store, Names({"Northwind Traders": axis(0), "Contoso Ltd": axis(3)}), cfg, llm=ScriptedLLM(reply))
    await memory.setup()
    await memory.agents.create(W, "a", name="Agent A")
    ns = memory.ontologies
    await ns.create(W, "org", name="Organizations", source="test", schema=json.dumps(schema))
    schema["constraints"].append({"type": "UNIQUENESS", "node_type": "Organization", "property_names": ["website"]})
    unique = await ns.revise(W, "org", json.dumps(schema))
    await ns.assign(W, "a", unique.id)
    for cid, org in (("first", "Northwind Traders"), ("second", "Contoso Ltd")):
        await memory.remember(Scope("u", cid, agent_id="a"),
                              [{"role": "user", "content": f"{org} is at northwind.example."}])
        assert (await memory.flush()).complete
    [item] = await memory.review.history(W)
    assert item.status == "confirmed" and item.decided_by == "resolver"
    assert (await memory.review.counts(W))["auto_merged"] == 1
