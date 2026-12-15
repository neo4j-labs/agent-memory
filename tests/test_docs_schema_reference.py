"""The graph schema reference (docs/modules/ROOT/pages/reference/graph-schema.adoc) is true.

- The committed partial, schema JSON and ontology are what docs/tools/generate_schema_reference.py writes now
  from the code and its notes file; notes that miss or name something the code does not have
  stop the generator.
- What the reference says matches a real store. On embedded Relate, `setup()` and workloads
  that use the library the way a program does (the documentation's trip-planning example with
  an embedder, the explicit API on shared and workspace scopes, and `flush()` and `learn()`
  with every model-backed stage on, through scripted fakes) write a graph whose indexes,
  constraints, labels, relationship types (with the labels at each end), property types and
  always-present properties are compared with the reference. Graph Data Science steps cannot
  run on Relate; their outputs are checked only against the code, by the generator.
- On Neo4j (the CI job with a Neo4j server; skipped where none can be reached), `setup()` and
  the trip-planning example: the indexes, constraints and engine settings Neo4j reports, and
  the graph written, are compared with the reference the same way.
- What the reference marks as written by the default configuration, which the site's schema
  diagrams draw, is what a default-configuration workload writes.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import importlib.util
import json
import re
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parents[1] / "docs"
MODULE = DOCS / "modules" / "ROOT"

_SHOW_INDEXES = ("SHOW INDEXES YIELD name, type, entityType, labelsOrTypes, properties, options, owningConstraint "
                 "RETURN *")
_SHOW_CONSTRAINTS = "SHOW CONSTRAINTS YIELD name, type, labelsOrTypes, properties RETURN *"


def _tool(name: str):
    spec = importlib.util.spec_from_file_location(name, DOCS / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def generator():
    return _tool("generate_schema_reference")


@pytest.fixture(scope="module")
def model(generator):
    return generator.build()


# --- The committed outputs are what the code generates ----------------------------------------


def test_neo4j_setup_example_counts_match_the_declared_schema():
    """Catch stale setup output even when the live Neo4j examples are unavailable."""
    from collections import Counter

    from neo4j_agent_memory.schema.v2 import SCHEMA_OBJECTS

    counts = Counter()
    for obj in SCHEMA_OBJECTS:
        if obj.constraint:
            target = "relationship" if obj.relationship else "node"
            counts[f"{target} property uniqueness constraints"] += 1
        else:
            counts[f"{obj.kind.value} indexes"] += 1
    output = MODULE / "examples" / "relate-to-neo4j-server" / "setup_neo4j.out"
    assert sorted(output.read_text(encoding="utf-8").splitlines()[1:]) == sorted(
        f"{number} {name}" for name, number in counts.items()
    ), "Record relate-to-neo4j-server again on a disposable Neo4j database"


def test_schema_reference_is_what_the_code_generates(generator, model):
    assert generator.OUT.read_text(encoding="utf-8") == generator.render(model), (
        "the graph schema partial is stale: run `uv run python docs/tools/generate_schema_reference.py`")
    assert generator.JSON_OUT.read_text(encoding="utf-8") == generator.render_json(model), (
        "graph-schema.json is stale: run `uv run python docs/tools/generate_schema_reference.py`")
    assert generator.ONTOLOGY_OUT.read_text(encoding="utf-8") == generator.render_json(generator.ontology(model)), (
        "graph-ontology.json is stale: run `uv run python docs/tools/generate_schema_reference.py`")


def test_database_ontology_covers_the_shared_graph(generator, model):
    doc = generator.ontology(model)
    assert doc["version"] == str(model["schemaVersion"])
    nodes = doc["nodes"]
    assert set(nodes) == {label["name"] for label in model["labels"]}
    for label in model["labels"]:
        node = nodes[label["name"]]
        assert node["labels"]["identifier"] == label["name"]
        if label["extends"]:
            assert node["labels"]["implied"] == [label["extends"]]
        for prop in label["properties"]:
            assert node["properties"][prop["name"]]["type"] == prop["type"]

    edges = doc["relationships"].values()
    patterns = {(r["from"]["node"], r["type"], r["to"]["node"]) for r in edges}
    assert len(patterns) == len(edges)
    assert patterns == {
        (source, rel["name"], target)
        for rel in model["relationshipTypes"] if rel["writtenByLibrary"]
        for end in rel["ends"] for source in end["from"] for target in end["to"]
    }
    assert all(source in nodes and target in nodes for source, _, target in patterns)
    by_type = {rel["name"]: rel for rel in model["relationshipTypes"]}
    for edge in edges:
        for prop in by_type[edge["type"]]["properties"]:
            assert edge["properties"][prop["name"]]["type"] == prop["type"]
    assert {t for s, k, t in patterns if s == "Proposal" and k == "PROPOSES"} == {
        "Statement", "Observation", "Reflection"}
    assert {t for s, k, t in patterns if s == "Reflection" and k == "GROUNDED_IN"} == {
        "Reflection", "Observation"}

    # A database constraint applies to the entire relationship type, even when
    # it appears under several different endpoint pairs.
    indexes, constraints = set(), set()
    for item in [*nodes.values(), *edges]:
        owner = item["labels"]["identifier"] if "labels" in item else item["type"]
        props = item.get("properties", {})
        for key, constraint in item.get("constraints", {}).items():
            assert constraint["type"] == "UNIQUE" and constraint["name"] == key
            assert set(constraint["properties"]) <= props.keys()
            constraints.add((owner, key, tuple(constraint["properties"])))
        for key, index in item.get("extensions", {}).get("indexes", {}).items():
            filters = index.get("custom", {}).get("filterableProperties", [])
            assert set(index["properties"] + filters) <= props.keys()
            if "labels" in item:
                assert index["labels"] == [owner]
            indexes.add((owner, key, index["type"], tuple(index["properties"]), tuple(filters)))
    assert constraints == {(c["on"], c["name"], tuple(c["properties"])) for c in model["constraints"]}
    assert indexes == {(i["on"], i["name"], i["type"].upper(), tuple(i["properties"]), tuple(i["filters"]))
                       for i in model["indexes"]}


def test_relate_accepts_the_database_ontology(generator, monkeypatch):
    """Validate the published document in isolation. Never apply it as a graph type."""
    monkeypatch.setenv("RELATE_PREVIEW", "ontology")
    relate = pytest.importorskip("relate")
    text = generator.ONTOLOGY_OUT.read_text(encoding="utf-8")
    doc = json.loads(text)
    db = relate.connect(":memory:")
    try:
        db.execute("CALL db.ontology.set($doc)", {"doc": text})
        stored = json.loads(db.execute("CALL db.ontology.get('json')").single()["ontology"])
    finally:
        db.close()
    # Newer engines may upgrade the document to a later specification on readback.
    assert stored["id"] == doc["id"] and stored["version"] == doc["version"]
    assert stored["nodes"].keys() == doc["nodes"].keys()
    assert stored["relationships"].keys() == doc["relationships"].keys()


_BREAKS = {
    "a written property with no note": (r"(?m)^index = .*\n", "", "index: the code writes it and it has no note"),
    "a note on a property the code never names": (r"(?m)^weight = ", "notAPropertyAnywhere = ",
                                                    "notAPropertyAnywhere: the code never names this property"),
    "a label with no note": (r"(?ms)^\[label\.Tool\]\n.*?(?=^\[label\.Observation\])", "",
                             "label Tool has no [label.Tool] note"),
    "a note on a label the schema lacks": (r"\Z", '\n[label.Nonsense]\nabout = "x"\nwritten = "x"\n',
                                           "[label.Nonsense]: the schema has no such label"),
    "a relationship type with no note": (r"(?m)^\[relationship\.CALLS\]\n.*\n", "",
                                         "relationship type CALLS has no [relationship.CALLS] note"),
    "a never-written relationship marked default": (r"(?m)^(\[relationship\.INITIATED_BY\]\n)", r"\1default = true\n",
                                             "[relationship.INITIATED_BY] default: must be true or false"),
}


@pytest.mark.parametrize("name", sorted(_BREAKS))
def test_notes_that_disagree_with_the_code_stop_the_generator(name, generator, tmp_path, monkeypatch):
    pattern, replacement, expected = _BREAKS[name]
    text = generator.NOTES.read_text(encoding="utf-8")
    broken, n = re.subn(pattern, replacement, text, count=1)
    assert n == 1, f"{name}: the pattern no longer matches the notes"
    notes = tmp_path / "notes.toml"
    notes.write_text(broken, encoding="utf-8")
    monkeypatch.setattr(generator, "NOTES", notes)
    with pytest.raises(SystemExit) as stopped:
        generator.build()
    assert expected in str(stopped.value)


def test_every_index_and_constraint_setup_creates_is_listed(generator, model):
    from neo4j_agent_memory.config import MemoryConfig
    from neo4j_agent_memory.schema import v2

    statements = v2.fresh_store_statements(MemoryConfig().embedding.dimensions)
    names = {o["name"] for o in [*model["indexes"], *model["constraints"]]}
    assert len(names) == len(statements)
    for statement in statements:
        assert any(f" {name} " in statement for name in names), statement


def test_the_json_describes_labels_relationships_and_properties(model):
    data = json.loads((MODULE / "attachments" / "graph-schema.json").read_text(encoding="utf-8"))
    assert {"schemaVersion", "labels", "relationshipTypes", "indexes", "constraints"} <= set(data)
    for item in [*data["labels"], *data["relationshipTypes"]]:
        assert isinstance(item["writtenByDefault"], bool) and isinstance(item["writtenByLibrary"], bool), item["name"]
        assert item["writtenByLibrary"] or not item["writtenByDefault"], item["name"]
    labels = {label["name"] for label in data["labels"]}
    for rel in data["relationshipTypes"]:
        for end in rel["ends"]:
            assert set(end["from"]) <= labels and set(end["to"]) <= labels, rel["name"]


# --- A real store holds what the reference says ------------------------------------------------


def _type(value) -> str | None:
    if isinstance(value, bool):
        return "BOOLEAN"
    if isinstance(value, int):
        return "INTEGER"
    if isinstance(value, float):
        return "FLOAT"
    if isinstance(value, str):
        return "STRING"
    if isinstance(value, dt.datetime):
        return "ZONED DATETIME" if value.tzinfo else "LOCAL DATETIME"
    if isinstance(value, list):
        inner = {_type(item) for item in value}
        return "LIST" if not inner else f"LIST<{inner.pop()}>" if len(inner) == 1 else "LIST<mixed>"
    return type(value).__name__


def _type_matches(found: str, stated: str) -> bool:
    if found == "LIST":  # an empty list has no element type
        return stated.startswith("LIST<")
    if found == "LIST<INTEGER>" and stated == "LIST<FLOAT>":
        return True  # an embedding of whole numbers, as a fake embedder gives
    return found == stated


async def _trip_store(path: Path):
    """The documentation's running example, with an embedder, on a fresh store."""
    from neo4j_agent_memory import EmbeddingConfig, Memory, MemoryConfig
    from neo4j_agent_memory.stores import RelateStore

    example = importlib.util.spec_from_file_location(
        "trip_planning", MODULE / "examples" / "trip-planning" / "trip_planning.py")
    trip = importlib.util.module_from_spec(example)
    example.loader.exec_module(trip)

    class Embedder:
        def embed_query(self, text: str) -> list[float]:
            vector = [0.0] * 8
            vector[len(text) % 8] = 1.0
            vector[(len(text) + 1) % 8] = 0.5
            return vector

    store = await RelateStore.open(path)
    memory = Memory(store, Embedder(), MemoryConfig(embedding=EmbeddingConfig(model="fake", dimensions=8)))
    await memory.setup()
    await trip.build(memory)
    return memory


async def _explicit_api(memory) -> None:
    """The explicit API beyond the example: a shared scope, a workspace, a session id, a merge,
    a relationship type that is not on the allowlist, a failed tool call."""
    from neo4j_agent_memory import Scope

    shared = Scope("", conversation_id="shared-notes")
    work = Scope("bob", conversation_id="work", workspace_id="acme")
    await memory.short_term.add_message(shared, "user", "Office hours are 9 to 5", metadata={"source": "wiki"})
    await memory.short_term.add_messages(work, [{"role": "user", "content": "Book the Porto offsite"}],
                                         session_id="session-7")
    porto = await memory.long_term.add_entity(work, "Porto", "location", description="A city")
    oporto = await memory.long_term.add_entity(work, "Oporto", "location")
    acme = await memory.long_term.add_entity(work, "Acme", "organization")
    await memory.long_term.add_relationship(work, acme.id, porto.id, "HAS_OFFICE_IN", properties={"since": 2019})
    await memory.long_term.merge_duplicate_entities(work, oporto.id, porto.id)
    await memory.long_term.add_entity(shared, "Wiki", "object")
    await memory.long_term.add_fact(shared, "the office", "OPENS_AT", "9")
    await memory.long_term.add_preference(work, "travel", "Trains over planes", context="Short trips")
    trace = await memory.reasoning.start_trace(work, "Book the offsite", session_id="session-7")
    step = await memory.reasoning.add_step(work, trace.id, thought="Try the booking tool", action="book",
                                           observation="it failed")
    await memory.reasoning.record_tool_call(work, step.id, "book", {"city": "Porto"}, status="error",
                                            error="no rooms", duration_ms=12)
    await memory.reasoning.complete_trace(work, trace.id, outcome="Not booked", success=False)
    first = await memory.reasoning.record_decision(work, chosen="Porto", alternatives=["Lisbon"],
                                                   entities=[porto.id], trace_id=trace.id)
    await memory.reasoning.set_decision_outcome(work, first.id, "Booked")
    await memory.reasoning.record_decision(work, chosen="Train", based_on=[step.id], precedent=first.id)
    from neo4j_agent_memory.forgetting import write_withdrawal
    marker = await memory.long_term.add_fact(work, "Tour", "starts", "tomorrow")
    await write_withdrawal(memory, identifier=marker.identifier, rev=marker.rev, space="user:bob")
    await memory.forget_memory(work, marker.identifier, reason="error")


async def _staged(path: Path):
    """`flush()` and `learn()` with every model-backed stage on, as the project's own tests run them."""
    from neo4j_agent_memory.stores import RelateStore
    from neo4j_agent_memory.write import runner
    from test_forget_complete import FILL  # every stage, with every summary level
    from test_write_read_integration import everything

    backoff, runner.RETRY_BACKOFF_SECONDS = runner.RETRY_BACKOFF_SECONDS, 0.0
    try:
        store = await RelateStore.open(path)
        memory, _, _ = await everything(store, FILL)
    finally:
        runner.RETRY_BACKOFF_SECONDS = backoff
    return memory


async def _extracted(path: Path):
    """The extract, resolve and distill stages, and retention, through scripted fakes."""
    import json as _json
    from datetime import datetime, timedelta, timezone

    from neo4j_agent_memory import EmbeddingConfig, Memory, MemoryConfig, Scope
    from neo4j_agent_memory.stores import RelateStore
    from write_fakes import ScriptedLLM, distill_reply, ent, rel

    def extract(_: str) -> str:
        return _json.dumps({"entities": [ent("Ana", description="The user's sister."), ent("Lisbon", "location")],
                            "relations": [rel("Ana", "Lisbon", "LIVES_IN"), rel("Ana", "Lisbon", "VISITS")]})

    class Embedder:
        def embed_query(self, text: str) -> list[float]:
            vector = [0.0] * 8
            vector[len(text) % 8] = 1.0
            return vector

    start = datetime(2023, 5, 10, 9, 0, tzinfo=timezone.utc)
    config = MemoryConfig(embedding=EmbeddingConfig(model="fake", dimensions=8)).with_values({
        "distill.enabled": True, "extract.enabled": True, "resolve.enabled": True,
        "retention.enabled": True, "retention.by_age": True, "flush.attempts": 1})
    store = await RelateStore.open(path)
    memory = Memory(store, Embedder(), config, llm=ScriptedLLM(distill_reply, by_format={"Extracted": extract}),
                    clock=lambda: datetime(2030, 1, 1, tzinfo=timezone.utc))
    await memory.setup()
    for conversation, day in (("c1", 0), ("c2", 7)):
        await memory.remember(Scope("u1", conversation_id=conversation), [
            {"role": ("user", "assistant")[i % 2], "created_at": start + timedelta(days=day, hours=i),
             "content": f"message {i}: my sister Ana lives in Lisbon and we plan a trip"} for i in range(4)])
    await memory.long_term.add_entity(Scope("u1"), "Ana", "person", description="Stored by the caller")
    result = await memory.flush()
    assert result.complete, result
    return memory


async def _contents(store) -> tuple[list[dict], list[dict]]:
    nodes = await store.read("MATCH (n) RETURN labels(n) AS labels, properties(n) AS props", {})
    rels = await store.read("MATCH (a)-[r]->(b) RETURN labels(a) AS start, type(r) AS type, labels(b) AS end, "
                            "properties(r) AS props", {})
    return nodes, rels


def _check_graph(model: dict, nodes: list[dict], rels: list[dict], extra_relationship_props: set[str]) -> list[str]:
    problems = []
    labels = {label["name"]: label for label in model["labels"]}
    for node in nodes:
        held = node["labels"]
        for label in held:
            if label not in labels or not labels[label]["writtenByLibrary"]:
                problems.append(f"a node with labels {held}: {label} is not a label the reference says is written")
        stated = {p["name"]: p for label in held if label in labels for p in labels[label]["properties"]}
        for name, value in node["props"].items():
            if name not in stated:
                problems.append(f"{held}.{name}: on a node but not in the reference")
            elif not _type_matches(_type(value), stated[name]["type"]):
                problems.append(f"{held}.{name}: {_type(value)} in the store, {stated[name]['type']} in the reference")
        for name, entry in stated.items():
            if entry["always"] and name not in node["props"]:
                problems.append(f"{held}.{name}: the reference says always, and a node lacks it")
    types = {rel["name"]: rel for rel in model["relationshipTypes"]}
    for rel in rels:
        entry = types.get(rel["type"])
        where = f"({':'.join(rel['start'])})-[:{rel['type']}]->({':'.join(rel['end'])})"
        if entry is None or not entry["writtenByLibrary"]:
            problems.append(f"{where}: not a type the reference says is written")
            continue
        if not any(set(end["from"]) & set(rel["start"]) and set(end["to"]) & set(rel["end"]) for end in entry["ends"]):
            problems.append(f"{where}: those ends are not in the reference")
        stated = {p["name"]: p for p in entry["properties"]}
        for name, value in rel["props"].items():
            if name in extra_relationship_props and (entry["configurable"] or rel["type"] == "RELATED_TO"):
                continue
            if name not in stated:
                problems.append(f"{where}.{name}: on a relationship but not in the reference")
            elif not _type_matches(_type(value), stated[name]["type"]):
                problems.append(f"{where}.{name}: {_type(value)} in the store, {stated[name]['type']} in the reference")
        for name, p in stated.items():
            if p["always"] and name not in rel["props"]:
                problems.append(f"{where}.{name}: the reference says always, and a relationship lacks it")
    return sorted(set(problems))


@pytest.fixture(scope="module")
def stores(tmp_path_factory):
    """The contents of the three workloads' stores, and what Relate reports of its schema."""
    pytest.importorskip("relate")
    root = tmp_path_factory.mktemp("schema-reference")

    async def run():
        out = {}
        trip = await _trip_store(root / "trip.rl")
        await _explicit_api(trip)
        out["schema"] = {
            "indexes": await trip.store.read(_SHOW_INDEXES, {}),
            "constraints": await trip.store.read(_SHOW_CONSTRAINTS, {}),
            "labels": [r["label"] for r in await trip.store.read("CALL db.labels() YIELD label RETURN label", {})],
            "types": [r["t"] for r in await trip.store.read(
                "CALL db.relationshipTypes() YIELD relationshipType AS t RETURN t", {})],
        }
        out["trip"] = await _contents(trip.store)
        await trip.close()
        for name, make in (("staged", _staged), ("extracted", _extracted)):
            memory = await make(root / f"{name}.rl")
            out[name] = await _contents(memory.store)
            await memory.close()
        return out

    return asyncio.run(run())


def _schema_problems(model: dict, engine: str, indexes: list[dict], constraints: list[dict],
                     dimensions: int | None) -> list[str]:
    """How the indexes and constraints an engine reports differ from the reference: names,
    types, what each is on, properties, and the settings the reference lists for that engine."""
    problems = []
    shown = {row["name"]: row for row in indexes if row["type"] != "LOOKUP"}
    owned = {row["name"] for row in shown.values() if row["owningConstraint"]}
    listed = {index["name"]: index for index in model["indexes"]}
    if set(shown) - owned != set(listed):
        problems.append(f"indexes: {engine} has {sorted(set(shown) - owned - set(listed))} not listed, "
                        f"lacks {sorted(set(listed) - set(shown))}")
    settings = model["engines"][engine]
    for name, index in listed.items():
        row = shown.get(name)
        if row is None:
            continue
        found = (row["type"].lower(), row["labelsOrTypes"], row["entityType"].lower(), row["properties"])
        stated = (index["type"], [index["on"]], index["entity"], index["properties"] + index["filters"])
        if found != stated:
            problems.append(f"{name}: {engine} reports {found}, the reference {stated}")
        config = (row["options"] or {}).get("indexConfig", {})
        if index["type"] == "vector":
            expected = {**settings["vector"],
                        "vector.similarity_function": index["options"]["vector.similarity_function"]}
            if dimensions is not None:
                expected["vector.dimensions"] = dimensions
            got = {k: config.get(k) for k in expected}
            got["vector.similarity_function"] = str(got["vector.similarity_function"]).lower()
            if got != expected:
                problems.append(f"{name}: {engine} reports {got}, the reference {expected}")
        if index["type"] == "fulltext" and {k: config.get(k) for k in settings["fulltext"]} != settings["fulltext"]:
            problems.append(f"{name}: {engine} reports {config}, the reference {settings['fulltext']}")
    by_name = {row["name"]: row for row in constraints}
    if not set(by_name) == {c["name"] for c in model["constraints"]} == owned:
        problems.append(f"constraints: {engine} has {sorted(by_name)}, owning {sorted(owned)}; "
                        f"the reference lists {sorted(c['name'] for c in model['constraints'])}")
    for constraint in model["constraints"]:
        row = by_name.get(constraint["name"])
        if row and (row["type"], row["labelsOrTypes"], row["properties"]) != (
                constraint["entity"].upper() + "_PROPERTY_UNIQUENESS", [constraint["on"]], constraint["properties"]):
            problems.append(f"{constraint['name']}: {engine} reports {row}")
    return problems


def test_relate_creates_the_indexes_and_constraints_the_reference_lists(model, stores):
    # The trip store is set up with 8 dimensions; the reference lists the default.
    assert _schema_problems(model, "relate", stores["schema"]["indexes"], stores["schema"]["constraints"], None) == []


async def test_workbench_extraction_schema_and_skill_versions_match_the_reference(model, store, config):
    from test_skills_namespace import A, W, finish, run, setup

    memory = await setup(store, config)
    await memory.agents.create(W, "a", name="Planner")
    schema = json.dumps({"node_types": [{"label": "Station"}]})
    rail = await memory.ontologies.create(W, "rail", name="Rail", schema=schema, source="test")
    await memory.ontologies.assign(W, "a", rail.latest_revision.id)
    for conversation in ("first", "second"):
        await run(memory, conversation)
    job = await memory.skills.distill(A, conversation_ids=["first", "second"])
    skill_id = await finish(memory, A, job)
    for published in (False, True):
        if published:
            await memory.skills.publish(W, skill_id, audience="agent")
        nodes, rels = await _contents(store)
        assert _check_graph(model, nodes, rels, extra_relationship_props=set()) == []
        assert {"HAS_REVISION", "USES_ONTOLOGY", "HAS_VERSION", "DISTILLED_FROM"} <= {r["type"] for r in rels}
        skill, = [n["props"] for n in nodes if "Skill" in n["labels"]]
        assert ("publishedVersionId" in skill) == published


async def test_neo4j_creates_the_indexes_and_constraints_the_reference_lists(model, neo4j_store):
    """The same comparison on Neo4j (run in the job that has a Neo4j server; the Relate-only
    run skips it): `setup()` with the default configuration and the trip-planning example,
    then what Neo4j reports, and the graph the example wrote against the reference."""
    from neo4j_agent_memory import Memory

    example = importlib.util.spec_from_file_location(
        "trip_planning", MODULE / "examples" / "trip-planning" / "trip_planning.py")
    trip = importlib.util.module_from_spec(example)
    example.loader.exec_module(trip)
    memory = Memory(neo4j_store)
    await memory.setup()
    await trip.build(memory)
    await _explicit_api(memory)
    indexes = await neo4j_store.read(_SHOW_INDEXES, {})
    constraints = await neo4j_store.read(_SHOW_CONSTRAINTS, {})
    assert _schema_problems(model, "neo4j", indexes, constraints, model["embeddingDimensions"]) == []
    nodes, rels = await _contents(neo4j_store)
    assert _check_graph(model, nodes, rels, extra_relationship_props={"since"}) == []
    assert {label for node in nodes for label in node["labels"]} == {
        label["name"] for label in model["labels"] if label["writtenByDefault"]}


@pytest.mark.parametrize("workload", ["trip", "staged", "extracted"])
def test_the_graph_a_workload_writes_is_in_the_reference(model, stores, workload):
    nodes, rels = stores[workload]
    # Properties a caller passes to add_relationship() are stored as given: here, `since`.
    assert _check_graph(model, nodes, rels, extra_relationship_props={"since"}) == []


def test_the_store_names_no_label_or_type_the_reference_lacks(model, stores):
    labels = {label["name"] for label in model["labels"] if label["writtenByLibrary"]}
    types = {rel["name"] for rel in model["relationshipTypes"] if rel["writtenByLibrary"]}
    assert set(stores["schema"]["labels"]) <= labels
    assert set(stores["schema"]["types"]) <= types


def test_the_sample_graph_has_what_the_page_says_it_shows(model, stores):
    """The page's live blocks read the sample graph: it must hold messages, entities,
    statements of each explicit kind, and an agent run."""
    nodes, _ = stores["trip"]
    seen = {label for node in nodes for label in node["labels"]}
    assert {"Conversation", "Message", "Entity", "Fact", "Preference", "Decision", "ReasoningTrace", "AgentStep",
            "ToolCall", "Tool", "PipelineMeta"} <= seen


def test_what_the_reference_marks_default_is_what_the_default_configuration_writes(model, stores):
    """`writtenByDefault`, which the schema diagrams draw, against the trip workload: the
    example and the explicit API with the default configuration (an embedder adds no label).
    Every label it writes is marked default and no other; every relationship type it writes is
    marked default, and the only others marked are the allowed relations it did not happen to use."""
    nodes, rels = stores["trip"]
    labels = {label for node in nodes for label in node["labels"]}
    types = {rel["type"] for rel in rels}
    assert {l["name"] for l in model["labels"] if l["writtenByDefault"]} == labels
    marked = {r["name"] for r in model["relationshipTypes"] if r["writtenByDefault"]}
    assert types <= marked
    assert marked - types <= set(model["entityRelationTypes"])


def test_the_comparison_catches_what_the_reference_does_not_say(model):
    nodes = [{"labels": ["Message"], "props": {"id": "m1", "role": 3, "invented": "x"}}]
    rels = [{"start": ["Message"], "type": "HAS_MESSAGE", "end": ["Conversation"], "props": {}}]
    problems = "\n".join(_check_graph(model, nodes, rels, set()))
    assert "Message.invented: on a node but not in the reference" in problems.replace("['Message']", "Message")
    assert "INTEGER in the store, STRING in the reference" in problems
    assert "the reference says always, and a node lacks it" in problems
    assert "those ends are not in the reference" in problems


def test_each_workload_writes_what_it_is_there_to_cover(stores):
    def seen(workload):
        nodes, rels = stores[workload]
        return {l for n in nodes for l in n["labels"]}, {r["type"] for r in rels}

    labels, types = seen("staged")
    assert {"Observation", "Reflection", "Community", "Skill", "SkillVersion", "SkillStep", "Rule"} <= labels
    assert {"SUPERSEDED_BY", "GROUNDED_IN", "IN_COMMUNITY", "DISTILLED_FROM", "GOVERNED_BY"} & types
    labels, types = seen("extracted")
    assert {"MENTIONS", "EXTRACTED_FROM", "LIVES_IN", "RELATED_TO"} <= types
    labels, types = seen("trip")
    assert {"RELATED_TO", "KNOWS", "HAS_PRECEDENT", "GROUNDED_IN", "ABOUT"} <= types
