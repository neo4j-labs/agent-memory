"""Property-aware entity resolution, on both backends: the ontology's properties asked for on the
schema path, stored as facts about their entity (ADR 0081), and read by resolution. The fake LLM
answers neo4j-graphrag's text prompt with its JSON graph format; the embedder is a table from
names to chosen vectors. No real model is called."""

from __future__ import annotations

import json
import math
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Callable

import pytest

from conftest import DIM, axis, wipe_neo4j
from neo4j_agent_memory import ConfigError, EmbeddingConfig, Memory, MemoryConfig, Scope
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.stores import Neo4jStore, RelateStore
from neo4j_agent_memory import engine
from neo4j_agent_memory.write import runner
from neo4j_agent_memory.write.resolve import JUDGE_PROPERTIES_V1, JUDGE_PROPERTIES_V2, unmerge
from support.recording import RecordingStore, dump
from write_fakes import ScriptedLLM, distill_reply, judge_reply, node, targets

T0 = datetime(2023, 5, 10, 9, 0, tzinfo=timezone.utc)
CLOCK = datetime(2030, 1, 1, tzinfo=timezone.utc)
BASE = MemoryConfig(embedding=EmbeddingConfig(model="test-embedder", dimensions=DIM))
SCHEMA = BASE.with_values({"extract.enabled": True, "extract.schema": "general"})
FACTS = SCHEMA.with_values({"extract.properties": True})  # part A and B
STRICT = FACTS.with_values({"resolve.enabled": True})  # resolution with facts written
ON = STRICT.with_values({"resolve.properties": True})  # property-aware scoring on
# An identifying list that also treats employer and home_location as identifying: the tests that
# pin the mechanism use it to show what identifying and descriptive classes change.
OLD_IDENTIFYING = ["date_of_birth", "employer", "home_location", "headquarters", "country", "date", "place"]
ON_OLD = ON.with_values({"resolve.identifying": OLD_IDENTIFYING})
OTHER = axis(DIM - 1)
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(runner, "RETRY_BACKOFF_SECONDS", 0.0)


def tilted(i: int, cos: float) -> list[float]:
    vector = [0.0] * DIM
    vector[i], vector[i + 1] = cos, math.sqrt(1 - cos * cos)
    return vector


class Names:
    def __init__(self, table: dict[str, list[float]] | None = None) -> None:
        self.table = table or {}

    def embed_query(self, text: str) -> list[float]:
        return self.table.get(text, OTHER)


def script(*rules: tuple[str, str, str, dict[str, Any]]) -> Callable[[str], str]:
    """A graph reply: for each TARGET line holding a rule's trigger, a node (label, name, properties)."""
    def reply(text: str) -> str:
        nodes = []
        for _, _, body in targets(text):
            for trigger, label, name, props in rules:
                if trigger in body:
                    nodes.append(node(str(len(nodes)), label, name=name, **props))
        return json.dumps({"nodes": nodes, "relationships": []})

    return reply


async def make(store: Any, cfg: MemoryConfig, reply: Callable[[str], str], embedder: Any = None, **kwargs: Any) -> Memory:
    llm = kwargs.pop("llm", None) or ScriptedLLM(reply)
    memory = Memory(store, embedder, cfg, llm=llm, clock=lambda: CLOCK, **kwargs)
    await memory.setup()
    return memory


async def say(memory: Memory, user: str, conversation: str, *texts: str, start: int = 0) -> None:
    await memory.remember(Scope(user, conversation_id=conversation), [
        {"id": f"{conversation}-{start + i}", "role": "user", "content": text, "created_at": T0 + timedelta(hours=start + i)}
        for i, text in enumerate(texts)])


async def live(store: Any, user: str = "u1") -> list[str]:
    rows = await store.read("MATCH (e:Entity) WHERE e.userId = $u AND e.mergedInto IS NULL AND e.name <> 'user' "
                            "RETURN e.name AS name ORDER BY name", {"u": user})
    return [r["name"] for r in rows]


async def same_as(store: Any) -> list[dict[str, Any]]:
    rows = await store.read("MATCH (a:Entity)-[r:SAME_AS]->(b:Entity) RETURN a.name AS a, b.name AS b, "
                            "a.userId AS user, properties(r) AS props", {})
    return sorted(rows, key=lambda r: (r["user"] or "", r["a"], r["b"]))


async def property_facts(store: Any) -> list[dict[str, Any]]:
    return await store.read(
        "MATCH (s:Statement) WHERE s.kind = 'property' OPTIONAL MATCH (s)-[:ABOUT]->(e:Entity) "
        "OPTIONAL MATCH (s)-[:EXTRACTED_FROM]->(m:Message) "
        "RETURN labels(s) AS labels, properties(s) AS props, collect(DISTINCT e.name) AS about, "
        "collect(DISTINCT m.id) AS messages ORDER BY props.text", {})


@asynccontextmanager
async def fresh(store: Any, tmp_path: Any, name: str) -> AsyncIterator[Any]:
    if isinstance(store, Neo4jStore):
        await wipe_neo4j(store)
        yield store
        return
    other = await RelateStore.open(tmp_path / f"{name}.rl")
    try:
        yield other
    finally:
        await other.close()


# --- A. Properties from the ontology -------------------------------------------------------------


def test_general_properties_ontology_shape_and_unique_properties():
    from neo4j_agent_memory.write.graphrag_extract import load_schema
    from neo4j_agent_memory.write.properties import unique_properties

    schema = load_schema("general", properties=True)
    assert [node.label for node in schema.node_types] == ["Person", "Organization", "Location", "Event", "Object"]
    assert [relationship.label for relationship in schema.relationship_types] == [
        "WORKS_AT", "FOUNDED_BY", "LIVES_IN", "LOCATED_IN", "MEMBER_OF", "SUBSIDIARY_OF", "PARTICIPATED_IN", "KNOWS", "OWNS",
    ]
    assert len(schema.patterns) == 13
    extra = {
        "Person": ["email", "date_of_birth", "employer", "home_location", "occupation"],
        "Organization": ["website", "headquarters", "industry"],
        "Location": ["country"],
        "Event": ["date", "place"],
        "Object": ["brand"],
    }
    assert [[prop.name for prop in node.properties] for node in schema.node_types] == [
        ["name", "description", *extra[node.label]] for node in schema.node_types
    ]
    assert unique_properties("general", True) == {("person", "email")}
    assert unique_properties("general", False) == set()


async def test_properties_need_a_schema(store):
    recording = RecordingStore(store)
    cfg = BASE.with_values({"extract.enabled": True, "extract.properties": True})
    with pytest.raises(ConfigError, match="extract.properties needs extract.schema"):
        await Memory(recording, config=cfg, llm=ScriptedLLM()).flush()
    assert recording.calls == []


async def test_template_asks_for_properties(store, tmp_path):
    from neo4j_agent_memory.write.graphrag_extract import CORE_PROPERTIES_TEMPLATE, CORE_TEMPLATE, PROPERTIES_RULE, load_schema

    for cfg, template, properties in ((FACTS, CORE_PROPERTIES_TEMPLATE, True), (SCHEMA, CORE_TEMPLATE, False)):
        async with fresh(store, tmp_path, f"t{properties}") as target:
            llm = ScriptedLLM(script())
            memory = await make(target, cfg, script(), llm=llm)
            await say(memory, "u1", "c1", "Ana works at Acme.")
            await memory.flush()
            (prompt,) = llm.calls
            assert prompt.startswith(template.split("{schema}")[0])
            assert str(load_schema("general", properties).model_dump(exclude_none=True)) in prompt
            assert (PROPERTIES_RULE in prompt) is properties
            cursor = await target.read("MATCH (p:PipelineMeta {id: 'stage:extract:c1'}) RETURN p.prompt AS prompt", {})
            assert cursor == [{"prompt": "graphrag-core-properties" if properties else "graphrag-core"}]
    # Everything but the properties rule and the node paragraph is the schema-free template.
    assert CORE_PROPERTIES_TEMPLATE.replace(PROPERTIES_RULE, "").replace(
        ', may hold "description", and may hold the other properties of rule 7.', ' and may hold "description".') == CORE_TEMPLATE


async def test_properties_with_the_graphrag_template(store):
    """extract.properties with graphrag_prompt "graphrag" (neo4j-graphrag's own
    template) asks with the properties ontology's schema, and the reply's property values are
    validated and stored as facts as on the core path."""
    llm = ScriptedLLM(script(("Ana", "Person", "Ana", {"employer": "Acme", "date_of_birth": "1990-05-02"})))
    memory = await make(store, FACTS.with_values({"extract.graphrag_prompt": "graphrag"}), script(), llm=llm)
    await say(memory, "u1", "c1", "Ana works at Acme.")
    assert (await memory.flush()).complete
    (prompt,) = llm.calls
    assert "date_of_birth" in prompt and "employer" in prompt
    assert sorted((f["props"]["predicate"], f["props"]["object"]) for f in await property_facts(store)) == [
        ("date_of_birth", "1990-05-02"), ("employer", "Acme")]


async def test_properties_are_validated_and_counted(store):
    reply = script(
        ("Ana", "Person", "Ana", {"employer": "  ", "date_of_birth": "May 1990", "email": ["a@x.org"],
                                  "occupation": "x" * 201, "home_location": 5, "age": 41}),
        ("Ana", "Person", "Ana", {"employer": "Globex", "home_location": 6}),
    )
    memory = await make(store, FACTS, reply)
    await say(memory, "u1", "c1", "Ana lives in house 5.")
    report = (await memory.flush()).stage("extract")
    assert report.dropped == {"property_empty": 1, "property_bad_date": 1, "property_bad_value": 1,
                              "property_too_long": 1, "pruned_property": 1, "property_conflict_in_window": 1}
    # The second node's employer is kept (the first's was empty); its home_location conflicts with the first's.
    assert sorted((f["props"]["predicate"], f["props"]["object"]) for f in await property_facts(store)) == [
        ("employer", "Globex"), ("home_location", "5")]
    capped = await make(store, FACTS.with_values({"extract.max_properties": 1}), reply)
    await say(capped, "u2", "c2", "Ana again.")
    assert (await capped.flush()).stage("extract").dropped["property_over_cap"] == 1


# --- B. Properties as facts ----------------------------------------------------------------------


async def test_properties_are_facts_about_the_entity(store):
    reply = script(("born", "Person", "Ana", {"employer": "Acme", "date_of_birth": "1990-05-02"}),
                   ("born", "Person", "user", {"home_location": "Lisbon"}))
    memory = await make(store, FACTS, reply, embedder=Names())
    await say(memory, "u1", "c1", "Hello there.", "Ana works at Acme and was born on 1990-05-02; I live in Lisbon.")
    result = await memory.flush()
    assert result.stage("extract").written["property_facts"] == 3
    facts = await property_facts(store)
    by_text = {f["props"]["text"]: f for f in facts}
    assert set(by_text) == {"Ana, date of birth: 1990-05-02", "Ana, employer: Acme", "the user, home location: Lisbon"}
    employer = by_text["Ana, employer: Acme"]
    assert sorted(employer["labels"]) == ["Fact", "Statement"] and employer["about"] == ["Ana"]
    assert employer["messages"] == ["c1-1"]
    props = employer["props"]
    assert {k: props[k] for k in ("kind", "subject", "predicate", "object", "denial", "conversationId", "userId",
                                  "saidAt", "messageIndex")} == {
        "kind": "property", "subject": "Ana", "predicate": "employer", "object": "Acme", "denial": False,
        "conversationId": "c1", "userId": "u1", "saidAt": T0 + timedelta(hours=1), "messageIndex": 1}
    assert props.get("embedding") is not None and props.get("eventDate") is None
    assert by_text["the user, home location: Lisbon"]["about"] == []  # never ABOUT the user's own entity
    entity = (await store.read("MATCH (e:Entity {name: 'Ana'}) RETURN properties(e) AS p", {}))[0]["p"]
    assert not {"employer", "date_of_birth", "home_location"} & set(entity)  # nothing on the node (ADR 0081)
    found = await memory.search("employer Acme", Scope("u1"), kinds=["fact"], k=5)
    assert "Ana, employer: Acme" in [h.item.text for h in found.hits]


async def test_a_second_flush_writes_nothing(store):
    reply = script(("Ana", "Person", "Ana", {"employer": "Acme"}))
    llm = ScriptedLLM(reply)
    memory = await make(store, ON, reply, embedder=Names(), llm=llm)
    await say(memory, "u1", "c1", "Ana works at Acme.")
    await memory.flush()
    before = await dump(store)
    recording = RecordingStore(store)
    second = Memory(recording, Names(), ON, llm=llm, clock=lambda: CLOCK)
    result = await second.flush()
    assert result.stage("extract").model_calls == 0 and len(llm.calls) == 1
    assert [call[0] for call in recording.calls if call[0] != "read"] == []
    assert await dump(store) == before
    # The window run again with the same reply writes the same nodes.
    await engine.reset_stage(memory, "extract", Scope("u1", conversation_id="c1"))
    await memory.flush()
    after = await dump(store)
    strip = lambda d: [n for n in d["nodes"] if "PipelineMeta" not in n["labels"]]  # noqa: E731
    assert strip(after) == strip(before) and after["relationships"] == before["relationships"]


async def test_a_changed_reply_prunes_only_property_facts(store):
    employer = {"value": "Acme"}
    reply = lambda text: script(("Ana", "Person", "Ana", {"employer": employer["value"]}))(text)  # noqa: E731
    cfg = FACTS.with_values({"distill.enabled": True})
    llm = ScriptedLLM(reply, by_format={"Distilled": lambda content: distill_reply(content.split("\n\n", 1)[1])})
    memory = await make(store, cfg, reply, llm=llm)
    scope = Scope("u1", conversation_id="c1")
    await say(memory, "u1", "c1", "Ana works at Acme.")
    await memory.flush()
    distilled = "MATCH (s:Statement) WHERE s.kind IS NULL RETURN s.text AS text"
    assert len(await store.read(distilled, {})) == 1
    employer["value"] = "Globex"
    await engine.reset_stage(memory, "extract", scope)
    report = (await memory.flush()).stage("extract")
    assert report.written["property_facts_pruned"] == 1
    assert [f["props"]["object"] for f in await property_facts(store)] == ["Globex"]
    assert len(await store.read(distilled, {})) == 1  # distillation's own statement stays
    # Distillation run again leaves the property facts alone.
    await engine.reset_stage(memory, "distill", scope)
    await memory.flush()
    assert [f["props"]["object"] for f in await property_facts(store)] == ["Globex"]
    assert len(await store.read(distilled, {})) == 1


# --- C. Property-aware resolution ----------------------------------------------------------------


async def test_same_name_different_employers_are_kept_apart(store, tmp_path):
    """The mechanism (ADR 0089), with employer identifying instead of descriptive."""
    reply = script(("Acme", "Person", "John Smith", {"employer": "Acme"}),
                   ("Globex", "Person", "John Smith", {"employer": "Globex"}),
                   ("phoned", "Person", "John Smith", {}))
    for cfg, apart in ((ON_OLD, True), (STRICT, False)):
        async with fresh(store, tmp_path, f"apart-{apart}") as target:
            memory = await make(target, cfg, reply, embedder=Names())
            await say(memory, "u1", "c1", "John Smith works at Acme.")
            await say(memory, "u1", "c2", "John Smith started at Globex.", start=1)
            await say(memory, "u1", "c3", "John Smith of Globex called.", start=2)
            await say(memory, "u1", "c4", "John Smith phoned.", start=3)
            result = await memory.flush()
            rows = await target.read("MATCH (e:Entity {name: 'John Smith'}) OPTIONAL MATCH (m:Message)-[:MENTIONS]->(e) "
                                     "RETURN e.key AS key, collect(m.id) AS messages ORDER BY key", {})
            if not apart:
                assert [r["key"] for r in rows] == ["u1|person|john smith"]
                continue
            assert result.stage("extract").written["split_on_conflict"] == 1
            assert [(r["key"], sorted(r["messages"])) for r in rows] == [
                ("u1|person|john smith", ["c1-0", "c4-3"]),  # the unqualified mention goes to the first
                ("u1|person|john smith|employer=globex", ["c2-1", "c3-2"])]
            assert await same_as(target) == [] and await live(target) == ["John Smith", "John Smith"]
            assert result.stage("resolve").written["blocked_by_conflict"] >= 1


async def test_different_names_same_email_are_merged(store, tmp_path):
    reply = script(("Bob", "Person", "Bob Jones", {"email": "bob@example.com"}),
                   ("Robert", "Person", "Robert Jones", {"email": "Bob@Example.com"}))
    for cfg, merged in ((ON, True), (STRICT, False)):
        async with fresh(store, tmp_path, f"email-{merged}") as target:
            memory = await make(target, cfg, reply, embedder=Names({"Bob Jones": axis(0), "Robert Jones": axis(3)}))
            await say(memory, "u1", "c1", "Bob Jones wrote from bob@example.com.", "Bob Jones again.")
            await say(memory, "u1", "c2", "Robert Jones, Bob@Example.com, called.", start=2)
            await memory.flush()
            if not merged:
                assert await live(target) == ["Bob Jones", "Robert Jones"] and await same_as(target) == []
                continue
            assert await live(target) == ["Bob Jones"]
            (edge,) = await same_as(target)
            props = edge["props"]
            assert (props["status"], props["method"], props["reviewedBy"], props["confidence"]) == (
                "confirmed", "property", "resolver", 1.0)
            assert {"method": "property", "property": "email", "class": "unique", "agree": True, "weight": 1.0} in \
                json.loads(props["evidence"])


async def test_a_conflict_blocks_a_merge_the_name_rule_makes(store, tmp_path):
    reply = script(("Lopez", "Person", "Maria Lopez", {"date_of_birth": "1980-01-01"}),
                   ("López", "Person", "Maria López", {"date_of_birth": "1991-02-02"}))
    close = Names({"Maria Lopez": axis(0), "Maria López": tilted(0, 0.999)})
    for cfg, blocked in ((ON, True), (STRICT, False)):
        async with fresh(store, tmp_path, f"block-{blocked}") as target:
            memory = await make(target, cfg, reply, embedder=close)
            await say(memory, "u1", "c1", "Maria Lopez was born in 1980.", "Maria Lopez again.")
            await say(memory, "u1", "c2", "Maria López was born in 1991.", start=2)
            report = (await memory.flush()).stage("resolve")
            if blocked:
                assert await live(target) == ["Maria Lopez", "Maria López"] and await same_as(target) == []
                assert report.written["blocked_by_conflict"] >= 1 and "merges" not in report.written
            else:
                assert await live(target) == ["Maria Lopez"] and report.written["merges"] == 1


async def test_identifying_agreement_lifts_a_held_pair(store):
    # cos 0.4: index score 0.7; 0.6 * 0.7 + 0.4 * fuzzy("jon smith", "john smith") = 0.799, in the review band.
    band = {"Jon Smith": axis(0), "John Smith": tilted(0, 0.4)}
    one = {"employer": "Acme"}
    two = {"employer": "Acme", "home_location": "Lisbon"}
    reply = script(("u1a", "Person", "Jon Smith", one), ("u1b", "Person", "John Smith", one),
                   ("u2a", "Person", "Jon Smith", two), ("u2b", "Person", "John Smith", two))
    memory = await make(store, ON_OLD, reply, embedder=Names(band))
    for user in ("u1", "u2"):
        await say(memory, user, f"{user}-c1", f"{user}a Jon Smith at Acme.", f"{user}a Jon Smith again.")
        await say(memory, user, f"{user}-c2", f"{user}b John Smith at Acme.", start=2)
    await memory.flush()
    edges = {e["user"]: e["props"] for e in await same_as(store)}
    assert edges["u1"]["status"] == "pending" and 0.78 <= edges["u1"]["confidence"] < 0.92  # 0.799 + 0.10
    assert edges["u2"]["status"] == "confirmed" and edges["u2"]["confidence"] == pytest.approx(0.999, abs=0.001)  # 0.799 + 0.20
    assert await live(store, "u1") == ["John Smith", "Jon Smith"] and await live(store, "u2") == ["Jon Smith"]


# --- Near names, shared identifying details, and what a unique property decides -------------------


async def test_one_shared_identifying_detail_does_not_merge_look_alike_names_without_the_judge(store, tmp_path):
    """Two different people with near names and one shared employer: the same-words rule
    holds the pair, and one identifying agreement does not override it (two would)."""
    reply = script(("Maria", "Person", "Maria Garcia", {"employer": "Acme"}),
                   ("Mario", "Person", "Mario Garcia", {"employer": "Acme"}))
    near = Names({"Maria Garcia": axis(0), "Mario Garcia": tilted(0, 0.999)})
    memory = await make(store, ON_OLD, reply, embedder=near)
    await say(memory, "u1", "c1", "Maria Garcia works at Acme.", "Maria Garcia again.")
    await say(memory, "u1", "c2", "Mario Garcia works at Acme too.", start=2)
    report = (await memory.flush()).stage("resolve")
    assert await live(store) == ["Maria Garcia", "Mario Garcia"] and "merges" not in report.written
    (edge,) = await same_as(store)
    assert edge["props"]["status"] == "pending" and report.written["held_for_review"] == 1


async def test_a_unique_value_agrees_only_as_written_apart_from_case_and_spaces(store, tmp_path):
    """An email address is an identifier: 'j.smith@acme.com' and 'jsmith@acme.com' are two."""
    reply = script(("Jane", "Person", "Jane Smith", {"email": "j.smith@acme.com"}),
                   ("John", "Person", "John Smith", {"email": "jsmith@acme.com"}))
    memory = await make(store, ON, reply, embedder=Names({"Jane Smith": axis(0), "John Smith": axis(3)}))
    await say(memory, "u1", "c1", "Jane Smith wrote from j.smith@acme.com.")
    await say(memory, "u1", "c2", "John Smith wrote from jsmith@acme.com.", start=1)
    await memory.flush()
    assert await live(store) == ["Jane Smith", "John Smith"] and await same_as(store) == []


async def test_entities_keyed_apart_stay_apart_when_the_conflicting_facts_are_forgotten(store):
    """Extraction keyed a second John Smith apart on a conflicting employer (ADR 0089). Forgetting
    the conversation that held the first one's employer leaves the names alone, and an exact name
    match then goes to review rather than merging the two."""
    reply = script(("Acme", "Person", "John Smith", {"employer": "Acme"}),
                   ("Globex", "Person", "John Smith", {"employer": "Globex"}),
                   ("phoned", "Person", "John Smith", {}))
    memory = await make(store, ON_OLD, reply, embedder=Names())
    await say(memory, "u1", "c1", "John Smith works at Acme.")
    await say(memory, "u1", "c2", "John Smith started at Globex.", start=1)
    await say(memory, "u1", "c4", "John Smith phoned.", start=3)
    assert (await memory.flush()).stage("extract").written["split_on_conflict"] == 1
    await memory.forget(Scope("u1", conversation_id="c1"))
    await say(memory, "u1", "c5", "John Smith phoned again.", start=4)
    report = (await memory.flush()).stage("resolve")
    assert await live(store) == ["John Smith", "John Smith"] and "merges" not in report.written
    assert [edge["props"]["status"] for edge in await same_as(store)] == ["pending"]


# --- Identifying and descriptive classes, and the limits of property-aware scoring ----------------


async def test_two_employers_one_name_is_one_entity(store, tmp_path):
    reply = script(("Acme", "Person", "John Smith", {"employer": "Acme"}),
                   ("Globex", "Person", "John Smith", {"employer": "Globex"}))
    memory = await make(store, ON, reply, embedder=Names())
    await say(memory, "u1", "c1", "John Smith works at Acme.")
    await say(memory, "u1", "c2", "John Smith started at Globex.", start=1)
    result = await memory.flush()
    assert "split_on_conflict" not in result.stage("extract").written
    assert await live(store) == ["John Smith"]
    assert sorted(f["props"]["object"] for f in await property_facts(store) if f["props"]["predicate"] == "employer") == [
        "Acme", "Globex"]


async def test_a_disagreeing_employer_does_not_block_a_merge(store, tmp_path):
    reply = script(("Lopez", "Person", "Maria Lopez", {"employer": "Acme"}),
                   ("López", "Person", "Maria López", {"employer": "Globex"}))
    close = Names({"Maria Lopez": axis(0), "Maria López": tilted(0, 0.999)})
    for cfg, blocked in ((ON, False), (ON_OLD, True)):
        async with fresh(store, tmp_path, f"employer-{blocked}") as target:
            memory = await make(target, cfg, reply, embedder=close)
            await say(memory, "u1", "c1", "Maria Lopez works at Acme.", "Maria Lopez again.")
            await say(memory, "u1", "c2", "Maria López works at Globex.", start=2)
            report = (await memory.flush()).stage("resolve")
            if blocked:
                assert await live(target) == ["Maria Lopez", "Maria López"] and report.written["blocked_by_conflict"] == 1
            else:
                assert await live(target) == ["Maria Lopez"] and report.written["merges"] == 1
                assert "blocked_by_conflict" not in report.written
                (edge,) = await same_as(target)
                assert {"method": "property", "property": "employer", "class": "descriptive", "agree": False,
                        "weight": -0.03} in json.loads(edge["props"]["evidence"])


async def test_a_shared_website_is_ordinary_evidence(store, tmp_path):
    """Two organizations with one website and names the same-words rule does not merge stay two; with a schema
    that declares website unique they merge (the mechanism is unchanged)."""
    reply = script(("Northwind", "Organization", "Northwind Traders", {"website": "northwind.example"}),
                   ("Contoso", "Organization", "Contoso Ltd", {"website": "northwind.example"}))
    names = Names({"Northwind Traders": axis(0), "Contoso Ltd": axis(3)})
    shipped = json.loads((ROOT / "src" / "neo4j_agent_memory" / "ontologies" / "general_properties.json").read_text())
    unique = {**shipped, "constraints": [*shipped["constraints"],
                                         {"type": "UNIQUENESS", "node_type": "Organization", "property_names": ["website"]}]}
    for cfg, merged in ((ON, False), (ON.with_values({"extract.schema": json.dumps(unique)}), True)):
        async with fresh(store, tmp_path, f"website-{merged}") as target:
            memory = await make(target, cfg, reply, embedder=names)
            await say(memory, "u1", "c1", "Northwind Traders is at northwind.example.", "Northwind Traders again.")
            await say(memory, "u1", "c2", "Contoso Ltd lists northwind.example.", start=2)
            await memory.flush()
            if merged:
                assert await live(target) == ["Northwind Traders"]
            else:
                assert await live(target) == ["Contoso Ltd", "Northwind Traders"] and await same_as(target) == []


async def test_email_is_still_unique():
    from neo4j_agent_memory.write.properties import unique_properties

    assert ("person", "email") in unique_properties("general", True)
    assert BASE.resolve.identifying == ("date_of_birth", "country", "date", "place")  # ADR 0122: headquarters descriptive


async def test_facts_written_with_properties_on_survive_a_rerun_with_them_off(store):
    """Distillation's prune leaves property facts alone whatever
    extract.properties says now, so a store written with it on loses none when a window is
    distilled again with it off."""
    reply = script(("Ana", "Person", "Ana", {"employer": "Acme"}))
    both = ON.with_values({"distill.enabled": True})
    memory = await make(store, both, reply, llm=ScriptedLLM(reply, by_format={"Distilled": distill_reply}))
    await say(memory, "u1", "c1", "Ana works at Acme.")
    await memory.flush()
    assert len(await property_facts(store)) == 1
    off = both.with_values({"extract.properties": False, "resolve.properties": False})
    again = await make(store, off, reply, llm=ScriptedLLM(reply, by_format={"Distilled": lambda text: json.dumps({"items": []})}))
    for stage in ("distill", "extract"):
        await engine.reset_stage(again, stage, Scope("u1"))
    await again.flush()
    assert len(await property_facts(store)) == 1


async def test_a_window_with_no_entity_prunes_its_property_facts(store):
    answer = {"value": script(("Ana", "Person", "Ana", {"employer": "Acme"}))}
    memory = await make(store, FACTS, lambda text: answer["value"](text))
    await say(memory, "u1", "c1", "Ana works at Acme.")
    await memory.flush()
    assert len(await property_facts(store)) == 1
    answer["value"] = lambda text: json.dumps({"nodes": [], "relationships": []})
    await engine.reset_stage(memory, "extract", Scope("u1"))
    report = (await memory.flush()).stage("extract")
    assert await property_facts(store) == [] and report.written["property_facts_pruned"] == 1


async def test_entities_keyed_apart_stay_apart_when_the_conflicting_facts_are_pruned(store):
    """The prune path (PROPERTY_FACTS_PRUNE): a rerun window whose new reply drops the
    conflicting date of birth; the two entities stay apart."""
    answer = {"second": {"date_of_birth": "1991-02-02"}}
    def reply(text: str) -> str:
        return script(("1980", "Person", "John Smith", {"date_of_birth": "1980-01-01"}),
                      ("1991", "Person", "John Smith", answer["second"]))(text)
    memory = await make(store, ON, reply, embedder=Names())
    await say(memory, "u1", "c1", "John Smith was born in 1980.")
    await say(memory, "u1", "c2", "John Smith was born in 1991.", start=1)
    assert (await memory.flush()).stage("extract").written["split_on_conflict"] == 1
    answer["second"] = {}
    await engine.reset_stage(memory, "extract", Scope("u1", conversation_id="c2"))
    report = (await memory.flush()).stage("extract")
    assert report.written["property_facts_pruned"] == 1
    assert [f["props"]["object"] for f in await property_facts(store)] == ["1980-01-01"]
    assert await live(store) == ["John Smith", "John Smith"]


async def test_blocked_by_conflict_counts_each_pair_once(store):
    reply = script(("Lopez", "Person", "Maria Lopez", {"date_of_birth": "1980-01-01"}),
                   ("López", "Person", "Maria López", {"date_of_birth": "1991-02-02"}))
    close = Names({"Maria Lopez": axis(0), "Maria López": tilted(0, 0.999)})
    memory = await make(store, ON, reply, embedder=close)
    await say(memory, "u1", "c1", "Maria Lopez was born in 1980.", "Maria Lopez again.", "Lopez said hello.")
    await say(memory, "u1", "c2", "Maria López was born in 1991.", "López once more.", start=3)
    report = (await memory.flush()).stage("resolve")
    assert report.written["blocked_by_conflict"] == 1


async def test_a_split_is_undone_by_merging(store):
    """A conflict-driven split is a keying decision, not a merge, so unmerge has
    nothing to reverse; the undo is long_term.merge_duplicate_entities."""
    reply = script(("1980", "Person", "John Smith", {"date_of_birth": "1980-01-01"}),
                   ("1991", "Person", "John Smith", {"date_of_birth": "1991-02-02"}))
    memory = await make(store, ON, reply, embedder=Names())
    await say(memory, "u1", "c1", "John Smith was born in 1980.")
    await say(memory, "u1", "c2", "John Smith was born in 1991.", start=1)
    await memory.flush()
    rows = await store.read("MATCH (e:Entity {name: 'John Smith'}) RETURN e.id AS id, e.key AS key ORDER BY key", {})
    assert len(rows) == 2
    await memory.long_term.merge_duplicate_entities(Scope("u1"), rows[1]["id"], rows[0]["id"])
    assert await live(store) == ["John Smith"]


# Synthetic name pairs written to exercise distinct and similar spellings.
DISTINCT = [("Maria Garcia", "Mario Garcia"), ("John Smith Jr", "John Smith Sr")]
SAME = [("Maria Lopez", "Maria López"), ("Lopez Maria", "Maria Lopez")]


async def test_missing_properties_change_nothing(store, tmp_path):
    pairs = [*DISTINCT, *SAME]
    table = {**{a: axis(0) for a, _ in pairs}, **{b: tilted(0, 0.99) for _, b in pairs}}
    rules = [(n, "Person", n, {}) for a, b in pairs for n in (a, b)]
    outcomes = []
    for cfg in (STRICT, ON):
        async with fresh(store, tmp_path, f"missing-{cfg.resolve.properties}") as target:
            memory = await make(target, cfg, script(*rules), embedder=Names(table))
            for i, (a, b) in enumerate(pairs):
                await say(memory, f"u{i}", f"c{i}a", f"{a} called.", f"{a} again.")
                await say(memory, f"u{i}", f"c{i}b", f"{b} wrote.", start=2)
            report = (await memory.flush()).stage("resolve")
            edges = [(e["user"], e["a"], e["b"], e["props"]["status"], e["props"]["confidence"], e["props"]["method"],
                      e["props"]["evidence"]) for e in await same_as(target)]
            outcomes.append((edges, [await live(target, f"u{i}") for i in range(len(pairs))],
                             {k: v for k, v in report.written.items() if k != "blocked_by_conflict"}))
    assert outcomes[0] == outcomes[1]
    assert outcomes[0][2]["merges"] == len(SAME) and outcomes[0][2]["held_for_review"] == len(DISTINCT)


async def test_scope_isolation(store):
    reply = script(("Bob", "Person", "Bob Jones", {"email": "bob@example.com"}),
                   ("Robert", "Person", "Robert Jones", {"email": "bob@example.com"}))
    memory = await make(store, ON, reply, embedder=Names({"Bob Jones": axis(0), "Robert Jones": axis(3)}))
    await say(memory, "a", "ca", "Bob Jones wrote.")
    await say(memory, "b", "cb", "Robert Jones wrote.", start=1)
    await say(memory, "", "cs", "Robert Jones, shared.", start=2)
    await memory.flush()
    assert await same_as(store) == []
    rows = await store.read("MATCH (e:Entity) WHERE e.name IN ['Bob Jones', 'Robert Jones'] AND e.mergedInto IS NULL "
                            "RETURN e.userId AS user, e.name AS name", {})
    assert sorted((r["user"] or "", r["name"]) for r in rows) == [("", "Robert Jones"), ("a", "Bob Jones"), ("b", "Robert Jones")]


async def test_property_gained_later_triggers_the_merge(store):
    reply = script(("bob@", "Person", "Bob Jones", {"email": "bob@example.com"}),
                   ("address", "Person", "Robert Jones", {"email": "bob@example.com"}),
                   ("called", "Person", "Robert Jones", {}))
    memory = await make(store, ON, reply, embedder=Names({"Bob Jones": axis(0), "Robert Jones": axis(3)}))
    await say(memory, "u1", "c1", "Bob Jones, bob@example.com.", "Bob Jones, bob@example.com, again.")
    await say(memory, "u1", "c2", "Robert Jones called.", start=2)
    await memory.flush()
    assert await live(memory.store) == ["Bob Jones", "Robert Jones"]
    await say(memory, "u1", "c3", "Robert's address is bob@example.com.", start=3)
    result = await memory.flush()
    assert result.stage("resolve").written["merges"] == 1 and await live(memory.store) == ["Bob Jones"]


@pytest.mark.parametrize("prompt, text, name", [
    (None, JUDGE_PROPERTIES_V2, "judge-properties-v2"),  # the default since 2026-11-28 (ADR 0121)
    ("judge-v1", JUDGE_PROPERTIES_V1, "judge-properties-v1"),
])
async def test_judge_sees_known_details(store, prompt, text, name):
    band = {"Jon Smith": axis(0), "John Smith": tilted(0, 0.4)}
    reply = script(("Jon", "Person", "Jon Smith", {"employer": "Acme"}), ("John", "Person", "John Smith", {"employer": "Acme"}))
    llm = ScriptedLLM(reply, by_format={"Judgement": judge_reply("no", 0.6)})
    values = {"resolve.judge": True, **({"resolve.prompt": prompt} if prompt else {})}
    memory = await make(store, ON.with_values(values), reply, embedder=Names(band), llm=llm)
    await say(memory, "u1", "c1", "Jon Smith at Acme.", "Jon Smith again.")
    await say(memory, "u1", "c2", "John Smith at Acme.", start=2)
    await memory.flush()
    (asked,) = llm.of("Judgement")
    assert asked[0]["content"] == text.replace("{type}", "person")
    entries = asked[1]["content"]
    assert entries.count("Known details:\n- employer: Acme (said 2023-05-10)") == 2
    cursor = await store.read("MATCH (p:PipelineMeta {id: 'stage:resolve:c2'}) RETURN p.prompt AS prompt", {})
    assert cursor == [{"prompt": name}]


async def test_unmerge_of_a_property_merge(store):
    reply = script(("Bob", "Person", "Bob Jones", {"email": "bob@example.com"}),
                   ("Robert", "Person", "Robert Jones", {"email": "bob@example.com"}))
    memory = await make(store, ON, reply, embedder=Names({"Bob Jones": axis(0), "Robert Jones": axis(3)}))
    await say(memory, "u1", "c1", "Bob Jones wrote.", "Bob Jones again.")
    await say(memory, "u1", "c2", "Robert Jones called.", start=2)
    await memory.flush()
    source = (await store.read("MATCH (e:Entity {name: 'Robert Jones'}) RETURN e.id AS id, e.mergedInto AS m", {}))[0]
    assert source["m"] is not None
    await unmerge(memory, Scope("u1"), source["id"])
    assert await live(store) == ["Bob Jones", "Robert Jones"]
    about = await store.read("MATCH (s:Statement {kind: 'property'})-[:ABOUT]->(e:Entity) RETURN e.name AS name ORDER BY name", {})
    assert [r["name"] for r in about] == ["Bob Jones", "Robert Jones"]  # each keeps its own facts
    await say(memory, "u1", "c3", "Robert Jones called again.", start=3)
    await memory.flush()
    assert await live(store) == ["Bob Jones", "Robert Jones"]  # the rejected pair is not merged again


async def test_queries_run_on_both_engines(store):
    memory = await make(store, ON, script())
    scope = Scope("u1").params()
    shared = Scope("").params()
    after = {"conversationId": "c1", "afterIndex": None, "afterId": None, "throughIndex": 9, "throughId": "z"}
    for query, params in (
        (Q.STATEMENTS_OF_MESSAGES_EXCEPT_PROPERTIES, {"messageIds": ["m"]}),
        (Q.DISTILLED_STATEMENTS_PRUNE_EXCEPT_PROPERTIES, {"messageIds": ["m"], "keep": []}),
        (Q.PROPERTY_FACTS_OF_MESSAGES, {"messageIds": ["m"]}),
        (Q.PROPERTY_FACTS_PRUNE, {"messageIds": ["m"], "keep": []}),
        (Q.PROPERTY_FACTS_OF_ENTITIES_USER, {**scope, "entityIds": ["e"]}),
        (Q.PROPERTY_FACTS_OF_ENTITIES_SHARED, {**shared, "entityIds": ["e"]}),
        (Q.RESOLVE_PROPERTY_CANDIDATES_USER, {**scope, "entityType": "person", "entityId": "e",
                                              "pairs": [{"predicate": "email", "value": "x"}]}),
        (Q.RESOLVE_PROPERTY_CANDIDATES_SHARED, {**shared, "entityType": "person", "entityId": "e",
                                                "pairs": [{"predicate": "email", "value": "x"}]}),
        (Q.RESOLVE_PROPERTY_WORK, after),
    ):
        if "DELETE" in query:
            await memory.store.write(query, params)
        else:
            assert await memory.store.read(query, params) == []


def test_configuration_values_are_checked():
    assert BASE.extract.properties is False and BASE.resolve.properties is False  # off by default
    for bad in ({"extract.properties": 1}, {"extract.max_properties": 0}, {"resolve.properties": "yes"},
                {"resolve.identifying": ["Employer"]}, {"resolve.identifying": ["employer", "employer"]},
                {"resolve.identifying_weight": 1.5}, {"resolve.descriptive_weight": -0.1}):
        with pytest.raises(ConfigError):
            BASE.with_values(bad)
    assert BASE.with_values({"resolve.identifying": []}).resolve.identifying == ()
    assert BASE.with_values({"resolve.identifying": ["employer"]}) == BASE.with_values({"resolve.identifying": ("employer",)})
