"""Entity and relation extraction without a schema, queue row 12
(docs/candidates/12-entity-extraction.md), and the pipeline it shares with row 13, on both
backends. Every model is a scripted fake (`write_fakes`); no real model is called."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from conftest import DIM, axis
from neo4j_agent_memory import EmbeddingConfig, Memory, MemoryConfig, Scope
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.schema.v1 import NAMS_DEFAULT_ALLOWED_RELATIONS
from neo4j_agent_memory.stores import Neo4jStore
from neo4j_agent_memory import engine
from neo4j_agent_memory.write import runner
from neo4j_agent_memory.write.extract import EXTRACT_V1, Extracted, system_prompt
from support.recording import RecordingStore, dump
from write_fakes import ScriptedLLM, ent, extract_reply, item, items_reply, rel

T0 = datetime(2023, 5, 10, 9, 0, tzinfo=timezone.utc)
CLOCK = datetime(2030, 1, 1, tzinfo=timezone.utc)
BASE = MemoryConfig(embedding=EmbeddingConfig(model="test-embedder", dimensions=DIM))
ON = BASE.with_values({"extract.enabled": True})


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(runner, "RETRY_BACKOFF_SECONDS", 0.0)


class Embedder:
    """Records what it embeds."""

    def __init__(self) -> None:
        self.texts: list[str] = []

    def embed_query(self, text: str) -> list[float]:
        self.texts.append(text)
        return axis(len(text) % DIM, tilt=0.3)


def config(**values: Any) -> MemoryConfig:
    return ON.with_values({f"extract.{k}": v for k, v in values.items()})


async def make(store: Any, *, cfg: MemoryConfig = ON, llm: Any = None, embedder: Any = None, **kwargs: Any) -> Memory:
    memory = Memory(store, embedder, cfg, llm=llm if llm is not None else ScriptedLLM(extract_reply()),
                    clock=kwargs.pop("clock", lambda: CLOCK), **kwargs)
    await memory.setup()
    return memory


def said(*texts: str, prefix: str = "m", roles: tuple[str, ...] = ("user",)) -> list[dict[str, Any]]:
    return [{"id": f"{prefix}{i + 1}", "role": roles[i % len(roles)], "content": text, "created_at": T0 + timedelta(hours=i)}
            for i, text in enumerate(texts)]


async def entities(memory: Memory) -> dict[str, dict[str, Any]]:
    """Every entity by its name (names are distinct in these tests)."""
    rows = await memory.store.read("MATCH (e:Entity) RETURN e.name AS name, properties(e) AS props", {})
    return {row["name"]: row["props"] for row in rows}


async def mentions(memory: Memory) -> list[tuple[str, str]]:
    rows = await memory.store.read("MATCH (m:Message)-[:MENTIONS]->(e:Entity) RETURN m.id AS m, e.name AS e", {})
    return sorted((row["m"], row["e"]) for row in rows)


async def sources(memory: Memory) -> list[tuple[str, str]]:
    rows = await memory.store.read("MATCH (e:Entity)-[:EXTRACTED_FROM]->(m:Message) RETURN e.name AS e, m.id AS m", {})
    return sorted((row["e"], row["m"]) for row in rows)


async def relations(memory: Memory) -> list[dict[str, Any]]:
    rows = await memory.store.read(
        "MATCH (s:Entity)-[r]->(t:Entity) RETURN s.name AS source, type(r) AS type, t.name AS target, properties(r) AS props", {})
    return sorted(rows, key=lambda r: (r["source"], r["type"], r["target"]))


# --- What is written ------------------------------------------------------------------------


async def test_extract_writes_entities_mentions_and_relations(store):
    reply = extract_reply([ent("user"), ent("Ana", description="The user's sister."), ent("Lisbon", "location")],
                          [rel("Ana", "Lisbon", "LIVES_IN"), rel("user", "Ana", "KNOWS")])
    memory = await make(store, llm=ScriptedLLM(reply))
    await memory.remember(Scope("u1", conversation_id="c1"),
                          said("My sister Ana lives in Lisbon.", "Lovely city.", "Ana and I talk every week.",
                               roles=("user", "assistant", "user")))
    result = await memory.flush()
    report = result.stage("extract")
    assert result.complete and report.windows == 1 and report.model_calls == 1
    assert report.written == {"entities_created": 3, "mentions": 3, "unattributed": 1, "relations_typed": 2}
    found = await entities(memory)
    assert {name: (e["key"], e["type"], e["userId"], e.get("mentionCount")) for name, e in found.items()} == {
        "user": ("u1|person|user", "person", "u1", 0),
        "Ana": ("u1|person|ana", "person", "u1", 2),
        "Lisbon": ("u1|location|lisbon", "location", "u1", 1),
    }
    assert found["Ana"]["description"] == "The user's sister." and found["Ana"]["canonicalName"] == "Ana"
    assert await mentions(memory) == [("m1", "Ana"), ("m1", "Lisbon"), ("m3", "Ana")]
    # "user" is named by no target, so it is derived from every target and mentioned by none.
    assert await sources(memory) == [("Ana", "m1"), ("Ana", "m3"), ("Lisbon", "m1"), ("user", "m1"), ("user", "m3")]
    lives, knows = await relations(memory)
    assert (lives["source"], lives["type"], lives["target"]) == ("Ana", "LIVES_IN", "Lisbon")
    assert {k: lives["props"][k] for k in ("method", "firstSeenAt", "lastSeenAt", "sourceMessages")} == {
        "method": "llm", "firstSeenAt": T0, "lastSeenAt": T0, "sourceMessages": ["m1"]}
    assert (knows["source"], knows["type"], knows["target"]) == ("user", "KNOWS", "Ana")
    assert knows["props"]["sourceMessages"] == ["m1", "m3"] and knows["props"]["firstSeenAt"] == T0 + timedelta(hours=2)
    # Readable through the existing surface.
    ana = await memory.long_term.get_entity_by_name(Scope("u1"), "Ana")
    related = await memory.long_term.get_related_entities(Scope("u1"), ana.id)
    assert sorted(e.name for e in related) == ["Lisbon", "user"]


async def test_prompt_is_extract_v1_with_types_and_relations(store):
    llm = ScriptedLLM(extract_reply())
    memory = await make(store, llm=llm)
    await memory.remember(Scope("u1", conversation_id="c1"), said("Hello."))
    await memory.flush()
    (system, user), = llm.calls
    types = "\n".join([
        "- person: a human being, named or known by their role",
        "- organization: a company, school, team, club, government body or other group of people",
        "- location: a place: a country, region, city, address, building or venue",
        "- event: something that happens at a time: a trip, appointment, meeting, celebration, deadline or incident",
        "- object: a physical or digital thing: a product, possession, vehicle, animal, device, document or piece of software",
        "- concept: an idea or other abstract thing: a subject, skill, hobby, health condition or method",
    ])
    assert system == {"role": "system", "content": EXTRACT_V1.replace("{types}", types).replace(
        "{relations}", ", ".join(NAMS_DEFAULT_ALLOWED_RELATIONS))}
    assert "{" not in system["content"] and llm.formats == [Extracted]
    assert user == {"role": "user", "content": "Messages:\n\n[1] TARGET 2023-05-10 (Wednesday) user: Hello."}
    # The configured types and allowlist are what the prompt lists.
    other = system_prompt(("person", "pet"), ("KNOWS", "OWNS"))
    assert "- pet\n" in other and "Use one of these when it fits: KNOWS, OWNS." in other


def test_the_output_model_is_strict_structured_output():
    schema = Extracted.model_json_schema()
    for obj in (schema, *schema["$defs"].values()):
        assert obj["additionalProperties"] is False and set(obj["required"]) == set(obj["properties"])


async def test_relation_outside_allowlist_is_related_to(store):
    reply = extract_reply([ent("user"), ent("Bike", "object")], [rel("user", "Bike", "OWNS")])
    memory = await make(store, llm=ScriptedLLM(reply))
    await memory.remember(Scope("u1", conversation_id="c1"), said("My bike is red."))
    report = (await memory.flush()).stage("extract")
    (owns,) = await relations(memory)
    assert (owns["type"], owns["props"]["predicate"], owns["props"]["method"]) == ("RELATED_TO", "owns", "llm")
    assert report.written["relations_related_to"] == 1
    # Allowlisted, the same relation is a typed edge.
    allowed = config().with_values({"long_term.allowed_relations": (*NAMS_DEFAULT_ALLOWED_RELATIONS, "OWNS")})
    memory = await make(store, cfg=allowed, llm=ScriptedLLM(reply))
    await memory.remember(Scope("u2", conversation_id="c2"), said("My bike is red.", prefix="x"))
    await memory.flush()
    assert [(r["source"], r["type"]) for r in await relations(memory) if r["props"]["sourceMessages"] == ["x1"]] == [
        ("user", "OWNS")]


async def test_validation_drops_and_counts(store):
    entity_list = [
        ent("  "),                                   # empty
        ent("x" * 121),                              # too_long
        ent("She"),                                  # pronoun
        ent("Rex", "animal"),                        # bad_type: not a configured type
        ent("user", "location"),                     # bad_type: the user is a person
        ent("Ana", "Person", "d" * 301),             # kept, the type lower-cased, the description cut
        ent("ana", "person", "another description"),  # the same entity again: one candidate
        ent("Lisbon", "location"),
        ent("user", "person"),
        ent("Porto", "location"),
        ent("Faro", "location"),                     # over_cap (max_entities 4)
    ]
    relation_list = [
        rel("Ana", "Nobody", "KNOWS"),               # unknown_entity
        rel("Ana", "ana", "KNOWS"),                  # self: one entity at both ends
        rel("Ana", "Lisbon", "  "),                  # no_type
        rel("Ana", "Lisbon", "LIVES_IN"),            # kept
        rel("user", "Porto", "VISITS"),              # over_cap (max_relations 1)
    ]
    memory = await make(store, cfg=config(max_entities=4, max_relations=1),
                        llm=ScriptedLLM(extract_reply(entity_list, relation_list)))
    await memory.remember(Scope("u1", conversation_id="c1"), said("Ana in Lisbon and Porto with me."))
    report = (await memory.flush()).stage("extract")
    assert report.dropped == {"empty": 1, "too_long": 1, "pronoun": 1, "bad_type": 2, "over_cap": 2,
                              "unknown_entity": 1, "self": 1, "no_type": 1}
    assert report.written["descriptions_cut"] == 1 and report.written["entities_created"] == 4
    found = await entities(memory)
    assert set(found) == {"Ana", "Lisbon", "user", "Porto"}
    assert found["Ana"]["type"] == "person" and found["Ana"]["description"] == "d" * 300
    assert [(r["source"], r["type"], r["target"]) for r in await relations(memory)] == [("Ana", "LIVES_IN", "Lisbon")]


async def test_same_name_twice_is_one_entity(store):
    """One user's mentions in two windows and two conversations are one node; another user's,
    and the shared scope's, are their own nodes."""
    reply = extract_reply([ent("Ana")])
    memory = await make(store, cfg=config(window_size=1), llm=ScriptedLLM(reply))
    await memory.remember(Scope("u1", conversation_id="c1"), said("Ana called.", "Hello.", prefix="a", roles=("user", "assistant")))
    await memory.remember(Scope("u1", conversation_id="c2"), said("Ana again.", prefix="b"))
    await memory.remember(Scope("u2", conversation_id="c3"), said("Ana is here.", prefix="c"))
    await memory.remember(Scope("", conversation_id="c4"), said("Ana is shared.", prefix="d"))
    await memory.flush()
    rows = await memory.store.read("MATCH (e:Entity) RETURN e.userId AS user, e.key AS key, e.mentionCount AS n ORDER BY key", {})
    assert [(r["user"], r["key"], r["n"]) for r in rows] == [
        ("u1", "u1|person|ana", 2), ("u2", "u2|person|ana", 1), (None, "|person|ana", 1)]
    assert await mentions(memory) == [("a1", "Ana"), ("b1", "Ana"), ("c1", "Ana"), ("d1", "Ana")]
    # Each user's search finds only its own entity.
    for user in ("u1", "u2"):
        found = await memory.long_term.search_entities(Scope(user), "Ana")
        assert {e.user_id for e in found.items()} == {user}


async def test_first_description_is_kept(store):
    descriptions = iter([None, "The user's sister.", "A friend from school."])
    embedder = Embedder()

    def reply(text: str) -> str:
        return json.dumps({"entities": [ent("Ana", description=next(descriptions))], "relations": []})

    memory = await make(store, cfg=config(window_size=1), llm=ScriptedLLM(reply), embedder=embedder)
    scope = Scope("u1", conversation_id="c1")
    for i, text in enumerate(("Ana called.", "Ana is my sister.", "Ana went to school with me.")):
        await memory.remember(scope, [{"id": f"m{i}", "role": "user", "content": text, "created_at": T0 + timedelta(hours=i)}])
        before = len(embedder.texts)
        await memory.flush()
        embedded = [t for t in embedder.texts[before:] if t.startswith("Ana")]
        assert embedded == [["Ana"], ["Ana: The user's sister."], []][i]
    assert (await entities(memory))["Ana"]["description"] == "The user's sister."


async def test_every_entity_is_embedded_when_an_embedder_is_given(store):
    scope = Scope("u1", conversation_id="c1")
    plain = await make(store, cfg=BASE)
    await plain.long_term.add_entity(scope, "Lisbon", "location")  # stored with no embedder: no embedding
    assert (await entities(plain))["Lisbon"].get("embedding") is None
    reply = extract_reply([ent("Lisbon", "location"), ent("Porto", "location")])
    memory = await make(store, llm=ScriptedLLM(reply), embedder=Embedder())
    await memory.remember(scope, said("Lisbon or Porto?"))
    await memory.flush()
    found = await entities(memory)
    assert all(e.get("embedding") is not None for e in found.values())
    result = await memory.search("Lisbon", Scope("u1"), kinds=["entity"])
    assert any("vector" in h.legs for h in result.hits)


async def test_mention_attribution(store):
    reply = extract_reply([ent("Ana"), ent("Maria Lopez"), ent("the user's sister"), ent("Al")])
    memory = await make(store, llm=ScriptedLLM(reply))
    await memory.remember(Scope("u1", conversation_id="c1"), said(
        "Maria called me about the flat in Alfama.",
        "Ana and Maria will come too.",
        "My sister is visiting next week.",
        "Is the user interface ready? Ana asked.",
    ))
    report = (await memory.flush()).stage("extract")
    assert report.written["partial_mentions"] == 2 and report.written["unattributed"] == 1
    assert await mentions(memory) == [
        ("m1", "Maria Lopez"),          # partial: "Maria" in m1 and m2, the earliest
        ("m2", "Ana"), ("m3", "the user's sister"), ("m4", "Ana"),  # literal; partial on "sister" alone
    ]
    # "Al" is not "Alfama": no target names it, so it is derived from every target.
    assert [m for e, m in await sources(memory) if e == "Al"] == ["m1", "m2", "m3", "m4"]


async def test_unattributed_entity_has_provenance_but_no_mentions(store):
    cfg = ON.with_values({"distill.enabled": True})
    llm = ScriptedLLM(by_format={
        "Extracted": extract_reply([ent("New York City", "location"), ent("Empire State Building", "location")],
                                   [rel("Empire State Building", "New York City", "LOCATED_IN")]),
        "Distilled": items_reply(item("fact", 1, "The user visited New York City.", subject="the user",
                                      predicate="visited", object="New York City")),
    })
    memory = await make(store, cfg=cfg, llm=llm)
    await memory.remember(Scope("u1", conversation_id="c1"), said("We went up the ESB in NYC.", "It was great."))
    report = (await memory.flush()).stage("extract")
    assert report.written["unattributed"] == 2 and report.written["relations_unattributed"] == 1
    assert "mentions" not in report.written and "about_links" not in report.written
    assert await mentions(memory) == []
    assert [m for e, m in await sources(memory) if e == "New York City"] == ["m1", "m2"]
    assert all(e.get("mentionCount") == 0 for e in (await entities(memory)).values())
    (located,) = await relations(memory)
    assert located["props"]["sourceMessages"] == ["m1", "m2"]
    assert await memory.store.read("MATCH (:Statement)-[r:ABOUT]->() RETURN count(r) AS n", {}) == [{"n": 0}]


async def test_extract_reads_only_target_roles(store):
    llm = ScriptedLLM(extract_reply([ent("Porto", "location")]))
    memory = await make(store, llm=llm)
    await memory.remember(Scope("u1", conversation_id="c1"),
                          said("Where should I go?", "Porto is lovely.", roles=("user", "assistant")))
    await memory.flush()
    assert "[2] CONTEXT 2023-05-10 (Wednesday) assistant: Porto is lovely." in llm.windows[0]
    # Only the assistant names Porto, and only targets are attributed: no MENTIONS to its message.
    assert await mentions(memory) == [] and await sources(memory) == [("Porto", "m1")]


async def test_rewriting_a_window_changes_nothing(store):
    reply = extract_reply([ent("user"), ent("Ana"), ent("Lisbon", "location")],
                          [rel("Ana", "Lisbon", "LIVES_IN"), rel("user", "Ana", "KNOWS")])
    memory = await make(store, llm=ScriptedLLM(reply), embedder=Embedder())
    await memory.remember(Scope("u1", conversation_id="c1"), said("Ana lives in Lisbon.", "Ana is great."))
    await memory.flush()
    before = await dump(store)
    assert await engine.reset_stage(memory, "extract", Scope("u1", conversation_id="c1")) == 1
    assert (await memory.flush()).stage("extract").windows == 1
    assert await dump(store) == before


async def test_a_second_flush_writes_nothing(store):
    llm = ScriptedLLM(extract_reply([ent("Ana")]))
    memory = await make(store, llm=llm)
    await memory.remember(Scope("u1", conversation_id="c1"), said("Ana called."))
    await memory.flush()
    before = await dump(store)
    recording = RecordingStore(store)
    result = await Memory(recording, None, ON, llm=llm, clock=lambda: CLOCK).flush()
    assert result.stage("extract").model_calls == 0 and len(llm.calls) == 1
    assert [call[0] for call in recording.calls if call[0] != "read"] == []
    assert await dump(store) == before


async def test_about_links_when_distillation_ran_first(store):
    cfg = ON.with_values({"distill.enabled": True})
    llm = ScriptedLLM(by_format={
        "Distilled": items_reply(item("fact", 1, "The user is moving to Lisbon.", subject="the user",
                                      predicate="is moving to", object="Lisbon")),
        "Extracted": extract_reply([ent("user"), ent("Lisbon", "location")], [rel("user", "Lisbon", "LIVES_IN")]),
    })
    memory = await make(store, cfg=cfg, llm=llm)
    await memory.remember(Scope("u1", conversation_id="c1"), said("As a user of maps, I am moving to Lisbon."))
    result = await memory.flush()
    assert result.stage("extract").written["about_links"] == 1 and "about_links" not in result.stage("distill").written
    links = await store.read("MATCH (s:Statement)-[:ABOUT]->(e:Entity) RETURN s.text AS text, e.name AS entity", {})
    assert links == [{"text": "The user is moving to Lisbon.", "entity": "Lisbon"}]  # never the user's own entity
    assert ("m1", "user") in await mentions(memory)  # although the message names "user"


async def test_tombstone_keys_keep_provenance(store):
    llm = ScriptedLLM(extract_reply([ent("Ana Silva"), ent("Ana")]))
    memory = await make(store, llm=llm)
    scope = Scope("u1", conversation_id="c1")
    await memory.remember(scope, said("Ana Silva is Ana.", prefix="a"))
    await memory.flush()
    found = await entities(memory)
    live = await memory.long_term.merge_duplicate_entities(Scope("u1"), found["Ana"]["id"], found["Ana Silva"]["id"])
    llm.answer = extract_reply([ent("Ana"), ent("Lisbon", "location")], [rel("Ana", "Lisbon", "LIVES_IN")])
    await memory.remember(scope, said("Ana moved to Lisbon.", prefix="b"))
    await memory.flush()
    assert ("b1", "Ana") in await mentions(memory)  # to the tombstone the name keys
    assert [(r["source"], r["type"], r["target"]) for r in await relations(memory)] == [("Ana Silva", "LIVES_IN", "Lisbon")]
    after = await entities(memory)
    assert after["Ana"]["mergedInto"] == live.id
    assert after["Ana Silva"]["mentionCount"] == 2  # a1 and b1, through the tombstone


async def test_explicit_edge_keeps_its_method(store):
    memory = await make(store, llm=ScriptedLLM(extract_reply([ent("Ana"), ent("Lisbon", "location")],
                                                             [rel("Ana", "Lisbon", "LIVES_IN")])))
    scope = Scope("u1", conversation_id="c1")
    ana = await memory.long_term.add_entity(scope, "Ana", "person")
    lisbon = await memory.long_term.add_entity(scope, "Lisbon", "location")
    await memory.long_term.add_relationship(scope, ana.id, lisbon.id, "LIVES_IN")
    await memory.remember(scope, said("Ana lives in Lisbon."))
    await memory.flush()
    (lives,) = await relations(memory)
    assert lives["props"]["method"] == "explicit" and lives["props"]["sourceMessages"] == ["m1"]
    assert lives["props"]["id"] == (await memory.long_term.add_relationship(scope, ana.id, lisbon.id, "LIVES_IN")).id


async def test_extraction_off_writes_no_entities(store):
    """With distill on and extract off, flush() writes statements and nothing of extraction."""
    cfg = BASE.with_values({"distill.enabled": True})
    llm = ScriptedLLM(by_format={"Distilled": items_reply()})
    memory = await make(store, cfg=cfg, llm=llm)
    await memory.remember(Scope("u1", conversation_id="c1"), said("Ana lives in Lisbon."))
    result = await memory.flush()
    assert [r.stage for r in result.stages] == ["distill"] and llm.of("Extracted") == []
    assert await entities(memory) == {} and await mentions(memory) == []


async def test_mention_counts_plan_uses_indexes(neo4j_store):
    """Runner specification 11.1: the user form seeks idx_entity_id, and finds the tombstones by an
    index too: idx_entity_user_id, or, since schema version 2, idx_entity_merged_into (Neo4j 2026.10
    chooses the latter on the test's store)."""
    memory = await make(neo4j_store)
    driver = neo4j_store._driver
    result = await driver.execute_query("EXPLAIN " + Q.MENTION_COUNTS_WRITE_USER, {"entityIds": ["e1"], "userId": "u1"},
                                        database_=neo4j_store.database)
    operators: list[tuple[str, str]] = []

    def walk(plan: Any) -> None:
        operators.append((plan["operatorType"], str(plan.get("args", {}).get("Details", ""))))
        for child in plan.get("children", []):
            walk(child)

    walk(result.summary.plan)
    names = [name for name, _ in operators]
    assert not any(n.startswith(("AllNodesScan", "NodeByLabelScan")) for n in names), operators
    seeks = " ".join(details for name, details in operators if "NodeIndexSeek" in name)
    assert "Entity(id)" in seeks and ("Entity(userId)" in seeks or "Entity(mergedInto)" in seeks), operators
    assert memory is not None


async def test_forget_conversation_keeps_derived_entities_and_relations(store):
    """ADR 0078 was rejected (2026-11-27): forgetting a conversation removes its messages and
    statements, and the entities and relations the stages derived from it are kept, with
    nothing left that a later read, search, flush or merge trips over. Since ADR 0100 the
    kept entities' mentionCount is recounted without the forgotten messages and their ids
    leave the relations' sourceMessages (decisions-2026-11-27-second.md section 1.4)."""
    def reply(text: str) -> str:
        names = [("Ana Maria", "person"), ("Ana", "person"), ("Lisbon", "location"), ("Porto", "location"), ("Bob", "person")]
        found = [ent(n, t) for n, t in names if n in text]
        relations = [rel("user", "Ana", "KNOWS")] + ([rel("Ana", "Lisbon", "LIVES_IN")] if "Lisbon" in text else [])
        return json.dumps({"entities": [ent("user"), *found], "relations": relations})

    cfg = ON.with_values({"resolve.enabled": True})
    memory = await make(store, cfg=cfg, llm=ScriptedLLM(reply), embedder=Embedder())
    c1, c2, user = Scope("u1", conversation_id="c1"), Scope("u1", conversation_id="c2"), Scope("u1")
    await memory.remember(c1, said("Ana lives in Lisbon. Bob and Ana Maria too.", prefix="a"))
    await memory.remember(c2, said("Ana is in Porto.", prefix="b"))
    assert (await memory.flush()).complete
    found = await entities(memory)
    await memory.long_term.merge_duplicate_entities(user, found["Ana Maria"]["id"], found["Ana"]["id"])
    entities_before, relations_before = await entities(memory), await relations(memory)
    assert found["Lisbon"]["mentionCount"] == 1 and entities_before["Ana"]["mentionCount"] == 2

    recording = RecordingStore(store)
    await Memory(recording, None, cfg, clock=lambda: CLOCK).forget(c1)
    # The pending-job lookup, one read (whether the store holds anything of c1; the review of
    # 2026-11-27), the new Memory's one read of the schema record before its first write (issue 10),
    # then one batch: the fixed list (ADR 0100).
    assert [call[0] for call in recording.calls] == ["read", "read", "read", "write_batch"]
    assert recording.calls[0][1] == Q.FORGET_JOB
    assert recording.calls[2][1] == Q.META_READ
    assert [cypher for cypher, _ in recording.calls[3][1]] == list(Q.forget_statements(c1))
    assert {r["conversationId"] for r in await store.read(Q.STAGE_CURSORS, {"stage": "extract"})} == {"c2"}

    # Every entity and relation is kept, Lisbon and Bob (named only in c1) and the tombstone
    # Ana Maria included; mentionCount counts only what is left, and the forgotten ids leave
    # sourceMessages (a relation whose every source went keeps an empty list).
    def without(rows: Any, key: str) -> Any:
        return {name: {k: v for k, v in row.items() if k != key} for name, row in rows.items()}

    entities_after = await entities(memory)
    assert without(entities_after, "mentionCount") == without(entities_before, "mentionCount")
    assert {name: entities_after[name]["mentionCount"] for name in ("Ana", "Lisbon", "Bob", "Porto")} == {
        "Ana": 1, "Lisbon": 0, "Bob": 0, "Porto": 1}
    assert ("Ana", "LIVES_IN", "Lisbon", ["a1"]) in [
        (r["source"], r["type"], r["target"], r["props"]["sourceMessages"]) for r in relations_before]
    relations_after = await relations(memory)
    assert [(r["source"], r["type"], r["target"]) for r in relations_after] == [
        (r["source"], r["type"], r["target"]) for r in relations_before]
    assert ("Ana", "LIVES_IN", "Lisbon", []) in [
        (r["source"], r["type"], r["target"], r["props"]["sourceMessages"]) for r in relations_after]
    assert not [m for r in relations_after for m in r["props"].get("sourceMessages") or () if m.startswith("a")]
    # The provenance edges went with the messages; none points at c1 any more.
    assert await mentions(memory) == [("b1", "Ana"), ("b1", "Porto")]
    assert {m for _, m in await sources(memory)} == {"b1"}
    assert await store.read("MATCH (m:Message) WHERE m.conversationId = 'c1' RETURN count(m) AS n", {}) == [{"n": 0}]

    # What reads entities still works over what was kept.
    lisbon = await memory.long_term.get_entity_by_name(user, "Lisbon")
    ana = await memory.long_term.get_entity_by_name(user, "Ana Maria")  # an alias of the survivor
    assert lisbon is not None and ana is not None and ana.name == "Ana"
    assert "Lisbon" in [e.name for e in await memory.long_term.get_related_entities(user, ana.id)]
    assert lisbon.id in {h.id for h in (await memory.search("Lisbon", user, kinds=["entity"])).hits}
    context = await memory.context("Where does Ana live?", user)
    assert context.sources and not [s for s in context.sources if s.startswith("a")]

    # A later flush that names the kept entities again writes onto them and recounts them,
    # and a merge and its undo work on them.
    await memory.remember(c2, said("Ana and Bob visited Lisbon.", prefix="x"))
    assert (await memory.flush()).complete
    after = await entities(memory)
    assert after["Lisbon"]["id"] == lisbon.id and after["Lisbon"]["mentionCount"] == 1  # x1 alone
    lives = [r for r in await relations(memory) if (r["source"], r["type"], r["target"]) == ("Ana", "LIVES_IN", "Lisbon")]
    assert [r["props"]["sourceMessages"] for r in lives] == [["x1"]]  # the forgotten id went with forget
    from neo4j_agent_memory.write.resolve import unmerge

    await unmerge(memory, user, after["Ana Maria"]["id"])
    assert (await memory.long_term.get_entity_by_name(user, "Ana Maria")).id == after["Ana Maria"]["id"]
