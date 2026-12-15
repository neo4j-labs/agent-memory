"""Property-aware resolution, property facts and the Entities section together, on both backends:
resolution's survivor choice (ADR 0082, through the origin marker of ADR 0084), property facts
(ADRs 0081 and 0088) read by the Entities section, `forget` (ADR 0078 rejected) over what they
read, and the guidance note (ADR 0065) at the head of the new sections. Scripted fakes only; no
real model is called."""

from __future__ import annotations

import pytest

from conftest import axis
from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory import context as C
from neo4j_agent_memory.write import runner
from test_context_sections import ALICE, build, reader
from test_context_sections import ON as SECTIONS
from test_write_properties import CLOCK, FACTS, Names, make, property_facts, same_as, say, script
from test_write_properties import ON as PROPERTIES


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(runner, "RETRY_BACKOFF_SECONDS", 0.0)


def entities_reader(memory: Memory, **values) -> Memory:
    """A read-only Memory over the same store with the Entities section on, and no LLM."""
    return Memory(memory.store, memory.embedder, memory.config.with_values(
        {"context.assemble": True, "context.entities": True, **values}), read_only=True, clock=lambda: CLOCK)


async def entity_rows(store) -> dict[str, dict]:
    rows = await store.read("MATCH (e:Entity) WHERE e.userId = 'u1' AND e.name <> 'user' RETURN properties(e) AS p", {})
    return {row["p"]["name"]: row["p"] for row in rows}


# --- ADR 0082's survivor under property-aware scoring -----------------------------------------------


async def test_an_explicit_entity_survives_a_merge_on_an_agreeing_unique_property(store):
    reply = script(("Bob Jones", "Person", "Bob Jones", {"email": "bob@example.com"}),
                   ("Robert", "Person", "Robert Jones", {"email": "Bob@Example.com"}))
    memory = await make(store, PROPERTIES, reply, embedder=Names({"Bob Jones": axis(0), "Robert Jones": axis(3)}))
    stored = await memory.long_term.add_entity(Scope("u1", conversation_id="c1"), "Bob Jones", "person",
                                               description="The user's accountant.")
    await say(memory, "u1", "c1", "Bob Jones wrote from bob@example.com.")
    # The extracted entity has three mentions to the explicit one's one: by mentions alone it would survive.
    await say(memory, "u1", "c2", "Robert Jones, Bob@Example.com, called.", "Robert Jones again.", "Robert Jones wrote.",
              start=1)
    result = await memory.flush()
    assert result.complete and result.stage("resolve").written.get("merges") == 1, result
    found = await entity_rows(store)
    live, tombstone = found["Bob Jones"], found["Robert Jones"]
    assert live["id"] == stored.id and live.get("mergedInto") is None and tombstone["mergedInto"] == stored.id
    assert live.get("origin") is None and tombstone["origin"] == "extract"
    assert (live["name"], live["canonicalName"], live["description"]) == ("Bob Jones", "Bob Jones", "The user's accountant.")
    assert live["aliases"] == ["Robert Jones"]
    (edge,) = await same_as(store)
    assert (edge["a"], edge["b"], edge["props"]["status"], edge["props"]["method"]) == (
        "Robert Jones", "Bob Jones", "confirmed", "property")
    # Both entities' property facts are reached from the survivor, through the tombstone.
    facts = await store.read(Q.PROPERTY_FACTS_OF_ENTITIES_USER, {**Scope("u1").params(), "entityIds": [stored.id]})
    assert sorted((row["entityId"], row["object"]) for row in facts) == [
        (stored.id, "Bob@Example.com"), (stored.id, "bob@example.com")]


# --- Row 24's property facts in the Entities section -------------------------------------------


async def test_an_entitys_property_facts_appear_on_its_line_in_the_entities_section(store):
    reply = script(("Ana", "Person", "Ana", {"employer": "Acme", "date_of_birth": "1990-05-02"}))
    memory = await make(store, FACTS, reply, embedder=Names())
    await say(memory, "u1", "c1", "Ana works at Acme and was born on 1990-05-02.")
    assert (await memory.flush()).complete
    facts = {row["props"]["text"]: row["props"]["id"] for row in await property_facts(store)}
    assert set(facts) == {"Ana, employer: Acme", "Ana, date of birth: 1990-05-02"}
    ana = (await entity_rows(store))["Ana"]["id"]
    context = await entities_reader(memory).context("Where does Ana work?", Scope("u1"))
    first = context.section("entities").lines[0]
    assert first.kind == "entity" and first.sources[0] == ana
    assert "Ana, employer: Acme" in first.text and "Ana, date of birth: 1990-05-02" in first.text
    assert set(first.sources[1:]) == set(facts.values())
    # With the section off (the default), nothing of it is read into the context.
    off = await Memory(store, memory.embedder, memory.config.with_values({"context.assemble": True}), read_only=True,
                       clock=lambda: CLOCK).context("Where does Ana work?", Scope("u1"))
    assert off.section("entities") is None and not set(facts.values()) & set(off.sources)


# --- forget over what property-aware resolution and the sections read --------------------------------


async def test_forgetting_a_conversation_takes_its_property_facts_and_keeps_the_entity(store):
    reply = script(("Acme", "Person", "Ana", {"employer": "Acme"}), ("born", "Person", "Ana", {"date_of_birth": "1990-05-02"}))
    memory = await make(store, PROPERTIES, reply, embedder=Names())
    await say(memory, "u1", "c1", "Ana works at Acme.")
    await say(memory, "u1", "c2", "Ana was born on 1990-05-02.", start=1)
    assert (await memory.flush()).complete
    ana = (await entity_rows(store))["Ana"]["id"]
    await memory.forget(Scope("u1", conversation_id="c1"))
    # The conversation's statements go with it, its property fact among them; the entity stays (ADR 0078 rejected).
    assert [row["props"]["text"] for row in await property_facts(store)] == ["Ana, date of birth: 1990-05-02"]
    assert (await entity_rows(store))["Ana"]["id"] == ana
    line = (await entities_reader(memory).context("Who is Ana?", Scope("u1"))).section("entities").lines[0]
    assert line.sources[0] == ana and "date of birth: 1990-05-02" in line.text and "employer" not in line.text
    # A later flush has nothing to do, and the conversation remembered again is processed again.
    assert (await memory.flush()).complete
    await say(memory, "u1", "c1", "Ana works at Acme.")
    assert (await memory.flush()).stage("extract").written.get("property_facts") == 1
    assert sorted(row["props"]["text"] for row in await property_facts(store)) == [
        "Ana, date of birth: 1990-05-02", "Ana, employer: Acme"]
    assert (await entity_rows(store))["Ana"]["id"] == ana


# --- The guidance note at the head of the new sections -----------------------------------------


@pytest.mark.parametrize("disagreement", [True, False])
async def test_the_guidance_note_heads_the_new_sections_within_the_budget(store, disagreement):
    memory = await build(store)
    values = {**SECTIONS, "context.guidance": True, "context.guidance_disagreement": disagreement,
              "context.token_budget": 2000}
    context = await reader(memory, values).context("Where does Ana live?", ALICE)
    assert [s.name for s in context.sections] == ["guidance", "instructions", "statements", "entities", "excerpts"]
    (note,) = context.section("guidance").lines
    sentences = [C.NOTE_INSTRUCTIONS, C.NOTE_STATEMENTS, C.NOTE_ENTITIES, C.NOTE_MESSAGES, C.REPLACES]
    if disagreement:
        sentences.append(C.DISAGREEMENT)
    assert note.text == " ".join(sentences) and note.sources == ()
    assert context.tokens <= 2000
    # The sections' lines are the same with the note as without it, but for what the budget gives the excerpts.
    without = await reader(memory, {**values, "context.guidance": False}).context("Where does Ana live?", ALICE)
    for name in ("instructions", "statements", "entities"):
        assert context.section(name).lines == without.section(name).lines, name
