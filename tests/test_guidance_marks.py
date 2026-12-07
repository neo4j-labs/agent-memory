"""The composed note's sentences for the two line marks (the second review of 2026-11-28,
docs/candidates/03-reading-guidance.md, "The second review"), on both backends: row 5's
"(replaced on ...)" and rows 22 and 23's "(archived)". Each sentence is in the note only while a
rendered line carries its mark, decided from what was marked and never from stored text. No model."""

from __future__ import annotations

import re

from graph_seed import CONFIG
from neo4j_agent_memory import context as C
from neo4j_agent_memory import retention as R
from test_retention import days, message, statement, supersede
from test_retention_read import U, mem, set_state

COMPOSE = {"context.guidance": True, "context.guidance_compose": True, "context.statements": True}
FORBIDDEN = ("benchmark", "beam", "question", "rubric", "answer", "conflict", "contradiction", "update", "score")
REPLACED_FORM = re.compile(r" \(replaced( on \d{4}-\d{2}-\d{2})?\)")


def test_the_sentences_are_general_and_placed_before_the_rules():
    for sentence in (C.NOTE_REPLACED, C.NOTE_REPLACED_FLAG, C.NOTE_ARCHIVED, C.NOTE_OUTCOMES):
        assert not any(word in sentence.lower() for word in FORBIDDEN), sentence
        assert len(sentence) <= 300
    config = CONFIG.with_values(COMPOSE).context
    both = C.composed_note({"statements", "excerpts"}, config, {C.REPLACED_MARK, C.ARCHIVED_MARK})
    assert both == " ".join([C.NOTE_STATEMENTS, C.NOTE_MESSAGES, C.NOTE_REPLACED, C.NOTE_ARCHIVED, C.REPLACES,
                             C.DISAGREEMENT])
    assert C.composed_note({"statements", "excerpts"}, config) == " ".join(
        [C.NOTE_STATEMENTS, C.NOTE_MESSAGES, C.REPLACES, C.DISAGREEMENT])
    # A context of Excerpts alone keeps the existing note, the owner's wording, whatever the marks.
    assert C.composed_note({"excerpts"}, config, {C.ARCHIVED_MARK}) == C.GUIDANCE


def test_the_reserve_covers_each_mark_while_it_is_possible():
    for values, marks in (({}, set()), ({"context.statements_superseded": "mark"}, {C.REPLACED_MARK}),
                          ({"context.instructions_superseded": "mark"}, {C.REPLACED_MARK}),
                          ({"context.entities_superseded": "mark"}, {C.REPLACED_MARK}),
                          ({"context.retention": "include"}, {C.ARCHIVED_MARK}),
                          ({"context.retention": "apply"}, set())):
        assert C._possible_marks(CONFIG.with_values({**COMPOSE, **values}).context) == marks, values


async def note_of(memory, query):
    context = await memory.context(query, U)
    assert context.sections[0].name == "guidance", [s.name for s in context.sections]
    return context, context.sections[0].lines[0].text


async def test_the_replaced_sentence_comes_with_a_replaced_line(store):
    memory = mem(store, {**COMPOSE, "context.statements_superseded": "mark"})
    await memory.setup()
    early = await statement(memory, "u1", "The badger lives in the wood", days(20))
    later = await statement(memory, "u1", "The badger lives in the field", days(10))
    context, note = await note_of(memory, "badger")
    assert C.NOTE_REPLACED not in note  # nothing replaced yet
    await supersede(memory, early, later)
    context, note = await note_of(memory, "badger")
    assert any(REPLACED_FORM.search(line.text) for line in context.section("statements").lines)
    assert C.NOTE_REPLACED in note and C.NOTE_ARCHIVED not in note
    shown = mem(store, COMPOSE)  # "show": the link is not read, no line is marked
    _, note = await note_of(shown, "badger")
    assert C.NOTE_REPLACED not in note


async def test_the_archived_sentence_comes_with_an_archived_line(store):
    memory = mem(store, {**COMPOSE, "context.retention": "include"})
    await memory.setup()
    old = await message(memory, "u1", "the badger dug", days(20))
    await statement(memory, "u1", "The badger digs", days(20), source=old)
    _, note = await note_of(memory, "badger")
    assert C.NOTE_ARCHIVED not in note  # nothing archived
    await set_state(store, [old])
    context, note = await note_of(memory, "badger")
    assert any(line.text.endswith(R.MARK) for section in context.sections[1:] for line in section.lines)
    assert C.NOTE_ARCHIVED in note
    applied = mem(store, {**COMPOSE, "context.retention": "apply"})  # left out, so no mark and no sentence
    _, note = await note_of(applied, "badger")
    assert C.NOTE_ARCHIVED not in note


async def test_stored_text_that_looks_like_a_mark_adds_no_sentence(store):
    memory = mem(store, {**COMPOSE, "context.retention": "include", "context.statements_superseded": "mark"})
    await memory.setup()
    await message(memory, "u1", "the badger note (archived)", days(20))
    await statement(memory, "u1", "The badger moved (replaced on 2020-01-01)", days(10))
    context, note = await note_of(memory, "badger")
    texts = [line.text for section in context.sections[1:] for line in section.lines]
    assert any(t.endswith(R.MARK) for t in texts) and any(REPLACED_FORM.search(t) for t in texts)
    assert C.NOTE_ARCHIVED not in note and C.NOTE_REPLACED not in note


async def test_the_replaced_sentence_comes_with_a_replaced_fact_on_an_entity_line(store):
    from neo4j_agent_memory import Scope

    memory = mem(store, {"context.guidance": True, "context.guidance_compose": True, "context.entities": True,
                         "context.entities_superseded": "mark"})
    await memory.setup()
    await message(memory, "u1", "Ana the badger keeper", days(30))
    ana = await memory.long_term.add_entity(Scope("u1"), "Ana", "person", description="a badger keeper")
    early = await statement(memory, "u1", "Ana lives in Lisbon", days(20))
    later = await statement(memory, "u1", "Ana lives in Porto", days(10))
    await store.write("MATCH (e:Entity {id: $e}), (s:Statement) WHERE s.id IN $ids CREATE (s)-[:ABOUT]->(e)",
                      {"e": ana.id, "ids": [early, later]})
    context, note = await note_of(memory, "Ana")
    assert C.NOTE_REPLACED not in note
    await supersede(memory, early, later)
    context, note = await note_of(memory, "Ana")
    [line] = context.section("entities").lines
    assert REPLACED_FORM.search(line.text) and C.NOTE_REPLACED in note, (line.text, note)


async def test_an_archived_fact_on_an_entity_line_adds_no_archived_sentence(store):
    """An entity line's facts carry no archived mark (22-time-based-forgetting.md S2), so an archived
    fact shown there is no reason for the sentence."""
    from neo4j_agent_memory import Scope

    memory = mem(store, {"context.guidance": True, "context.guidance_compose": True, "context.entities": True,
                         "context.retention": "include"})
    await memory.setup()
    await message(memory, "u1", "Ana the badger keeper", days(30))
    ana = await memory.long_term.add_entity(Scope("u1"), "Ana", "person", description="a badger keeper")
    fact = await statement(memory, "u1", "Ana lives in Lisbon", days(20))
    await store.write("MATCH (e:Entity {id: $e}), (s:Statement {id: $s}) CREATE (s)-[:ABOUT]->(e)", {"e": ana.id, "s": fact})
    await set_state(store, [fact])
    context, note = await note_of(memory, "Ana")
    [line] = context.section("entities").lines
    assert "Lisbon" in line.text and not line.text.endswith(R.MARK)
    assert C.NOTE_ARCHIVED not in note
