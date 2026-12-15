"""The reading-guidance note: its wording is fixed, it names no evaluation domain, and it keeps the
existing note when nothing new applies, on both backends."""

from __future__ import annotations

import re

import pytest

from graph_seed import CONFIG
from neo4j_agent_memory import context as C
from neo4j_agent_memory import retention as R
from neo4j_agent_memory.model_calls import estimate_tokens
from test_context_sections import ALL_QUERY, every_section, lines, reader
from test_retention import days, message, statement, supersede
from test_retention_read import U, mem, set_state

COMPOSE = {"context.guidance": True, "context.guidance_compose": True, "context.statements": True}
FORBIDDEN = ("benchmark", "beam", "question", "rubric", "answer", "conflict", "contradiction", "update", "score")
REPLACED_FORM = re.compile(r" \(replaced( on \d{4}-\d{2}-\d{2})?\)")


def test_the_sentences_are_general_and_placed_before_the_rules():
    for sentence in (C.NOTE_SKILLS, C.NOTE_REPLACED, C.NOTE_REPLACED_FLAG, C.NOTE_ARCHIVED, C.NOTE_OUTCOMES):
        assert not any(word in sentence.lower() for word in FORBIDDEN), sentence
        assert len(sentence) <= 300
    config = CONFIG.with_values(COMPOSE).context
    both = C.composed_note({"statements", "excerpts"}, config, {C.REPLACED_MARK, C.ARCHIVED_MARK})
    assert both == " ".join([C.NOTE_STATEMENTS, C.NOTE_MESSAGES, C.NOTE_REPLACED, C.NOTE_ARCHIVED, C.REPLACES,
                             C.DISAGREEMENT])
    assert C.composed_note({"statements", "excerpts"}, config) == " ".join(
        [C.NOTE_STATEMENTS, C.NOTE_MESSAGES, C.REPLACES, C.DISAGREEMENT])
    assert C.NOTE_ARCHIVED in C.composed_note({"excerpts"}, config, {C.ARCHIVED_MARK})


@pytest.mark.parametrize("compose", [False, True])
def test_the_first_mark_pays_for_its_sentence_or_is_left_out(compose):
    config = CONFIG.with_values({**COMPOSE, "context.guidance_compose": compose,
                                 "context.retention": "include"}).context
    first, second = "A message", "Another message" + R.MARK
    note = C.composed_note({"excerpts"}, config, {C.ARCHIVED_MARK})
    tokens = estimate_tokens("\n\n".join((note, first, second)))
    for limit in (tokens - 1, tokens):
        budget = C._Budget(limit, config)
        assert budget.admit("excerpts", first) and budget.note == C.GUIDANCE
        assert budget.admit("excerpts", second, archived=True) == (limit == tokens)
        assert budget.note == (note if limit == tokens else C.GUIDANCE)


async def test_only_rendered_guidance_is_charged_while_sections_fill(store, monkeypatch):
    memory, scope = await every_section(store)
    guided = reader(memory, {"context.guidance": True, "context.guidance_compose": True})
    admit = C._Budget.admit
    charges = []

    def measure(self, section, line, share=None, **marks):
        taken = admit(self, section, line, share, **marks)
        if self.guidance:
            charges.append(estimate_tokens(self.note))
            assert self.reserved == 0  # excerpts_share is off
            if taken:
                assert self.note == C.composed_note(self.kinds, self.guidance, self.marks)
            assert estimate_tokens(" " * (self.chars + len(self.note) + 2)) <= self.tokens
        return taken

    monkeypatch.setattr(C._Budget, "admit", measure)
    for limit in (600, 800, 3000):
        charges.clear()
        context = await guided.context(ALL_QUERY, scope, token_budget=limit)
        note = context.section("guidance").text
        assert context.tokens == estimate_tokens(context.text) <= limit
        assert max(charges) == charges[-1] == estimate_tokens(note)
        assert note == C.composed_note({s.name for s in context.sections[1:]}, guided.config.context)
        comparison = await memory.context(ALL_QUERY, scope, token_budget=limit - estimate_tokens(note))
        assert len(lines(context, "statements")) >= len(lines(comparison, "statements")) > 0


@pytest.mark.parametrize("compose", [True, False])
async def test_curated_fact_and_its_guidance_enter_together(store, config, compose):
    from neo4j_agent_memory import Memory, Scope
    from support.curation_scenarios import W, reviewer
    from test_curation_exit import reader as session

    settings = {**COMPOSE, "agents.enabled": True, "curation.enabled": True, "context.guidance_compose": compose}
    memory = Memory(store, config=config.with_values(settings))
    await memory.setup()
    fact = await memory.long_term.add_fact(Scope("u", "trip", agent_id="a"), "Harbor", "opens", "daily", level="agent")
    scope = Scope("u", "visit", agent_id="b", team_id="t")
    await memory.remember(scope, [{"id": "hours", "role": "user", "content": "Harbor hours?"}])
    await memory.flush()
    [proposal] = await memory.review.pending(W, kind="promotion")
    await reviewer(memory, team="t").review.decide(proposal.id, "promote", level="team")

    full = await memory.context("Harbor", scope)
    [line] = full.section("statements").lines
    assert line.sources == (fact.id,) and line.text.endswith(" (curated, promoted from agent a)")
    excerpt = full.section("excerpts").text
    assert full.sources == (fact.id, "hours")
    note = C.composed_note({"statements"}, memory.config.context)
    fact_only = note + "\n\n" + line.text
    message_only = C.GUIDANCE + "\n\n" + excerpt
    both = C.composed_note({"statements", "excerpts"}, memory.config.context) + "\n\n" + line.text + "\n\n" + excerpt
    assert full.text == both and full.tokens == estimate_tokens(both)
    inside = session(memory, "t")
    for limit, expected in (
        (184, fact_only), (187, fact_only),
        (full.tokens, both), (full.tokens - 1, fact_only),
        (estimate_tokens(fact_only), fact_only), (estimate_tokens(fact_only) - 1, message_only),
        (estimate_tokens(message_only), message_only), (estimate_tokens(message_only) - 1, ""),
    ):
        direct = await memory.context("Harbor", scope, token_budget=limit)
        bound = await inside.context("Harbor", token_budget=limit)
        for result in (direct, bound):
            assert result.tokens == estimate_tokens(result.text) <= limit
            assert result.text == expected, limit
            assert (C.NOTE_STATEMENTS in result.text) == (fact.id in result.sources)
            assert bool(result.section("guidance")) == bool(expected)
        assert direct.sections == bound.sections

    outside = Scope("u", "visit", agent_id="b")
    for result in (await memory.context("Harbor", outside, token_budget=187),
                   await session(memory).context("Harbor", token_budget=187)):
        assert result.text == message_only and result.sources == ("hours",)
        assert result.tokens == estimate_tokens(result.text) <= 187
    plain = await reader(memory, {"context.guidance": False}).context("Harbor", scope)
    assert plain.sections == full.sections[1:] and plain.tokens == estimate_tokens(plain.text)
    short = reader(memory, {"context.statements_share": 0.05})
    limited = await short.context("Harbor", scope, token_budget=full.tokens)
    assert limited.text == message_only and limited.tokens == estimate_tokens(limited.text) <= full.tokens
    await set_state(store, [fact.id])
    archived = await reader(memory, {"context.retention": "include"}).context("Harbor", scope)
    assert C.NOTE_ARCHIVED in archived.text
    assert [leg.hits for leg in archived.legs if leg.kind == "statement" and leg.leg == "retention"] == [1]


async def test_each_curated_section_charges_one_quoted_mark_per_agent(store, monkeypatch):
    memory, scope = await every_section(store)
    guided = reader(memory, {**COMPOSE, "agents.enabled": True, "curation.enabled": True})
    # Model duplicate marks on both sides of a contradiction, and distinct conflicts in source order.
    await store.write("MATCH (n:Statement|Entity|Community|Observation|Reflection) "
                      "SET n.curated=true, n.promotedFrom=$agent, n.conflictId=n.id", {"agent": "a\nb"})
    await store.write("MATCH (n:Observation|Reflection) SET n.space='org:'", {})
    expected = {"instructions", "statements", "contradictions", "entities", "communities", "outline"}
    charged = set()
    admit = C._Budget.admit
    suffix = " (curated, promoted from agent a b)"

    def check(self, section, line, share=None, **marks):
        if section in expected:
            assert line.endswith(suffix) and line.count(suffix) == 1
            charged.add(section)
        return admit(self, section, line, share, **marks)

    monkeypatch.setattr(C._Budget, "admit", check)
    result = await guided.context(ALL_QUERY, scope, token_budget=5000)
    assert result.tokens == estimate_tokens(result.text) <= 5000
    assert charged == expected
    for name in expected:
        for line in result.section(name).lines:
            assert line.text.endswith(suffix) and line.conflict_id == line.sources[0]


async def test_skills_sentence_costs_only_what_fits(store, config):
    from test_w1_context import published_skills
    from support.skill_scenarios import A

    memory, _ = await published_skills(store, config.with_values({
        "context.guidance": True, "context.guidance_compose": True,
        "context.skills_share": 1, "context.skills_max": 1,
    }))
    full = await memory.context("booking", A)
    assert C.NOTE_SKILLS in full.section("guidance").text
    fits = await memory.context("booking", A, token_budget=full.tokens)
    assert fits.text == full.text and fits.tokens == estimate_tokens(fits.text)
    short = await memory.context("booking", A, token_budget=full.tokens - 1)
    assert not short.sections and short.tokens == 0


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
