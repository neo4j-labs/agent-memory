"""The assembled context sections: the always-on Instructions block, the Statements section and the
Entities section with the entity-anchored leg, on both backends."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping, Sequence

import pytest

from conftest import DIM
from neo4j_agent_memory import EmbeddingConfig, Memory, MemoryConfig, Scope
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.write import runner
from write_fakes import ScriptedLLM, ent, item, rel, targets

T0 = datetime(2023, 5, 10, 9, 0, tzinfo=timezone.utc)
CLOCK = datetime(2030, 1, 1, tzinfo=timezone.utc)
BASE = MemoryConfig(embedding=EmbeddingConfig(model="test-embedder", dimensions=DIM))
STAGES = {"distill.enabled": True, "extract.enabled": True}
ALICE, BOB, SHARED = Scope("alice"), Scope("bob"), Scope("")
ON = {"context.instructions": True, "context.statements": True, "context.entities": True, "context.entity_leg": True}

# The values that only shape a section, set away from their defaults: with every switch off
# they must change nothing.
SHAPING = {
    "context.instructions_kinds": ("preference",), "context.instructions_max": 1, "context.instructions_share": 0.5,
    "context.statements_depth": 3, "context.statements_max": 1, "context.statements_share": 0.9,
    "context.statements_replace_excerpts": True, "context.entities_max": 1, "context.entities_from_hits": 1,
    "context.entity_relations": 1, "context.entity_facts": 1, "context.entities_share": 0.9,
    "context.entity_leg_weight": 3.0,
}


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(runner, "RETRY_BACKOFF_SECONDS", 0.0)


KEYWORDS = ("lisbon", "budget", "english", "window", "ana", "gluten", "french", "american")


class Embedder:
    """A bag of keywords: texts that share one are close."""

    def __init__(self) -> None:
        self.calls = 0

    def embed_query(self, text: str) -> list[float]:
        self.calls += 1
        lower = text.lower()
        return [0.05 + (1.0 if word in lower else 0.0) for word in KEYWORDS]


# What the scripted distiller says about each user turn, by a phrase in it.
DISTILLED = {
    "British English": [item("instruction", 0, "The user wants answers in British English.", category="language")],
    "sister Ana lives in Lisbon and": [
        item("fact", 0, "The user's sister Ana lives in Lisbon.", subject="Ana", predicate="lives in", object="Lisbon"),
        item("fact", 0, "Ana does not eat gluten.", subject="Ana", predicate="eats", object="gluten", denial=True),
    ],
    "window seats": [item("preference", 0, "The user prefers window seats when flying.", category="travel")],
    "budget for the Lisbon trip": [
        item("fact", 0, "The user's budget for the Lisbon trip is 6200 euros.", subject="the user",
             predicate="has a budget of", object="6200 euros", event_date="2023-06"),
    ],
    "American English": [item("instruction", 0, "The user wants answers in American English.", category="language")],
    "in French": [item("instruction", 0, "The user wants answers in French.", category="language"),
                  item("fact", 0, "Bob's sister Ana lives in Lisbon.", subject="Ana", predicate="lives in",
                       object="Lisbon")],
}


def distill(text: str) -> str:
    items = []
    for number, _, body in targets(text):
        for phrase, found in DISTILLED.items():
            if phrase in body:
                items += [{**x, "message": number} for x in found]
    return json.dumps({"items": items})


def extract(text: str) -> str:
    entities, relations = [], []
    if "Ana" in text:
        entities.append(ent("Ana", description="The user's sister."))
    if "Lisbon" in text:
        entities.append(ent("Lisbon", "location"))
    if "Ana" in text and "Lisbon" in text:
        relations.append(rel("Ana", "Lisbon", "LIVES_IN"))
    return json.dumps({"entities": entities, "relations": relations})


CONVERSATIONS = {
    ("alice", "c1", 0): [("user", "Please always answer me in British English from now on."), ("assistant", "Of course."),
                         ("user", "My sister Ana lives in Lisbon and she is coming with us."), ("assistant", "Lovely.")],
    ("alice", "c2", 5): [("user", "I prefer window seats when I fly."), ("assistant", "Noted."),
                         ("user", "Our budget for the Lisbon trip is now 6200 euros."), ("assistant", "Understood.")],
    ("alice", "c3", 9): [("user", "Actually, answer me in American English from now on."), ("assistant", "Sure.")],
    ("bob", "d1", 2): [("user", "My sister Ana lives in Lisbon too, and answer me in French."), ("assistant", "D'accord.")],
}


def mid(conversation: str, i: int) -> str:
    return f"{conversation}-{i}"


async def build(store, *, stages: bool = True) -> Memory:
    """Every conversation remembered and, with `stages`, distilled and extracted."""
    llm = ScriptedLLM(distill, by_format={"Extracted": extract})
    config = BASE.with_values(STAGES if stages else {})
    memory = Memory(store, Embedder(), config, llm=llm, clock=lambda: CLOCK)
    await memory.setup()
    for (user, conversation, day), turns in CONVERSATIONS.items():
        rows = [{"id": mid(conversation, i), "role": role, "content": content,
                 "created_at": T0 + timedelta(days=day, minutes=i)} for i, (role, content) in enumerate(turns)]
        await memory.remember(Scope(user, conversation_id=conversation), rows)
    if stages:
        result = await memory.flush()
        assert result.complete, result
    return memory


def reader(memory: Memory, values: Mapping[str, Any], store: Any = None) -> Memory:
    """A read-only Memory over the same store with these context values, and no LLM."""
    return Memory(store or memory.store, memory.embedder, memory.config.with_values(
        {"context.assemble": True, **values}), read_only=True, clock=lambda: CLOCK)


class Recording:
    """A GraphStore that records the statements read through it."""

    def __init__(self, store: Any) -> None:
        self.store = store
        self.reads: list[str] = []

    async def read(self, cypher, params):
        self.reads.append(cypher)
        return await self.store.read(cypher, params)

    async def write(self, cypher, params):
        await self.store.write(cypher, params)

    async def write_batch(self, ops):
        await self.store.write_batch(ops)

    async def close(self):
        pass


def shown(context) -> tuple:
    return context.text, tuple((s.name, s.lines) for s in context.sections), context.tokens


def lines(context, name: str) -> list[str]:
    section = context.section(name)
    return [line.text for line in section.lines] if section else []


async def statement_id(memory: Memory, text: str) -> str:
    rows = await memory.store.read("MATCH (s:Statement {text: $text}) RETURN s.id AS id", {"text": text})
    assert len(rows) == 1, (text, rows)
    return rows[0]["id"]


async def entity_id(memory: Memory, user: str, name: str) -> str:
    rows = await memory.store.read("MATCH (e:Entity {name: $name, userId: $user}) RETURN e.id AS id", {"name": name, "user": user})
    assert len(rows) == 1, (user, name, rows)
    return rows[0]["id"]


NEW_QUERIES = {name: getattr(Q, name) for name in (
    "CONTEXT_STATEMENT_VECTOR_SEARCH_USER", "CONTEXT_STATEMENT_VECTOR_SEARCH_SHARED", "CONTEXT_STATEMENT_FULLTEXT_SEARCH",
    "STANDING_STATEMENTS_USER", "STANDING_STATEMENTS_SHARED", "STATEMENT_SOURCE_MESSAGES", "MESSAGE_ENTITIES",
    "STATEMENT_ENTITIES", "CONTEXT_ENTITIES", "CONTEXT_ENTITY_RELATIONS", "CONTEXT_ENTITY_STATEMENTS_USER",
    "CONTEXT_ENTITY_STATEMENTS_SHARED", "ANCHORED_MESSAGES_USER", "ANCHORED_MESSAGES_SHARED", "ANCHORED_STATEMENTS_USER",
    "ANCHORED_STATEMENTS_SHARED", "ENTITY_FULLTEXT_SEARCH")}


# --- Off means unchanged -------------------------------------------------------------------


@pytest.mark.parametrize("base", [{}, {"context.fusion": "rrf", "context.token_budget": 400, "context.timeline": True,
                                       "context.session_labels": True, "context.guidance": True}])
async def test_with_every_switch_off_the_context_and_its_reads_are_unchanged(store, base):
    memory = await build(store)
    for query, scope in (("Where does Ana live?", ALICE), ("budget", Scope("alice", conversation_id="c2")), ("x", BOB)):
        plain = Recording(store)
        before = await reader(memory, base, plain).context(query, scope)
        shaped = Recording(store)
        after = await reader(memory, {**base, **SHAPING}, shaped).context(query, scope)
        assert shown(after) == shown(before) and after.legs == before.legs
        assert shaped.reads == plain.reads
        assert not set(plain.reads) & set(NEW_QUERIES.values())  # nothing of the new sections is read


async def test_with_nothing_distilled_or_extracted_the_sections_render_nothing(store):
    memory = await build(store, stages=False)
    assert await store.read("MATCH (n) WHERE n:Statement OR n:Entity RETURN count(n) AS n", {}) == [{"n": 0}]
    llm = ScriptedLLM(distill)
    for query in ("Where does Ana live?", "budget"):
        off = await reader(memory, {}).context(query, ALICE)
        embedder = Embedder()
        on = await Memory(store, embedder, memory.config.with_values({"context.assemble": True, **ON}), llm=llm,
                          read_only=True).context(query, ALICE)
        assert shown(on) == shown(off)
        assert embedder.calls == 1 and llm.calls == []  # the query's embedding, and no model call
        statuses = {(leg.kind, leg.leg): leg.status for leg in on.legs}
        assert statuses[("message", "entity")] == "skipped" and statuses[("statement", "entity")] == "skipped"


# --- The always-on Instructions block ---------------------------------------------------------


async def test_the_block_holds_the_users_standing_instructions_and_preferences_whatever_the_query(store):
    memory = await build(store)
    british = await statement_id(memory, "The user wants answers in British English.")
    for query in ("zebra crossing", "Where does Ana live?", "?"):
        context = await reader(memory, {"context.instructions": True}).context(query, ALICE)
        assert context.sections[0].name == "instructions"
        assert lines(context, "instructions") == [
            "[2023-05-10] instruction (language): The user wants answers in British English.",
            "[2023-05-15] preference (travel): The user prefers window seats when flying.",
            "[2023-05-19] instruction (language): The user wants answers in American English.",
        ]  # oldest first; Bob's instruction is not there
        first = context.section("instructions").lines[0]
        assert first.sources == (british, mid("c1", 0)) and first.kind == "statement" and first.whole
    # A conversation's scope still reads the user's statements from every conversation.
    scoped = await reader(memory, {"context.instructions": True}).context("zebra", Scope("alice", conversation_id="c2"))
    assert len(lines(scoped, "instructions")) == 3
    bob = await reader(memory, {"context.instructions": True}).context("zebra", BOB)
    assert lines(bob, "instructions") == ["[2023-05-12] instruction (language): The user wants answers in French."]


async def test_a_short_block_keeps_the_first_kind_and_then_the_newest(store):
    memory = await build(store)
    one = await reader(memory, {"context.instructions": True, "context.instructions_max": 1}).context("x", ALICE)
    # Instructions come before preferences, and of the two instructions the later change is kept.
    assert lines(one, "instructions") == ["[2023-05-19] instruction (language): The user wants answers in American English."]
    two = await reader(memory, {"context.instructions": True, "context.instructions_max": 2}).context("x", ALICE)
    assert [line.split("] ")[1].split(":")[0] for line in lines(two, "instructions")] == [
        "instruction (language)", "instruction (language)"]
    preferences = await reader(memory, {"context.instructions": True, "context.instructions_max": 1,
                                        "context.instructions_kinds": ["preference", "instruction"]}).context("x", ALICE)
    assert lines(preferences, "instructions") == ["[2023-05-15] preference (travel): The user prefers window seats when flying."]
    # The share of a budget: room for one line only.
    budget = 60
    shared = await reader(memory, {"context.instructions": True, "context.instructions_share": 0.5}).context(
        "x", ALICE, token_budget=budget)
    assert len(lines(shared, "instructions")) == 1 and shared.tokens <= budget


async def test_a_restated_preference_is_one_line_and_shared_statements_stay_apart(store):
    memory = await build(store)
    writer = Memory(store, Embedder(), BASE, clock=lambda: CLOCK)
    for _ in range(2):
        await writer.long_term.add_preference(Scope("alice", conversation_id="c1"), "food", "Spicy food, please.")
    await writer.long_term.add_preference(SHARED, "food", "A shared preference for tea.")
    block = lines(await reader(memory, {"context.instructions": True}).context("x", ALICE), "instructions")
    assert [line for line in block if "Spicy" in line] == ["[2030-01-01] preference (food): Spicy food, please."]
    assert not [line for line in block if "tea" in line]
    shared = lines(await reader(memory, {"context.instructions": True}).context("x", SHARED), "instructions")
    assert shared == ["[2030-01-01] preference (food): A shared preference for tea."]


# --- The Statements section ---------------------------------------------------------------------


async def test_the_statements_section_shows_matching_statements_dated_and_linked_to_their_messages(store):
    memory = await build(store)
    context = await reader(memory, {"context.statements": True}).context("What is the budget for the Lisbon trip?", ALICE)
    assert [s.name for s in context.sections] == ["statements", "excerpts"]
    shown_lines = context.section("statements").lines
    texts = [line.text for line in shown_lines]
    budget = "[2023-05-15] fact: The user's budget for the Lisbon trip is 6200 euros. (event date 2023-06)"
    assert budget in texts and "[2023-05-10] fact: The user's sister Ana lives in Lisbon." in texts
    assert not [t for t in texts if "Bob" in t]
    said = [t[1:11] for t in texts]
    assert said == sorted(said)  # oldest first
    line = shown_lines[texts.index(budget)]
    assert line.sources == (await statement_id(memory, "The user's budget for the Lisbon trip is 6200 euros."),
                            mid("c2", 2))
    assert {(leg.kind, leg.leg, leg.status) for leg in context.legs} >= {("statement", "vector", "ran"),
                                                                         ("statement", "fulltext", "ran")}
    # The source message is still an excerpt, unless the section replaces it.
    assert mid("c2", 2) in context.section("excerpts").sources
    replaced = await reader(memory, {"context.statements": True, "context.statements_replace_excerpts": True}).context(
        "What is the budget for the Lisbon trip?", ALICE)
    assert mid("c2", 2) not in replaced.section("excerpts").sources
    # A denied statement is shown as said.
    gluten = await reader(memory, {"context.statements": True}).context("Can Ana eat gluten?", ALICE)
    assert "[2023-05-10] fact: Ana does not eat gluten." in lines(gluten, "statements")


async def test_statements_use_the_excerpts_fusion_and_cap(store):
    memory = await build(store)
    query = "Lisbon budget English"
    for fusion in ("interleave", "rrf"):
        capped = await reader(memory, {"context.statements": True, "context.fusion": fusion,
                                       "context.statements_max": 2}).context(query, ALICE)
        assert len(lines(capped, "statements")) == 2
    vector_only = await reader(memory, {"context.statements": True, "context.fulltext_weight": 0}).context(query, ALICE)
    fulltext = next(leg for leg in vector_only.legs if (leg.kind, leg.leg) == ("statement", "fulltext"))
    assert fulltext.status == "off"


async def test_the_block_and_the_statements_section_do_not_repeat_a_statement(store):
    memory = await build(store)
    context = await reader(memory, {"context.instructions": True, "context.statements": True}).context(
        "answers in British English", ALICE)
    assert [s.name for s in context.sections][:2] == ["instructions", "statements"]
    block, section = context.section("instructions").sources, context.section("statements").sources
    assert not set(block) & set(section)
    assert not [t for t in lines(context, "statements") if "British English" in t]


async def test_the_statements_share_caps_the_section_and_the_excerpts_take_the_rest(store):
    memory = await build(store)
    query = "Lisbon budget sister Ana window"
    free = await reader(memory, {"context.statements": True}).context(query, ALICE)
    assert len(lines(free, "statements")) >= 3
    budget = 200
    tight = await reader(memory, {"context.statements": True, "context.statements_share": 0.15}).context(
        query, ALICE, token_budget=budget)
    assert len(lines(tight, "statements")) == 1  # 30 tokens hold one statement line
    assert tight.section("excerpts").lines and tight.tokens <= budget


# --- The Entities section and the entity-anchored leg -------------------------------------------


async def test_the_entities_section_shows_the_entity_the_query_names_with_relations_and_facts(store):
    memory = await build(store)
    context = await reader(memory, {"context.entities": True}).context("Where does Ana live?", ALICE)
    assert [s.name for s in context.sections] == ["entities", "excerpts"]
    ana, lisbon = await entity_id(memory, "alice", "Ana"), await entity_id(memory, "alice", "Lisbon")
    first, *rest = context.section("entities").lines
    assert first.kind == "entity" and first.sources[0] == ana
    assert first.text.startswith("Ana (person): The user's sister. Relations: Ana LIVES_IN Lisbon. Facts: [2023-05-10] ")
    assert "The user's sister Ana lives in Lisbon." in first.text and "Ana does not eat gluten." in first.text
    facts = {await statement_id(memory, "The user's sister Ana lives in Lisbon."), await statement_id(memory, "Ana does not eat gluten.")}
    assert set(first.sources[1:]) == facts
    assert [line.sources[0] for line in rest] == [lisbon]  # mentioned by the top hits
    bob_ana = await entity_id(memory, "bob", "Ana")
    assert bob_ana not in context.sources and not [t for t in lines(context, "entities") if "Bob" in t]
    assert ("entity", "fulltext", "ran") in {(leg.kind, leg.leg, leg.status) for leg in context.legs}
    # The user's own entity is never shown, and a fact the Statements section shows is not repeated.
    both = await reader(memory, {"context.entities": True, "context.statements": True}).context("Where does Ana live?", ALICE)
    shown_statements = set(both.section("statements").sources)
    assert not shown_statements & set(both.section("entities").sources[1:])


async def test_entities_are_read_through_a_merge_to_the_surviving_entity(store):
    memory = await build(store)
    scope = Scope("alice", conversation_id="c1")
    writer = Memory(store, Embedder(), BASE, clock=lambda: CLOCK)
    survivor = await writer.long_term.add_entity(scope, "Ana Silva", "person", description="The user's sister, a teacher.")
    ana = await entity_id(memory, "alice", "Ana")
    await writer.long_term.merge_duplicate_entities(scope, ana, survivor.id)
    context = await reader(memory, {"context.entities": True}).context("Where does Ana live?", ALICE)
    first = context.section("entities").lines[0]
    assert first.sources[0] == survivor.id and ana not in context.sources
    assert first.text.startswith("Ana Silva (person, also called Ana): The user's sister, a teacher. Relations: Ana Silva LIVES_IN Lisbon.")
    assert "Ana does not eat gluten." in first.text  # its ABOUT link is on the tombstone


async def test_the_entity_leg_brings_in_what_the_named_entity_is_linked_to(store):
    memory = await build(store)
    # No embedder and no fulltext leg for messages or statements: only the entity leg can find anything.
    bare = Memory(store, None, memory.config.with_values({"context.assemble": True, "context.fulltext_weight": 0,
                                                          "context.statements": True}), read_only=True)
    assert (await bare.context("Tell me about Ana", ALICE)).sources == ()
    leg = Memory(store, None, bare.config.with_values({"context.entity_leg": True}), read_only=True)
    context = await leg.context("Tell me about Ana", ALICE)
    assert set(context.section("excerpts").sources) == {mid("c1", 2)}  # the message that names Ana; not Bob's
    assert {line.split("] ")[1] for line in lines(context, "statements")} == {
        "fact: The user's sister Ana lives in Lisbon.", "fact: Ana does not eat gluten."}
    reports = {(r.kind, r.leg): (r.status, r.hits) for r in context.legs}
    assert reports[("message", "entity")] == ("ran", 1) and reports[("statement", "entity")] == ("ran", 2)
    # Within one conversation's scope, only that conversation's messages.
    other = await leg.context("Tell me about Ana", Scope("alice", conversation_id="c2"))
    assert other.section("excerpts") is None
    # Under RRF the leg is weighted; at weight 0 it adds hits but no score.
    rrf = Memory(store, None, leg.config.with_values({"context.fusion": "rrf"}), read_only=True)
    assert set((await rrf.context("Tell me about Ana", ALICE)).section("excerpts").sources) == {mid("c1", 2)}


async def test_a_shared_scope_sees_no_users_statements_or_entities(store):
    memory = await build(store)
    context = await reader(memory, ON).context("Where does Ana live? budget English", SHARED)
    assert [s.name for s in context.sections if s.name != "excerpts"] == []
    for user, other in ((ALICE, "bob"), (BOB, "alice")):
        seen = await reader(memory, ON).context("Where does Ana live? budget English", user)
        theirs = {r["id"] for r in await store.read(
            "MATCH (n) WHERE (n:Statement OR n:Entity OR n:Message) AND n.userId = $u RETURN n.id AS id", {"u": other})}
        assert not set(seen.sources) & theirs


PRIORITY_SECTIONS = ("instructions", "traces", "statements", "timeline", "contradictions",
                     "entities", "paths", "communities", "outline")
ALL_SECTIONS = {**{f"context.{name}": True for name in PRIORITY_SECTIONS},
                "context.communities_route": "always", "context.outline_when": "always",
                "context.traces_dedupe": False}
ALL_QUERY = "Dmitri met Eva and Femi again"


async def every_section(store):
    """At least two candidates in each section from Instructions through Outline."""
    from test_write_read_integration import U, everything

    memory, _, ids = await everything(store)
    for name in ("Eva", "Femi"):
        await memory.long_term.add_relationship(U, ids["Dmitri"], ids[name], "KNOWS")
        await memory.long_term.add_preference(U, "travel", f"Ask {name} about travel.")
    facts = await store.read(
        "MATCH (s:Statement:Fact {userId: 'u1'}) RETURN s.id AS id ORDER BY s.saidAt, id LIMIT 3", {})
    await store.write(Q.CONTRADICTS_WRITE, {"userId": "u1", "decisions": [
        {"earlierId": facts[0]["id"], "laterId": other["id"], "props": {
            "id": f"rc-{i}", "stage": "reconcile", "method": "judge", "prompt": "reconcile-v1",
            "probability": 0.9}} for i, other in enumerate(facts[1:])]})
    return reader(memory, ALL_SECTIONS), U


async def test_each_section_stops_at_the_first_line_over_its_share(store, monkeypatch):
    from neo4j_agent_memory.context import _Budget

    memory, scope = await every_section(store)
    full = await memory.context(ALL_QUERY, scope)
    for name in PRIORITY_SECTIONS:
        assert len(lines(full, name)) >= 2, name

    # Give each section one token. Even trying a second candidate after the cut is a bug.
    tried = []
    admit = _Budget.admit

    def record(self, section, line, share=None, **marks):
        if section in PRIORITY_SECTIONS:
            tried.append(section)
        return admit(self, section, line, share, **marks)

    monkeypatch.setattr(_Budget, "admit", record)
    tight = reader(memory, {f"context.{name}_share": 0.001 for name in PRIORITY_SECTIONS})
    context = await tight.context(ALL_QUERY, scope, token_budget=1000)
    assert tried == list(PRIORITY_SECTIONS)
    assert all(context.section(name) is None for name in PRIORITY_SECTIONS)
    assert context.tokens <= 1000


async def test_skills_share_recall_lines_budget_and_omission_marks(store):
    from neo4j_agent_memory.model_calls import estimate_tokens
    from test_learn import ALL
    from test_recall_procedures import learned

    kinds = ("procedure", "anti_pattern", "success_criteria", "rule", "precedent")
    memory = await learned(store, ALL.with_values({"procedures.slots": kinds, "procedures.char_budget": 157}),
                           failed=True)
    scope, query = Scope("u1"), "Change booking find_booking"
    await memory.long_term.add_preference(scope, "travel", "Prefer trains.")
    rec = await memory.recall_procedures(query, scope, k=5)
    expected = rec.section("procedures").lines
    assert tuple(line.kind for line in expected) == kinds
    assert not expected[0].whole and expected[0].text.endswith(' [step 2 and "Done when" left out]')

    enabled = reader(memory, {"context.skills": True, "context.skills_max": 5})
    full = await reader(enabled, {"context.instructions": True, "context.traces": True}).context(query, scope)
    assert [s.name for s in full.sections][:3] == ["instructions", "skills", "traces"]
    assert full.section("skills").lines == expected
    assert (await reader(enabled, {"context.skills_max": 1}).context(query, scope)).section("skills").lines == expected[:1]
    first = estimate_tokens(expected[0].text)
    half = reader(enabled, {"context.skills_share": 0.5})
    for limit, count in ((2 * first - 1, 0), (2 * first, 1)):
        result = await half.context(query, scope, token_budget=limit)
        assert result.tokens == estimate_tokens(result.text) <= limit
        assert lines(result, "skills") == [line.text for line in expected[:count]]
    # The application hint cannot switch on library reads.
    recording = Recording(store)
    off = await reader(memory, {"procedures.recall": True}, recording).context(query, scope)
    assert not off.section("skills") and {leg.kind for leg in off.legs} == {"message"}
    assert not any("Skill" in q or ":Rule" in q or ":Decision" in q for q in recording.reads)
