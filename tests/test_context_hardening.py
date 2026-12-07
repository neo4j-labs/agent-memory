"""The read side's known limits fixed behind values that are off by default
(docs/candidates/hardening-2026-11-27.md sections 5.1 to 5.3), on both backends:
`context.entities_superseded`, `context.anchor_names` and `context.instructions_complete`.
Off, each read is as before; on, the limit the reviews found is gone. No model is called."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from conftest import DIM
from neo4j_agent_memory import EmbeddingConfig, Memory, MemoryConfig, Scope
from neo4j_agent_memory import context as C
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.keys import alias_id
from test_context_sections import Recording, build, lines, reader, statement_id, shown

T0 = datetime(2024, 1, 1, 9, 0, tzinfo=timezone.utc)
BASE = MemoryConfig(embedding=EmbeddingConfig(model="test-embedder", dimensions=DIM))
ALICE = Scope("alice")
HARDENING = {"context.entities_superseded": "show", "context.anchor_names": False, "context.instructions_complete": False}


def plain(store: Any) -> Memory:
    return Memory(store, None, BASE, clock=lambda: T0)


def at(memory: Memory, values: dict[str, Any], store: Any = None) -> Memory:
    return Memory(store or memory.store, None, BASE.with_values({"context.assemble": True, **values}), read_only=True,
                  clock=lambda: T0)


# --- 5.1: a property fact reconciliation closed, in the Entities section --------------------


async def test_entities_superseded_show_is_the_section_as_before_and_reads_no_supersession(store):
    memory = await build(store)
    gluten = await statement_id(memory, "Ana does not eat gluten.")
    lisbon = await statement_id(memory, "The user's sister Ana lives in Lisbon.")
    await memory.store.write(Q.SUPERSEDED_BY_WRITE, {"userId": "alice", "decisions": [
        {"earlierId": gluten, "laterId": lisbon, "props": {"closed": True}}]})
    values = {"context.entities": True}
    before, recorded = Recording(store), Recording(store)
    old = await reader(memory, values, before).context("Where does Ana live?", ALICE)
    new = await reader(memory, {**values, "context.entities_superseded": "show"}, recorded).context("Where does Ana live?", ALICE)
    assert shown(new) == shown(old) and recorded.reads == before.reads
    assert Q.STATEMENT_SUPERSESSION not in recorded.reads
    first = lines(old, "entities")[0]
    assert "Ana does not eat gluten." in first and "replaced" not in first  # the limit, as it stands with "show"


async def test_entities_superseded_hide_and_mark(store):
    memory = await build(store)
    gluten = await statement_id(memory, "Ana does not eat gluten.")
    lisbon = await statement_id(memory, "The user's sister Ana lives in Lisbon.")
    await memory.store.write(Q.SUPERSEDED_BY_WRITE, {"userId": "alice", "decisions": [
        {"earlierId": gluten, "laterId": lisbon, "props": {"closed": True}}]})
    hidden = await reader(memory, {"context.entities": True, "context.entities_superseded": "hide"}).context(
        "Where does Ana live?", ALICE)
    first = hidden.section("entities").lines[0]
    assert "Ana does not eat gluten." not in first.text and "lives in Lisbon." in first.text
    assert gluten not in first.sources and lisbon in first.sources
    marked = await reader(memory, {"context.entities": True, "context.entities_superseded": "mark"}).context(
        "Where does Ana live?", ALICE)
    first = marked.section("entities").lines[0]
    assert "Ana does not eat gluten. (replaced on 2023-05-10)" in first.text
    assert "lives in Lisbon. (replaced" not in first.text and gluten in first.sources


def test_entities_superseded_is_checked():
    for bad in ("yes", None, True):
        with pytest.raises(Exception):
            BASE.with_values({"context.entities_superseded": bad})
    for name in ("context.anchor_names", "context.instructions_complete"):
        with pytest.raises(Exception):
            BASE.with_values({name: "yes"})


# --- 5.2: an entity known only by an alias that shares no word with its name ----------------


async def robert(store: Any) -> tuple[Memory, str]:
    memory = plain(store)
    await memory.setup()
    entity = await memory.long_term.add_entity(ALICE, "Robert Hale", "person", description="The user's neighbour.")
    await memory.store.write(Q.RESOLVE_ALIASES_WRITE, {"userId": "alice", "targetId": entity.id,
                                                          "rows": [{"id": alias_id(entity.id, "bob"), "norm": "bob"}]})
    await memory.long_term.add_entity(Scope("bob-user"), "Bobby Tables", "person")
    other = await memory.long_term.add_entity(Scope("carol"), "Robert Stone", "person")
    await memory.store.write(Q.RESOLVE_ALIASES_WRITE, {"userId": "carol", "targetId": other.id,
                                                          "rows": [{"id": alias_id(other.id, "bob"), "norm": "bob"}]})
    await memory.long_term.add_entity(ALICE, "user", "person")
    return memory, entity.id


async def test_an_alias_with_no_word_of_the_name_is_an_anchor_only_with_anchor_names(store):
    memory, rid = await robert(store)
    values = {"context.entities": True, "context.entity_leg": True}
    off = await at(memory, values).context("When is Bob visiting? Ask the user.", ALICE)
    assert rid not in off.sources
    assert ("message", "entity", "skipped") in {(r.kind, r.leg, r.status) for r in off.legs}
    on = await at(memory, {**values, "context.anchor_names": True}).context("When is Bob visiting? Ask the user.", ALICE)
    [line] = on.section("entities").lines
    assert line.sources[0] == rid and line.text.startswith("Robert Hale (person): The user's neighbour.")
    reports = {(r.kind, r.leg): r for r in on.legs}
    assert reports[("entity", "name")].status == "ran" and reports[("entity", "name")].hits == 1
    assert reports[("message", "entity")].status == "ran"


async def test_a_name_merged_away_reaches_its_survivor_and_off_reads_as_before(store):
    memory = plain(store)
    await memory.setup()
    survivor = await memory.long_term.add_entity(ALICE, "Robert Hale", "person")
    bob = await memory.long_term.add_entity(ALICE, "Bob", "person")
    await memory.long_term.merge_duplicate_entities(ALICE, bob.id, survivor.id)
    values = {"context.entities": True}
    first, second = Recording(store), Recording(store)
    off = await at(memory, values, first).context("Did Bob call?", ALICE)
    also_off = await at(memory, {**values, **HARDENING}, second).context("Did Bob call?", ALICE)
    assert shown(off) == shown(also_off) and first.reads == second.reads and off.legs == also_off.legs
    assert survivor.id not in off.sources
    assert Q.ANCHOR_NORM_ENTITIES not in first.reads and Q.ANCHOR_ALIAS_ENTITIES not in first.reads
    on = await at(memory, {**values, "context.anchor_names": True}).context("Did Bob call?", ALICE)
    assert on.section("entities").lines[0].sources[0] == survivor.id and bob.id not in on.sources


def test_query_norms_are_runs_of_up_to_five_words_and_drop_empty_ones():
    norms = C._query_norms("When is Dr. Bob-Smith of the Acme Corp visiting?")
    assert norms[0] == "when" and "dr bob-smith" in norms and "bob-smith" in norms and "acme" in norms
    assert all(len(n.split()) <= 6 for n in norms)
    assert C._query_norms("?!") == []


# --- 5.3: the always-on block past its first rows, and statements with no saidAt ----------


async def standing(store: Any, n_repeats: int = 85) -> Memory:
    memory = plain(store)
    await memory.setup()
    rows = [{"id": "older", "props": {"text": "Always answer in metric units.", "kind": "instruction",
                                      "saidAt": T0, "category": "units"}}]
    rows += [{"id": f"r{i:03d}", "props": {"text": "Keep answers short.", "kind": "instruction",
                                           "saidAt": T0 + timedelta(days=1, minutes=i)}} for i in range(n_repeats)]
    rows.append({"id": "undated", "props": {"text": "The user likes jazz.", "kind": "preference", "category": "music"}})
    await memory.store.write(Q.PREFERENCES_WRITE, {"userId": "alice", "statements": rows})
    return memory


async def test_an_older_distinct_instruction_and_an_undated_preference_reach_the_block_only_when_complete(store):
    memory = await standing(store)
    off = lines(await at(memory, {"context.instructions": True}).context("anything", ALICE), "instructions")
    assert off == ["[2024-01-02] instruction: Keep answers short."]  # the limit: the older one and the undated are dropped
    on = lines(await at(memory, {"context.instructions": True, "context.instructions_complete": True}).context(
        "anything", ALICE), "instructions")
    assert on == ["[2024-01-01] instruction (units): Always answer in metric units.",
                  "[2024-01-02] instruction: Keep answers short.", "preference (music): The user likes jazz."]


async def test_with_few_rows_complete_gives_the_same_block_and_off_reads_as_before(store):
    memory = await standing(store, n_repeats=3)
    await memory.store.write("MATCH (s:Statement {id: 'undated'}) DETACH DELETE s", {})
    first, second, third = Recording(store), Recording(store), Recording(store)
    off = await at(memory, {"context.instructions": True}, first).context("anything", ALICE)
    explicit = await at(memory, {"context.instructions": True, **HARDENING}, second).context("anything", ALICE)
    on = await at(memory, {"context.instructions": True, "context.instructions_complete": True}, third).context("anything", ALICE)
    assert shown(off) == shown(explicit) == shown(on) and first.reads == second.reads
    assert Q.STANDING_KIND_PAGE_USER not in third.reads  # the first read was not full


async def test_the_scan_cap_is_reported(store, monkeypatch):
    monkeypatch.setattr(C, "STANDING_SCAN_ROWS", 10)
    memory = await standing(store)
    context = await at(memory, {"context.instructions": True, "context.instructions_complete": True,
                                "context.instructions_max": 2}).context("anything", ALICE)
    [report] = [r for r in context.legs if r.kind == "instruction"]
    assert report.reason == "read stopped at 10 rows of kind instruction" and report.hits >= 10
    # The older instruction stays out (beyond the cap, now with a report); the next kind is read.
    assert lines(context, "instructions") == ["[2024-01-02] instruction: Keep answers short.",
                                              "preference (music): The user likes jazz."]


async def test_a_lower_kind_is_not_read_once_the_higher_kinds_fill_the_block(store):
    memory = await standing(store)
    recorded = Recording(store)
    context = await at(memory, {"context.instructions": True, "context.instructions_complete": True,
                                "context.instructions_max": 2}, recorded).context("anything", ALICE)
    assert len(lines(context, "instructions")) == 2
    assert Q.STANDING_UNDATED_PAGE_USER not in recorded.reads  # instructions filled it; preferences not read


async def test_another_users_standing_statements_never_reach_the_block(store):
    memory = await standing(store)
    other = await at(memory, {"context.instructions": True, "context.instructions_complete": True}).context(
        "anything", Scope("bob"))
    assert lines(other, "instructions") == []
    shared = await at(memory, {"context.instructions": True, "context.instructions_complete": True}).context(
        "anything", Scope(""))
    assert lines(shared, "instructions") == []
