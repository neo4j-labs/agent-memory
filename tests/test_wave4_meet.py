"""Where the fourth wave's tracks meet on the merged branch (2026-11-27): the decisions track
(forget made complete, the property classes, rules from trusted text, the composed note), the
graph rows (salience, structural vectors and edges, paths, the connecting-paths section) and the
hardening track (record_decision and get_precedents, the read-side values, relative verdicts).
Both backends where a store is involved. No model beyond the fakes."""

from __future__ import annotations

import re

import pytest

from graph_seed import CONFIG
from neo4j_agent_memory import ConfigError, Memory, MemoryConfig, Scope
from neo4j_agent_memory import context as CX
from neo4j_agent_memory import queries as Q
from test_four_tracks_meet import LINE_FORMS, U, _said, everything
from test_graph_rows_forget import ON as GRAPH_ON
from test_graph_rows_forget import derived, seeded
from test_learn import Embedder as TextEmbedder
from test_path_embeddings import Embedder

C1 = Scope("u1", conversation_id="c-u1")
C2 = Scope("u1", conversation_id="c-u1-later")

# --- forget over what the graph rows and the hardening track write, switches off and on ----------

# Every value of the graph rows and of the hardening track that writes or reads what forget must take,
# on; forget must send the same fixed list as with every value off (ADR 0100).
EVERY_ON = GRAPH_ON.with_values({
    "context.assemble": True, "context.entities": True, "context.paths": True,
    "context.anchor_names": True, "context.instructions": True, "context.instructions_complete": True,
    "context.entities_superseded": "mark", "learn.enabled": True, "learn.linear_history": True,
    "learn.grounding": True, "learn.later_runs": "leader", "learn.decisions": True,
})


async def decisions(store, user: str) -> dict[str, dict]:
    rows = await store.read(
        "MATCH (d:Statement:Decision) WHERE d.userId = $u "
        "OPTIONAL MATCH (d)-[r]->(x) "
        "RETURN d.id AS id, d.conversationId AS conversationId, collect([type(r), x.id]) AS links ORDER BY id",
        {"u": user})
    return {row["id"]: {"conversationId": row["conversationId"],
                        "links": sorted(tuple(link) for link in row["links"] if link[0] is not None)} for row in rows}


@pytest.mark.parametrize("which", ["every value off", "every value on"])
async def test_forget_takes_the_graph_rows_and_the_recorded_decisions_whatever_the_switches(store, which):
    memory, ids = await seeded(store)  # the graph rows' results for u1 and u2, written with their values on
    later = (await memory.remember(C2, [{"role": "user", "content": "We settled the Lisbon plan"}]))[0].id
    # Decisions a caller recorded (ADR 0098): one in the forgotten conversation, one of the user's
    # with it as its precedent and based on a message of each conversation, and one of u2's.
    in_c1 = await memory.reasoning.record_decision(C1, chosen="the Lisbon office", based_on=[ids["t1"]],
                                                   entities=[ids["Ana"]])
    kept = await memory.reasoning.record_decision(U, chosen="keep the Lisbon plan", based_on=[ids["t1"], later],
                                                  entities=[ids["Ana"]], precedent=in_c1.id)
    other = await memory.reasoning.record_decision(Scope("u2"), chosen="the Porto office")
    before_u2 = (await derived(store, "u2"), await decisions(store, "u2"))
    assert in_c1.conversation_id == "c-u1" and kept.conversation_id is None

    config = CONFIG if which == "every value off" else EVERY_ON
    forgetting = Memory(store, Embedder(), config=config)
    assert Q.forget_statements(C1)[-len(Q.ANALYSIS_FORGET):] == Q.ANALYSIS_FORGET
    await forgetting.forget(C1)
    assert await derived(store, "u1") == dict.fromkeys(before_u2[0], 0)  # salience, vectors, edges, paths, records
    left = await decisions(store, "u1")
    assert set(left) == {kept.id}  # the conversation's decision went with it, the user's stays
    # What it rested on in the forgotten conversation, and its precedent there, are gone; the rest stays.
    assert left[kept.id]["links"] == sorted([("ABOUT", ids["Ana"]), ("GROUNDED_IN", later)])
    found = await forgetting.reasoning.get_precedents(U, "the Lisbon plan")
    assert [hit.id for hit in found.hits] == [kept.id] and found.hits[0].item.precedent_ids == ()
    assert (await derived(store, "u2"), await decisions(store, "u2")) == before_u2

    await forgetting.forget(U)
    assert await store.read("MATCH (n) WHERE n.userId = 'u1' RETURN count(n) AS n", {}) == [{"n": 0}]
    assert await store.read("MATCH (p:EntityPath)-[:THROUGH]->(e:Entity) WHERE p.userId = 'u1' OR e.userId = 'u1' "
                            "RETURN count(p) AS n", {}) == [{"n": 0}]
    assert (await derived(store, "u2"), await decisions(store, "u2")) == before_u2
    assert other.id in await decisions(store, "u2")


def test_forget_sends_the_same_statements_off_and_on():
    for scope in (C1, U, Scope("")):
        sent = Q.forget_statements(scope)
        assert len(set(sent)) == len(sent)
        for statement in Q.ANALYSIS_FORGET:
            assert statement in sent, (scope, statement)
    # The two configurations above are both valid, and forget reads neither (one list per scope shape).
    assert CONFIG != EVERY_ON


# --- The composed note over the merged branch's sections, the graph rows' paths and the hardening
# --- track's read-side values included --------------------------------------------------------

PATH_LINE = re.compile(r"^\[path\] .+ to .+: .+\.$")


async def test_the_composed_note_has_a_true_sentence_for_the_paths_and_the_hardened_sections(store):
    memory, _, ids = await everything(store)
    await memory.long_term.add_relationship(U, ids["Dmitri"], ids["Eva"], "KNOWS")
    cfg = memory.config.with_values({
        "context.assemble": True, "context.token_budget": 6000, "context.guidance": True,
        "context.guidance_compose": True, "context.instructions": True, "context.entities": True,
        "context.outline": True, "context.outline_when": "always",
        "context.communities": True, "context.communities_route": "always",
        "context.traces": True, "context.statements": True, "context.contradictions": True,
        "context.paths": True,
        # The hardening track's read side (each off by default).
        "context.anchor_names": True, "context.instructions_complete": True, "context.entities_superseded": "mark",
    })
    reader = Memory(store, TextEmbedder(), cfg, read_only=True)
    context = await reader.context("Dmitri met Eva again", U)
    names = [section.name for section in context.sections]
    assert {"paths", "communities", "statements", "entities", "traces"} <= set(names), names
    note = context.sections[0].lines[0].text
    assert names[0] == "guidance" and note == CX.composed_note(set(names[1:]), cfg.context)
    assert CX.NOTE_PATHS in note
    # The sentences come in the sections' order: the paths' after the entities', before the communities'.
    assert note.index(CX.NOTE_ENTITIES) < note.index(CX.NOTE_PATHS) < note.index(CX.NOTE_COMMUNITIES)
    forms = {**LINE_FORMS, "paths": PATH_LINE}
    for section in context.sections[1:]:
        for line in section.lines:
            assert forms[section.name].match(line.text), (section.name, line.text)
    assert all(_said(line.text) is None for line in context.section("paths").lines)  # "it is undated"
    assert any("Dmitri" in line.text and "Eva" in line.text for line in context.section("paths").lines)
    assert context.tokens <= 6000


def test_the_note_is_reserved_for_the_paths_section():
    """The bound reserved before the sections are filled covers the paths' sentence."""
    cfg = MemoryConfig().with_values({"context.assemble": True, "context.guidance": True,
                                      "context.guidance_compose": True, "context.paths": True}).context
    assert CX.NOTE_PATHS in CX.composed_note(CX._possible_kinds(cfg), cfg)
    assert CX.NOTE_PATHS not in CX.composed_note({"excerpts", "entities"}, cfg)


# --- The arms named for each row's verdict (PLAN.md's Phase 3 status table) are valid ----------

M = "gpt-4.1-mini-2025-04-14"
D = {"context.assemble": True, "distill.enabled": True, "distill.model": M, "context.statements": True}
# Row 12's arm E includes context.anchor_names since the owner's decision of 2026-11-28 (D16); E+ is gone.
E = {"context.assemble": True, "extract.enabled": True, "extract.model": M, "context.entities": True,
     "context.entity_leg": True, "context.anchor_names": True}
E_RRF = {**E, "context.fusion": "rrf"}
G = {**E, "extract.schema": "general"}
F = {**G, "resolve.enabled": True}
B9 = {"learn.enabled": True, "learn.model": M, "procedures.recall": True, "procedures.char_budget": 650}
ROW5 = {"reconcile.enabled": True, "reconcile.model": M, "context.statements_superseded": "mark",
        "context.contradictions": True}
SUMMARIES = {"context.assemble": True, "summarize.enabled": True, "summarize.model": M, "context.outline": True}
COMMUNITIES = {"context.assemble": True, "extract.enabled": True, "extract.model": M, "communities.enabled": True}
STRUCTURE = {"structural.enabled": True, "structural.dimension": 128, "structural.seed": 42,
             "structural.text_features": True, "structural.property_ratio": 0.5,
             "structural.iteration_weights": (0.0, 1.0, 1.0), "structural.normalization_strength": 0.0,
             "structural.neighbours": 5, "structural.similarity_cutoff": 0.5, "structural.max_nodes": 30000,
             "structural.rerun_fraction": 0.1}
PATH_LEG = {"context.path_leg": True, "context.path_leg_weight": 1.0, "context.path_min_anchors": 2,
            "context.path_top": 5}
TIMELINE = {"context.assemble": True, "context.timeline": True}

# (row, base arm, candidate arm); "default" is {}.
PAIRS = [
    ("guidance composed, with disagreement", TIMELINE,
     {**TIMELINE, "context.guidance": True, "context.guidance_compose": True, "context.guidance_disagreement": True}),
    ("guidance composed, without", TIMELINE,
     {**TIMELINE, "context.guidance": True, "context.guidance_compose": True, "context.guidance_disagreement": False}),
    ("3", {}, D),
    ("4", D, {**D, "context.instructions": True, "context.instructions_complete": True}),
    ("5", D, {**D, **ROW5}),
    ("5 G1", {**D, **ROW5}, {**D, **ROW5, "reconcile.candidates": "knn"}),
    ("5 entities read side", {**D, **ROW5, **G, "extract.properties": True},
     {**D, **ROW5, **G, "extract.properties": True, "context.entities_superseded": "mark"}),
    ("6 first part", {}, SUMMARIES),
    ("6 levels", SUMMARIES, {**SUMMARIES, "summarize.levels": ("observation", "conversation", "period", "recurring")}),
    ("6 second part", {**COMMUNITIES, "context.communities": True},
     {**COMMUNITIES, "context.communities": True, "communities.summaries": True, "communities.model": M}),
    ("7", E, {**E, "resolve.enabled": True}),
    ("7 over 13 (base only)", G, F),
    ("8 spreading", E, {**E, "context.spread_leg": True}),
    ("8 PageRank", E, {**E, "context.pagerank_leg": True}),
    ("9", {}, B9),
    ("10a", E_RRF, {**E_RRF, "salience.enabled": True, "salience.method": "degree", "salience.rerun_fraction": 0.1,
                    "context.salience": True, "context.salience_weight": 0.25}),
    ("10b", E, {**E, "context.paths": True, "context.paths_max_anchors": 4, "context.paths_max_hops": 3,
                "context.paths_per_pair": 2, "context.paths_pool": 25, "context.paths_max": 6,
                "context.paths_share": 0.1}),
    ("11a", D, {**D, "distill.model": "gpt-4o-mini-2024-07-18"}),
    ("11b", E, {**E, "extract.model": "gpt-4o-mini-2024-07-18"}),
    ("11c", D, {**D, "distill.window_size": 24}),
    ("11d", E, {**E, "extract.window_size": 24}),
    ("11e", D, {**D, "distill.context_chars": 200}),
    ("11f", E, {**E, "extract.context_chars": 200}),
    ("12", {}, E),
    ("13", E, G),  # relative over row 12's arm since the owner's decision of 2026-11-28 (D11)
    ("14 and 15 local", {**COMMUNITIES, "context.community_leg": True},
     {**COMMUNITIES, "context.community_leg": True, "communities.enabled": True}),
    ("15 global", {**COMMUNITIES, "context.communities": True, "communities.summaries": True, "communities.model": M},
     {**COMMUNITIES, "context.communities": True, "communities.summaries": True, "communities.model": M,
      "context.communities_route": "always"}),
    ("16", {}, {"context.traces": True, "context.traces_max": 2}),
    ("17", B9, {**B9, "learn.decisions": True, "procedures.slots": ("procedure", "rule", "precedent")}),
    ("18", B9, {**B9, "learn.grounding": True, "procedures.evidence": True}),
    ("19 leg", E, {**E, **STRUCTURE, "structural.algorithm": "fastrp", "context.structural_leg": True,
                   "context.structural_leg_weight": 1.0, "context.structural_from_hits": 5}),
    ("19 feature", E_RRF, {**E_RRF, **STRUCTURE, "structural.algorithm": "fastrp", "context.structural_feature": True,
                           "context.structural_feature_weight": 0.25, "context.structural_from_hits": 5}),
    ("20 random walk", E, {**E, "path_embeddings.enabled": True, "path_embeddings.method": "random_walk",
                           "path_embeddings.walks_per_entity": 2, "path_embeddings.walk_length": 4, **PATH_LEG}),
    ("20 shortest", E, {**E, "path_embeddings.enabled": True, "path_embeddings.method": "shortest",
                        "path_embeddings.max_hops": 3, **PATH_LEG}),
    ("24", F, {**F, "extract.properties": True, "resolve.properties": True}),
    ("24 attribution", F, {**F, "extract.properties": True}),
]


@pytest.mark.parametrize("row,base,candidate", PAIRS, ids=[p[0] for p in PAIRS])
def test_every_arm_named_for_a_verdict_is_a_valid_configuration(row, base, candidate):
    for arm in (base, candidate):
        MemoryConfig().with_values(arm)
    # A relative pair's candidate is its base plus the row's values: nothing of the base is dropped.
    assert all(candidate.get(k) == v or k in ("distill.model", "extract.model") for k, v in base.items()), row


def test_rules_are_left_out_of_row_9s_arm():
    """Row 9's arm B and the arms built on it (rows 17, 18, G2) drop learn.rules: since ADR 0103 it
    needs skills-v2, and on STATE-Bench, which marks no text as trusted, it stores no rule."""
    assert "learn.rules" not in B9
    with pytest.raises(ConfigError, match="0103"):
        MemoryConfig().with_values({**B9, "learn.rules": True})
    MemoryConfig().with_values({**B9, "learn.rules": True, "learn.prompt": "skills-v2"})


# --- record_decision (hardening) against reconciliation (row 5) ------------------------------


async def test_a_recorded_decision_is_reconciled_as_the_users_own_and_stays_a_precedent(store):
    """A decision a caller recorded is one of the user's statements: reconciliation may pair it
    with a later distilled decision (only `learn`'s are left out), and get_precedents still
    returns it once superseded (ADR 0098). Recording it again leaves reconciliation's link."""
    from datetime import timedelta

    from conftest import axis
    from test_write_reconcile import CLOCK, T0, Texts, links, llm, tilted
    from test_write_reconcile import ON as RECONCILE_ON
    from test_write_reconcile import say as said
    from write_fakes import item

    table = {"Chose the train.": axis(0), "Chose the bus.": tilted(0, 0.9)}
    early = Memory(store, Texts(table), RECONCILE_ON, clock=lambda: T0 - timedelta(days=1))
    await early.setup()
    user = Scope("u")
    recorded = await early.reasoning.record_decision(user, chosen="the train")
    assert recorded.text == "Chose the train."
    bus = item("decision", 0, "Chose the bus.", chosen="the bus")
    model = llm({"we take the bus instead": [bus]}, {(recorded.text, "Chose the bus."): ("supersedes", 0.9)})
    memory = Memory(store, Texts(table), RECONCILE_ON, llm=model, clock=lambda: CLOCK)
    await said(memory, "u", "c", "we take the bus instead")
    assert (await memory.flush()).complete
    [(earlier, later, kind, props)] = await links(store)
    assert (earlier, later, kind, props["closed"]) == ("Chose the train.", "Chose the bus.", "SUPERSEDED_BY", True)
    found = await memory.reasoning.get_precedents(user, "the train")
    assert recorded.id in [hit.id for hit in found.hits]
    await early.reasoning.record_decision(user, chosen="the train", decision_id=recorded.id)
    assert [link[:3] for link in await links(store)] == [("Chose the train.", "Chose the bus.", "SUPERSEDED_BY")]


def test_arm_e_includes_anchor_names_and_e_plus_is_gone():
    """The owner's decision of 2026-11-28 (D16): context.anchor_names joins row 12's arm E, so every
    arm built on E carries it, and no pair measures E plus anchor names beside E."""
    assert E["context.anchor_names"] is True
    for arm in (E_RRF, G, F):
        assert arm["context.anchor_names"] is True
    assert not any("anchor names" in row for row, _, _ in PAIRS)
