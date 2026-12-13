"""Retention (ADR 0113), the graph-analytics writers, and the fixes that keep `forget` complete and
guarded, together: the statements `forget` sends, what they reset, and the census of a whole user.
No model is called."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from graph_seed import CONFIG, entity, say
from neo4j_agent_memory import Memory, MemoryConfig, Scope
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.write.betweenness import write_betweenness
from neo4j_agent_memory.write.entity_structure import write_neighbourhoods
from neo4j_agent_memory.write.link_prediction import write_suggestions

LAST = datetime(2026, 1, 1, tzinfo=timezone.utc)
NOW = datetime(2026, 12, 1, tzinfo=timezone.utc)  # after graph_seed's T0, so no message is in the future
GRAPH_ROWS_FORGET = (Q.FORGET_USER_SUGGESTIONS, Q.FORGET_USER_NEIGHBOURHOOD, Q.FORGET_USER_BETWEENNESS)


def days(n: float) -> datetime:
    return LAST - timedelta(days=n)


# --- forget's fixed lists (ADR 0100) with what both tracks add, and the review's guard ---------------


def test_forget_lists_hold_graph_and_retention_deletes_each_guarded():
    conversation, user = Q.forget_statements(Scope("u1", conversation_id="c1")), Q.forget_statements(Scope("u1"))
    for statement in GRAPH_ROWS_FORGET:
        assert statement in conversation and statement in user
    assert Q.FORGET_RETENTION_COVERS in conversation and Q.FORGET_RETENTION_COVERS not in user
    # The review's rule (queries.forget_statements): a statement that resets something of the whole
    # user when a conversation is forgotten checks `conversationFound`.
    for statement in (*GRAPH_ROWS_FORGET, Q.FORGET_RETENTION_COVERS):
        assert "$conversationFound" in statement


async def seed(memory: Memory, user: str) -> dict[str, str]:
    """A user with every graph-analytics result: suggestions, betweenness, neighbourhood vectors,
    and retention states decided by a cover, outside the conversation forgotten."""
    ana, bea = await entity(memory, user, "Ana"), await entity(memory, user, "Bea")
    await say(memory, user, "Ana and Bea", [ana, bea], conversation=f"{user}-c1", message_id=f"{user}-m1")
    kept = await say(memory, user, "a turn its statements hold", [], conversation=f"{user}-c2", message_id=f"{user}-m2")
    stored = await memory.long_term.add_fact(Scope(user, conversation_id=f"{user}-c2"), "Ana", "LIKES", "tea")
    await write_suggestions(memory, user, [{"a": min(ana, bea), "b": max(ana, bea), "score": 0.9, "common": 1}])
    await write_betweenness(memory, user, {ana: 1.0, bea: 0.5})
    await write_neighbourhoods(memory, user, {ana: [1.0, 0.0], bea: [0.0, 1.0]})
    await memory.store.write(
        "MATCH (m:Message {id: $m}) SET m.retention = 'archived', m.retentionReason = 'covered:statements' "
        "WITH 1 AS one MATCH (s:Statement {id: $s}) SET s.retention = 'archived', s.retentionReason = 'covered:superseded'",
        {"m": kept, "s": stored.id})
    return {"ana": ana, "bea": bea, "message": kept, "statement": stored.id}


async def results(store, user: str) -> dict[str, int]:
    out = {}
    for name, cypher in (
        ("suggestions", "MATCH (a:Entity)-[r:SUGGESTED_RELATION]->() WHERE a.userId = $u RETURN count(r) AS n"),
        ("betweenness", "MATCH (e:Entity) WHERE e.userId = $u AND e.betweenness IS NOT NULL RETURN count(e) AS n"),
        ("neighbourhood", "MATCH (e:Entity) WHERE e.userId = $u AND e.neighbourhoodEmbedding IS NOT NULL RETURN count(e) AS n"),
        ("covers", "MATCH (n) WHERE (n:Message OR n:Statement) AND n.userId = $u AND n.retention IS NOT NULL "
                   "RETURN count(n) AS n"),
    ):
        out[name] = int((await store.read(cypher, {"u": user}))[0]["n"])
    return out


async def test_forget_of_a_conversation_that_holds_nothing_keeps_the_graph_and_retention_results(store):
    """The conversation-found guard (FORGET_CONVERSATION_FOUND) over the deletes the graph and
    retention steps added: a
    conversation that never existed, or is another user's, resets nothing of the user."""
    memory = Memory(store, None, CONFIG)
    await memory.setup()
    await seed(memory, "u1")
    await seed(memory, "u2")
    full = {"suggestions": 1, "betweenness": 2, "neighbourhood": 2, "covers": 2}
    assert await results(store, "u1") == full
    await memory.forget(Scope("u1", conversation_id="does-not-exist"))
    await memory.forget(Scope("u1", conversation_id="u2-c1"))  # another user's conversation
    assert await results(store, "u1") == full and await results(store, "u2") == full
    # A conversation the store holds resets them (ADR 0100); the next flush computes them again.
    await memory.forget(Scope("u1", conversation_id="u1-c1"))
    assert await results(store, "u1") == {"suggestions": 0, "betweenness": 0, "neighbourhood": 0, "covers": 0}
    assert await results(store, "u2") == full


async def test_forget_of_a_user_leaves_none_of_the_graph_and_retention_results(store):
    """forget(user)'s census with the retention step's record and states and
    the graph-analytics results written: only the schema and origin records are left."""
    values = {"retention.enabled": True, "retention.by_age": True}
    memory = Memory(store, None, CONFIG.with_values(values), clock=lambda: NOW)
    await memory.setup()
    await seed(memory, "u1")
    await memory.remember(Scope("u1", conversation_id="u1-c3"), [{"role": "user", "content": "old", "created_at": days(400)},
                                                                 {"role": "user", "content": "latest", "created_at": LAST}])
    await memory.store.write(
        "MATCH (c:Conversation {id: 'u1-c3'}) CREATE (c)-[:HAS_OBSERVATION]->(:Observation {id: 'o1', conversationId: "
        "'u1-c3', endTime: $t, content: 'summary', startIndex: 0, endIndex: 1, retention: 'archived', retentionReason: 'age'})",
        {"t": days(400)})
    result = await memory.flush()
    assert result.stage("retention") is not None
    records = await store.read("MATCH (p:PipelineMeta) WHERE p.id STARTS WITH 'analysis:' RETURN p.id AS id ORDER BY id", {})
    assert [row["id"] for row in records] == ["analysis:betweenness:u1", "analysis:entity_structure:u1",
                                              "analysis:link_prediction:u1", "analysis:retention:u1"]
    expected = await store.read("MATCH (m) WHERE m.identifier IS NOT NULL RETURN DISTINCT m.identifier AS id ORDER BY id", {})
    await memory.forget(Scope("u1"))
    assert await store.read("MATCH (t:Tombstone) RETURN t.identifier AS id ORDER BY id", {}) == expected
    left = await store.read("MATCH (n) WHERE NOT n:Tombstone RETURN labels(n) AS labels, n.id AS id ORDER BY id", {})
    assert [(sorted(row["labels"]), row["id"]) for row in left] == [
        (["PipelineMeta"], "forget:u1"), (["PipelineMeta"], "schema"), (["PipelineMeta"], "store")]


# --- retention over the graph track's readers -----------------------------------------------------


SPREAD = CONFIG.with_values({"context.spread_leg": True, "context.expansion_min_entities": 1,
                             "context.expansion_from_hits": 0, "context.spread_suggested": True})


async def test_an_archived_turn_reached_over_a_suggested_relation_stays_out(store):
    """Spreading over the suggested relations finds a turn no other leg finds; archived, it
    leaves the context under "apply" and is marked under "include" (ADR 0112's mark)."""
    memory = Memory(store, None, SPREAD)
    await memory.setup()
    ana, bea = await entity(memory, "u1", "Ana"), await entity(memory, "u1", "Bea")
    about_bea = await say(memory, "u1", "the hotel booking", [bea], message_id="about-bea")
    await say(memory, "u1", "Ana called", [ana], message_id="about-ana")
    await write_suggestions(memory, "u1", [{"a": min(ana, bea), "b": max(ana, bea), "score": 0.9, "common": 2}])
    assert about_bea in (await memory.context("Ana", Scope("u1"))).section("excerpts").sources
    await store.write("MATCH (m:Message {id: $id}) SET m.retention = 'archived', m.retentionReason = 'age'", {"id": about_bea})
    ignoring = await memory.context("Ana", Scope("u1"))
    assert about_bea in ignoring.section("excerpts").sources  # "ignore", the default, reads no state
    applying = await Memory(store, None, SPREAD.with_values({"context.retention": "apply"})).context("Ana", Scope("u1"))
    assert all(about_bea not in section.sources for section in applying.sections)
    assert "about-ana" in applying.section("excerpts").sources
    assert [r.status for r in applying.legs if r.leg == "spread" and r.kind == "message"] == ["ran"]
    dropped = [r.hits for r in applying.legs if r.leg == "retention" and r.kind == "message"]
    assert len(dropped) == 1 and dropped[0] >= 1
    including = await Memory(store, None, SPREAD.with_values({"context.retention": "include"})).context("Ana", Scope("u1"))
    assert about_bea in including.section("excerpts").sources
    assert any(line.text.endswith(" (archived)") for line in including.section("excerpts").lines)


async def test_the_betweenness_feature_does_not_bring_an_archived_turn_back(store):
    """Row 21b's feature leg reorders what the other legs found; an archived turn about the bridge
    entity, which it would put first, is left out under "apply" and the rest keep their order."""
    base = CONFIG.with_values({"context.fusion": "rrf", "context.betweenness_feature": True,
                               "context.betweenness_weight": 5.0})
    memory = Memory(store, None, base)
    await memory.setup()
    a, b = await entity(memory, "u1", "Ana"), await entity(memory, "u1", "Bea")
    for i in range(3):
        await say(memory, "u1", f"budget note {i}", [a if i else b], message_id=f"n{i}")
    await write_betweenness(memory, "u1", {a: 0.2, b: 1.0})
    assert (await memory.context("budget", Scope("u1"))).section("excerpts").sources[0] == "n0"
    await store.write("MATCH (m:Message {id: 'n0'}) SET m.retention = 'archived', m.retentionReason = 'age'", {})
    applying = await Memory(store, None, base.with_values({"context.retention": "apply"})).context("budget", Scope("u1"))
    assert sorted(applying.section("excerpts").sources) == ["n1", "n2"]
    assert [r.status for r in applying.legs if r.leg == "betweenness" and r.kind == "message"] == ["ran"]


# --- salience and betweenness before relevance-based forgetting, in one flush ---------------------


async def test_retention_runs_last_and_reads_the_salience_of_the_same_flush(neo4j_store):
    """Retention follows every GDS step of the graph track (write/analyse.py's ORDER) and its
    low_salience rule reads the scores the salience step wrote in the same flush. Betweenness,
    on entities, is not one of its inputs: entities are never subject (22-...md A1)."""
    values = {"salience.enabled": True, "betweenness.enabled": True, "link_prediction.enabled": True,
              "retention.enabled": True, "retention.by_relevance": True, "retention.relevance_rules": ["low_salience"],
              "retention.kinds": ["message"]}
    memory = Memory(neo4j_store, None, CONFIG.with_values(values), clock=lambda: NOW)
    await memory.setup()
    paris = await entity(memory, "u1", "Paris", "location")
    for i, c in enumerate(("trip", "job")):
        own = await entity(memory, "u1", f"{c} friend")
        await say(memory, "u1", f"{c}: Paris", [paris, own], conversation=f"c-{c}", message_id=f"{c}-1", at=days(30 + i))
    linked = await say(memory, "u1", "this one has a statement", [paris], conversation="c-trip", message_id="linked",
                       at=days(30))
    stored = await memory.long_term.add_fact(Scope("u1", conversation_id="c-trip"), "Paris", "IS", "a city")
    await neo4j_store.write("MATCH (s:Statement {id: $s}), (m:Message {id: $m}) MERGE (s)-[:EXTRACTED_FROM]->(m)",
                            {"s": stored.id, "m": linked})
    await say(memory, "u1", "nothing links here", [], conversation="c-job", message_id="lone", at=days(30))
    await say(memory, "u1", "latest", [], conversation="c-job", message_id="latest", at=LAST)
    result = await memory.flush()
    steps = [report.stage for report in result.stages]
    assert steps[-1] == "retention" and steps.index("salience") < steps.index("betweenness") < steps.index("retention")
    rows = await neo4j_store.read(
        "MATCH (m:Message {userId: 'u1'}) RETURN m.id AS id, m.salience AS salience, m.retention AS state, "
        "m.retentionReason AS reason ORDER BY id", {})
    by_id = {row["id"]: row for row in rows}
    assert by_id["linked"]["salience"] > 0 and by_id["linked"]["state"] is None
    assert by_id["trip-1"]["salience"] > 0 and by_id["trip-1"]["state"] is None  # its entities count
    assert (by_id["lone"]["salience"], by_id["lone"]["state"], by_id["lone"]["reason"]) == (0.0, "demoted", "low_salience")
    assert by_id["latest"]["state"] is None  # younger than retention.relevance_min_age_days
    assert await neo4j_store.read("MATCH (e:Entity) WHERE e.betweenness IS NOT NULL RETURN e.id AS id", {})
    assert await neo4j_store.read("CALL gds.graph.list() YIELD graphName RETURN graphName", {}) == []


# --- The reference configurations the pairs below name are valid -----------------------------------

from test_graph_decision_integration import B9, D, E, E_RRF, M, ROW5, SUMMARIES  # noqa: E402  (the fourth wave's arms)

D5 = {**D, **ROW5}
R = {**E, "resolve.enabled": True}
# Conversation keys (ADR 0154): R_J is R with the judge on the ingest model; it adds
# conversation keys (same-name-v1, two re-asks: the defaults).
R_J = {**R, "resolve.judge": True, "resolve.model": M}
E10S = {**E, "salience.enabled": True, "salience.method": "degree", "salience.rerun_fraction": 0.1}
APPLY = {"context.retention": "apply", "context.retention_demote_factor": 0.9, "context.retention_overfetch": 2}
BY_AGE = {"retention.enabled": True, "retention.by_age": True, "retention.reference": "history",
          "retention.demote_after_days": 90.0, "retention.archive_after_days": 365.0}
BY_RELEVANCE = {"retention.enabled": True, "retention.by_relevance": True, "retention.reference": "history"}
PAIRS5 = [
    ("21a", {**E, "context.spread_leg": True},
     {**E, "context.spread_leg": True, "link_prediction.enabled": True, "context.spread_suggested": True}),
    ("21b", E_RRF, {**E_RRF, "betweenness.enabled": True, "context.betweenness_feature": True}),
    ("21c", R, {**R, "resolve.node_similarity": True}),
    ("G5", R, {**R, "resolve.clusters": True}),
    ("G6", R, {**R, "resolve.structure": True}),
    ("12 (conversation keys)", R_J, {**R_J, "extract.key_scope": "conversation"}),
    ("G2", B9,  # learn.grouping's default, "signature", is the base's grouping
     {**B9, "learn.grouping": "gds", "learn.gds_top_k": 5, "learn.gds_similarity_cutoff": 0.5}),
    ("22a", {}, {"context.assemble": True, "context.recency": True, "context.recency_weight": 0.25,
                 "context.recency_half_life_days": 30.0, "context.recency_reference": "history"}),
    ("22b", {}, {"context.assemble": True, **APPLY, **BY_AGE, "retention.kinds": ("message",)}),
    ("22c", D5, {**D5, **APPLY, **BY_AGE, "retention.kinds": ("message", "statement"),
                 "retention.superseded_archive_after_days": 30.0}),
    ("23a", D5, {**D5, **APPLY, **BY_RELEVANCE, "retention.relevance_rules": ("superseded", "covered_message"),
                 "retention.kinds": ("message", "statement")}),
    ("23b", SUMMARIES, {**SUMMARIES, **APPLY, **BY_RELEVANCE, "retention.relevance_rules": ("covered_observation",),
                        "retention.kinds": ("observation",)}),
    ("23c", E10S, {**E10S, **APPLY, **BY_RELEVANCE, "retention.relevance_rules": ("low_salience",),
                   "retention.kinds": ("message",), "retention.salience_floor": 0.0,
                   "retention.relevance_min_age_days": 7.0}),
]


@pytest.mark.parametrize("row,base,candidate", PAIRS5, ids=[p[0] for p in PAIRS5])
def test_every_retention_graph_configuration_is_valid_and_keeps_its_base(row, base, candidate):
    from neo4j_agent_memory.write import retention as W

    for arm in (base, candidate):
        config = MemoryConfig().with_values(arm)
        if config.retention.enabled:  # the step's own preflight, before any write
            W.check(SimpleNamespace(config=config))
    assert all(candidate.get(k) == v for k, v in base.items()), row
