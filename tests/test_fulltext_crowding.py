"""Fulltext crowding: when a leg asks for $k rows and the index returns a full page of $fetch, the
leg reports itself crowded and the result keeps the same order (ADR 0245), on both engines."""

from __future__ import annotations


import pytest

from conftest import axis
from neo4j_agent_memory import EmbeddingConfig, Memory, MemoryConfig, Scope
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.checks import sanitise_fulltext
from neo4j_agent_memory.models import LegReport, SearchResult
from neo4j_agent_memory.search import FULLTEXT, VECTOR, run_legs
from support.fulltext import CROWD, OTHERS, T0, bound, crowd_messages
from support.recording_compatibility import old_statement

ALICE = Scope("alice", conversation_id="c-alice")
QUERY = "Lisbon hotel"
OWN = "My hotel in Lisbon is Casa do Rio."


def config(**search) -> MemoryConfig:
    return MemoryConfig(embedding=EmbeddingConfig(model="test-embedder", dimensions=8)).with_values(
        {f"search.{name}": value for name, value in search.items()})


def memory(store, **search) -> Memory:
    return Memory(store, None, config(**search))  # no embedder: the fulltext legs only


@pytest.fixture
async def crowded(store):
    await memory(store).setup()
    await memory(store).remember(ALICE, [{"id": "own", "role": "user", "content": OWN, "created_at": T0}])
    await crowd_messages(store)
    return store


def fulltext_report(result, kind: str = "message") -> LegReport:
    return next(leg for leg in result.legs if leg.kind == kind and leg.leg == FULLTEXT)


# --- Crowding at the defaults ----------------------------------------------------------------------


@pytest.mark.w0_exit
async def test_with_the_defaults_the_hit_is_lost_and_the_leg_says_crowded(crowded):
    result = await memory(crowded).search(QUERY, ALICE, kinds=["message"], k=10)
    assert result.hits == ()
    report = fulltext_report(result)
    assert (report.status, report.hits, report.crowded) == ("ran", 0, True)
    assert "possibly crowded" in report.reason and "first 100 rows" in report.reason
    assert result.crowded() == (report,) and report not in result.skipped()


@pytest.mark.w0_exit
async def test_with_fulltext_max_fetch_set_the_leg_reads_deeper_and_finds_the_hit(crowded):
    result = await memory(crowded, fulltext_max_fetch=10_000).search(QUERY, ALICE, kinds=["message"], k=10)
    assert [hit.id for hit in result.hits] == ["own"]
    report = fulltext_report(result)
    assert (report.status, report.hits, report.crowded, report.reason) == ("ran", 1, False, None)
    assert result.crowded() == ()


@pytest.mark.w0_exit
async def test_a_ceiling_below_the_crowd_still_reports_crowded_at_the_last_fetch(crowded):
    result = await memory(crowded, fulltext_max_fetch=200).search(QUERY, ALICE, kinds=["message"], k=10)
    report = fulltext_report(result)
    assert result.hits == () and report.crowded and "first 200 rows" in report.reason


@pytest.mark.w0_exit
async def test_a_ceiling_below_the_first_fetch_reads_once(crowded):
    from support.recording import RecordingStore

    recording = RecordingStore(crowded)
    result = await memory(recording, fulltext_max_fetch=50).search(QUERY, ALICE, kinds=["message"], k=10)
    assert fulltext_report(result).crowded and "first 100 rows" in fulltext_report(result).reason
    assert [call[2]["fetch"] for call in recording.calls if call[1] == Q.MESSAGE_FULLTEXT_PAGED] == [100]


@pytest.mark.w0_exit
async def test_context_flags_its_message_leg_and_finds_the_line_with_the_ceiling(crowded):
    plain = await memory(crowded).context(QUERY, ALICE)
    assert "Casa do Rio" not in plain.text
    assert fulltext_report(plain).crowded
    deeper = await memory(crowded, fulltext_max_fetch=10_000).context(QUERY, ALICE)
    assert "Casa do Rio" in deeper.text and not fulltext_report(deeper).crowded


@pytest.mark.w0_exit
async def test_fact_search_is_flagged_and_found_the_same_way(store):
    await memory(store).setup()
    await memory(store).long_term.add_fact(ALICE, "my hotel", "IN", "Lisbon")
    rows = [{"id": f"fact-{i}", "props": {"userId": f"other-{i}", "text": CROWD, "subject": "Lisbon hotel",
                                          "predicate": "IS", "object": "Lisbon hotel"}} for i in range(OTHERS)]
    await store.write("UNWIND $rows AS row MERGE (s:Statement:Fact {id: row.id}) SET s += row.props", {"rows": rows})
    plain = await memory(store).long_term.search_facts(ALICE, QUERY)
    assert plain.hits == () and fulltext_report(plain, "fact").crowded
    deeper = await memory(store, fulltext_max_fetch=10_000).long_term.search_facts(ALICE, QUERY)
    assert len(deeper.hits) == 1 and not fulltext_report(deeper, "fact").crowded


@pytest.mark.w0_exit
async def test_the_context_entity_anchor_leg_is_flagged_and_found_the_same_way(store):
    await memory(store).setup()
    await memory(store).long_term.add_entity(ALICE, "Lisbon", "location")
    rows = [{"id": f"ent-{i}", "props": {"userId": f"other-{i}", "name": "Lisbon hotel", "type": "location",
                                         "key": f"other-{i}|location|lisbon hotel"}} for i in range(OTHERS)]
    await store.write("UNWIND $rows AS row MERGE (e:Entity {id: row.id}) SET e += row.props", {"rows": rows})

    def entity_leg(ctx) -> LegReport:
        return next(leg for leg in ctx.legs if leg.kind == "entity" and leg.leg == FULLTEXT)

    plain = await Memory(store, None, config().with_values({"context.entities": True})).context(QUERY, ALICE)
    assert entity_leg(plain).crowded and entity_leg(plain).hits == 0
    deeper = await Memory(store, None, config(fulltext_max_fetch=10_000).with_values({"context.entities": True})).context(
        QUERY, ALICE)
    assert not entity_leg(deeper).crowded and entity_leg(deeper).hits == 1


@pytest.mark.w0_exit
async def test_a_conversation_scoped_search_crowded_by_the_users_other_conversations_is_flagged(store):
    await memory(store).setup()
    await memory(store).remember(ALICE, [{"id": "own", "role": "user", "content": OWN, "created_at": T0}])
    await crowd_messages(store, 150, user="alice")
    result = await memory(store).search(QUERY, ALICE, kinds=["message"], k=10)
    assert result.hits == () and fulltext_report(result).crowded
    # The same user's whole store is not crowded: its own messages fill k.
    whole = await memory(store).search(QUERY, Scope("alice"), kinds=["message"], k=10)
    assert len(whole.hits) == 10 and not fulltext_report(whole).crowded


@pytest.mark.w0_exit
async def test_a_short_leg_from_a_page_that_is_not_full_is_not_crowded(store):
    await memory(store).setup()
    await memory(store).remember(ALICE, [{"id": "own", "role": "user", "content": OWN, "created_at": T0}])
    await crowd_messages(store, 30)
    result = await memory(store).search(QUERY, ALICE, kinds=["message"], k=10)
    assert [hit.id for hit in result.hits] == ["own"] and not fulltext_report(result).crowded


@pytest.mark.w0_exit
@pytest.mark.parametrize("k, reads", [(2_147_483_647, 1), (2_147_483_648, 0)],
                         ids=["at-the-boundary", "beyond-it"])
async def test_a_fetch_past_the_engines_rows_raises_before_any_query(store, k, reads):
    """`k` times `search.fulltext_overfetch` past the rows an
    index may be asked for (2,147,483,647) raises a `ValueError` before the store is read, where
    each engine raises its own error; at the boundary the search runs."""
    from support.recording import RecordingStore

    recording = RecordingStore(store)
    m = memory(recording, fulltext_overfetch=1)
    await m.setup()
    recording.calls.clear()
    if reads:
        await m.search(QUERY, ALICE, kinds=["message"], k=k)
    else:
        with pytest.raises(ValueError, match="2,147,483,647"):
            await m.search(QUERY, ALICE, kinds=["message"], k=k)
    assert len([call for call in recording.calls if call[0] == "read" and call[1] != Q.FORGET_JOB]) == reads


@pytest.mark.w0_exit
def test_skipped_leaves_a_crowded_leg_out_and_crowded_names_it():
    crowded = LegReport("message", FULLTEXT, "ran", 0, reason="possibly crowded", crowded=True)
    skipped = LegReport("message", "vector", "skipped", reason="no embedder is configured")
    result = SearchResult((), (skipped, crowded))
    assert result.skipped() == (skipped,) and result.crowded() == (crowded,)
    assert [f for f in LegReport.__dataclass_fields__] == ["kind", "leg", "status", "hits", "reason", "thresholded",
                                                           "crowded", "cut"]


@pytest.mark.w0_exit
async def test_recall_finds_a_crowded_skill_by_reading_deeper_as_before(store):
    """The skill fulltext leg reads deeper the way every crowded fulltext leg does, with the
    ceiling the skill kind declares (`search.MAX_SKILL_FETCH`), until the user's skill is found."""
    m = memory(store)
    await m.setup()
    rows = [{"id": f"sk-{i}", "props": {"userId": f"other-{i}", "name": "booking flights", "status": "published",
                                        "description": "booking flights booking flights", "publishedVersionId": f"v-{i}"}}
            for i in range(150)]
    rows.append({"id": "sk-own", "props": {"userId": "alice", "name": "booking", "status": "published",
                                           "description": "how alice books a trip", "publishedVersionId": "v-own"}})
    await store.write("UNWIND $rows AS row MERGE (sk:Skill {id: row.id}) SET sk += row.props", {"rows": rows})
    pool = m.config.procedures.pool
    legs, reports = await run_legs(store, m.config, "booking flights", Scope("alice"), "skill", pool, None)
    assert [row["id"] for row in dict(legs)[FULLTEXT]] == ["sk-own"]
    assert not next(r for r in reports if r.leg == FULLTEXT).crowded
    context = await m.recall_procedures("booking flights", Scope("alice"))
    assert not any(r.crowded for r in context.legs)


# --- The paged statements against the statements they replaced ----------------------------------


async def test_a_paged_statement_returning_no_row_raises():
    """A paged statement always returns one row (the page size with the rows); a store that
    returns none is not an empty page, and is not mistaken for a leg that is not crowded."""
    from neo4j_agent_memory import queries as Q
    from neo4j_agent_memory.errors import StoreError
    from neo4j_agent_memory.search import _paged_rows

    class NoRow:
        async def read(self, cypher, params):
            return []

    with pytest.raises(StoreError, match="returned no row"):
        await _paged_rows(NoRow(), Q.MESSAGE_FULLTEXT_PAGED, {}, 1, 10, 10)


@pytest.mark.own_cypher  # runs the statements the recordings hold, as written
@pytest.mark.parametrize("k, fetch", [(3, 30), (10, 100), (5, 12), (40, 400)])
async def test_the_paged_message_statement_keeps_the_old_rows_and_their_order_ties_included(store, k, fetch):
    """Twelve users each with sixteen messages of four identical texts (so every score is tied
    with three others or more), and some messages of other scopes in between: the new statement
    returns the rows the old one kept from the same page, every field as it returned them, in the
    order every search now gives: by score, then, among equal scores, the older first
    (`createdAt`, then `index`, then `id`; here all written at once, so by id)."""
    await memory(store).setup()
    texts = ["budget note", "the budget", "budget budget plan", "a note on the travel budget"]
    rows = [{"id": f"m-{u:02d}-{i:02d}", "props": {
        "userId": None if u == 11 else f"u{u % 4}", "conversationId": f"c{u % 3}", "role": "user",
        "content": texts[i % 4], "createdAt": T0}} for u in range(12) for i in range(16)]
    await store.write("UNWIND $rows AS row MERGE (m:Message {id: row.id}) SET m += row.props", {"rows": rows})
    for scope in (Scope("u1"), Scope("u2", conversation_id="c2"), Scope(""), Scope("", conversation_id="c1")):
        params = {**scope.params(), "text": sanitise_fulltext("Budget note?"), "k": k, "fetch": fetch}
        kept = await store.read(old_statement(Q.MESSAGE_FULLTEXT_PAGED), {**params, "k": fetch})  # all it kept
        (after,) = await store.read(Q.MESSAGE_FULLTEXT_PAGED, params)
        assert after["rows"] == sorted(kept, key=lambda r: (-r["score"], r["id"]))[:k]
        assert after["pageSize"] == min(fetch, len(rows))


@pytest.mark.own_cypher  # runs the statements the recordings hold, as written
async def test_the_other_paged_statements_keep_the_old_rows_and_their_order(store):
    await memory(store).setup()
    statements = [{"id": f"s-{i:03d}", "props": {"userId": f"u{i % 3}", "text": ["budget", "budget plan"][i % 2],
                                                "category": ["money", None][i % 2]}} for i in range(60)]
    await store.write("UNWIND $rows AS row MERGE (s:Statement:Fact {id: row.id}) SET s += row.props", {"rows": statements})
    entities = [{"id": f"e-{i:03d}", "props": {"userId": f"u{i % 3}", "name": ["Budget", "Budget Office"][i % 2],
                                              "mergedInto": "e-000" if i % 7 == 3 else None}} for i in range(60)]
    await store.write("UNWIND $rows AS row MERGE (e:Entity {id: row.id}) SET e += row.props", {"rows": entities})
    skills = [{"id": f"sk-{i:03d}", "props": {"userId": f"u{i % 3}", "name": ["budget", "budget plan"][i % 2],
                                              "status": ["published", "draft"][i % 5 == 4]}} for i in range(60)]
    await store.write("UNWIND $rows AS row MERGE (sk:Skill {id: row.id}) SET sk += row.props", {"rows": skills})
    for k, fetch in ((3, 30), (10, 100), (4, 9)):
        for new, extra in ((Q.STATEMENT_FULLTEXT_PAGED, {"label": "Fact", "category": None}),
                           (Q.STATEMENT_FULLTEXT_PAGED, {"label": "Fact", "category": "money"}),
                           (Q.CURRENT_STATEMENT_FULLTEXT_PAGED, {"label": "Fact", "category": None}),
                           (Q.CONTEXT_STATEMENT_FULLTEXT_PAGED, {}),
                           (Q.ENTITY_FULLTEXT_PAGED, {}),
                           (Q.RECALL_SKILL_FULLTEXT_PAGED, {})):
            params = {**Scope("u1").params(), "text": "budget", "k": k, "fetch": fetch, **extra}
            params = bound(new, params)
            kept = await store.read(old_statement(new), {**params, "k": fetch})  # every row the old one kept
            (after,) = await store.read(new, params)
            if new in (Q.STATEMENT_FULLTEXT_PAGED, Q.CURRENT_STATEMENT_FULLTEXT_PAGED, Q.ENTITY_FULLTEXT_PAGED):
                # Legacy rows have no public identity, so the two added projections read null.
                kept = [{**row, "identifier": None, "rev": None} for row in kept]
            # Among equal scores the older first, and a statement
            # then by its kind, text and id: none of these rows has a time, so by kind (all Fact),
            # text and id where the order has one (entities, skills and statements now).
            if new in (Q.ENTITY_FULLTEXT_PAGED, Q.RECALL_SKILL_FULLTEXT_PAGED):
                assert after["rows"] == sorted(kept, key=lambda r: (-r["score"], r["id"]))[:k]
            else:
                assert len(after["rows"]) == min(k, len(kept)) and all(r in kept for r in after["rows"])
                assert [r["score"] for r in after["rows"]] == sorted((r["score"] for r in kept), reverse=True)[:k]


async def test_statement_ties_are_ordered_by_kind_text_and_id(store):
    """After score and `saidAt`, tied statements order by kind
    (the first of `Decision`, `Fact`, `Preference` and `Rule`), then text, then id, on both engines."""
    subject = memory(store)
    await subject.setup()
    rows = (("z-decision", "Decision"), ("a-fact", "Fact"), ("z-fact", "Fact"), ("z-preference", "Preference"),
            ("z-rule", "Rule"))
    props = {"userId": "u1", "text": "the same words", "saidAt": T0, "embedding": axis(0)}
    for id, label in reversed(rows):
        await store.write(f"CREATE (s:Statement:{label} {{id: $id}}) SET s += $props", {"id": id, "props": props})
    legs, _ = await run_legs(subject.store, subject.config, "the same words", Scope("u1"), "statement", 10, axis(0))
    # The vector and reconciliation searches order by the alias, the paged search by labels(s).
    candidates = await store.read(Q.CONTEXT_STATEMENT_FULLTEXT_SEARCH,
                                  {"userId": "u1", "text": "words", "fetch": 100, "k": 10})
    for hits in (dict(legs)[FULLTEXT], dict(legs)[VECTOR], candidates):
        assert [row["id"] for row in hits] == [id for id, _ in rows]


async def test_crowding_applies_to_the_union_of_readable_spaces(store):
    """A single fulltext page serves three levels, even with 500 competing users."""
    cfg = config().with_values({"agents.enabled": True})
    memory = Memory(store, config=cfg)
    await memory.setup()
    keys = ["user:alice", "agent:a", "org:"]
    rows = [{"id": key, "space": key, "text": OWN, "saidAt": T0} for key in keys]
    rows += [{"id": f"other-{i}", "space": f"user:other-{i}", "text": CROWD, "saidAt": T0} for i in range(500)]
    await store.write("UNWIND $rows AS row CREATE (s:Statement:Fact) SET s += row, s.subject = 'city', "
                      "s.predicate = 'IS', s.object = 'Lisbon'", {"rows": rows})
    scope = Scope("alice", agent_id="a")
    first = await memory.search(QUERY, scope, kinds=("fact",))
    assert not first.hits and fulltext_report(first, "fact").crowded
    deeper = Memory(store, config=cfg.with_values({"search.fulltext_max_fetch": 10000}))
    result = await deeper.search(QUERY, scope, kinds=("fact",))
    assert {hit.id for hit in result.hits} == set(keys)
    assert not fulltext_report(result, "fact").crowded
