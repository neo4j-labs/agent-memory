"""A fulltext query is cut to `search.fulltext_max_terms` terms (default 1,024), repeats dropped
first, and the leg's report says so (ADR 0245; docs/candidates/28-w0-foundations.md, sections 2.2
and 2.5), on both engines.

Before the cut, a query of more than 1,024 sanitised terms raised on Relate (`more than 1024
clauses`) through `search()`, `context()` and the `memory_search` tool; Neo4j 2026.10 raised from
1,025 terms too, as measured on 2026-12-05. The documentation writers met it as a "1,024-word
prompt" through the Pydantic AI adapter: sanitising splits `don't` and `$6,200` in two, so about
1,024 words give more than 1,024 terms. At the default cap no query that ran before is cut.
"""

from __future__ import annotations

import pytest

from neo4j_agent_memory import ConfigError, EmbeddingConfig, Memory, MemoryConfig, Scope
from neo4j_agent_memory.checks import capped_terms, sanitise_fulltext
from neo4j_agent_memory.search import FULLTEXT
from neo4j_agent_memory.tools import call_tool

ALICE = Scope("alice", conversation_id="c1")
PROSE = ("I don't want to spend more than $6,200 on the trip to Lisbon, and my sister's hotel "
         "should be near the river; please remember what I said about trains and the budget ").split()


def words(n: int, source: list[str] = PROSE) -> str:
    return " ".join(source[i % len(source)] for i in range(n))


DISTINCT_5000 = " ".join(f"w{i}" for i in range(5000))
REPEATS_1100 = " ".join(["budget"] * 1100)
PROSE_1100 = words(1100)
PROMPT_1024 = words(1024)  # 1,024 words, more than 1,024 terms once sanitised


# --- capped_terms --------------------------------------------------------------------------------


def test_the_1024_word_prompt_has_more_than_1024_terms_once_sanitised():
    assert len(PROMPT_1024.split()) == 1024 and len(sanitise_fulltext(PROMPT_1024).split()) > 1024


@pytest.mark.parametrize("text", ["", "budget", "a b c", " ".join(["x"] * 500), " ".join(f"t{i}" for i in range(500))])
def test_a_query_at_or_under_the_cap_is_unchanged(text):
    assert capped_terms(text, 500, 500) == text


@pytest.mark.parametrize("text", [DISTINCT_5000, REPEATS_1100, sanitise_fulltext(PROSE_1100), sanitise_fulltext(PROMPT_1024)])
def test_a_longer_query_keeps_first_occurrences_in_order_up_to_the_cap(text):
    cut = capped_terms(text, 500, 500)
    terms = cut.split()
    assert len(terms) <= 500 and len(set(terms)) == len(terms)
    assert terms == list(dict.fromkeys(text.split()))[:500]
    assert capped_terms(cut, 500, 500) == cut  # idempotent


def test_the_cap_counts_terms_not_distinct_terms():
    assert capped_terms("a b a c", 3, 3) == "a b c" and capped_terms("a b a", 3, 3) == "a b a"
    assert capped_terms("a b c d", 2, 2) == "a b"


def test_a_distinct_limit_cuts_distinct_terms_and_leaves_repeats_alone():
    assert capped_terms("a b a b", 4, 2) == "a b a b"  # 4 terms, 2 distinct: within both
    assert capped_terms("a b c a", 4, 2) == "a b"  # 3 distinct
    assert capped_terms("a a a a a", 4, 2) == "a"  # 5 terms


# --- The write path's helpers ---------------------------------------------------------------------


def test_the_lookup_query_is_none_with_keyword_search_off_or_no_text():
    """`search.keyword_query`: `None` when `search.fulltext` is off or the text sanitises to
    nothing, and the store's limits are not read in either case."""
    from neo4j_agent_memory import queries as Q
    from neo4j_agent_memory.search import keyword_query

    class NoLimits:
        def fulltext_limits(self, properties):
            raise AssertionError("the limits were read")

    config = MemoryConfig()
    assert keyword_query(NoLimits(), config.with_values({"search.fulltext": False}), Q.ENTITY_FULLTEXT_SEARCH, "budget") is None
    assert keyword_query(NoLimits(), config, Q.ENTITY_FULLTEXT_SEARCH, " - !?") is None


def test_the_lookup_query_is_cut_at_the_indexs_limits_and_the_setting():
    from neo4j_agent_memory import queries as Q
    from neo4j_agent_memory.search import keyword_query

    config = MemoryConfig()
    assert keyword_query(_Declaring((3, 2)), config, Q.ENTITY_FULLTEXT_SEARCH, "a b a c") == "a b"
    assert keyword_query(_Declaring((3, 2)), config.with_values({"search.fulltext_max_terms": 1}),
                         Q.ENTITY_FULLTEXT_SEARCH, "a b a c") == "a"


def test_the_lookup_fetch_size_is_k_times_the_overfetch():
    from neo4j_agent_memory.search import lookup_fetch

    config = MemoryConfig().with_values({"search.fulltext_overfetch": 7})
    assert lookup_fetch(3, config) == 21


# --- Through the library, on both engines --------------------------------------------------------


@pytest.fixture
async def memory(store):
    m = Memory(store, None, MemoryConfig(embedding=EmbeddingConfig(model="test-embedder", dimensions=8)))
    await m.setup()
    await m.remember(ALICE, [{"id": "m1", "role": "user", "content": "My budget for the trip is 6200 euros."}])
    await m.long_term.add_fact(ALICE, "user", "HAS_BUDGET", "6200 euros")
    return m


def fulltext_reports(result) -> list:
    return [leg for leg in result.legs if leg.leg == FULLTEXT and leg.status == "ran"]


DISTINCT_1025 = " ".join(f"w{i}" for i in range(1025))


@pytest.mark.parametrize("query, n, sent", [(DISTINCT_5000, 5000, 1024), (DISTINCT_1025, 1025, 1024), (REPEATS_1100, 1100, 1),
                                            (PROSE_1100, None, None), (PROMPT_1024, None, None)],
                         ids=["5000-distinct", "1025-distinct", "1100-repeats", "1100-words-of-prose",
                              "the-1024-word-prompt"])
async def test_a_long_query_runs_and_says_it_was_cut(memory, query, n, sent):
    terms = sanitise_fulltext(query).split()
    n = n or len(terms)
    sent = sent or min(1024, len(set(terms)))
    note = f"query cut to {sent} of {n} terms"
    result = await memory.search(query, ALICE, kinds=["message", "fact", "preference"])
    assert fulltext_reports(result) and all(leg.reason == note and leg.cut for leg in fulltext_reports(result))
    # The entity index covers two properties: on Neo4j it takes at most 512 distinct terms.
    entity = await memory.search(query, ALICE, kinds=["entity"])
    entity_sent = min(sent, distinct_limit(memory.store, "ENTITY_FULLTEXT_PAGED"))
    assert [(leg.reason, leg.cut) for leg in fulltext_reports(entity)] == [(f"query cut to {entity_sent} of {n} terms", True)]
    context = await memory.context(query, ALICE)
    assert any(leg.reason == note and leg.cut for leg in fulltext_reports(context))
    found = await call_tool(memory, ALICE, "memory_search", {"query": query})
    assert "error" not in found and isinstance(found["results"], list)


async def test_the_cut_query_still_finds_the_users_text(memory):
    result = await memory.search("budget " + DISTINCT_5000, ALICE, kinds=["message"])
    assert [hit.id for hit in result.hits] == ["m1"]


@pytest.mark.parametrize("query", [" ".join(f"w{i}" for i in range(n - 1)) + " budget" for n in (500, 501, 1024)]
                         + [" ".join(["budget"] * n) for n in (501, 1024)],
                         ids=["500-distinct", "501-distinct", "1024-distinct", "501-repeats", "1024-repeats"])
async def test_a_query_of_at_most_1024_terms_runs_uncut(memory, query):
    result = await memory.search(query, ALICE, kinds=["message"])
    (leg,) = fulltext_reports(result)
    assert leg.reason is None and not leg.cut and [hit.id for hit in result.hits] == ["m1"]


def test_the_cap_cannot_be_set_past_the_engines_limit():
    assert MemoryConfig().search.fulltext_max_terms == 1024
    with pytest.raises(ConfigError, match="search.fulltext_max_terms must be at most 1024"):
        MemoryConfig().with_values({"search.fulltext_max_terms": 1025})


async def test_the_cap_is_a_setting(store):
    m = Memory(store, None, MemoryConfig(embedding=EmbeddingConfig(model="test-embedder", dimensions=8)).with_values(
        {"search.fulltext_max_terms": 3}))
    await m.setup()
    await m.remember(ALICE, [{"id": "m1", "role": "user", "content": "budget"}])
    result = await m.search("Budget, budget: my budget for the trip", ALICE, kinds=["message"])
    (leg,) = fulltext_reports(result)
    assert leg.reason == "query cut to 3 of 7 terms" and leg.cut and [hit.id for hit in result.hits] == ["m1"]


# --- Per statement, at the limit its index has on the engine in use --------------------------------
#
# Relate counts every term, repeats included, against 1,024 clauses, whatever the index covers.
# Neo4j 2026.10 (default settings) refuses more than 1,024 terms, repeats included, when it parses
# the query, and then counts one clause per distinct term per indexed property against 1,024:
# 512 distinct terms over the entity and skill indexes, which cover a name and a description.
# Measured on 2026-12-05; written out here, not derived, so the tests check the derivation.

STATEMENTS = {  # name: (label, properties to store, parameters)
    "MESSAGE_FULLTEXT_PAGED": ("Message", {"content": "w5 w511 w600 budget"}, {"conversationId": None}),
    "STATEMENT_FULLTEXT_PAGED": ("Statement:Fact", {"text": "w5 w511 w600 budget"}, {"label": "Fact", "category": None}),
    "CURRENT_STATEMENT_FULLTEXT_PAGED": ("Statement:Fact", {"text": "w5 w511 w600 budget"},
                                         {"label": "Fact", "category": None}),
    "CONTEXT_STATEMENT_FULLTEXT_PAGED": ("Statement:Fact", {"text": "w5 w511 w600 budget"}, {}),
    "ENTITY_FULLTEXT_PAGED": ("Entity", {"name": "w5 budget", "description": "w511 w600"}, {}),
    "TRACE_FULLTEXT_PAGED": ("ReasoningTrace", {"task": "w5 w511 w600 budget"}, {"successOnly": False}),
    "CONTEXT_TRACES_FULLTEXT_PAGED": ("ReasoningTrace", {"task": "w5 w511 w600 budget", "completedAt": "2026-01-01"}, {}),
    "RECALL_SKILL_FULLTEXT_PAGED": ("Skill", {"name": "w5 budget", "description": "w511 w600", "status": "published"}, {}),
    "DECISION_FULLTEXT_PAGED": ("Statement:Decision", {"text": "w5 w511 w600 budget"},
                                {"label": "Decision", "category": None}),
}


def distinct_limit(store, name: str) -> int:
    """The distinct terms the statement's index takes on the store's engine (the values are
    pinned by `test_each_engine_counts_as_measured` below)."""
    from neo4j_agent_memory import queries as Q
    from neo4j_agent_memory.checks import fulltext_index_properties

    return store.fulltext_limits(fulltext_index_properties(Q.FULLTEXT_INDEX_OF[getattr(Q, name)]))[1]


def distinct(n: int) -> str:
    return " ".join(f"w{i}" for i in range(n))


@pytest.fixture
async def indexed(store):
    m = Memory(store, None, MemoryConfig(embedding=EmbeddingConfig(model="test-embedder", dimensions=8)))
    await m.setup()
    for i, (label, props, _) in enumerate(STATEMENTS.values()):
        await store.write(f"CREATE (n:{label} {{id: $id}}) SET n += $props",
                          {"id": f"x{i}", "props": {**props, "userId": "alice"}})
    return m


async def leg(memory, name: str, text: str):
    from neo4j_agent_memory import queries as Q
    from neo4j_agent_memory.search import fulltext_leg

    params = {**Scope("alice").params(), **STATEMENTS[name][2]}
    return await fulltext_leg(memory.store, memory.config, "x", getattr(Q, name), params, text, 10)


def test_every_paged_statement_is_tested_at_its_limit():
    from support.query_catalog import QUERY_NAMES

    assert set(STATEMENTS) == {name for name in QUERY_NAMES if name.endswith("_FULLTEXT_PAGED")}


@pytest.mark.parametrize("name", sorted(STATEMENTS))
async def test_each_statement_is_cut_at_what_its_index_accepts(indexed, name):
    limit = distinct_limit(indexed.store, name)
    for n in (limit - 1, limit):
        rows, report = await leg(indexed, name, distinct(n))
        assert report.reason is None and not report.cut and [row["id"] for row in rows], (name, n)
    rows, report = await leg(indexed, name, distinct(limit + 1))
    assert report.reason == f"query cut to {limit} of {limit + 1} terms" and report.cut and rows
    for text, note in ((distinct(5000), f"query cut to {limit} of 5000 terms"),
                       (" ".join(["budget"] * 5000), "query cut to 1 of 5000 terms"),
                       (" ".join(["budget"] * 1024), None),
                       (" ".join(["budget"] * 1025), "query cut to 1 of 1025 terms")):
        rows, report = await leg(indexed, name, text)
        assert report.reason == note and report.cut == (note is not None) and rows, (name, note)


# Every paged statement that replaced a statement of the starting commit. DECISION_FULLTEXT_PAGED
# replaced STATEMENT_FULLTEXT_PAGED in get_precedents with other fields (the decision's), so its rows
# are compared with that statement's by id and score in tests/test_reasoning_decisions.py. The trace
# fulltext statements are new with schema draft 2 and have no starting-commit form.
REPLACED = sorted(set(STATEMENTS) - {"DECISION_FULLTEXT_PAGED", "TRACE_FULLTEXT_PAGED", "CONTEXT_TRACES_FULLTEXT_PAGED"})


@pytest.mark.own_cypher  # runs the statements the recordings hold, as written
@pytest.mark.parametrize("name", REPLACED)
async def test_no_query_the_starting_commit_ran_returns_anything_else(indexed, name):
    """Around each limit, the starting commit's statement (one row per hit, the query sent
    whole) against today's: where the old one ran, the rows are the same and nothing is cut;
    where it raised, it raised because the query was past the index's limit, and today's runs."""
    from neo4j_agent_memory import queries as Q
    from support.w0_recordings import old_statement
    from support.fulltext import bound

    old = old_statement(getattr(Q, name))
    limit = distinct_limit(indexed.store, name)
    params = {**Scope("alice").params(), **STATEMENTS[name][2], "k": 10, "fetch": 100}
    cases = [distinct(n) for n in (511, 512, 513, 1023, 1024, 1025)] + [" ".join(["budget"] * n) for n in (1024, 1025)]
    for text in cases:
        terms = text.split()
        within = len(terms) <= 1024 and len(set(terms)) <= limit
        try:
            before = await indexed.store.read(old, bound(old, {**params, "text": text}))
        except Exception:  # noqa: BLE001 - the engine's own error, whichever it raises
            before = None
        assert (before is not None) == within, (name, len(terms), len(set(terms)))
        rows, report = await leg(indexed, name, text)
        if before is not None:
            assert {r["id"] for r in rows} == {r["id"] for r in before} and report.reason is None and not report.cut, (
                name, len(terms))
        else:
            assert report.cut and report.reason.startswith("query cut to"), (name, len(terms))


# --- How a store says what it accepts (no server needed) ----------------------------------------


def test_each_engine_counts_as_measured():
    """Neo4j 2026.10 (default settings): 1,024 terms, and 1,024 distinct terms per indexed
    property; Relate: 1,024 terms on every index (2026-12-05)."""
    from neo4j_agent_memory.stores import Neo4jStore, RelateStore

    neo4j = object.__new__(Neo4jStore)  # the limits need no connection
    assert [neo4j.fulltext_limits(n) for n in (0, 1, 2, 3, 4)] == [(1024, 1024), (1024, 1024), (1024, 512),
                                                                  (1024, 341), (1024, 256)]
    relate = object.__new__(RelateStore)
    assert [relate.fulltext_limits(n) for n in (1, 2, 4)] == [(1024, 1024)] * 3
    assert {name: distinct_limit(neo4j, name) for name in STATEMENTS} == {
        name: 512 if name in ("ENTITY_FULLTEXT_PAGED", "RECALL_SKILL_FULLTEXT_PAGED") else 1024 for name in STATEMENTS}


def test_the_index_properties_come_from_the_schema():
    from neo4j_agent_memory.checks import fulltext_index_properties

    assert {name: fulltext_index_properties(name) for name in (
        "idx_message_fulltext", "idx_statement_fulltext", "idx_entity_fulltext", "idx_skill_fulltext")} == {
        "idx_message_fulltext": 1, "idx_statement_fulltext": 1, "idx_entity_fulltext": 2, "idx_skill_fulltext": 2}
    with pytest.raises(KeyError):
        fulltext_index_properties("idx_unknown")


def test_a_store_that_declares_no_limits_gets_the_default():
    """`GraphStore`'s optional `fulltext_limits`: a store or wrapper that does not declare it is
    held to 1,024 terms on every index (Relate's limits), within `search.fulltext_max_terms`."""
    from neo4j_agent_memory import queries as Q
    from neo4j_agent_memory.search import _term_limits
    from neo4j_agent_memory.stores import Neo4jStore
    from neo4j_agent_memory.stores.base import DEFAULT_FULLTEXT_LIMITS
    from support.recording import RecordingStore

    config = MemoryConfig()
    assert DEFAULT_FULLTEXT_LIMITS == (1024, 1024)
    assert _term_limits(object(), config, Q.ENTITY_FULLTEXT_PAGED) == (1024, 1024)
    assert _term_limits(object(), config.with_values({"search.fulltext_max_terms": 512}), Q.ENTITY_FULLTEXT_PAGED) == (512, 512)
    neo4j = object.__new__(Neo4jStore)
    assert _term_limits(neo4j, config, Q.ENTITY_FULLTEXT_PAGED) == (1024, 512)
    assert _term_limits(neo4j, config, Q.MESSAGE_FULLTEXT_PAGED) == (1024, 1024)
    assert _term_limits(RecordingStore(neo4j), config, Q.ENTITY_FULLTEXT_PAGED) == (1024, 1024)  # a wrapper: the default



class _Declaring:
    """A store that declares `fulltext_limits` as given."""

    def __init__(self, limits) -> None:
        self.limits = limits

    def fulltext_limits(self, properties):
        if isinstance(self.limits, Exception):
            raise self.limits
        return self.limits


@pytest.mark.parametrize("limits", [(0, 0), (-1, -1), (True, True), (1.5, 2.0), 7, None, (1, 2, 3), ("a", "b"),
                                    [512], RuntimeError("no limits here")],
                         ids=["zeros", "negative", "bools", "floats", "an-int", "none", "three", "strings", "one",
                              "raises"])
def test_a_store_declaring_limits_wrongly_is_told(limits):
    from neo4j_agent_memory import StoreError
    from neo4j_agent_memory import queries as Q
    from neo4j_agent_memory.search import _term_limits

    with pytest.raises(StoreError, match=r"^_Declaring\.fulltext_limits (must be a pair of positive integers|raised)"):
        _term_limits(_Declaring(limits), MemoryConfig(), Q.ENTITY_FULLTEXT_PAGED)


@pytest.mark.parametrize("limits", [(700, 300), [1024, 512]])
def test_a_store_declaring_limits_rightly_is_held_to_them(limits):
    from neo4j_agent_memory import queries as Q
    from neo4j_agent_memory.search import _term_limits

    assert _term_limits(_Declaring(limits), MemoryConfig(), Q.ENTITY_FULLTEXT_PAGED) == tuple(limits)


async def test_a_wrong_declaration_raises_from_search(memory):
    from neo4j_agent_memory import StoreError
    from support.recording import RecordingStore

    class Wrong(RecordingStore):
        def fulltext_limits(self, properties):
            return (0, 0)

    wrong = Memory(Wrong(memory.store), None, memory.config)
    with pytest.raises(StoreError, match=r"Wrong\.fulltext_limits must be a pair of positive integers .*got \(0, 0\)"):
        await wrong.search(DISTINCT_1025, ALICE, kinds=["message"])
