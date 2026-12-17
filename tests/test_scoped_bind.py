"""The scope filter's binding (`neo4j_agent_memory._scope_filter`): each statement of the query
module that holds a scope fragment is declared with `scoped(...)` and carries its variants; the
shipped stores run the variant for the parameters they are sent; any other text, such as a
caller's own Cypher, runs as it came.

The shared shape's variant is false where the fragment is null (a node that has a userId), so the
two select the same rows only where the fragment is a conjunct of a filter.
`test_every_scoped_statement_returns_the_same_rows_written_and_bound` runs every statement of the
query module both ways in the shared shapes, on both engines, and compares what each returns and
what the store holds afterwards.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

import neo4j_agent_memory
from conftest import wipe_neo4j
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory._scope_filter import (
    CONVERSATION_FRAGMENT,
    ConversationHalf,
    ExactStatement,
    ScopedStatement,
    UserHalf,
    halves,
    holds_fragment,
    scoped,
    text_to_run,
)
from neo4j_agent_memory.stores import RelateStore
from support.query_catalog import sample_params, statements
from support.query_run import run_all

USER = {"userId": "alice", "conversationId": None}
USER_IN = {"userId": "alice", "conversationId": "c1"}
SHARED = {"userId": None, "conversationId": None}
SHARED_IN = {"userId": None, "conversationId": "c1"}

TEMPLATE = scoped(f"MATCH (m:Message) WHERE {Q._in_user('m')} AND {Q._in_conversation('m')} RETURN m.id AS id")

# The two fragments as the query module writes them for `m`, spelled out.
USER_TEXT = "(m.userId = $userId OR ($userId IS NULL AND m.userId IS NULL))"
CONVERSATION_TEXT = "($conversationId IS NULL OR m.conversationId = $conversationId)"


def test_the_fragments_are_the_query_modules():
    assert (Q._in_user("m"), Q._in_conversation("m")) == (USER_TEXT, CONVERSATION_TEXT)


@pytest.mark.parametrize(("params", "expected"), [
    (USER, (UserHalf.USER, ConversationHalf.ANY)),
    (USER_IN, (UserHalf.USER, ConversationHalf.ONE)),
    (SHARED, (UserHalf.SHARED, ConversationHalf.ANY)),
    (SHARED_IN, (UserHalf.SHARED, ConversationHalf.ONE)),
    ({"userId": "", "conversationId": ""}, (UserHalf.USER, ConversationHalf.ONE)),
    ({"conversationId": "c1"}, (UserHalf.UNSENT, ConversationHalf.ONE)),
    ({"userId": "alice"}, (UserHalf.USER, ConversationHalf.UNSENT)),
    ({}, (UserHalf.UNSENT, ConversationHalf.UNSENT)),
])
def test_the_parameters_give_the_shape(params, expected):
    assert halves(params) == expected


@pytest.mark.parametrize(("user", "conversation", "where"), [
    (UserHalf.USER, ConversationHalf.ANY, "(m.userId = $userId) AND (true)"),
    (UserHalf.USER, ConversationHalf.ONE, "(m.userId = $userId) AND (m.conversationId = $conversationId)"),
    (UserHalf.SHARED, ConversationHalf.ANY, "(m.userId IS NULL) AND (true)"),
    (UserHalf.SHARED, ConversationHalf.ONE, "(m.userId IS NULL) AND (m.conversationId = $conversationId)"),
    # A half whose parameter is not sent stays as written, so a missing parameter fails as it would have.
    (UserHalf.USER, ConversationHalf.UNSENT, f"(m.userId = $userId) AND {CONVERSATION_TEXT}"),
    (UserHalf.UNSENT, ConversationHalf.ANY, f"{USER_TEXT} AND (true)"),
    (UserHalf.UNSENT, ConversationHalf.UNSENT, f"{USER_TEXT} AND {CONVERSATION_TEXT}"),
])
def test_each_shape_binds_both_halves(user, conversation, where):
    expected = f"MATCH (m:Message) WHERE {where} RETURN m.id AS id"
    assert TEMPLATE.variant(user, conversation) == expected
    assert type(TEMPLATE.variant(user, conversation)) is str


def test_a_store_runs_the_variant_for_its_parameters():
    assert text_to_run(TEMPLATE, USER_IN) == ("MATCH (m:Message) WHERE (m.userId = $userId) AND "
                                              "(m.conversationId = $conversationId) RETURN m.id AS id")
    assert text_to_run(TEMPLATE, SHARED) == "MATCH (m:Message) WHERE (m.userId IS NULL) AND (true) RETURN m.id AS id"


def test_other_variable_names_and_properties_are_bound():
    cypher = scoped(f"MATCH (rt:ReasoningTrace)-[:HAS_STEP]->(s:AgentStep) WHERE {Q._in_user('rt')} "
                    f"AND {Q._in_conversation('s', 'sessionKey')} AND {Q._in_user('s')} RETURN rt.id")
    assert text_to_run(cypher, USER_IN) == (
        "MATCH (rt:ReasoningTrace)-[:HAS_STEP]->(s:AgentStep) WHERE (rt.userId = $userId) "
        "AND (s.sessionKey = $conversationId) AND (s.userId = $userId) RETURN rt.id")


def test_text_that_is_not_an_exact_fragment_is_left_alone():
    # Two variables, another parameter, another condition on the conversation.
    near = ["(a.userId = $userId OR ($userId IS NULL AND b.userId IS NULL))",
            "(a.userId = $owner OR ($owner IS NULL AND a.userId IS NULL))",
            "($conversationId IS NULL OR EXISTS { MATCH (sk)--(rt) WHERE rt.conversationId = $conversationId })"]
    cypher = scoped(f"MATCH (m:Message), (a), (b), (sk) WHERE {Q._in_user('m')} AND " + " AND ".join(near) + " RETURN m")
    for params in (USER, USER_IN, SHARED, SHARED_IN):
        assert all(text in text_to_run(cypher, params) for text in near)


def test_a_statement_without_a_fragment_cannot_be_declared_scoped():
    with pytest.raises(ValueError, match="holds `in_user` or `in_conversation`"):
        scoped("MATCH (n:Entity) WHERE n.userId = $userId RETURN n.id")


@pytest.mark.parametrize("cypher", [
    "MATCH (n:Entity) WHERE n.userId = $userId RETURN n.id",
    str(TEMPLATE),  # the exact fragments, in a plain string: a caller's own Cypher
])
def test_a_plain_string_runs_as_it_came(cypher):
    for params in (USER, USER_IN, SHARED, SHARED_IN):
        assert text_to_run(cypher, params) is cypher


def test_every_statement_that_holds_a_fragment_is_declared_and_no_other():
    every = statements()
    holding = {name for name, cypher in every.items() if holds_fragment(cypher)}
    declared = {name for name, cypher in every.items() if isinstance(cypher, ScopedStatement)}
    assert len(holding) > 190 and declared == holding


def test_no_module_but_the_scope_filter_and_the_query_module_writes_a_fragment():
    """So no statement with a fragment is assembled at call time where it is not declared."""
    root = Path(neo4j_agent_memory.__file__).parent
    writers = sorted(str(p.relative_to(root)) for p in root.rglob("*.py")
                     if re.search(r"in_user\(|in_conversation\(|\$userId IS NULL AND", p.read_text()))
    assert writers == ["_scope_filter.py", "queries.py"], writers


# --- Written and bound return the same ----------------------------------------------------------


def _shared(conversation: str | None):
    """Sample parameters for the shared scope: no user, and `conversation` where the statement
    holds the conversation half (elsewhere a statement keeps its sample, which some need set)."""
    def params_of(name: str, cypher: str) -> dict:
        given = {"userId": None, **({"conversationId": conversation} if CONVERSATION_FRAGMENT.search(cypher) else {})}
        return sample_params(name, cypher, given)

    return params_of


async def _run(store, config, params_of) -> dict:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(neo4j_agent_memory.keys, "new_origin", lambda: "store:comparison")
        results, failures = await run_all(store, config, params_of)
    nodes = await store.read("MATCH (n) RETURN labels(n) AS labels, properties(n) AS props", {})
    for node in nodes:
        node["props"].pop("embedding", None)
        node["labels"] = sorted(node["labels"])
    rels = await store.read("MATCH (a)-[r]->(b) RETURN type(r) AS type, properties(r) AS props, "
                            "coalesce(a.id, a.norm) AS a, coalesce(b.id, b.norm) AS b", {})
    text = lambda rows: sorted(json.dumps(row, sort_keys=True, default=str) for row in rows)  # noqa: E731
    return {"reads": {name: text(rows) for name, rows in results.items()}, "failures": failures,
            "nodes": text(nodes), "relationships": text(rels)}


@pytest.mark.parametrize("conversation", [None, "c-shared"], ids=["shared", "shared+conversation"])
async def test_every_scoped_statement_returns_the_same_rows_written_and_bound(store, config, tmp_path, monkeypatch,
                                                                              conversation):
    """The shared shapes are the only ones whose variant can differ from the fragment (false where
    it is null): every statement of the query module, run in order on the conformance test's store
    as written and as bound, gives the same rows (in any order) and leaves the same store."""
    import neo4j_agent_memory.stores.neo4j_store as neo4j_module
    import neo4j_agent_memory.stores.relate_store as relate_module

    for module in (neo4j_module, relate_module):  # every statement as the query module wrote it
        monkeypatch.setattr(module, "text_to_run", lambda cypher, params: str(cypher))
    written = await _run(store, config, _shared(conversation))
    monkeypatch.undo()
    if isinstance(store, RelateStore):
        second = await RelateStore.open(tmp_path / "bound.rl")
    else:
        await wipe_neo4j(store)
        second = store
    try:
        bound = await _run(second, config, _shared(conversation))
    finally:
        if second is not store:
            await second.close()
    assert len(written["reads"]) > 200 and written["nodes"]
    assert bound == written


# --- The shipped stores run the bound text ---------------------------------------------------------


async def test_both_stores_run_what_the_binder_returns(store, monkeypatch):
    """Each of read, write and write_batch sends its statement through `text_to_run` with its
    parameters and runs the text that comes back."""
    import neo4j_agent_memory.stores.neo4j_store as neo4j_module
    import neo4j_agent_memory.stores.relate_store as relate_module

    seen: list[tuple[str, dict]] = []

    def spy(cypher, params):
        seen.append((cypher, dict(params)))
        return {"read": "RETURN $userId AS bound", "write": "CREATE (:BoundProbe {userId: $userId})"}[cypher]

    for module in (neo4j_module, relate_module):
        monkeypatch.setattr(module, "text_to_run", spy)
    assert await store.read("read", {"userId": "alice"}) == [{"bound": "alice"}]
    await store.write("write", {"userId": "bob"})
    await store.write_batch([("write", {"userId": "carol"}), ("write", {"userId": "dave"})])
    monkeypatch.undo()
    rows = await store.read("MATCH (p:BoundProbe) RETURN p.userId AS u ORDER BY u", {})
    assert [row["u"] for row in rows] == ["bob", "carol", "dave"]
    assert seen == [("read", {"userId": "alice"}), ("write", {"userId": "bob"}), ("write", {"userId": "carol"}),
                    ("write", {"userId": "dave"})]


@pytest.mark.own_cypher
@pytest.mark.parametrize(("scope", "expected"), [(USER, ["a1", "a2"]), (USER_IN, ["a1"]), (SHARED, ["s1"]),
                                                 (SHARED_IN, [])], ids=["user", "user+conversation", "shared",
                                                                        "shared+conversation"])
async def test_a_bound_statement_returns_what_the_statement_as_written_returns(store, scope, expected):
    """One of the query module's statements, on both engines: bound (sent as declared) and as written
    (the same text as a plain string, which a store runs as it came), the same rows."""
    await store.write(
        "UNWIND $rows AS row CREATE (m:Message {id: row.id}) SET m += row.props",
        {"rows": [{"id": "a1", "props": {"userId": "alice", "conversationId": "c1"}},
                  {"id": "a2", "props": {"userId": "alice", "conversationId": "c2"}},
                  {"id": "b1", "props": {"userId": "bob", "conversationId": "c3"}},
                  {"id": "s1", "props": {"conversationId": "c4"}}]})
    params = {**scope, "ids": ["a1", "a2", "b1", "s1"]}
    assert isinstance(Q.LEG_MESSAGES_BY_ID, ScopedStatement)
    assert sorted(r["id"] for r in await store.read(Q.LEG_MESSAGES_BY_ID, params)) == expected
    assert sorted(r["id"] for r in await store.read(str(Q.LEG_MESSAGES_BY_ID), params)) == expected


FRAGMENT = Q._in_user("n")


@pytest.mark.own_cypher
@pytest.mark.parametrize(("cypher", "expected"), [
    # Each would return otherwise if bound for the shared scope (the variant is false, not null, for
    # a node with a userId); a caller's statement is run as written.
    (f"MATCH (n:Probe) WHERE NOT {FRAGMENT} RETURN n.id AS id ORDER BY id", []),
    (f"MATCH (n:Probe) RETURN n.id AS id, {FRAGMENT} AS mine ORDER BY id",
     [{"id": "a", "mine": None}, {"id": "b", "mine": None}, {"id": "s", "mine": True}]),
    (f"MATCH (n:Probe) WHERE ({FRAGMENT}) IS NULL RETURN n.id AS id ORDER BY id", [{"id": "a"}, {"id": "b"}]),
    (f"RETURN '{FRAGMENT}' AS txt", [{"txt": FRAGMENT}]),
])
async def test_a_callers_own_cypher_runs_as_written(store, cypher, expected):
    await store.write("CREATE (:Probe {id: 'a', userId: 'alice'}), (:Probe {id: 'b', userId: 'bob'}), (:Probe {id: 's'})", {})
    params = {"userId": None, "conversationId": None}
    assert await store.read(cypher, params) == expected
    await store.write(f"MATCH (n:Probe) WHERE NOT {FRAGMENT} SET n.touched = true", params)
    assert await store.read("MATCH (n:Probe) WHERE n.touched RETURN n.id AS id", {}) == []


async def test_in_this_suite_a_statement_derived_from_a_scoped_one_fails_at_the_store(store):
    """The suite's guard (conftest): a plain string holding a fragment, as `str(q)` or `q + "..."` make
    from a scoped statement, would run unbound; reaching a store, it fails the test instead."""
    for derived in (str(Q.TRACES_LIST), Q.TRACES_LIST + " "):
        with pytest.raises(AssertionError, match="reached a store as a plain string"):
            await store.read(derived, {**USER, "limit": 1})
    assert await store.read(Q.TRACES_LIST, {**USER, "limit": 1}) == []


# --- Keyword legs look their index up by the text the query module wrote ------------------------


def test_each_keyword_statement_is_scoped_and_its_variants_are_no_lookup_key():
    """`search._term_limits` finds a keyword statement's index by its text in
    `queries.FULLTEXT_INDEX_OF`; the stores bind that text afterwards, so no variant is a key."""
    # The two review lookups use exact authorized keys, independent of keyword search.
    exact = {text for text in Q.FULLTEXT_INDEX_OF if isinstance(text, ExactStatement)}
    assert exact == {Q.REVIEW_USER_ITEM, Q.REVIEW_WORKSPACE_ITEM}
    keywords = Q.FULLTEXT_INDEX_OF.keys() - exact
    assert len(keywords) == 13
    for text in keywords:
        assert isinstance(text, ScopedStatement)
        for params in (USER, USER_IN, SHARED, SHARED_IN):
            bound = text_to_run(text, params)
            assert bound != text and bound not in Q.FULLTEXT_INDEX_OF


@pytest.mark.parametrize("name", ["MESSAGE_FULLTEXT_PAGED", "ENTITY_FULLTEXT_PAGED"])
async def test_a_bound_keyword_statement_still_gets_its_term_limits(store, monkeypatch, name):
    """On both engines: the keyword leg is sent the query module's statement (the store binds it
    below), and its query is cut at its index's limit."""
    from test_fulltext_terms import STATEMENTS, distinct, distinct_limit

    from neo4j_agent_memory import EmbeddingConfig, Memory, MemoryConfig, Scope
    from neo4j_agent_memory.search import fulltext_leg

    config = MemoryConfig(embedding=EmbeddingConfig(model="test-embedder", dimensions=8))
    await Memory(store, None, config).setup()
    label, props, extra = STATEMENTS[name]
    await store.write(f"CREATE (n:{label} {{id: 'x'}}) SET n += $props", {"props": {**props, "userId": "alice"}})
    sent: list[str] = []
    read = store.read

    async def recording(cypher, params):
        sent.append(cypher)
        return await read(cypher, params)

    monkeypatch.setattr(store, "read", recording)
    limit = distinct_limit(store, name)
    cypher = getattr(Q, name)
    rows, report = await fulltext_leg(store, config, "x", cypher, {**Scope("alice").params(), **extra},
                                      distinct(limit + 1), 10)
    assert sent == [cypher] and isinstance(sent[0], ScopedStatement)
    assert report.reason == f"query cut to {limit} of {limit + 1} terms" and [row["id"] for row in rows] == ["x"]


@pytest.mark.parametrize("workspace", [False, True], ids=["user-agent", "workspace"])
def test_each_space_variant_guards_the_intended_variables(workspace):
    from neo4j_agent_memory import Scope
    from neo4j_agent_memory._levels import filters, variant
    from neo4j_agent_memory._scope_filter import USER_FRAGMENT
    from neo4j_agent_memory.spaces import readable
    from support.space_queries import space_reads

    scope = Scope.workspace() if workspace else Scope("u", "c", agent_id="a")
    targets = {
        "SUMMARY_NODES_USER SUMMARY_NODES_SHARED": "x:Observation",
        "OUTLINE_USER_SUMMARIES": "r:Reflection",
        "RETENTION_OF_OBSERVATIONS": "o:Observation",
        "RETENTION_LIST[Observation]": "n:Observation",
        "RECALL_DECISIONS": "s:Statement",
        "STATEMENT_SOURCE_MESSAGES": "s:Statement m:Message",
        "RECALL_STATEMENT_LINKS DECISION_FULLTEXT_PAGED DECISION_VECTOR_SEARCH_USER DECISION_VECTOR_SEARCH_SHARED":
            "x:Statement x:Message x:Entity",
        "RECALL_SKILL_MEMBERS": "rt:ReasoningTrace",
        "RECALL_SKILL_STEPS": "a:AgentStep b:AgentStep",
        "STATEMENT_SUPERSESSION": "o:Statement n:Statement s:Statement later:Statement",
        "STATEMENT_CONTRADICTIONS": "e:Statement l:Statement later:Statement",
        "STATEMENT_VECTOR_SEARCH_CURRENT_SHARED STATEMENT_VECTOR_SEARCH_CURRENT_USER CURRENT_STATEMENT_FULLTEXT_PAGED":
            "later:Statement",
        "CONVERSATION_GET CONVERSATIONS_LIST CONVERSATION_JUDGEMENTS": "c:Conversation",
        "STANDING_KIND_PAGE_SHARED STANDING_STATEMENTS_SHARED STANDING_UNDATED_PAGE_SHARED "
        "STANDING_KIND_PAGE_USER STANDING_STATEMENTS_USER STANDING_UNDATED_PAGE_USER": "s:Statement",
        "RETENTION_LIST[Statement]": "n:Statement",
        "ENTITIES_BY_NAME": "e:Entity",
        "ANCHOR_NORM_ENTITIES": "x:Entity",
        "COMMUNITY_LARGEST": "c:Community",
        "CONVERSATION_MESSAGES CONVERSATION_RECENT_MESSAGES CONVERSATION_STARTS": "m:Message c:Conversation",
        "TRACE_STEPS TRACES_STEPS": "rt:ReasoningTrace s:AgentStep tc:ToolCall",
        "TOOL_STATS": "tc:ToolCall",
        "STATEMENT_ENTITIES": "s:Statement x:Entity t:Entity",
        "MESSAGE_ENTITIES": "m:Message x:Entity t:Entity",
        "BRIDGE_OF_MESSAGES BRIDGE_OF_STATEMENTS": "x:Entity t:Entity",
        "ENTITY_LINK_COUNTS_SHARED ENTITY_LINK_COUNTS_USER": "x:Entity m:Message s:Statement",
        "GdsGraph.PROJECT_USER_GRAPH": "s:Message s:Statement s:Entity t:Message t:Statement t:Entity",
        "GdsGraph.PAGERANK_STREAM": "e:Entity n:Message n:Statement n:Entity",
        "TRACE_FULLTEXT_PAGED CONTEXT_TRACES_FULLTEXT_PAGED CONTEXT_TRACES_FULLTEXT_JUDGED_PAGED": "rt:ReasoningTrace",
    }
    catalog = space_reads()
    for names, guards in targets.items():
        for name in names.split():
            f = filters(readable(scope), set(), scope.conversation_id)
            query = catalog[name]
            text = variant(f, query, ("agent:a",))
            assert text != query and not USER_FRAGMENT.search(text), name
            for guard in guards.split():
                var, label = guard.split(":")
                assert f.visible(var, label) in text, (name, guard)
            if query in (Q.CONVERSATION_GET, Q.CONVERSATIONS_LIST):
                assert "m.space = c.space" in text and "c.agentId AS agentId" in text
            if query == Q.RECALL_DECISIONS:
                assert "s.curated AS curated, s.promotedFrom AS agent" in text
            if query == Q.STATEMENT_CONTRADICTIONS:
                assert text.count(f.visible("later", "Statement")) == 2
            if "SEARCH rt IN (FULLTEXT INDEX" in query:
                assert ("rt.conversationId = $conversationId" in text) == (not workspace)


@pytest.mark.parametrize("agent", [False, True], ids=["entities", "statements"])
def test_stage_partition_guards(agent):
    from neo4j_agent_memory._scope_filter import stage_space

    for query, var in ((Q.COMMUNITIES_WRITE, "c"), (Q.PATHS_WRITE, "p")):
        text = stage_space(query, statements=agent)
        assert f"ON CREATE SET {var}.space = $userId," in text
        assert f"WHERE {var}.space = $userId" in text
        assert ("e.space = 'org:'" if agent else "e.space = $userId") in text
    for query in (Q.GdsGraph.PROJECT_USER_ANALYSIS, Q.GdsGraph.PROJECT_USER_ANALYSIS_FEATURES):
        text = stage_space(query, statements=agent)
        assert "{userId: $userId}" not in text and "userId = $userId" not in text
        assert ("UNION ALL" in text) == (not agent)
        if agent:
            assert "MATCH (s:Statement {space: $userId})" in text
            assert "t:Statement|Entity|Message AND t.space = 'org:'" in text
        else:
            assert "MATCH (s:Entity {space: $userId})" in text
            assert "t:Entity AND t.space = $userId" in text
