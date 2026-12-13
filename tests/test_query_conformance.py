"""Every query constant in `neo4j_agent_memory.queries` runs on both backends,
returns what it should, and returns the same on both.

Constants are discovered, not listed (`tests/support/query_catalog.py`). Each `$parameter`
gets its value from SAMPLES there by name, so a new constant needs nothing here unless it introduces a
parameter name that no earlier constant used; the test then fails and names it.

The run order: the writes that build data (twice, so a write that needs another
write's rows finds them), then every read, then the writes that remove or merge
data. EXPECTED states what the main reads return; the cross-engine test
compares every deterministic read's rows between Neo4j and Relate.
"""

from __future__ import annotations

import re

import pytest

from conftest import open_neo4j
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory import setup
from neo4j_agent_memory.stores import RelateStore
from support.fulltext import bound
from support.query_catalog import QUERY_NAMES, SAMPLES, built_queries, parameters
from support.query_run import T0, is_read, run_all

def test_queries_are_discovered():
    assert "META_READ" in QUERY_NAMES and "MESSAGE_FULLTEXT_PAGED" in QUERY_NAMES
    assert not any(name.startswith("_") for name in QUERY_NAMES)


def test_every_parameter_has_a_sample_value():
    missing = {name: sorted(parameters(getattr(Q, name)) - SAMPLES.keys()) for name in QUERY_NAMES}
    missing = {name: params for name, params in missing.items() if params}
    assert not missing, f"add sample values to SAMPLES for: {missing}"


FORBIDDEN = {
    "APOC": re.compile(r"\bapoc\.", re.I),
    "elementId": re.compile(r"\belementId\s*\(", re.I),
    "CALL IN TRANSACTIONS": re.compile(r"\bIN\s+TRANSACTIONS\b", re.I),
    "db.index procedures (use SEARCH)": re.compile(r"\bdb\.index\.", re.I),
    "unbounded variable-length path": re.compile(r"\*\s*\]|\*\s*\d*\s*\.\.\s*\]"),
    # A quantifier is written straight after the group's parenthesis; the
    # query module writes arithmetic with spaces (`coalesce(x, 0) + 1`).
    "unbounded quantified path": re.compile(r"\)[+*]|\{\s*\d*\s*,\s*\}"),
    "id() function": re.compile(r"(?<![.\w])id\s*\("),
}


@pytest.mark.parametrize(
    "cypher",
    ["MATCH ((a)-->(b))+ RETURN a", "MATCH ((a)-->(b))* RETURN a", "MATCH ((a)-->(b)){1,} RETURN a",
     "MATCH (a)-[*]->(b) RETURN a", "MATCH (a)-[*2..]->(b) RETURN a", "MATCH (a) RETURN elementId(a)"],
)
def test_the_portable_subset_rules_catch_what_they_are_for(cypher):
    assert any(pattern.search(cypher) for pattern in FORBIDDEN.values())


@pytest.mark.parametrize("name", QUERY_NAMES)
def test_query_stays_in_the_portable_subset(name):
    cypher = getattr(Q, name)
    broken = [rule for rule, pattern in FORBIDDEN.items() if pattern.search(cypher)]
    assert not broken, f"{name} uses {broken}"


@pytest.mark.parametrize("name", sorted(built_queries()))
def test_built_queries_stay_in_the_portable_subset(name):
    broken = [rule for rule, pattern in FORBIDDEN.items() if pattern.search(built_queries()[name])]
    assert not broken, f"{name} uses {broken}"


def ids(rows):
    return [row["id"] for row in rows]


def first(rows):
    assert rows, "no rows"
    return rows[0]


def kept(rows):
    """The rows a statement in the paged shape (`*_PAGED`) kept: its one row's `rows`."""
    assert len(rows) == 1 and set(rows[0]) == {"pageSize", "rows"}, rows
    return rows[0]["rows"]


# What the main reads return over the seed plus the building writes. Every
# read not listed here must still run; the reads listed must return this.
EXPECTED = {
    "META_READ": lambda r: first(r)["schemaVersion"] == 1,
    "ANY_DATA": lambda r: r == [{"found": 1}],
    "SHOW_INDEXES": lambda r: {"idx_message_embedding", "idx_message_fulltext"} <= {x["name"] for x in r},
    "SHOW_VECTOR_INDEXES": lambda r: "idx_message_embedding" in {x["name"] for x in r},
    "COUNT_MESSAGES_MISSING_USER": lambda r: r == [{"n": 0}],  # m2 was backfilled; m3's conversation is shared
    "COUNT_EMPTY_USER_CONVERSATION": lambda r: r == [{"n": 0}],
    "COUNT_EMPTY_USER_MESSAGE": lambda r: r == [{"n": 0}],
    "COUNT_EMPTY_USER_ENTITY": lambda r: r == [{"n": 0}],
    "COUNT_EMPTY_USER_TRACE": lambda r: r == [{"n": 0}],
    "MESSAGES_BY_ID": lambda r: sorted(ids(r)) == ["m1", "m9"],
    "CONVERSATION_GET": lambda r: [(x["id"], x["userId"], x["messageCount"]) for x in r] == [("c-alice", "alice", 3)],
    "CONVERSATION_MESSAGES": lambda r: ids(r) == ["m1", "m2", "m9"],
    "CONVERSATION_RECENT_MESSAGES": lambda r: ids(r) == ["m1", "m2", "m9"],
    # Only conversations with messages, the earliest message's time, unsorted (the caller sorts).
    "CONVERSATION_STARTS": lambda r: [(x["id"], x["startedAt"]) for x in r] == [("c-alice", T0.replace(hour=10))],
    "CONVERSATIONS_LIST": lambda r: [(x["id"], x["messageCount"]) for x in r] == [("c-alice", 3)],
    "MESSAGE_FIND": lambda r: ids(r) == ["m1"],
    "ENTITY_BY_KEY": lambda r: ids(r) == ["e1"],
    "ENTITY_BY_ID": lambda r: [(x["id"], x["name"], x["description"]) for x in r] == [("e1", "Grace", "an engineer")],
    "ENTITIES_BY_NAME": lambda r: ids(r) == ["e1"],
    "RELATIONSHIP_GET": lambda r: [(x["id"], x["type"], x["predicate"], x["properties"]["confidence"]) for x in r] == [("r1", "WORKS_AT", None, 0.9)],
    "ENTITY_RELATIONSHIPS": lambda r: sorted((x["type"], x["predicate"], x["outgoing"], x["otherId"]) for x in r)
    == [("KNOWS", None, False, "e3"), ("RELATED_TO", "employed_by", True, "e2"), ("WORKS_AT", None, True, "e2")],
    "RELATED_ENTITIES": lambda r: [(x["id"], x["name"]) for x in r] == [("e2", "Acme"), ("e3", "Grace Hopper")],
    "STATEMENTS_BY_ID": lambda r: [(x["id"], sorted(x["labels"]), x["text"]) for x in r] == [("st-1", ["Fact", "Statement"], "the budget is 6200")],
    "TRACE_GET": lambda r: [(x["id"], x["sessionId"], x["outcome"], x["success"]) for x in r] == [("t1", "session-1", "done", True)],
    "STEP_GET": lambda r: [(x["id"], x["traceId"], x["stepNumber"], x["reasoning"]) for x in r] == [("step-1", "t1", 1, "add it up")],
    "TOOL_CALL_GET": lambda r: [(x["id"], x["stepId"], x["toolName"], x["durationMs"]) for x in r] == [("tc-1", "step-1", "calculator", 3)],
    "TRACE_STEPS": lambda r: [(x["id"], [c["id"] for c in x["toolCalls"]]) for x in r] == [("step-1", ["tc-1"])],
    "TRACES_LIST": lambda r: ids(r) == ["t1"],
    "TOOL_STATS": lambda r: [(x["name"], x["totalCalls"], x["successfulCalls"], x["failedCalls"]) for x in r] == [("calculator", 1, 1, 0)],
    "MESSAGE_VECTOR_SEARCH_USER": lambda r: ids(r)[0] == "m1" and sorted(ids(r)) == ["m1", "m2", "m9"],
    "MESSAGE_VECTOR_SEARCH_USER_CONVERSATION": lambda r: ids(r)[0] == "m1" and sorted(ids(r)) == ["m1", "m2", "m9"],
    "MESSAGE_VECTOR_SEARCH_SHARED": lambda r: ids(r) == ["m3"],
    "MESSAGE_VECTOR_SEARCH_SHARED_CONVERSATION": lambda r: r == [],  # c-alice holds no shared message
    "MESSAGE_FULLTEXT_PAGED": lambda r: sorted(ids(kept(r))) == ["m1", "m2", "m9"],
    "STATEMENT_VECTOR_SEARCH_USER": lambda r: ids(r) == ["st-1"],
    "STATEMENT_VECTOR_SEARCH_SHARED": lambda r: r == [],
    "STATEMENT_FULLTEXT_PAGED": lambda r: ids(kept(r)) == ["st-1"],
    "ENTITY_VECTOR_SEARCH_USER": lambda r: ids(r) == ["e1"],  # e2 has no embedding
    "ENTITY_VECTOR_SEARCH_SHARED": lambda r: r == [],
    "ENTITY_FULLTEXT_SEARCH": lambda r: r == [],  # neither entity says "budget"
    "ENTITY_FULLTEXT_PAGED": lambda r: r == [{"pageSize": 0, "rows": []}],
    "TRACE_VECTOR_SEARCH_USER": lambda r: ids(r) == ["t1"],
    "TRACE_VECTOR_SEARCH_SHARED": lambda r: r == [],
    # WORKS_AT, RELATED_TO and SAME_AS to e2, EXTRACTED_FROM to m1 and m9; the seed's KNOWS and copied WORKS_AT from e3.
    "USER_EDGES_FROM_ENTITY": lambda r: sorted((x["source"], x["target"]) for x in r)
    == [("e1", "e2"), ("e1", "e2"), ("e1", "e2"), ("e1", "m1"), ("e1", "m9"), ("e3", "e1"), ("e3", "e2"), ("e5", "m1")],
    # STATEMENT_SOURCES_WRITE and ABOUT_WRITE linked st-1 to m1 and e1.
    # And the seed's property fact pf-1, ABOUT e4 and EXTRACTED_FROM m2; and reconciliation's
    # links (st-1 SUPERSEDED_BY pf-1, pf-1 CONTRADICTS st-d).
    "USER_EDGES_FROM_STATEMENT": lambda r: sorted((x["source"], x["target"]) for x in r)
    # CHOSE_WRITE and REJECTED_WRITE linked st-1 to e1 too (the shared `links` sample); st-d governed by rule-1.
    # dec-r (DECISION_RECORD's override) is based on m1 and st-1 and follows st-d (ADR 0098).
    == [("dec-r", "m1"), ("dec-r", "st-1"), ("dec-r", "st-d"), ("pf-1", "e4"), ("pf-1", "m2"), ("pf-1", "st-d"), ("st-1", "e1"),
        ("st-1", "e1"), ("st-1", "e1"), ("st-1", "m1"), ("st-1", "pf-1"), ("st-d", "rule-1")],
    "DECISION_EXISTING": lambda r: [(sorted(x["labels"]), x["userId"], x["origin"], x["distilled"]) for x in r]
    == [(["Decision", "Statement"], "alice", None, 0)],
    "DECISIONS_BY_ID": lambda r: [(x["id"], x["chosen"]) for x in r] == [("dec-r", "the bus"), ("st-d", "the train")],
    "DECISION_LINKS": lambda r: [(x["type"], x["targetId"], x["method"]) for x in r] == [("HAS_PRECEDENT", "st-d", "explicit")],
    # get_precedents' legs (ADR 0256): each hit with its decision's fields and its links (the
    # precedent and rule edges `Decision.from_row` joins, and the grounding `recall` renders).
    # No decision of the seed has an embedding (tests/test_reasoning_decisions.py runs them over some that do).
    "DECISION_VECTOR_SEARCH_USER": lambda r: r == [],
    "DECISION_VECTOR_SEARCH_SHARED": lambda r: r == [],
    "DECISION_FULLTEXT_PAGED": lambda r: [(x["id"], x["chosen"], sorted((y["type"], y["targetId"]) for y in x["links"]))
                                          for x in kept(r)] == [("st-d", "the train", [("GOVERNED_BY", "rule-1"),
                                                                                       ("GROUNDED_IN", "as-g")])],
    "OWNED_STATEMENTS": lambda r: sorted(x["id"] for x in r) == ["st-1"],
    "OWNED_MESSAGES": lambda r: sorted(x["id"] for x in r) == ["m1", "m9"],
    "USER_EDGES_FROM_MESSAGE": lambda r: sorted((x["source"], x["target"]) for x in r) == [("m1", "e1"), ("m1", "e4"), ("m2", "e3")],
    "SNAPSHOT_COUNT_NODES": lambda r: first(r)["n"] > 0,
    "SNAPSHOT_COUNT_RELATIONSHIPS": lambda r: first(r)["n"] > 0,
    # The write path. m1 to m3 were seeded without an index; only m9 has one.
    "FLUSH_CONVERSATIONS": lambda r: [(x["id"], x["userId"], x["lastIndex"], x["messages"]) for x in r] == [("c-alice", "alice", 0, 1)],
    "FLUSH_SCOPED_CONVERSATIONS": lambda r: [(x["id"], x["userId"], x["lastIndex"], x["messages"]) for x in r]
    == [("c-alice", "alice", 0, 1)],
    "STAGE_CONVERSATION": lambda r: [(x["id"], x["userId"]) for x in r] == [("c-alice", "alice")],
    "UNINDEXED_MESSAGES": lambda r: r == [{"n": 3}],
    "UNINDEXED_MESSAGES_IN_SCOPE": lambda r: r == [{"n": 2}],
    "STAGE_CURSORS": lambda r: [(x["id"], x["userId"], x["throughId"], x["skipped"]) for x in r]
    == [("stage:probe:c-alice", "alice", "m9", ["0:m0 to 0:m0: an error"]), ("stage:probe:c-shared", None, "m3", None)],
    "PENDING_MESSAGES": lambda r: [(x["id"], x["index"]) for x in r] == [("m9", 0)],
    "MESSAGES_BEFORE": lambda r: ids(r) == ["m9"],
    "MESSAGES_THROUGH_COUNT": lambda r: r == [{"n": 1}],
    "CURSORS_IN_SCOPE": lambda r: r == [{"n": 1}],
    "SNAPSHOT_CURSORS_READ": lambda r: [(x["id"], x["props"]["stage"]) for x in r]
    == [("stage:probe:c-alice", "probe"), ("stage:probe:c-shared", "probe")],
    "STATEMENTS_OF_MESSAGES": lambda r: [(x["id"], x["messageId"], x["text"]) for x in r] == [("st-1", "m1", "the budget is 6200")],
    "MENTIONED_ENTITIES": lambda r: [(x["messageId"], x["entityId"]) for x in r] == [("m1", "e1"), ("m1", "e4")],
    # Entity extraction and resolution.
    "ENTITIES_BY_KEYS": lambda r: [(x["key"], x["id"], x["embedded"], x["mergedInto"]) for x in r]
    == [("alice|person|grace", "e1", True, None)],
    "RESOLVE_WORK": lambda r: r == [],  # m1 and m2 have no index; m9 mentions nothing
    "RESOLVE_ENTITY": lambda r: [(x["id"], x["normName"], x["hasNameEmbedding"]) for x in r] == [("e1", "grace", False)],
    "RESOLVE_ENTITIES_BY_IDS": lambda r: ids(r) == ["e1", "e2", "e3"],
    # alice's live entities; e4 is e3's tombstone at read time, so it is left out.
    "RESOLVE_USER_ENTITIES": lambda r: ids(r) == ["e1", "e2", "e3", "e5"],
    "RESOLVE_TOMBSTONES": lambda r: ids(r) == ["e4"],
    # ENTITIES_EXTRACT_WRITE matched e1 (written by ENTITIES_WRITE first), so marked none;
    # ENTITY_EXPLICIT_WRITE clears the marker in any case.
    "RESOLVE_ORIGINS": lambda r: [(x["id"], x["origin"]) for x in r] == [("e1", None), ("e2", None), ("e3", None)],
    "RESOLVE_ALIAS_CANDIDATES": lambda r: ids(r) == ["e3"],
    "RESOLVE_NORM_CANDIDATES": lambda r: ids(r) == ["e3"],
    "RESOLVE_FULLTEXT_CANDIDATES": lambda r: ids(r) == ["e3"],
    "ENTITY_NAME_VECTOR_SEARCH_USER": lambda r: [(x["id"], round(x["score"], 4)) for x in r] == [("e3", 1.0)],
    "ENTITY_NAME_VECTOR_SEARCH_SHARED": lambda r: r == [],
    "SAME_AS_BETWEEN": lambda r: [(x["otherId"], x["outgoing"], x["status"]) for x in r] == [("e2", True, "pending")],
    "RESOLVE_EXCERPTS": lambda r: ids(r) == ["m2", "m1"],
    # Conversation keys (ADR 0154): the same reads over EXTRACTED_FROM. e1 was derived from
    # m1 and m9 (m9, the one message with an index, is in the unit's range), e5 from m1; e3 counts its
    # own mention (m2) and its tombstone e4's (m1).
    "RESOLVE_WORK_EXTRACTED": lambda r: [(x["id"], x["first"], x["normName"]) for x in r] == [("e1", 0, "grace")],
    "EXTRACTED_ENTITIES": lambda r: [(x["messageId"], x["entityId"]) for x in r] == [("m1", "e1"), ("m1", "e5"),
                                                                                       ("m9", "e1")],
    "RESOLVE_SOURCE_EXCERPTS": lambda r: ids(r) == ["m9", "m1"],
    "ENTITY_SOURCE_COUNTS": lambda r: [(x["id"], x["n"]) for x in r] == [("e1", 2), ("e2", 0), ("e3", 2)],
    # The context sections. st-1 has no saidAt and no Preference exists, so the block is empty.
    "CONTEXT_STATEMENT_VECTOR_SEARCH_USER": lambda r: [(x["id"], x["eventDate"]) for x in r] == [("rule-1", None), ("st-1", None)],
    "CONTEXT_STATEMENT_VECTOR_SEARCH_SHARED": lambda r: r == [],
    "CONTEXT_STATEMENT_FULLTEXT_SEARCH": lambda r: ids(r) == ["st-1"],
    "CONTEXT_STATEMENT_FULLTEXT_PAGED": lambda r: ids(kept(r)) == ["st-1"],
    "STANDING_STATEMENTS_USER": lambda r: r == [],
    "STANDING_STATEMENTS_SHARED": lambda r: r == [],
    "STATEMENT_SOURCE_MESSAGES": lambda r: [(x["statementId"], x["messageId"]) for x in r] == [("st-1", "m1")],
    # m1 names e1 and e4, a tombstone of e3, which is read through to e3.
    "MESSAGE_ENTITIES": lambda r: sorted((x["sourceId"], x["entityId"]) for x in r) == [("m1", "e1"), ("m1", "e3")],
    "STATEMENT_ENTITIES": lambda r: [(x["sourceId"], x["entityId"]) for x in r] == [("st-1", "e1")],
    "CONTEXT_ENTITIES": lambda r: sorted(ids(r)) == ["e1", "e2", "e3"],
    "CONTEXT_ENTITY_RELATIONS": lambda r: sorted((x["entityId"], x["type"], x["outgoing"], x["otherId"]) for x in r) == [
        ("e1", "KNOWS", False, "e3"), ("e1", "RELATED_TO", True, "e2"), ("e1", "WORKS_AT", True, "e2"),
        ("e2", "RELATED_TO", False, "e1"), ("e2", "WORKS_AT", False, "e1"), ("e2", "WORKS_AT", False, "e3"),
        ("e3", "KNOWS", True, "e1"), ("e3", "WORKS_AT", True, "e2")],
    # pf-1, a property fact about e3's tombstone e4, is read through to e3: an entity's
    # extracted properties reach the Entities section as statements about it (ADR 0081).
    "CONTEXT_ENTITY_STATEMENTS_USER": lambda r: sorted((x["entityId"], x["id"]) for x in r) == [("e1", "st-1"), ("e3", "pf-1")],
    "CONTEXT_ENTITY_STATEMENTS_SHARED": lambda r: r == [],
    # m1 reaches two anchors (e1, and e3 through its tombstone e4); m2 one.
    "ANCHORED_MESSAGES_USER": lambda r: [(x["id"], x["score"]) for x in r] == [("m1", 2.0), ("m2", 1.0)],
    "ANCHORED_MESSAGES_SHARED": lambda r: r == [],
    "ANCHORED_STATEMENTS_USER": lambda r: [(x["id"], x["score"]) for x in r] == [("pf-1", 1.0), ("st-1", 1.0)],
    "ANCHORED_STATEMENTS_SHARED": lambda r: r == [],
    # Property facts (pf-1, about e3's tombstone e4, from m2).
    "STATEMENTS_OF_MESSAGES_EXCEPT_PROPERTIES": lambda r: [(x["id"], x["messageId"]) for x in r] == [("st-1", "m1")],
    "PROPERTY_FACTS_OF_MESSAGES": lambda r: ids(r) == ["pf-1"],
    "PROPERTY_FACTS_OF_ENTITIES_USER": lambda r: [(x["entityId"], x["factId"], x["predicate"], x["object"]) for x in r]
    == [("e3", "pf-1", "employer", " Acme ")],
    "PROPERTY_FACTS_OF_ENTITIES_SHARED": lambda r: r == [],
    "RESOLVE_PROPERTY_CANDIDATES_USER": lambda r: ids(r) == ["e3"],
    "RESOLVE_PROPERTY_CANDIDATES_SHARED": lambda r: r == [],
    "RESOLVE_PROPERTY_WORK": lambda r: r == [],  # m1 and m2 have no index
    # Reconciliation and its read side.
    "LAST_MESSAGE": lambda r: [(x["id"], x["index"]) for x in r] == [("m9", 0)],
    "RECONCILE_WORK": lambda r: r == [],  # m9 is the only indexed message, and nothing is derived from it
    "RECONCILE_WORK_OF_MESSAGES": lambda r: [(x["id"], x["sourceId"]) for x in r] == [("st-1", "m1")],
    "RECONCILE_STATEMENTS": lambda r: [(x["id"], x["sourceId"], x["superseded"]) for x in r] == [("st-1", "m1", True)],
    "RECONCILE_SLOT_CANDIDATES_USER": lambda r: r == [],  # pf-1 is a property fact, left out
    "RECONCILE_SLOT_CANDIDATES_SHARED": lambda r: r == [],
    "RECONCILE_KIND_CANDIDATES_USER": lambda r: r == [],
    "RECONCILE_KIND_CANDIDATES_SHARED": lambda r: r == [],
    "RECONCILE_KIND_CANDIDATES_OF_IDS_USER": lambda r: r == [],
    "RECONCILE_KIND_CANDIDATES_OF_IDS_SHARED": lambda r: r == [],
    "RECONCILE_DECIDED_BETWEEN": lambda r: [(x["a"], x["b"], x["type"], x["prompt"]) for x in r]
    == [("st-1", "pf-1", "SUPERSEDED_BY", "reconcile-v1")],
    "CONTEXT_STATEMENTS_BY_ID": lambda r: ids(r) == ["st-1"],
    "CLOSED_STATEMENTS": lambda r: ids(r) == ["st-1"],  # superseded by pf-1 through a closed link
    "STATEMENT_SUPERSESSION": lambda r: [(x["supersededId"], x["replacedOn"], x["id"]) for x in r]
    == [("st-1", T0.replace(hour=11), "pf-1")],
    "STATEMENT_CONTRADICTIONS": lambda r: [(x["earlierId"], x["laterId"]) for x in r] == [("pf-1", "st-d")],
    "STATEMENT_VECTOR_SEARCH_CURRENT_USER": lambda r: r == [],  # st-1 is superseded
    "STATEMENT_VECTOR_SEARCH_CURRENT_SHARED": lambda r: r == [],
    "CURRENT_STATEMENT_FULLTEXT_PAGED": lambda r: kept(r) == [],
    # Summaries.
    "CONVERSATION_OBSERVATIONS": lambda r: [(x["id"], x["sourceMsgIds"], x["startIndex"]) for x in r] == [("o-1", ["m1"], 0)],
    "CONVERSATION_LIVE_REFLECTIONS": lambda r: [(x["id"], x["sourceObsIds"], x["inputKey"]) for x in r] == [("r-1", ["o-1"], "k1")],
    "SUMMARY_NODES_USER": lambda r: sorted((x["conversationId"], x["id"]) for x in r) == [("c-alice", "o-1"), ("c-alice", "r-1")],
    "SUMMARY_NODES_SHARED": lambda r: r == [],
    "USER_REFLECTIONS": lambda r: [(x["userId"], x["id"], x["kind"], x["sourceIds"]) for x in r] == [("alice", "r-u", "period", ["r-1", "o-1"])],
    "OUTLINE_USER_SUMMARIES": lambda r: [(x["id"], x["kind"], x["content"]) for x in r] == [("r-u", "period", "a period")],
    # Rows 14, 6, 15 and 8. COMMUNITIES_WRITE grouped e1 and e3 as cm-1, and
    # COMMUNITY_SUMMARY_WRITE summarised it.
    "COMMUNITY_USER_SIZES": lambda r: "alice" in [x["userId"] for x in r],
    "COMMUNITY_RUNS": lambda r: [(x["userId"], x["id"], x["runHash"]) for x in r] == [("alice", "cm-1", "run-hash")],
    "COMMUNITY_MEMBERS": lambda r: [(x["communityId"], x["id"]) for x in r] == [("cm-1", "e1"), ("cm-1", "e3")],
    "COMMUNITY_SUMMARY_CANDIDATES": lambda r: [(x["id"], x["size"], x["summaryInputHash"]) for x in r] == [("cm-1", 2, "input-hash")],
    "COMMUNITY_SUMMARY_TARGETS": lambda r: r == [],
    "ENTITY_COMMUNITIES": lambda r: [(x["entityId"], x["communityId"]) for x in r] == [("e1", "cm-1"), ("e3", "cm-1")],
    "COMMUNITY_OTHER_MEMBERS": lambda r: [(x["communityId"], x["id"]) for x in r] == [("cm-1", "e3")],
    "COMMUNITY_SUMMARIES_READ": lambda r: [(x["id"], x["name"], x["summary"]) for x in r]
    == [("cm-1", "Grace and her work", "Grace works at Acme.")],
    "COMMUNITY_LARGEST": lambda r: ids(r) == ["cm-1"],
    "SPREAD_NEIGHBOURS": lambda r: [(x["seedId"], x["entityId"]) for x in r] == [("e1", "e2"), ("e1", "e3")],
    # e3 is named by m2 and, through its tombstone e4, by m1.
    "ENTITY_LINK_COUNTS_USER": lambda r: {x["entityId"]: x["messages"] for x in r}["e3"] == 2,
    "SPREAD_MESSAGE_LINKS_USER": lambda r: [(x["id"], x["entityId"]) for x in r] == [("m1", "e1"), ("m1", "e3"), ("m2", "e3")],
    "SPREAD_MESSAGE_LINKS_SHARED": lambda r: r == [],
    "LEG_MESSAGES_BY_ID": lambda r: sorted(ids(r)) == ["m1", "m9"],
    "LEG_STATEMENTS_BY_ID": lambda r: ids(r) == ["st-1"],
    # Reasoning memory as context: t1 is completed, with one step and its call.
    "CONTEXT_TRACES_USER": lambda r: [(x["id"], x["success"]) for x in r] == [("t1", True)],
    "CONTEXT_TRACES_SHARED": lambda r: r == [],
    "TRACES_STEPS": lambda r: [(x["traceKey"], x["id"], [c["id"] for c in x["toolCalls"]]) for x in r] == [("t1", "step-1", ["tc-1"])],
    # Procedural and decision memory (rows 9, 17, 18).
    "LEARN_TRACES_USER": lambda r: [(x["id"], x["steps"]) for x in r] == [("t1", 1)],
    "LEARN_TRACES_SHARED": lambda r: r == [],
    # A current judged failure with no recorded success is read; a stale one is not; nor is
    # one on a trace whose success is recorded.
    "LEARN_TRACES_JUDGED_USER": lambda r: [(x["id"], x["success"], x["judgedVerdict"], x["judgedReason"]) for x in r]
    == [("tj-1", None, "failed", "Not done: tj-1"), ("tj-2", None, None, None), ("tj-3", True, None, None)],
    "LEARN_TRACES_JUDGED_SHARED": lambda r: r == [],
    "LEARN_SKILLS": lambda r: [(x["id"], x["versionId"], x["members"], x["versions"], x["laterSuccesses"]) for x in r]
    == [("sk-1", "sv-1", ["t1"], 1, 1)],
    "RECALL_SKILL_VECTOR_PAGED": lambda r: [(x["id"], x["versionId"]) for x in kept(r)] == [("sk-1", "sv-1")],
    "RECALL_SKILL_FULLTEXT_PAGED": lambda r: ids(kept(r)) == ["sk-1"],
    "RECALL_SKILL_STEPS": lambda r: [(x["id"], x["tool"], sorted(x["groundedTraces"])) for x in r] == [("ss-1", "calculator", ["t1", "t1"])],
    "RECALL_SKILL_COMPONENTS": lambda r: [(x["id"], x["kind"]) for x in r] == [("sc-1", "anti_pattern")],
    "RECALL_SKILL_MEMBERS": lambda r: [(x["versionId"], x["traceId"], x["success"]) for x in r] == [("sv-1", "t1", True)],
    "RECALL_STATEMENT_LINKS": lambda r: [(x["statementId"], x["type"], x["targetId"]) for x in r]
    == [("rule-1", "GROUNDED_IN", "tc-g"), ("st-d", "GOVERNED_BY", "rule-1"), ("st-d", "GROUNDED_IN", "as-g")],
    "RECALL_DECISIONS": lambda r: [(x["id"], x["chosen"]) for x in r] == [("st-d", "the train")],
    "DECISIONS_UNCHECKED_USER": lambda r: r == [],  # PRECEDENTS_WRITE checked st-d
    "TOOLS_KNOWN": lambda r: r == [{"name": "calculator", "known": True}],
    "GROUNDING_TOOL_CALLS_USER": lambda r: [(x["id"], x["status"]) for x in r] == [("tc-1", "success")],
    "LEARNED_DECISIONS_OF_TRACES": lambda r: r == [],
    # Resolution's graph-analytics parts: written on live entities only (e4 is e3's tombstone), read through tombstones.
    "USER_SAME_AS_LINKS": lambda r: [(x["a"], x["b"], x["status"]) for x in r] == [("e1", "e2", "pending")],
    "NEIGHBOURHOOD_OF": lambda r: [(x["id"], x["v"]) for x in r] == [("e3", [0.6, 0.8])],
    "USER_SUGGESTIONS": lambda r: [(x["a"], x["b"], x["common"]) for x in r] == [("e1", "e3", 2)],
    "BRIDGE_ENTITY_CONVERSATIONS": lambda r: [x["entityId"] for x in r] == ["e1", "e3", "e4"],
    "BRIDGE_OF_MESSAGES": lambda r: r == [{"id": "m1", "value": 0.75}],
}

# Engine-specific output, or scores on no fixed scale, left out of the comparison.
NOT_COMPARED = {"SHOW_INDEXES", "SHOW_VECTOR_INDEXES"}


def test_every_expectation_names_a_read():
    assert set(EXPECTED) <= {name for name in QUERY_NAMES if is_read(getattr(Q, name))}


async def test_every_query_runs_and_returns_what_it_should(store, config):
    results, failures = await run_all(store, config)
    assert not failures, failures
    wrong = {}
    for name, check in EXPECTED.items():
        try:
            ok = check(results[name]) is True  # a check passes by returning True, nothing else
        except (AssertionError, KeyError, IndexError, TypeError):
            ok = False
        if not ok:
            wrong[name] = results[name]
    assert not wrong, wrong
    # The removing writes ran last and removed the scope's conversation and messages.
    assert await store.read(Q.MESSAGES_BY_ID, {"ids": ["m1", "m2", "m9"], "userId": "alice"}) == []
    assert await store.read(Q.CONVERSATION_GET, {"conversationId": "c-alice", "userId": "alice"}) == []
    # ENTITY_MERGE merged e1 into e2, and its reduce(...) moved e1's name into e2's aliases.
    merged = await store.read(Q.ENTITY_BY_ID, {"entityId": "e1", "userId": "alice"})
    target = await store.read(Q.ENTITY_BY_ID, {"entityId": "e2", "userId": "alice"})
    assert [(x["mergedInto"], y["aliases"]) for x, y in zip(merged, target)] == [("e2", ["Grace"])]
    # DELETE_SCOPE_CURSORS and CURSORS_RESET removed alice's cursor and left the shared one, the schema
    # record and the evidence records, which belong to no user.
    left = await store.read("MATCH (p:PipelineMeta) RETURN p.id AS id ORDER BY id", {})
    # The completed erasure record remains, without the pending cursor.
    assert ids(left) == ["evidence:probe", "forget:alice", "outbox-counter", "schema", "stage:probe:c-shared", "store"]
    # Running the same journal append twice cannot replace an existing operation.
    assert await store.read("MATCH (j:JournalEntry) RETURN j.id AS id, j.seq AS seq", {}) == [
        {"id": "test-entry", "seq": 1}]
    # DECISIONS_WRITE wrote its own sample as alice's Statement:Decision; it has no conversation, so it stays.
    # MENTION_COUNTS_WRITE_USER counted e3's own mention (m2) and its tombstone's (m1).
    counts = await store.read("MATCH (e:Entity) WHERE e.id IN ['e1', 'e2', 'e3'] RETURN e.id AS id, e.mentionCount AS n ORDER BY id", {})
    assert [(x["id"], x["n"]) for x in counts] == [("e1", 1), ("e2", 0), ("e3", 2)]
    # Removing the messages kept the relations derived from them, with their sourceMessages
    # (m1 from EXTRACTED_RELATIONSHIPS_WRITE, m9 from MERGED_RELATION_SOURCES_WRITE; ADR 0078
    # was rejected); DELETE_MERGED_RELATIONS removed the copy on e3.
    edges = await store.read("MATCH (s:Entity)-[r]->(t:Entity) WHERE type(r) IN ['KNOWS', 'WORKS_AT'] "
                             "RETURN s.id AS s, type(r) AS type, t.id AS t, r.sourceMessages AS src ORDER BY s, type", {})
    assert [(x["s"], x["type"], x["t"], x["src"]) for x in edges] == [
        ("e1", "WORKS_AT", "e2", ["m1", "m9"]), ("e3", "KNOWS", "e1", ["m1"])]
    # e5, derived from m1 alone, and its alias are kept; DELETE_UNMERGED_ALIASES removed the
    # alias RESOLVE_ALIASES_WRITE gave e3; ENTITY_UNMERGE made e4 live again.
    assert await store.read("MATCH (e:Entity {id: 'e5'}) RETURN e.id AS id", {}) == [{"id": "e5"}]
    assert await store.read("MATCH (a:Alias) RETURN a.norm AS norm", {}) == [{"norm": "old name"}]
    unmerged = await store.read("MATCH (e:Entity {id: 'e4'}) RETURN e.mergedInto AS m, e.mergedAt AS at", {})
    assert unmerged == [{"m": None, "at": None}]
    described = await store.read("MATCH (e:Entity {id: 'e2'}) RETURN e.description AS d, e.embedding AS v", {})
    assert described == [{"d": "a company", "v": None}]
    sameas = await store.read("MATCH (:Entity {id: 'e1'})-[r:SAME_AS]->(:Entity {id: 'e2'}) RETURN r.status AS s, r.createdAt AS c", {})
    assert sameas == [{"s": "pending", "c": SAMPLES["now"]}]
    decision = await store.read("MATCH (s:Decision {id: 'st-d'}) RETURN labels(s) AS labels, s.userId AS userId, "
                                "s.alternatives AS alternatives", {})
    assert [(sorted(x["labels"]), x["userId"], x["alternatives"]) for x in decision] == [
        (["Decision", "Statement"], "alice", ["the plane"])]


def canonical_value(key, v):
    """A value both engines should agree on: floats rounded, label lists sorted."""
    if isinstance(v, float):
        return round(v, 4)
    if isinstance(v, list):
        items = [canonical_value(None, x) for x in v]
        # A list of maps is a collection the statement does not order (`links`), so its rows are
        # compared as a set; a list of values (an alternative's spellings, an entity's aliases) keeps its order.
        if items and all(isinstance(item, dict) for item in items):
            return sorted(items, key=repr)
        return sorted(items, key=repr) if key in ("labels", "sourceLabels", "targetLabels") else items
    if isinstance(v, dict):
        return {k: canonical_value(k, x) for k, x in sorted(v.items())}
    return v


def canonical(name: str, rows: list[dict]):
    """Rows in a form both engines should agree on: fulltext scores (no fixed
    scale) dropped, other floats rounded, label lists sorted, row order kept
    only where the query orders it."""
    if name.endswith("_FULLTEXT_PAGED"):  # one row: the page size, and the kept rows, unordered, without scores
        return [{"pageSize": row["pageSize"], "rows": sorted(canonical_rows(row["rows"], fulltext=True), key=repr)}
                for row in rows]
    fulltext = "FULLTEXT" in name
    out = canonical_rows(rows, fulltext=fulltext)
    return out if not fulltext and "ORDER BY" in getattr(Q, name) else sorted(out, key=repr)


def canonical_rows(rows: list[dict], *, fulltext: bool) -> list:
    """Rows with their values made comparable (`canonical_value`), a fulltext score left out."""
    return [{k: canonical_value(k, v) for k, v in sorted(row.items()) if not (fulltext and k == "score")} for row in rows]


async def test_every_deterministic_read_returns_the_same_on_both_engines(tmp_path, config):
    neo4j = await open_neo4j()
    relate = await RelateStore.open(tmp_path / "store.rl")
    try:
        on_neo4j, neo4j_failures = await run_all(neo4j, config)
        on_relate, relate_failures = await run_all(relate, config)
    finally:
        await neo4j.close()
        await relate.close()
    assert not neo4j_failures and not relate_failures, (neo4j_failures, relate_failures)
    differ = {
        name: (canonical(name, on_neo4j[name]), canonical(name, on_relate[name]))
        for name in on_neo4j
        if name not in NOT_COMPARED and canonical(name, on_neo4j[name]) != canonical(name, on_relate[name])
    }
    assert not differ, differ


# The read path's fulltext statements (ADR 0228): one row with the index's page size, also when the
# page is full and no row of it passes the scope's filter, and when nothing matches.
PAGED = {
    "MESSAGE_FULLTEXT_PAGED": ("Message", {"content": "budget"}, {"conversationId": None}),
    "STATEMENT_FULLTEXT_PAGED": ("Statement:Fact", {"text": "budget"}, {"label": "Fact", "category": None}),
    "CURRENT_STATEMENT_FULLTEXT_PAGED": ("Statement:Fact", {"text": "budget"}, {"label": "Fact", "category": None}),
    "CONTEXT_STATEMENT_FULLTEXT_PAGED": ("Statement:Fact", {"text": "budget"}, {}),
    "ENTITY_FULLTEXT_PAGED": ("Entity", {"name": "budget"}, {}),
    "TRACE_FULLTEXT_PAGED": ("ReasoningTrace", {"task": "budget"}, {"successOnly": False}),
    "CONTEXT_TRACES_FULLTEXT_PAGED": ("ReasoningTrace", {"task": "budget", "completedAt": "2026-01-01"}, {}),
    "RECALL_SKILL_FULLTEXT_PAGED": ("Skill", {"name": "budget", "status": "published"}, {}),
    "DECISION_FULLTEXT_PAGED": ("Statement:Decision", {"text": "budget"}, {"label": "Decision", "category": None}),
}


def test_every_paged_fulltext_statement_is_tested_for_its_page_size():
    assert set(PAGED) == {name for name in QUERY_NAMES if name.endswith("_FULLTEXT_PAGED")}


def test_every_fulltext_statement_is_listed_with_the_index_it_queries():
    """Each keyword query is cut to what its index accepts by the index this lists, the read path's
    and the write stages' alike, so every statement that queries a fulltext index is here."""
    fulltext = {getattr(Q, name) for name in QUERY_NAMES if "FULLTEXT INDEX" in getattr(Q, name)}
    assert set(Q.FULLTEXT_INDEX_OF) == fulltext and len(fulltext) == 13
    for statement, index in Q.FULLTEXT_INDEX_OF.items():
        assert f"(FULLTEXT INDEX {index} FOR $text" in statement


@pytest.mark.parametrize("name", sorted(PAGED))
async def test_a_paged_statement_returns_its_page_size_when_it_keeps_no_row(store, config, name):
    await setup(store, config)
    label, props, extra = PAGED[name]
    rows = [{"id": f"x{i}", "props": {**props, "userId": "bob"}} for i in range(5)]
    await store.write(f"UNWIND $rows AS row CREATE (n:{label} {{id: row.id}}) SET n += row.props", {"rows": rows})
    cypher = getattr(Q, name)
    base = {"userId": "alice", "k": 3, **extra}
    full = await store.read(cypher, bound(cypher, {**base, "text": "budget", "fetch": 4}))
    assert full == [{"pageSize": 4, "rows": []}]
    none = await store.read(cypher, bound(cypher, {**base, "text": "zebra", "fetch": 4}))
    assert none == [{"pageSize": 0, "rows": []}]
    bob = await store.read(cypher, bound(cypher, {**base, "userId": "bob", "text": "budget", "fetch": 4}))
    assert bob[0]["pageSize"] == 4 and len(bob[0]["rows"]) == 3 and {"id", "score"} <= set(bob[0]["rows"][0])
