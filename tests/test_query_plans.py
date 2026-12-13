"""The EXPLAIN gate: no scoped statement's plan scans a label or the relationships where an
index could serve it, on either engine, unless `tests/plan_allowlist.toml` says why.

Every statement of the query module is discovered as the conformance test discovers it
(`QUERY_NAMES`, `built_queries()`, and `connecting_paths` for each depth). A statement is
scoped when it takes `$userId`; the few reads that find a record by its key whatever its user
(`OWNER_READS`) are planned too, as written. Each scoped statement is bound as the shipped stores bind it
(`_scope_filter.text_to_run`) in every shape of scope that changes its text, and each shape is
EXPLAINed on a set-up store holding many users' data, so the engine's planner sees a store in
which a user's rows are few: on Relate through relate-db's own connection to the store's file
(`cursor.consume().plan`), on Neo4j through the driver (`summary.plan`). Neither is part of the
`GraphStore` protocol; both are test helpers here.

A plan fails when an operator is a label scan (`NodeByLabelScan` and its union, intersection and
subtraction forms), `AllNodesScan`, or a relationship-type or all-relationships scan, unless the
engine, the statement and the shape are listed in the allow-list with a one-line reason. On
Relate a fulltext `SEARCH` is rendered as a label scan with `SEARCH` in its details, which is
the index, so it passes. An allow-list entry that no longer scans fails too, so the list shrinks
as indexes are added, and so does an allowed plan whose number of scanning operators is not the
entry's `scans`, so a second scan in an allowed statement is not hidden by the first.

The shapes: `user` and `shared` (the user half of the scope filter bound for a user, or for the
shared scope), each with `+conversation` or `+any conversation` when the statement also holds
the conversation half; a statement that holds neither fragment has the one shape `as written`.
"""

from __future__ import annotations

import os
import re
import tomllib
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Awaitable, Callable

import pytest

from conftest import DIM, open_neo4j
from neo4j_agent_memory import EmbeddingConfig, MemoryConfig, setup
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory._scope_filter import (
    CONVERSATION_FRAGMENT, USER_FRAGMENT, ConversationHalf, UserHalf, text_to_run,
)
from neo4j_agent_memory.stores import RelateStore
from support.query_catalog import QUERY_NAMES, SAMPLES, sample_params, statements
from support.space_queries import space_targets

ALLOWLIST = Path(__file__).with_name("plan_allowlist.toml")
ENGINES = ("neo4j", "relate")
SCAN = re.compile(r"AllNodesScan|NodeByLabels?Scan|RelationshipTypes?Scan|AllRelationshipsScan")
USER, SHARED = "user", "shared"

# The pairs of statements `X_USER` and `X_SHARED` that hold the user half of the scope filter, of
# which callers send the one that fits the scope (`queries.for_user`, `scope.shared`): each member
# is planned in its own user shape only.
SCOPE_PAIRS = ("ANCHORED_MESSAGES", "ANCHORED_STATEMENTS", "CONTEXT_ENTITY_STATEMENTS", "DELETE_MESSAGE_MENTION_COUNTS",
               "FORGET_MENTION_COUNTS", "MENTION_COUNTS_WRITE", "PROPERTY_FACTS_OF_ENTITIES",
               "RESOLVE_PROPERTY_CANDIDATES", "SPREAD_MESSAGE_LINKS", "SPREAD_STATEMENT_LINKS")
_SENT_IN = {**{f"{stem}_USER": UserHalf.USER for stem in SCOPE_PAIRS},
            **{f"{stem}_SHARED": UserHalf.SHARED for stem in SCOPE_PAIRS}}
_LABELS = {UserHalf.USER: USER, UserHalf.SHARED: SHARED, ConversationHalf.ONE: "conversation",
           ConversationHalf.ANY: "any conversation"}


def _scope(user: UserHalf, conversation: ConversationHalf) -> dict[str, Any]:
    """A shape's parameters. A half the statement does not hold (UNSENT) is sent as a user's or a
    conversation's id all the same: statements written with an equality on them take them."""
    return {"userId": None if user is UserHalf.SHARED else "u1",
            "conversationId": None if conversation is ConversationHalf.ANY else "u1-c1"}


def shapes(cypher: str, name: str = "") -> dict[str, dict[str, Any]]:
    """Each shape of scope `cypher` is sent in that gives it its own text, by label, with the
    scope's parameters: both user shapes when it holds the user half of the scope filter (only
    its own for a member of a pair in SCOPE_PAIRS), both conversation shapes when it holds the
    conversation half, and the one shape `as written` when it holds neither."""
    if not USER_FRAGMENT.search(cypher):
        users = [UserHalf.UNSENT]
    elif name in _SENT_IN:
        users = [_SENT_IN[name]]
    else:
        users = [UserHalf.USER, UserHalf.SHARED]
    held = CONVERSATION_FRAGMENT.search(cypher)
    conversations = [ConversationHalf.ONE, ConversationHalf.ANY] if held else [ConversationHalf.UNSENT]
    out: dict[str, dict[str, Any]] = {}
    for user in users:
        for conversation in conversations:
            label = "+".join(_LABELS[half] for half in (user, conversation) if half in _LABELS) or "as written"
            out[label] = _scope(user, conversation)
    return out


def test_the_scope_pairs_are_every_pair_that_holds_the_user_half():
    pairs = {name[:-len("_USER")] for name in QUERY_NAMES
             if name.endswith("_USER") and f"{name[:-len('_USER')]}_SHARED" in QUERY_NAMES}
    holding = {stem for stem in pairs if USER_FRAGMENT.search(getattr(Q, f"{stem}_USER") + getattr(Q, f"{stem}_SHARED"))}
    assert holding == set(SCOPE_PAIRS)


# The reads that find a record by its key whatever its user, so a write can tell another scope's
# record from a free key (they return the owner, which the caller compares): not scoped, by design,
# and planned here all the same, in their one shape `as written`.
OWNER_READS = ("STATEMENT_HELD", "TRACE_HELD", "STEP_HELD", "TOOL_CALL_HELD", "CONVERSATION_OWNER",
               "MESSAGE_IDS_ELSEWHERE", "FORGET_JOB")


def scoped() -> dict[str, str]:
    """The statements the gate plans: every one that takes `$userId`, and the OWNER_READS."""
    return {name: cypher for name, cypher in statements().items() if "$userId" in cypher or name in OWNER_READS}


def test_the_owner_reads_are_unscoped_reads_of_the_query_module():
    found = statements()
    assert all(name in found and "$userId" not in found[name] for name in OWNER_READS)


# --- The store the plans are made on -----------------------------------------------------------

USERS = 60

# Many users' data over every label a scoped statement reads, and some shared rows, so a
# cost-based planner sees one user's rows as few. Ids are prefixed by the user ("u7-c1-m2").
SEED = (
    "UNWIND range(1, $users) AS u WITH 'u' + toString(u) AS user "
    "UNWIND range(1, 3) AS c WITH user, user + '-c' + toString(c) AS conversation "
    "CREATE (cv:Conversation {id: conversation, userId: user, workspaceId: '', sessionId: conversation, createdAt: $now}) "
    "WITH user, conversation, cv UNWIND range(0, 3) AS i "
    "CREATE (cv)-[:HAS_MESSAGE]->(m:Message {id: conversation + '-m' + toString(i), conversationId: conversation, "
    "userId: user, role: 'user', content: 'hello world', index: i, createdAt: $now, extractionStatus: 'done'}) "
    "CREATE (m)-[:MENTIONS]->(e:Entity {id: conversation + '-e' + toString(i), key: conversation + '|e|' + toString(i), "
    "userId: user, name: 'n' + toString(i), normName: 'n' + toString(i), type: 'PERSON', aliases: [], createdAt: $now}) "
    "CREATE (s:Statement:Fact {id: conversation + '-s' + toString(i), userId: user, conversationId: conversation, "
    "text: 'a fact', saidAt: $now})-[:ABOUT]->(e) "
    "CREATE (s)-[:EXTRACTED_FROM]->(m) "
    "CREATE (rt:ReasoningTrace {id: conversation + '-t' + toString(i), userId: user, conversationId: conversation, "
    "task: 'a task', startedAt: $now})-[:HAS_STEP]->(st:AgentStep {id: conversation + '-st' + toString(i), "
    "traceId: conversation + '-t' + toString(i), conversationId: conversation, stepNumber: 1, createdAt: $now})"
    "-[:USED_TOOL]->(:ToolCall {id: conversation + '-tc' + toString(i), stepId: conversation + '-st' + toString(i), "
    "conversationId: conversation, toolName: 'calculator', status: 'success', createdAt: $now}) "
    "CREATE (cv)-[:HAS_TRACE]->(rt) "
    "CREATE (cv)-[:HAS_OBSERVATION]->(:Observation {id: conversation + '-o' + toString(i), conversationId: conversation, "
    "content: 'an observation'}) "
    "CREATE (cv)-[:HAS_REFLECTION]->(:Reflection {id: conversation + '-r' + toString(i), conversationId: conversation, "
    "content: 'a reflection'}) "
    "CREATE (:Alias {id: e.id + '-a', norm: 'alias' + toString(i), entityId: e.id, userId: user})-[:ALIAS_OF]->(e) "
    "CREATE (:PipelineMeta {id: 'stage:extract:' + conversation + toString(i), workspaceId: '', stage: 'extract', "
    "conversationId: conversation, userId: user})"
)
# The links, and the nodes of the labels with no userId index, that the scoped statements read,
# so no relationship type or label a statement names is empty to the planner.
SEED_LINKS = (
    "UNWIND range(1, $users) AS u WITH 'u' + toString(u) AS user "
    "UNWIND range(1, 3) AS c WITH user, user + '-c' + toString(c) AS conversation "
    "MATCH (e0:Entity {id: conversation + '-e0'}), (e1:Entity {id: conversation + '-e1'}), "
    "(s0:Statement {id: conversation + '-s0'}), (s1:Statement {id: conversation + '-s1'}), "
    "(m0:Message {id: conversation + '-m0'}), (m1:Message {id: conversation + '-m1'}), "
    "(rt:ReasoningTrace {id: conversation + '-t0'}), (st:AgentStep {id: conversation + '-st0'}), "
    "(tc:ToolCall {id: conversation + '-tc0'}) "
    "CREATE (e0)-[:SAME_AS {status: 'pending'}]->(e1), (e0)-[:SUGGESTED_RELATION]->(e1), (e0)-[:STRUCT_SIMILAR]->(e1), "
    "(e0)-[:RELATED_TO {id: conversation + '-r'}]->(e1), (m0)-[:STRUCT_SIMILAR]->(m1), (s0)-[:STRUCT_SIMILAR]->(s1), "
    "(s0)-[:SUPERSEDED_BY]->(s1), (s0)-[:CONTRADICTS]->(s1), (s0)-[:RESTATES]->(s1), (s0)-[:GROUNDED_IN]->(st), "
    "(s0)-[:GROUNDED_IN]->(tc), (e0)-[:EXTRACTED_FROM]->(m0) "
    "CREATE (d0:Statement:Decision {id: conversation + '-d0', userId: user, conversationId: conversation, text: 'a decision', "
    "saidAt: $now})-[:HAS_PRECEDENT]->(d1:Statement:Decision {id: conversation + '-d1', userId: user, "
    "conversationId: conversation, text: 'a decision', saidAt: $now}) "
    "CREATE (d0)-[:GOVERNED_BY]->(:Statement:Rule {id: conversation + '-rule', userId: user, text: 'a rule'}) "
    "CREATE (:Statement:Preference {id: conversation + '-pref', userId: user, conversationId: conversation, "
    "text: 'a preference', kind: 'preference', saidAt: $now}) "
    "CREATE (e0)-[:IN_COMMUNITY]->(:Community {id: conversation + '-cm', userId: user}) "
    "CREATE (:EntityPath {id: conversation + '-p', userId: user})-[:THROUGH]->(e0) "
    "CREATE (:Reflection {id: conversation + '-ur', userId: user, kind: 'period', content: 'a period'})"
    "-[:GROUNDED_IN]->(:Reflection {id: conversation + '-cr', conversationId: conversation, content: 'a reflection'}) "
    "CREATE (sk:Skill {id: conversation + '-sk', userId: user, origin: 'learn', status: 'published'})"
    "-[:HAS_VERSION]->(sv:SkillVersion {id: conversation + '-sv', skillId: conversation + '-sk'})"
    "-[:HAS_STEP]->(:SkillStep {id: conversation + '-ss'}) "
    "CREATE (sv)-[:HAS_COMPONENT]->(:SkillComponent {id: conversation + '-sc'}) "
    "CREATE (sv)-[:DISTILLED_FROM]->(rt) "
    "CREATE (tc)-[:INSTANCE_OF]->(:Tool {toolName: 'tool-' + conversation})"
)
SEED_SHARED = (
    "UNWIND range(1, 20) AS i "
    "CREATE (:Conversation {id: 'shared-c' + toString(i), workspaceId: '', createdAt: $now})"
    "-[:HAS_MESSAGE]->(:Message {id: 'shared-m' + toString(i), conversationId: 'shared-c' + toString(i), role: 'user', "
    "content: 'shared', index: 0, createdAt: $now}) "
    "CREATE (:Entity {id: 'shared-e' + toString(i), key: 'shared|e|' + toString(i), name: 's', normName: 's', "
    "type: 'PERSON', aliases: []}) "
    "CREATE (:Statement:Fact {id: 'shared-s' + toString(i), text: 'shared fact'})"
)


async def seeded(store) -> None:
    await setup(store, MemoryConfig(embedding=EmbeddingConfig(model="test-embedder", dimensions=DIM)))
    now = SAMPLES["now"]
    await store.write(SEED, {"users": USERS, "now": now})
    await store.write(SEED_LINKS, {"users": USERS, "now": now})
    await store.write(SEED_SHARED, {"now": now})
    await store.write(
        "MATCH (e:Entity) WHERE e.userId IS NOT NULL CREATE (:EntityContribution "
        "{id: e.id + '-writer', agentId: e.userId})-[:CONTRIBUTES_TO]->(e)", {})
    # Give the planner representative index samples for the space variants too.
    for label in ("Conversation", "ReasoningTrace", "Message", "Statement", "Entity", "Reflection", "Community"):
        await store.write(f"MATCH (n:{label}) SET n.space = CASE WHEN n.userId IS NULL THEN 'org:' "
                          "ELSE 'user:' + n.userId END", {})


# --- Plans ----------------------------------------------------------------------------------------


def _operators(plan: dict[str, Any]) -> list[tuple[str, str]]:
    """(operator, details) of every operator of a plan, from either engine's form."""
    if "root" in plan:  # relate.plan/v1
        plan = plan["root"]
    name = plan.get("operator") or plan.get("operatorType") or ""
    details = plan.get("details")
    if details is None:
        details = (plan.get("args") or {}).get("Details", "")
    out = [(name.split("@")[0], str(details))]
    for child in plan.get("children") or ():
        out += _operators(child)
    return out


def scans(engine: str, plan: dict[str, Any]) -> list[str]:
    return [f"{op}: {details}" for op, details in _operators(plan)
            if SCAN.search(op) and not (engine == "relate" and "SEARCH" in details)]


def _replanned(cypher: str) -> str:
    """EXPLAIN on Neo4j, planned afresh: the server keeps plans by statement text, and a plan made
    on another test's data could otherwise come back from its cache."""
    if cypher.startswith("CYPHER 25 "):
        return "EXPLAIN CYPHER 25 replan=force " + cypher[len("CYPHER 25 "):]
    return "EXPLAIN CYPHER replan=force " + cypher


def runs_on(engine: str, cypher: str) -> bool:
    """Whether the library sends this statement to the engine: Graph Data Science runs on Neo4j only."""
    return engine == "neo4j" or "gds." not in cypher


async def explain_all(engine: str, tmp_path: Path) -> dict[tuple[str, str], list[str] | str]:
    """Every scoped statement in every shape, as a shipped store would run it: its plan's scans,
    or the error EXPLAIN raised."""
    targets = [(name, label, text_to_run(cypher, scope), sample_params(name, cypher, scope))
               for name, cypher in scoped().items() if runs_on(engine, cypher)
               for label, scope in shapes(cypher, name).items()]
    targets.extend(entry for entry in space_targets() if runs_on(engine, entry[2]))
    planner = _neo4j_plans if engine == "neo4j" else _relate_plans
    out: dict[tuple[str, str], list[str] | str] = {}
    async with planner(tmp_path) as explain:
        for name, label, cypher, params in targets:
            try:
                out[(name, label)] = scans(engine, await explain(cypher, params))
            except Exception as error:  # noqa: BLE001 - reported with the others
                out[(name, label)] = f"{type(error).__name__}: {error}"
    return out


@asynccontextmanager
async def _neo4j_plans(tmp_path: Path) -> AsyncIterator[Callable[[str, dict], Awaitable[dict]]]:
    """EXPLAIN on a seeded Neo4j database, through the driver (not part of `GraphStore`)."""
    store = await open_neo4j()
    try:
        await seeded(store)
        # The planner's estimates come from index samples, which a fresh index has not taken:
        # resample every index, and clear the plan cache, before planning.
        await store._driver.execute_query("CALL db.prepareForReplanning()", database_=store.database)

        async def explain(cypher: str, params: dict) -> dict:
            result = await store._driver.execute_query(_replanned(cypher), params, database_=store.database)
            return result.summary.plan

        yield explain
    finally:
        await store.close()


@asynccontextmanager
async def _relate_plans(tmp_path: Path) -> AsyncIterator[Callable[[str, dict], Awaitable[dict]]]:
    """EXPLAIN on a seeded Relate file, through relate-db's own connection to it."""
    import relate

    path = tmp_path / "plans.rl"
    store = await RelateStore.open(path)
    try:
        await seeded(store)
    finally:
        await store.close()
    conn = relate.connect(os.fspath(path))

    async def explain(cypher: str, params: dict) -> dict:
        return conn.execute("EXPLAIN " + cypher, params).consume().plan

    try:
        yield explain
    finally:
        conn.close()


# --- The allow-list ---------------------------------------------------------------------------------


def allowlist() -> dict[tuple[str, str, str], tuple[str, int]]:
    """(engine, statement, shape) -> (reason, how many scanning operators its plan has)."""
    entries = tomllib.loads(ALLOWLIST.read_text())["scan"]
    out: dict[tuple[str, str, str], tuple[str, int]] = {}
    for entry in entries:
        assert {"statement", "engines", "shapes", "reason"} <= set(entry) <= {"statement", "engines", "shapes",
                                                                              "reason", "scans"}, entry
        assert isinstance(entry.get("scans", 1), int) and entry.get("scans", 1) >= 1, entry
        assert entry["reason"].strip() and "\n" not in entry["reason"], entry
        assert set(entry["engines"]) <= set(ENGINES) and entry["engines"], entry
        for engine in entry["engines"]:
            for shape in entry["shapes"]:
                key = (engine, entry["statement"], shape)
                assert key not in out, f"{key} is listed twice"
                out[key] = (entry["reason"], entry.get("scans", 1))
    return out


def test_the_allowlist_names_only_statements_and_shapes_that_exist():
    known = {(name, shape) for name, cypher in scoped().items() for shape in shapes(cypher, name)}
    known.update((name, shape) for name, shape, _, _ in space_targets())
    unknown = sorted({(statement, shape) for _, statement, shape in allowlist()} - known)
    assert not unknown, f"allow-list entries for no scoped statement or shape: {unknown}"


def test_the_scan_rule_catches_what_it_is_for():
    relate_scan = {"root": {"operator": "ProduceResults", "details": "", "children": [
        {"operator": "NodeByLabelScan", "details": "(c:Conversation), WHERE filter", "children": []}]}}
    relate_search = {"root": {"operator": "NodeByLabelScan", "details": "SEARCH m IN (FULLTEXT INDEX ...)", "children": []}}
    neo4j_scan = {"operatorType": "Filter@neo4j", "args": {"Details": "x"}, "children": [
        {"operatorType": "UnionNodeByLabelsScan@neo4j", "args": {"Details": "n:A|B"}, "children": []}]}
    neo4j_rels = {"operatorType": "DirectedRelationshipTypeScan@neo4j", "args": {"Details": "(a)-[r:R]->(b)"}, "children": []}
    neo4j_seek = {"operatorType": "NodeIndexSeek@neo4j", "args": {"Details": "RANGE INDEX"}, "children": []}
    assert scans("relate", relate_scan) and not scans("relate", relate_search)
    assert scans("neo4j", neo4j_scan) and scans("neo4j", neo4j_rels) and not scans("neo4j", neo4j_seek)


def test_shapes_follow_the_fragments_a_statement_holds():
    assert set(shapes(Q.TRACES_LIST)) == {"user+conversation", "user+any conversation", "shared+conversation",
                                          "shared+any conversation"}
    assert set(shapes(Q.CONVERSATIONS_LIST)) == {USER, SHARED}
    assert set(shapes(Q.connecting_paths(2))) == {"as written"}
    assert set(shapes(Q.ANCHORED_STATEMENTS_USER, "ANCHORED_STATEMENTS_USER")) == {USER}
    assert set(shapes(Q.ANCHORED_STATEMENTS_SHARED, "ANCHORED_STATEMENTS_SHARED")) == {SHARED}
    assert set(shapes(Q.RESOLVE_USER_ENTITIES, "RESOLVE_USER_ENTITIES")) == {USER, SHARED}


@pytest.mark.w0_exit
@pytest.mark.parametrize("engine", ENGINES)
async def test_no_scoped_statement_scans_where_an_index_could_serve_it(engine, tmp_path):
    found = await explain_all(engine, tmp_path)
    allowed = {(statement, shape): value for (e, statement, shape), value in allowlist().items() if e == engine}
    errors = {key: value for key, value in found.items() if isinstance(value, str)}
    assert not errors, f"EXPLAIN failed on {engine}: {errors}"
    scanning = {key: value for key, value in found.items() if value and key not in allowed}
    stale = sorted(key for key in allowed if key in found and not found[key])
    # A second scan in an allowed plan, or one fewer, is a change the list must be brought in line with.
    counted = {key: found[key] for key in allowed if key in found and found[key] and len(found[key]) != allowed[key][1]}
    missing = sorted(key for key in allowed if key not in found)
    assert not scanning, f"scoped statements that scan on {engine}, not in the allow-list: {scanning}"
    assert not stale, f"allow-list entries that no longer scan on {engine}; remove them: {stale}"
    assert not counted, f"allowed plans on {engine} whose number of scans is not the entry's `scans`: {counted}"
    assert not missing, f"allow-list entries for statements not planned on {engine}: {missing}"
