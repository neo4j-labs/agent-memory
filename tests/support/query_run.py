"""The conformance test's run of every statement of the query module, shared with the scope
binder's tests: the store it seeds (`seed`), and the order it runs the constants in (the writes
that build data, twice, then every read, then the writes that remove or merge data: `run_all`).
"""

from __future__ import annotations

import re
from datetime import datetime, timezone

from conftest import axis
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory import setup
from support.query_catalog import QUERY_NAMES, sample_params


def is_read(cypher: str) -> bool:
    returning_writes = (Q.FLUSH_CLAIM, Q.FLUSH_UNIT_CLAIM, Q.FLUSH_GUARD_RESULT,
                        Q.FORGET_WRITE_GUARD, Q.FORGET_JOB_GUARD)
    return cypher not in returning_writes and re.search(r"\bRETURN\b", cypher) is not None


T0 = datetime(2026, 11, 24, 9, 0, tzinfo=timezone.utc)


async def seed(store) -> None:
    await store.write(
        "UNWIND $rows AS row MERGE (c:Conversation {id: row.id}) SET c += row.props",
        {"rows": [{"id": "c-alice", "props": {"userId": "alice", "createdAt": T0}}, {"id": "c-shared", "props": {"createdAt": T0}}]},
    )
    rows = [
        {"id": "m1", "c": "c-alice", "props": {"userId": "alice", "content": "my budget is 6200", "embedding": axis(0), "createdAt": T0.replace(hour=10)}},
        {"id": "m2", "c": "c-alice", "props": {"content": "the budget lacks a user id", "embedding": axis(0, tilt=0.2), "createdAt": T0.replace(hour=11)}},
        {"id": "m3", "c": "c-shared", "props": {"content": "a shared budget note", "embedding": axis(1), "createdAt": T0}},
    ]
    await store.write(
        "UNWIND $rows AS row MATCH (c:Conversation {id: row.c}) MERGE (m:Message {id: row.id}) "
        "SET m += row.props, m.conversationId = row.c MERGE (c)-[:HAS_MESSAGE]->(m)",
        {"rows": rows},
    )
    # For extraction and resolution: e3 with its tombstone e4 (each mentioned by a message), a
    # relation extracted from m1 alone, a relation a merge copied, and e5, derived from m1 alone.
    entities = [
        # e1 and e2 as the building writes create them (they merge on `key`), so edges can reach them here.
        {"id": "e1", "props": {"key": "alice|person|grace", "name": "Grace", "canonicalName": "Grace", "normName": "grace",
                               "type": "PERSON", "userId": "alice", "createdAt": T0}},
        {"id": "e2", "props": {"key": "alice|organization|acme", "name": "Acme", "canonicalName": "Acme", "normName": "acme",
                               "type": "ORGANIZATION", "userId": "alice", "createdAt": T0}},
        {"id": "e3", "props": {"key": "alice|person|grace hopper", "name": "Grace Hopper", "normName": "grace hopper",
                               "type": "person", "userId": "alice", "aliases": ["G. Hopper"]}},
        {"id": "e4", "props": {"key": "alice|person|g hopper", "name": "G. Hopper", "normName": "g hopper",
                               "type": "person", "userId": "alice", "mergedInto": "e3"}},
        {"id": "e5", "props": {"key": "alice|person|old name", "name": "Old Name", "normName": "old name",
                               "type": "person", "userId": "alice"}},
    ]
    await store.write("UNWIND $rows AS row MERGE (e:Entity {id: row.id}) SET e += row.props", {"rows": entities})
    await store.write(
        "MATCH (m1:Message {id: 'm1'}), (m2:Message {id: 'm2'}), (e3:Entity {id: 'e3'}), (e4:Entity {id: 'e4'}), "
        "(e5:Entity {id: 'e5'}) "
        "MERGE (m1)-[:MENTIONS]->(e4) MERGE (m2)-[:MENTIONS]->(e3) MERGE (e5)-[:EXTRACTED_FROM]->(m1) "
        "MERGE (a:Alias {norm: 'old name', entityId: 'e5'}) MERGE (a)-[:ALIAS_OF]->(e5)",
        {},
    )
    await store.write(
        "MATCH (e1:Entity {id: 'e1'}), (e2:Entity {id: 'e2'}), (e3:Entity {id: 'e3'}) "
        "CREATE (e3)-[:KNOWS {id: 'r-k', method: 'llm', sourceMessages: ['m1']}]->(e1) "
        "CREATE (e3)-[:WORKS_AT {id: 'r-w', method: 'merge'}]->(e2)",
        {},
    )
    # Procedural memory: the skill version the step, component and member writes attach to (they
    # sort before SKILL_VERSION_WRITE, which then updates it).
    # And a step and call of t1 for grounding links to point at (STEP_WRITE and TOOL_CALL_WRITE sort later).
    await store.write("CREATE (:SkillVersion {id: 'sv-1', skillId: 'sk-1'}) "
                      "CREATE (:AgentStep {id: 'as-g', traceId: 't1'})-[:USED_TOOL]->(:ToolCall {id: 'tc-g', status: 'success'})", {})
    # Three completed traces of a user of their own, judged failed as the outcome stage writes
    # it (the marker the engine's own text of the trace's time): current with no recorded success; stale
    # (marked for another time); and current but with a success recorded, so not read.
    await store.write(
        "UNWIND $rows AS row CREATE (rt:ReasoningTrace {id: row.id, userId: 'judged-user', task: 'judged', "
        "startedAt: row.at, completedAt: row.at, updatedAt: row.at}) SET rt.success = row.success, "
        "rt.judgedVerdict = 'failed', rt.judgedReason = 'Not done: ' + row.id, "
        "rt.judgedTraceUpdatedAt = CASE WHEN row.stale THEN 'another time' ELSE toString(rt.updatedAt) END",
        {"rows": [{"id": "tj-1", "at": T0.replace(hour=1), "success": None, "stale": False},
                  {"id": "tj-2", "at": T0.replace(hour=2), "success": None, "stale": True},
                  {"id": "tj-3", "at": T0.replace(hour=3), "success": True, "stale": False}]},
    )
    # A property fact about e3's tombstone, from m2.
    await store.write(
        "MATCH (m2:Message {id: 'm2'}), (e4:Entity {id: 'e4'}) "
        "CREATE (s:Statement:Fact {id: 'pf-1', kind: 'property', userId: 'alice', conversationId: 'c-alice', "
        "text: 'G. Hopper, employer: Acme', subject: 'G. Hopper', predicate: 'employer', object: ' Acme ', saidAt: $t}) "
        "CREATE (s)-[:ABOUT]->(e4) CREATE (s)-[:EXTRACTED_FROM]->(m2)",
        {"t": T0.replace(hour=11)},
    )


# Writes that remove or merge data run after every read.
LAST = {"ENTITY_MERGE", "ENTITY_MERGE_REPOINT", "MESSAGE_DELETE", "CURSORS_RESET", "DISTILLED_STATEMENTS_PRUNE",
        "LEARNED_DECISIONS_PRUNE", "LEARNED_DECISIONS_UNLINK", "LEARNED_DECISIONS_UNLINK_PRECEDENTS",
        "LEARNED_DECISIONS_RECHECK", "SKILL_VERSION_STEPS_CLEAR", "SKILL_VERSION_COMPONENTS_CLEAR",
        "SKILL_VERSION_RULES_CLEAR",
        "DISTILLED_STATEMENTS_PRUNE_EXCEPT_PROPERTIES", "PROPERTY_FACTS_PRUNE",
        "UNMERGE_TARGET_ALIASES", "ENTITY_UNMERGE",
        # Queue rows 5 and 6: writes that remove links or nodes the reads look for.
        "RECONCILE_PAIR_CLEAR", "OBSERVATIONS_DELETE", "USER_REFLECTIONS_DELETE", "USER_REFLECTION_GROUNDING_CLEAR",
        # ADR 0098: recording a decision again first removes its links and the 'similar' ones into it.
        "DECISION_UNLINK_OWN", "DECISION_UNLINK_FOLLOWERS"}


def is_last(name: str) -> bool:
    return name in LAST or name.startswith(("DELETE_", "CLEAR_", "FORGET_"))


async def run_all(store, config, params_of=sample_params) -> tuple[dict[str, list[dict]], dict[str, str]]:
    """Run every constant in order, each with `params_of(name, cypher)` (the samples by default);
    return each read's rows and each failure."""
    await setup(store, config)
    await seed(store)
    writes = [n for n in QUERY_NAMES if not is_read(getattr(Q, n)) and not is_last(n)]
    reads = [n for n in QUERY_NAMES if is_read(getattr(Q, n))]
    last = [n for n in QUERY_NAMES if not is_read(getattr(Q, n)) and is_last(n)]
    last.sort(key=lambda n: n == "FORGET_JOB_DELETE")  # the job write's conformance cleanup runs last
    results: dict[str, list[dict]] = {}
    failures: dict[str, str] = {}
    for name in [*writes, *writes, *reads, *last]:
        cypher = getattr(Q, name)
        params = params_of(name, cypher)
        try:
            if is_read(cypher):
                rows = await store.read(cypher, params)
                assert isinstance(rows, list) and all(isinstance(r, dict) for r in rows)
                results[name] = rows
            else:
                await store.write(cypher, params)
        except Exception as error:  # noqa: BLE001 - collected and reported together
            failures[name] = f"{type(error).__name__}: {error}"
    return results, failures
