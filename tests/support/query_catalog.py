"""The query module's statements, as the tests discover them, and a sample value for each of
their parameters.

`QUERY_NAMES` is every upper-case string constant of `neo4j_agent_memory.queries`;
`built_queries()` the statements it builds at call time, for every label they accept;
`statements()` both, by name. Each `$parameter` gets its value from `SAMPLES` by name, and from
`OVERRIDES` for the one constant that needs its own; a statement whose parameter has neither is
named by `sample_params`, never sent with a null. The conformance test runs them all on both
engines; the plan gate and the scope binder's tests read them from here.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Mapping

from conftest import DIM, axis
from neo4j_agent_memory import keys, queries as Q
from neo4j_agent_memory._scope_filter import CONVERSATION_FRAGMENT, USER_FRAGMENT, ConversationHalf, UserHalf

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

USER, SHARED = "user", "shared"

# The pairs of statements `X_USER` and `X_SHARED` that hold the user half of the scope filter, of
# which callers send the one that fits the scope (`queries.for_user`, `scope.shared`): each member
# is planned in its own user shape only.
SCOPE_PAIRS = ("ANCHORED_MESSAGES", "ANCHORED_STATEMENTS", "CONTEXT_ENTITY_STATEMENTS", "DELETE_MESSAGE_MENTION_COUNTS",
               "ERASE_LEVEL_RUNS", "FORGET_MENTION_COUNTS", "MENTION_COUNTS_WRITE", "PROPERTY_FACTS_OF_ENTITIES",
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

class Execution(Enum):
    READ = "read"
    WRITE = "write"
    RETURNING_WRITE = "returning_write"


_STRING_OR_QUOTED_NAME = re.compile(r"'(?:[^']|'')*'|\"(?:[^\"]|\\.)*\"|`[^`]*`")
_RETURN = re.compile(r"\bRETURN\b", re.I)
_MUTATION = re.compile(r"\b(?:CREATE|MERGE|SET|REMOVE|DELETE|DROP)\b", re.I)


def execution(cypher: str) -> Execution:
    clauses = _STRING_OR_QUOTED_NAME.sub(" ", cypher)
    returns = _RETURN.search(clauses) is not None
    if _MUTATION.search(clauses):
        return Execution.RETURNING_WRITE if returns else Execution.WRITE
    return Execution.READ if returns else Execution.WRITE


SAMPLES = {
    "unsupported": False,
    "counterId": "outbox-counter",
    "entry": {"id": "test-entry", "op": "remember", "args": "{}", "state": "pending"},
    "target": "st-f",
    "leaseHolder": "test-flusher",
    "priorErasure": None,
    "leaseUntil": datetime(2026, 11, 24, 12, 5, tzinfo=timezone.utc),
    "identity": {"step": "salience", "userId": "alice"},
    "message": None,
    "run": "c-alice",
    "gone": ["m1"],
    "owner": "st-1",
    "changes": {"supportIds": ["st-1"]},
    "lost": ["sv-1"],
    "counts": [{"id": "sv-1", "count": 1}],
    "count": 1,
    "clearRun": False,
    "bind": True,
    "user": "alice",
    "id": "schema",
    "stamp": {"stage": "explicit"},
    "identifier": "test-identifier",
    "origin": "store:fixture",
    "rev": "test-rev",
    "workspaceId": "",
    "amount": 1,
    "newId": "moved",
    "by": "reviewer",
    "byKind": "human",
    "reason": "user_request",
    "runId": "c",
    "contributions": [],
    "meta": {"schemaVersion": 1, "embeddingModel": "test-embedder", "embeddingDimensions": DIM},
    "limit": 100,
    "skip": 0,
    "minSimilarity": 0.8,
    "afterConfidence": None,
    "reviewPairs": [{"aid": "e1", "bid": "e2", "itemId": keys.review_item_id("e1", "e2")}],
    "userId": "alice",
    "space": "user:alice",
    "boundUserId": "alice",
    "agentId": "a",
    "agentIds": ["a", "b"],
    "conversationId": "c-alice",
    "embedding": axis(0),
    "k": 3,
    # The parameters only the plan gate plans with (connecting_paths, and the GDS statements on Neo4j),
    # as the library sends them.
    "pool": 10,
    "states": ["demoted", "archived"],
    "since": datetime(2026, 11, 24, 12, 0, tzinfo=timezone.utc),
    "iterations": 20,
    "damping": 0.85,
    "seed": 42,
    "cutoff": 0.5,
    "zeros": [0.0] * DIM,
    "features": ["embedding"],
    "dimension": 16,
    "propertyRatio": 0.5,
    "fetch": 30,
    "text": "budget",
    "now": datetime(2026, 11, 24, 12, 0, tzinfo=timezone.utc),
    "sessionId": "session-1",
    "messages": [
        {"id": "m9", "offset": 0, "props": {"role": "user", "content": "the budget again", "embedding": axis(0, tilt=0.5)},
         "createProps": {"createdAt": datetime(2026, 11, 24, 12, 0, tzinfo=timezone.utc), "extractionStatus": "pending"}}
    ],
    "ids": ["m1", "m9", "st-1"],
    "messageId": "m1",
    "conversationIds": ["c-alice"],
    "entities": [
        {"key": "alice|person|grace", "id": "e1", "name": "Grace", "normName": "grace", "type": "PERSON",
         "description": "an engineer", "embedding": axis(2)},
        {"key": "alice|organization|acme", "id": "e2", "name": "Acme", "normName": "acme", "type": "ORGANIZATION",
         "description": None, "embedding": None},
    ],
    "key": "alice|person|grace",
    "entityId": "e1",
    "name": "Grace",
    "relationships": [
        {"sourceId": "e1", "targetId": "e2", "type": "WORKS_AT", "predicate": "employed_by", "id": "r1",
         "method": "explicit", "props": {"confidence": 0.9}, "seenAt": datetime(2026, 11, 24, 10, 0, tzinfo=timezone.utc),
         "sourceMessages": ["m1"]}
    ],
    "sourceId": "e1",
    "targetId": "e2",
    "type": "WORKS_AT",
    "predicate": None,
    "relationTypes": ["WORKS_AT", "KNOWS", "RELATED_TO"],
    "relationType": None,
    "depth": 2,
    "canonicalName": None,
    "statements": [{"id": "st-1", "props": {"text": "the budget is 6200", "category": "money", "embedding": axis(3)}}],
    "label": "Fact",
    "category": None,
    "traceId": "t1",
    "trace": {"task": "plan the budget", "taskEmbedding": axis(4), "startedAt": datetime(2026, 11, 24, tzinfo=timezone.utc)},
    "stepId": "step-1",
    "step": {"reasoning": "add it up", "actionTaken": "sum"},
    "toolCallId": "tc-1",
    "toolCall": {"toolName": "calculator", "input": "{}", "status": "success", "durationMs": 3},
    "outcome": "done",
    "success": True,
    "toolName": None,
    "successOnly": False,
    # short_term.delete_message (ADR 0123): the message's index and the summaries drawn only from it.
    "messageIndex": 0,
    "drawnObservations": ["o-none"],
    "drawnReflections": ["r-none"],
    "drawnUserReflections": ["r-u-none"],
    "drawnSummaries": ["o-none"],
    "conversationFound": True,  # forget's guard on the statements that reset the whole user (review of 2026-11-27)
    "jobId": "forget:alice",
    "nextStatement": 0,
    "batchNodes": 1000,
    "after": None,
    "afterWorkspace": "",
    "keys": ["m1"],
    # The write path's stage runner.
    "stage": "probe",
    "afterIndex": None,
    "afterId": None,
    "beforeIndex": 1,
    "beforeId": "",
    "throughIndex": 0,
    "throughId": "m9",
    "cursorId": "stage:probe:c-alice",
    "generation": "test-generation",
    "expected": [],
    "jobGeneration": 1,
    "erasePage": 0,
    "runs": ["c-alice"],
    "batchRows": [],
    "cursorIds": ["stage:distill:c-alice"],
    "stageProgress": [],
    "inputVersion": 0,
    "sliceId": None,
    "localSummary": False,
    "summaryMessages": [],
    "summaryVersions": [{"conversationId": "c-alice", "version": 0, "sliceId": None}],
    "idx": 0,
    "last": "m1",
    "previousReflection": "r-1",
    "request": datetime(2026, 11, 24, 12, 5, tzinfo=timezone.utc),
    "at": datetime(2026, 11, 24, 11, 0, tzinfo=timezone.utc),  # an evidence record's answer (ADR 0235)
    "cursor": {"stage": "probe", "conversationId": "c-alice", "userId": "alice", "throughIndex": 0, "throughId": "m9",
               "throughCount": 1, "prompt": "probe-v1", "failures": 0, "lastError": None,
               "skipped": ["0:m0 to 0:m0: an error"], "updatedAt": datetime(2026, 11, 26, 9, 0, tzinfo=timezone.utc),
               "conversationCreatedAt": datetime(2026, 11, 24, 9, 0, tzinfo=timezone.utc)},
    "rows": [{"id": "stage:probe:c-shared", "props": {"id": "stage:probe:c-shared", "workspaceId": "", "stage": "probe",
                                                      "conversationId": "c-shared", "throughIndex": 0, "throughId": "m3",
                                                      "throughCount": 1}}],
    # What the stages derive (statement distillation).
    "messageIds": ["m1", "m9"],
    "keep": ["st-1"],
    "links": [{"statementId": "st-1", "messageId": "m1", "entityId": "e1"}],
    # Entity extraction and resolution. The seed adds e3 (Grace Hopper), its tombstone e4,
    # and e5, an entity derived only from m1, which removing m1 keeps (ADR 0078 was rejected).
    "mentions": [{"messageId": "m1", "key": "alice|person|grace"}],
    "sources": [{"messageId": "m1", "key": "alice|person|grace"}],
    "entityIds": ["e1", "e2", "e3"],
    "entityType": "person",
    "norm": "grace",
    "norms": ["grace hopper"],
    "candidateIds": ["e2"],
    "nameEmbeddings": [{"id": "e3", "nameEmbedding": axis(0)}],
    "fromId": "e1",
    "toId": "e2",
    "sameAs": {"status": "pending", "confidence": 0.8, "method": "fuzzy", "evidence": "[]"},
    "description": "a company",
    "aliases": ["G. Hopper"],
    # The context sections over statements and entities.
    "kinds": ["preference", "instruction"],
    # Entities sharing a property value. The seed adds pf-1, a property fact
    # about e4 (e3's tombstone) from m2.
    "pairs": [{"predicate": "employer", "value": "acme"}],
    # Reconciliation. st-1 (a fact from m1) is superseded by pf-1, the seed's
    # property fact; pf-1 and st-d (DECISIONS_WRITE's sample) contradict (CONTRADICTS_WRITE's override).
    "predicates": ["employer"],
    "statementPairs": [{"a": "st-1", "b": "pf-1"}],
    "decisions": [{"earlierId": "st-1", "laterId": "pf-1",
                   "props": {"id": "rc-1", "closed": True, "stage": "reconcile", "method": "judge",
                             "prompt": "reconcile-v1", "probability": 0.9}}],
    "statementIds": ["st-1"],
    # Summaries. o-1 and r-1 are c-alice's observation and reflection; r-u is a
    # user-level period reflection grounded in both (the overrides below).
    "observations": [{"id": "o-1", "props": {"content": "the user planned the budget", "sourceMsgIds": ["m1"],
                                             "startIndex": 0, "endIndex": 0, "startTime": datetime(2026, 11, 24, 10, 0, tzinfo=timezone.utc),
                                             "endTime": datetime(2026, 11, 24, 10, 0, tzinfo=timezone.utc), "embedding": axis(5)}}],
    "observationIds": ["o-1"],
    "reflectionId": "r-1",
    "props": {"content": "a conversation about the budget", "sourceObsIds": ["o-1"], "inputKey": "k1",
              "startTime": datetime(2026, 11, 24, 10, 0, tzinfo=timezone.utc),
              "endTime": datetime(2026, 11, 24, 10, 0, tzinfo=timezone.utc), "embedding": axis(6)},
    "sourceIds": ["r-1"],
    "reflectionIds": ["r-u"],
    # Entity communities and their summaries (rows 14 and 6): cm-1 groups e1 and e3.
    "communities": [{"id": "cm-1", "size": 2, "members": ["e1", "e3"]}],
    "algorithm": "leiden",
    "runSize": 5,
    "runConfig": "config-hash",
    "runHash": "run-hash",
    "minSize": 2,
    "communityId": "cm-1",
    "communityIds": ["cm-1"],
    "title": "Grace and her work",
    "summary": "Grace works at Acme.",
    "inputHash": "input-hash",
    "prompt": "community-summary-v1",
    "model": "fake-model",
    "error": "an error",
    # The graph legs (rows 15 and 8).
    "seedIds": ["e1"],
    # The graph rows (rows 10, 19 and 20).
    "recordId": "analysis:salience:alice",
    "anchorIds": ["e3", "e1"],
    "minAnchors": 1,
    "paths": [{"id": "ep-1", "method": "shortest", "text": "Grace Hopper (person) KNOWS Grace (person).", "textHash": "h1",
               "embedding": axis(3), "length": 2, "entityIds": ["e3", "e1"], "weight": 1.0}],
    # Procedural and decision memory: a learned skill sk-1 of alice
    # distilled from t1, with one step grounded in tc-1 and step-1, a component, and a rule.
    "skills": [{"id": "sk-1", "leaderTraceId": "t1", "reason": "empty", "props": {
        "name": "plan-the-budget", "description": "How to plan the budget.", "status": "published",
        "publishedVersionId": "sv-1", "latestVersionId": "sv-1", "toolChain": ["calculator"], "embedding": axis(0)}}],
    "skillId": "sk-1",
    "versionId": "sv-1",
    "version": {"version": "1.0.0", "procedureFormat": "graph", "settingsDigest": "d", "memberCount": 1,
                "distilledAt": datetime(2026, 11, 24, 9, 0, tzinfo=timezone.utc)},
    "previousId": "sv-0",
    "steps": [{"id": "ss-1", "props": {"position": 0, "name": "add it up", "description": "Sum the items.", "tool": "calculator"}}],
    "components": [{"id": "sc-1", "props": {"claimId": "c-001", "kind": "anti_pattern", "content": "Do not guess."}}],
    "traceIds": ["t1"],
    "rules": [{"id": "rule-1", "text": "Budgets above 5000 need approval.", "category": "budget",
               "saidAt": datetime(2026, 11, 24, 9, 0, tzinfo=timezone.utc), "embedding": axis(0, tilt=0.5)}],
    "ruleIds": ["rule-1"],
    "tools": ["calculator"],
    "versionIds": ["sv-1"],
    "types": ["GROUNDED_IN", "GOVERNED_BY", "HAS_PRECEDENT", "EXTRACTED_FROM"],
    # Decision and skill grounding.
    "precedentId": "st-d",
    "skillIds": ["sk-1"],
    "kind": "preference",
    "afterSaidAt": datetime(2026, 11, 24, 12, 0, tzinfo=timezone.utc),
    # Rows 22 and 23, retention: the record's reference and the reads it adds.
    "reference": datetime(2026, 11, 24, 12, 0, tzinfo=timezone.utc),
    "reads": 2,
    # The outcome scorer (ADR 0144): a judgement as the stage writes it.
    "roles": ["user", "assistant", "tool"],
    "judged": {"judgedVerdict": "succeeded", "judgedScore": 0.9, "judgedReason": "It was done.", "judgedBy": "model",
               "judgedPrompt": "outcome-v1", "judgedFailures": None},
}

_TO_CALL = [{"sourceId": "{}", "targetId": "tc-g", "props": {"sourceType": "ToolCall", "status": "success"}}]
_TO_STEP = [{"sourceId": "{}", "targetId": "as-g", "props": {"sourceType": "AgentStep"}}]


def _links(rows, source):
    return {"links": [{**row, "sourceId": source} for row in rows]}

# A sample for one constant only, where the shared one would not do: DECISIONS_WRITE sorts
# before FACTS_WRITE, so with the shared sample it would claim st-1 as a Decision first.
OVERRIDES = {
    "SAME_AS_CREATE": {"sameAs": {**SAMPLES["sameAs"], "itemId": keys.review_item_id("e1", "e2")}},
    "REVIEW_BACKFILL": {"pairs": [{"aid": "x", "bid": "y", "itemId": keys.review_item_id("x", "y")}]},
    **{name: {"space": "org:"} for name in
       ("REVIEW_WORKSPACE_PAIRS", "REVIEW_BULK", "REVIEW_HISTORY", "REVIEW_COUNTS",
        "REVIEW_PENDING_GUARD", "REVIEW_DECISION")},
    **{name: {"space": "org:", "id": keys.review_item_id("e1", "e2"), "text": f'"{keys.review_item_id("e1", "e2")}"'}
       for name in ("REVIEW_WORKSPACE_ITEM", "REVIEW_USER_ITEM")},
    "FLUSH_GUARD": {"jobGeneration": 0},
    "FLUSH_GUARD_RESULT": {"jobGeneration": 0},
    "TOMBSTONE_RECORD": {"origin": "store:fixture", "rows": [
        {"identifier": "public-id", "rev": "rev-1", "space": "user:alice", "tombstoneId": "mark-1"}]},
    "WITHDRAWAL_RECORD": {"id": "withdrawal-1", "props": {
        "origin": "store:fixture", "identifier": "public-id", "rev": "rev-1", "space": "agent:example"}},
    # The evidence records (ADR 0235) are their own PipelineMeta nodes, not the schema record.
    "EVIDENCE_WRITE": {"id": "evidence:probe"},
    "EVIDENCE_READ": {"id": "evidence:probe"},
    # The judged trace read over a user of its own, whose traces the seed judged by hand.
    "LEARN_TRACES_JUDGED_USER": {"userId": "judged-user"},
    "DECISIONS_WRITE": {"statements": [{"id": "st-d", "props": {"text": "chose the train", "chosen": "the train",
                                                                "alternatives": ["the plane"], "status": "decided"}}]},
    # get_precedents' legs (ADR 0256) over the seed's decisions.
    "DECISION_FULLTEXT_PAGED": {"label": "Decision", "text": "train"},
    "DECISION_VECTOR_SEARCH_USER": {"label": "Decision"},
    "DECISION_VECTOR_SEARCH_SHARED": {"label": "Decision"},
    # `keys` elsewhere are snapshot keys (message ids).
    "ENTITIES_BY_KEYS": {"keys": ["alice|person|grace"]},
    # Grace is also derived from m9, the one message with an index, so RESOLVE_WORK_EXTRACTED has a row.
    "ENTITY_SOURCES_WRITE": {"sources": [{"messageId": "m1", "key": "alice|person|grace"},
                                         {"messageId": "m9", "key": "alice|person|grace"}]},
    # Resolution's reads and writes on e3 and its tombstone e4, where the shared samples name e1 and e2.
    "RESOLVE_ALIASES_WRITE": {"targetId": "e3", "rows": [{"id": "alias-e3-grace", "norm": "grace"}]},
    "RESOLVE_FULLTEXT_CANDIDATES": {"text": "grace"},
    "RESOLVE_TOMBSTONES": {"entityId": "e3"},
    "RESOLVE_TARGET_DESCRIPTION": {"embedding": None},
    "MERGED_RELATION_SOURCES_WRITE": {"relationships": [
        {"sourceId": "e1", "targetId": "e2", "type": "WORKS_AT", "predicate": None, "sourceMessages": ["m9"]}]},
    "DELETE_MERGED_RELATIONS": {"relationships": [{"sourceId": "e3", "targetId": "e2", "type": "WORKS_AT", "predicate": None}]},
    "DELETE_UNMERGED_ALIASES": {"targetId": "e3", "norms": ["grace"]},
    "UNMERGE_TARGET_ALIASES": {"targetId": "e3", "identifier": "entity-3"},
    "ENTITY_UNMERGE": {"sourceId": "e4", "targetId": "e3"},
    "PROPERTY_FACTS_OF_MESSAGES": {"messageIds": ["m2"]},
    "CONTRADICTS_WRITE": {"decisions": [{"earlierId": "pf-1", "laterId": "st-d",
                                         "props": {"id": "rc-2", "stage": "reconcile", "method": "rule:lasting-property",
                                                   "probability": 1.0}}]},
    "STATEMENT_CONTRADICTIONS": {"ids": ["pf-1"]},
    "USER_REFLECTION_WRITE": {"identifier": "reflection-user", "reflectionId": "r-u", "props": {"userId": "alice", "kind": "period", "content": "a period",
                                                               "inputKey": "k2", "sourceIds": ["r-1", "o-1"]}},
    "USER_REFLECTION_GROUNDED_IN_REFLECTIONS": {"reflectionId": "r-u", "sourceIds": ["r-1", "r-u"]},
    "USER_REFLECTION_GROUNDED_IN_OBSERVATIONS": {"reflectionId": "r-u", "sourceIds": ["o-1"]},
    "USER_REFLECTION_GROUNDING_CLEAR": {"reflectionId": "r-u"},
    # Procedural and decision memory.
    "SKILLS_ARCHIVE": {"skills": [{"id": "sk-none", "reason": "empty"}]},
    "STATEMENT_GROUNDING_TO_TOOLCALL": _links(_TO_CALL, "rule-1"),
    "STATEMENT_GROUNDING_TO_AGENTSTEP": {"links": [{"sourceId": "st-d", "targetId": "as-g",
                                                    "props": {"sourceType": "AgentStep", "role": "made_at"}}]},
    "SKILL_STEP_GROUNDING_TO_TOOLCALL": _links(_TO_CALL, "ss-1"),
    "SKILL_STEP_GROUNDING_TO_AGENTSTEP": _links(_TO_STEP, "ss-1"),
    "SKILL_COMPONENT_GROUNDING_TO_TOOLCALL": _links(_TO_CALL, "sc-1"),
    "SKILL_COMPONENT_GROUNDING_TO_AGENTSTEP": _links(_TO_STEP, "sc-1"),
    "DECISION_RULES_WRITE": {"links": [{"decisionId": "st-d", "ruleId": "rule-1"}]},
    "PRECEDENTS_WRITE": {"rows": [{"id": "st-d", "precedentId": None, "score": None}]},
    "SKILL_VERSION_COUNTS_WRITE": {"rows": [{"versionId": "sv-1", "laterSuccesses": 1, "laterFailures": 0}]},
    "TRACES_STEPS": {"ids": ["t1"]},
    "OUTCOME_TRACE_STEPS": {"ids": ["t1"]},
    "RECALL_STATEMENT_LINKS": {"ids": ["rule-1", "st-d"]},
    "RECALL_DECISIONS": {"ids": ["st-d"]},
    # A decision recorded by a caller (ADR 0098): dec-r, whose precedent is st-d.
    "DECISION_RECORD": {"id": "dec-r", "props": {"text": "chose the bus", "chosen": "the bus", "alternatives": [],
                                                 "status": "decided", "precedentCheckedAt": datetime(2026, 11, 24, 12, 0, tzinfo=timezone.utc)}},
    "DECISION_EXISTING": {"id": "dec-r"},
    "DECISION_UNLINK_OWN": {"id": "dec-r"},
    "DECISION_UNLINK_FOLLOWERS": {"id": "dec-r"},
    "DECISION_EXPLICIT_PRECEDENT_WRITE": {"id": "dec-r"},
    "STATEMENT_GROUNDING_TO_MESSAGE": {"links": [{"sourceId": "dec-r", "targetId": "m1",
                                                  "props": {"sourceType": "Message", "role": "based_on"}}]},
    "STATEMENT_GROUNDING_TO_STATEMENT": {"links": [{"sourceId": "dec-r", "targetId": "st-1",
                                                    "props": {"sourceType": "Statement", "role": "based_on"}}]},
    "DECISIONS_BY_ID": {"ids": ["dec-r", "st-d"]},
    "DECISION_LINKS": {"ids": ["dec-r"]},
    "ANCHOR_NORM_ENTITIES": {"norms": ["grace", "acme"]},
    "ANCHOR_ALIAS_ENTITIES": {"norms": ["grace"]},
    # The graph-analytics steps: the analysis record's
    # step is a name, and each write's rows have the shape its statement reads.
    "ANALYSIS_LOCK": {"step": "salience"},
    "ANALYSIS_RECORDS": {"step": "salience"},
    "ANALYSIS_RECORD": {"step": "salience"},
    "SALIENCE_WRITE_MESSAGE": {"rows": [{"id": "m1", "salience": 0.5}]},
    "SALIENCE_WRITE_STATEMENT": {"rows": [{"id": "st-1", "salience": 1.0}]},
    "SALIENCE_WRITE_ENTITY": {"rows": [{"id": "e3", "salience": 0.25}]},
    "STRUCT_VECTORS_WRITE_MESSAGE": {"rows": [{"id": "m1", "v": [0.6, 0.8]}]},
    "STRUCT_VECTORS_WRITE_ENTITY": {"rows": [{"id": "e3", "v": [0.8, 0.6]}]},
    "PATH_STEP_MESSAGES": {"steps": [["e3", "e1"]]},
    "PATH_STEP_STATEMENTS": {"steps": [["e3", "e1"]]},
    # Resolution's graph-analytics parts.
    "NEIGHBOURHOOD_WRITE": {"rows": [{"id": "e3", "v": [0.6, 0.8]}, {"id": "e4", "v": [1.0, 0.0]}]},
    "SUGGESTIONS_WRITE": {"rows": [{"id": "sr-1", "a": "e1", "b": "e3", "score": 0.9, "common": 2}]},
    "BETWEENNESS_WRITE": {"rows": [{"id": "e3", "value": 0.75}, {"id": "e4", "value": 1.0}]},
    "NEIGHBOURHOOD_OF": {"ids": ["e3", "e4"]},
    # short_term.delete_message's statements (ADR 0123) run here on a message that does not exist, so
    # the end state this test checks stays what the other removing writes leave;
    # tests/test_delete_message.py checks what they do, on both engines.
    **{name: {"messageId": "m-gone"} for name in (
        "DELETE_MESSAGE_RELATION_SOURCES", "DELETE_MESSAGE_MENTION_COUNTS_USER", "DELETE_MESSAGE_MENTION_COUNTS_SHARED",
        "DELETE_MESSAGE_RULES", "DELETE_MESSAGE_STATEMENTS", "DELETE_MESSAGE_SUMMARY_SOURCES", "DELETE_MESSAGE_CURSORS")},
}

QUERY_NAMES = sorted(name for name in vars(Q) if name.isupper() and not name.startswith("_") and isinstance(getattr(Q, name), str))
PARAMETER = re.compile(r"\$([A-Za-z_][A-Za-z0-9_]*)")



def parameters(cypher: str) -> set[str]:
    return set(PARAMETER.findall(cypher))


def built_queries() -> dict[str, str]:
    """The statements the query module builds at run time, for every label they accept."""
    out = {"snapshot_unknown_labels": Q.snapshot_unknown_labels()}
    for label in Q.ERASE_AGENT_ITEMS:
        for i, query in enumerate(Q.erase_owned(label)):
            out[f"erase_owned({label})[{i}]"] = query
    for label in Q.SNAPSHOT_LABELS:
        out[f"snapshot_nodes_read({label})"] = Q.snapshot_nodes_read(label)
        out[f"snapshot_relationships_read({label})"] = Q.snapshot_relationships_read(label)
        out[f"snapshot_nodes_write({label})"] = Q.snapshot_nodes_write(label, ("Fact",))
        out[f"snapshot_relationships_write({label})"] = Q.snapshot_relationships_write(label, "Entity")
    out["Gds.project_nodes"] = Q.Gds.project_nodes("Statement", ("topic",))
    for holder in (Q.Gds, Q.GdsGraph):
        out.update({f"{holder.__name__}.{name}": value for name, value in _constants(holder).items()})
    return out


_CYPHER = re.compile(r"(CYPHER 25 )?(MATCH|OPTIONAL MATCH|MERGE|CREATE|UNWIND|WITH|RETURN|CALL) ")


def _constants(holder: Any) -> dict[str, str]:
    """The public upper-case string constants of a module or class."""
    return {name: value for name, value in vars(holder).items()
            if name.isupper() and not name.startswith("_") and isinstance(value, str)}



def statements() -> dict[str, str]:
    """Every statement of the query module, constants, those it holds only in a table (by label:
    `RETENTION_LIST[Message]`) and built ones, by name."""
    out = {name: getattr(Q, name) for name in QUERY_NAMES}
    named = {id(value) for value in out.values()}
    for table, values in vars(Q).items():
        if table.isupper() and isinstance(values, dict):
            out.update({f"{table}[{key}]": value for key, value in values.items()
                        if isinstance(value, str) and _CYPHER.match(value) and id(value) not in named})
    out.update(built_queries())
    out.update({f"connecting_paths({hops})": Q.connecting_paths(hops) for hops in range(1, 5)})
    return out


def sample_params(name: str, cypher: str, given: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Every parameter of `cypher`: from `given`, else `OVERRIDES[name]`, else `SAMPLES`; a
    parameter with no sample raises KeyError naming the statement and the parameter."""
    out = {}
    for p in parameters(cypher):
        if given is not None and p in given:
            out[p] = given[p]
        elif p in OVERRIDES.get(name, {}):
            out[p] = OVERRIDES[name][p]
        elif p in SAMPLES:
            out[p] = SAMPLES[p]
        else:
            raise KeyError(f"{name}: no sample value for ${p}; add one to SAMPLES")
    return out
