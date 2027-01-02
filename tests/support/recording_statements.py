"""Historical statements and change tables for the eight compatibility recordings.

The eight recordings, by the names used here:

    default        tests/test_off_means_unchanged.py
    reasoning      tests/test_off_means_unchanged_reasoning.py
    key_scope      tests/test_key_scope_off_unchanged.py
    learn_judged   tests/test_learn_judged_off_unchanged.py
    outcome_off    tests/test_outcome_off_unchanged.py
    outcome_v1     tests/test_outcome_v1_unchanged.py
    traces         tests/test_traces_unchanged.py
    write_stages   tests/test_write_properties_off.py

No recording is re-recorded. Each test passes what it loaded from its fixture through
`translate(name, expected)` before comparing, so a statement the library no longer sends as the
recording holds it is expected in its current form; every other part of a recording (hits, context
text, model requests, stage reports, the store) must stay byte-identical. A change that needs
anything else to differ stops for the maintainer.

`RECORDING_STATEMENTS` holds one `Replacement` per recorded statement text a later change replaced:

- `old`: the statement exactly as the recordings hold it, written out here (not read from
  `queries`, which no longer sends it, or sends it from another caller only);
- `new`: the statements sent in its place, in order (usually one), read from `queries`; it may
  hold the old statement itself, kept, with a statement now sent beside it;
- `added`: parameters every new statement receives on top of the recorded ones;
- `rewrite`: for a change that reshapes the recorded parameters themselves, the recorded
  parameters as the new statement receives them (by default unchanged);
- `recordings`: the recordings it applies to. A statement text two callers share (one changed,
  one not) is translated only in the recordings where the changed caller sent it:
  `ENTITY_FULLTEXT_SEARCH` is still what `learn` sends, so learn_judged keeps it;
- `adr`: the decision that replaced it, an ADR number or the change's name.

To extend the table, a later change appends its own `Replacement` entries and says in its pull
request which recordings each changes. `RECORDING_STORE` holds the named differences in stored
data (the schema record, alias ids; ADR 0244); `translate` applies them with the rest.

Two kinds of entry hold what a change adds rather than replaces:

- `RECORDING_ADDED`: one `Added` per store call a change adds: `call` (a write_batch) is inserted
  into the recorded list of calls at `path` (keys from the recording's root, the part a test loads
  for one engine) before the recorded call at `index`, or appended when `index` is the list's
  length;
- `RECORDING_STORE`: one `StoredNode` per node a change adds to the store dump at `path`; the
  dump's nodes are then ordered as the recordings order them (`test_off_means_unchanged.dump`: by
  their JSON).

Both are applied by `translate`, by path, before the replacements, so neither matches by content;
a test that loads only part of a recording passes that part's path as `at`. Every entry is the
same on both engines.

One kind of entry holds what a change sends beside a recorded statement (the caller-id reads
before a write, ADRs 0248 and 0255):

- `RECORDING_BEFORE`: one `Before` per statement a change sends before a recorded one, `recorded`
  (the text as the recordings hold it), in the recordings it names, with `statement` written out
  as it is sent (not read from `queries`, so a change to its text is one the recordings see):
  `placed` says whether it is a read sent before the store call that holds `recorded`, or a
  statement sent before it in its write batch; `params` makes its parameters from the recorded
  statement's. Matched by content, before the replacements, so `recorded` is the old text when a
  `Replacement` also changes it.

One kind of entry holds what a change sends after a recorded statement (the trace fulltext legs):
- `RECORDING_AFTER`: one `After` per read a change sends after a recorded vector read, with the
  same matching rules as `Before` and an optional parameter predicate for two queries that share
  a statement. `recording_trace_outputs.py` accounts for the new leg's reports and hits.

One kind of entry holds what a change alters in stored data (schema draft changes):

- `RECORDING_CHANGED`: one `Changed` per stored item a change alters: wherever a store dump of the
  recordings it names holds `before` (a node or a relationship, exactly as `dump` writes it), it
  is expected as `after`, and the dump's list is ordered again as the recordings order it.
  Matched by content, every value written out, so a dump that holds `before` nowhere fails
  `tests/test_recording_compatibility.py`.
"""

from __future__ import annotations

import json

from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Callable, Mapping

from neo4j_agent_memory import keys, queries as Q

RECORDINGS = frozenset({"default", "reasoning", "key_scope", "learn_judged", "outcome_off", "outcome_v1", "traces",
                        "write_stages"})
EXACT_RECORDINGS = frozenset({"outcome_off"})
LEGACY_RECORDING_FILES = {
    "learn_judged": "learn_judged_off_unchanged.json",
    "outcome_v1": "outcome_v1_unchanged.json",
    "traces": "traces_unchanged.json",
    "write_stages": "write_stages_unchanged.json",
}


def _unchanged(params: Mapping[str, Any], variant: str = "") -> dict[str, Any]:
    return dict(params)


@dataclass(frozen=True)
class Replacement:
    adr: str
    old: str
    new: tuple[str, ...]
    recordings: frozenset[str]
    added: Mapping[str, Any] = field(default_factory=dict)
    rewrite: Callable[[Mapping[str, Any], str], dict[str, Any]] = _unchanged

    def __post_init__(self) -> None:
        assert self.recordings <= RECORDINGS, self.recordings - RECORDINGS
        assert self.new != (self.old,) or self.rewrite is not _unchanged or self.added


# ADR 0228: the read path's fulltext legs return the index's page size with their rows.
_MESSAGE_FULLTEXT_SEARCH = (
    'CYPHER 25 MATCH (m:Message) SEARCH m IN (FULLTEXT INDEX idx_message_fulltext FOR $text '
    'LIMIT $fetch) SCORE AS score WHERE (m.userId = $userId OR ($userId IS NULL AND m.userId IS '
    'NULL)) AND ($conversationId IS NULL OR m.conversationId = $conversationId) RETURN m.id AS '
    'id, m.conversationId AS conversationId, m.userId AS userId, m.role AS role, m.content AS '
    'content, m.metadata AS metadata, m.index AS `index`, m.createdAt AS createdAt, score ORDER '
    'BY score DESC LIMIT $k'
)
_STATEMENT_FULLTEXT_SEARCH = (
    'CYPHER 25 MATCH (s:Statement) SEARCH s IN (FULLTEXT INDEX idx_statement_fulltext FOR $text '
    'LIMIT $fetch) SCORE AS score WHERE (s.userId = $userId OR ($userId IS NULL AND s.userId IS '
    'NULL)) AND $label IN labels(s) AND ($category IS NULL OR s.category = $category) RETURN '
    's.id AS id, labels(s) AS labels, s.userId AS userId, s.conversationId AS conversationId, '
    's.text AS text, s.subject AS subject, s.predicate AS predicate, s.object AS object, '
    's.category AS category, s.preference AS preference, s.context AS context, s.kind AS kind, '
    's.saidAt AS saidAt, score ORDER BY score DESC LIMIT $k'
)
# Unchanged in `queries` and still sent by `learn` (the write path); `search()` and `context()`
# send ENTITY_FULLTEXT_PAGED instead.
_ENTITY_FULLTEXT_SEARCH = (
    'CYPHER 25 MATCH (e:Entity) SEARCH e IN (FULLTEXT INDEX idx_entity_fulltext FOR $text LIMIT '
    '$fetch) SCORE AS score WHERE (e.userId = $userId OR ($userId IS NULL AND e.userId IS NULL)) '
    'AND e.mergedInto IS NULL RETURN e.id AS id, e.name AS name, e.type AS type, e.description '
    'AS description, e.canonicalName AS canonicalName, e.aliases AS aliases, e.key AS key, '
    'e.userId AS userId, e.createdAt AS createdAt, e.updatedAt AS updatedAt, e.mergedInto AS '
    'mergedInto, score ORDER BY score DESC LIMIT $k'
)

# ADR 0246: get_tool_stats also filters by the scope's conversation (sent with `conversationId`
# already, so no parameter is added). The reasoning recording calls it with a user scope only.
_TOOL_STATS = (
    "MATCH (rt:ReasoningTrace)-[:HAS_STEP]->(:AgentStep)-[:USED_TOOL]->(tc:ToolCall) WHERE (rt.userId = "
    "$userId OR ($userId IS NULL AND rt.userId IS NULL)) AND ($toolName IS NULL OR tc.toolName = $toolName) "
    "WITH DISTINCT tc WITH tc.toolName AS name, count(tc) AS totalCalls, sum(CASE WHEN tc.status = "
    "'success' THEN 1 ELSE 0 END) AS successfulCalls, sum(CASE WHEN tc.status IN ['failure', 'error', "
    "'timeout'] THEN 1 ELSE 0 END) AS failedCalls, avg(tc.durationMs) AS avgDurationMs RETURN name, "
    "totalCalls, successfulCalls, failedCalls, avgDurationMs ORDER BY totalCalls DESC, name"
)

# ADR 0250: an alias is written with its key and its entity's userId; the resolve stage sends each
# norm with the alias's id. The recordings that run it (key_scope, write_stages) hold three aliases,
# all of user u1: (entity, norm), the id `keys.alias_id` derives, written out, and the recordings
# whose store holds it.
_RESOLVE_ALIASES_WRITE = (
    "MATCH (t:Entity {id: $targetId}) WHERE (t.userId = $userId OR ($userId IS NULL AND t.userId IS NULL)) "
    "UNWIND $norms AS norm MERGE (a:Alias {norm: norm, entityId: t.id}) MERGE (a)-[:ALIAS_OF]->(t)"
)
_RESOLVE_RUN = frozenset({"key_scope", "write_stages"})
_ALIASES: tuple[tuple[tuple[str, str], str, frozenset[str]], ...] = (
    (("0f1e6ab6-da24-51c4-9b2e-1d21e24abbe5", "robert jones"), "5d02ed01-9036-53ee-9f73-08c7ff7187b6",
     frozenset({"key_scope"})),
    (("43a1683e-d960-5a1f-95ae-1763039242f6", "maria lopez"), "d477160d-3ddc-5507-b2b1-bf91e8e407dd", _RESOLVE_RUN),
    (("4cfa7885-59d1-57dc-80c6-1430962e2055", "lisbon"), "520d4054-aa50-5030-b9a9-a1b6c6150bd9",
     frozenset({"key_scope"})),
)
_ALIAS_IDS = {pair: alias for pair, alias, _ in _ALIASES}
_ALIAS_USER = "u1"


def _alias_rows(params: Mapping[str, Any], variant: str = "") -> dict[str, Any]:
    """RESOLVE_ALIASES_WRITE's recorded `norms` as the rows it is sent now, each with its alias id."""
    rows = [{"id": _ALIAS_IDS[(params["targetId"], norm)], "norm": norm} for norm in params["norms"]]
    return {**{key: value for key, value in params.items() if key != "norms"}, "rows": rows}


# Forgetting a user also removes the aliases that
# hold the user's userId, whatever became of their entity; the statement that removes them through
# the user's entities is unchanged and still sent first.
_DELETE_SCOPE_ALIASES = (
    "MATCH (a:Alias)-[:ALIAS_OF]->(e:Entity) WHERE $conversationId IS NULL AND (e.userId = $userId OR ($userId IS "
    "NULL AND e.userId IS NULL)) WITH DISTINCT a DETACH DELETE a"
)

# The message vector legs ask the index for $fetch rows
# ($k times `search.fulltext_overfetch`, 10 in every recording), order by score and then by when each
# message was written, and cut to $k after the index.
_MESSAGE_VECTOR_SEARCH = (
    'CYPHER 25 MATCH (m:Message) SEARCH m IN (VECTOR INDEX idx_message_embedding FOR $embedding WHERE {where} '
    'LIMIT $k) SCORE AS score RETURN m.id AS id, m.conversationId AS conversationId, m.userId AS userId, m.role '
    'AS role, m.content AS content, m.metadata AS metadata, m.index AS `index`, m.createdAt AS createdAt, score '
    'ORDER BY score DESC'
)
_RECORDED_OVERFETCH = 10

# The outcome marker read gained the conversation's owner for the delayed-write guard.
_RECORDED_OUTCOME_CONVERSATIONS = (
    "MATCH (c:Conversation) WHERE c.judgedPrompt IS NOT NULL OR c.judgedFailures IS NOT NULL "
    "OR c.judgedVerdict IS NOT NULL "
    "RETURN c.id AS id, c.judgedPrompt AS judgedPrompt, c.judgedMessageCount AS judgedMessageCount, "
    "c.judgedLastMessageId AS judgedLastMessageId, c.judgedFailures AS judgedFailures ORDER BY id"
)


def _over_fetched(params: Mapping[str, Any], variant: str = "") -> dict[str, Any]:
    """A message vector leg's recorded parameters, with the $fetch it is sent now."""
    return {**params, "fetch": params["k"] * _RECORDED_OVERFETCH}


_READ_PATH = frozenset({"default", "reasoning", "key_scope", "outcome_off", "outcome_v1", "traces"})

# ADR 0247: a batch of messages is written all or nothing; MESSAGES_WRITE first counts the batch's
# ids (`$ids`, the ids of `$messages` in order) held by another conversation's message. Every
# recording calls `remember`; these three hold its calls (the others start recording after it).
_REMEMBERED = frozenset({"default", "reasoning", "key_scope"})
_MESSAGES_WRITE = (
    "MERGE (c:Conversation {id: $conversationId}) ON CREATE SET c.userId = $userId, c.workspaceId = $workspaceId, "
    "c.sessionId = $sessionId, c.createdAt = $now WITH c WHERE (c.userId = $userId OR ($userId IS NULL AND c.userId "
    "IS NULL)) SET c.updatedAt = $now, c.sessionId = coalesce(c.sessionId, $sessionId) WITH c OPTIONAL MATCH "
    "(c)-[:HAS_MESSAGE]->(x:Message) WITH c, coalesce(max(x.index), -1) AS last UNWIND $messages AS row MERGE "
    "(m:Message {id: row.id}) ON CREATE SET m.index = last + 1 + row.offset, m.conversationId = c.id, m += "
    "row.createProps WITH c, m, row WHERE m.conversationId = c.id SET m += row.props, m.userId = c.userId MERGE "
    "(c)-[:HAS_MESSAGE]->(m)"
)


def _message_ids(params: Mapping[str, Any]) -> list[str]:
    return [row["id"] for row in params["messages"]]


def _with_message_ids(params: Mapping[str, Any], variant: str = "") -> dict[str, Any]:
    return {**params, "ids": _message_ids(params)}

# Every other search ordered by score alone gains the same final keys (older first), which
# the recordings' results do not see; the vector legs of statements, entities and traces as recorded.
_STATEMENT_VECTOR_SEARCH_USER = (
    'CYPHER 25 MATCH (s:Statement) SEARCH s IN (VECTOR INDEX idx_statement_embedding FOR $embedding WHERE s.userId '
    '= $userId LIMIT $fetch) SCORE AS score WHERE $label IN labels(s) AND ($category IS NULL OR s.category = '
    '$category) RETURN s.id AS id, labels(s) AS labels, s.userId AS userId, s.conversationId AS conversationId, '
    's.text AS text, s.subject AS subject, s.predicate AS predicate, s.object AS object, s.category AS category, '
    's.preference AS preference, s.context AS context, s.kind AS kind, s.saidAt AS saidAt, score ORDER BY score '
    'DESC LIMIT $k'
)
_ENTITY_VECTOR_SEARCH_USER = (
    'CYPHER 25 MATCH (e:Entity) SEARCH e IN (VECTOR INDEX idx_entity_embedding FOR $embedding WHERE e.userId = '
    '$userId LIMIT $fetch) SCORE AS score WHERE e.mergedInto IS NULL RETURN e.id AS id, e.name AS name, e.type AS '
    'type, e.description AS description, e.canonicalName AS canonicalName, e.aliases AS aliases, e.key AS key, '
    'e.userId AS userId, e.createdAt AS createdAt, e.updatedAt AS updatedAt, e.mergedInto AS mergedInto, score '
    'ORDER BY score DESC LIMIT $k'
)
_TRACE_VECTOR_SEARCH_USER = (
    'CYPHER 25 MATCH (rt:ReasoningTrace) SEARCH rt IN (VECTOR INDEX idx_reasoningtrace_task_embedding FOR '
    '$embedding WHERE rt.userId = $userId LIMIT $fetch) SCORE AS score WHERE ($successOnly = false OR rt.success = '
    'true) OPTIONAL MATCH (c:Conversation {id: rt.conversationId}) RETURN rt.id AS id, rt.conversationId AS '
    'conversationId, c.sessionId AS sessionId, rt.userId AS userId, rt.task AS task, rt.outcome AS outcome, '
    'rt.success AS success, rt.startedAt AS startedAt, rt.completedAt AS completedAt, score ORDER BY score DESC '
    'LIMIT $k'
)

# Before past runs as context came newest first among equally similar runs.
_OLD_CONTEXT_TRACES_USER = (
    'CYPHER 25 MATCH (rt:ReasoningTrace) SEARCH rt IN (VECTOR INDEX idx_reasoningtrace_task_embedding FOR '
    '$embedding WHERE rt.userId = $userId LIMIT $fetch) SCORE AS score WHERE rt.completedAt IS NOT NULL '
    'RETURN rt.id AS id, rt.task AS task, rt.outcome AS outcome, rt.success AS success, rt.completedAt AS '
    'completedAt, score ORDER BY score DESC, id LIMIT $k'
)
_OLD_CONTEXT_TRACES_SHARED = (
    'CYPHER 25 MATCH (rt:ReasoningTrace) SEARCH rt IN (VECTOR INDEX idx_reasoningtrace_task_embedding FOR '
    '$embedding WHERE rt.userId IS NULL LIMIT $fetch) SCORE AS score WHERE rt.completedAt IS NOT NULL RETURN '
    'rt.id AS id, rt.task AS task, rt.outcome AS outcome, rt.success AS success, rt.completedAt AS '
    'completedAt, score ORDER BY score DESC, id LIMIT $k'
)
_OLD_CONTEXT_TRACES_JUDGED_USER = (
    'CYPHER 25 MATCH (rt:ReasoningTrace) SEARCH rt IN (VECTOR INDEX idx_reasoningtrace_task_embedding FOR '
    '$embedding WHERE rt.userId = $userId LIMIT $fetch) SCORE AS score WHERE rt.completedAt IS NOT NULL '
    'RETURN rt.id AS id, rt.task AS task, rt.outcome AS outcome, rt.success AS success, rt.completedAt AS '
    'completedAt, CASE WHEN rt.judgedTraceUpdatedAt = toString(coalesce(rt.updatedAt, rt.completedAt)) THEN '
    'rt.judgedVerdict ELSE null END AS judgedVerdict, CASE WHEN rt.judgedTraceUpdatedAt = '
    'toString(coalesce(rt.updatedAt, rt.completedAt)) THEN rt.judgedScore ELSE null END AS judgedScore, CASE '
    'WHEN rt.judgedTraceUpdatedAt = toString(coalesce(rt.updatedAt, rt.completedAt)) THEN rt.judgedReason '
    'ELSE null END AS judgedReason, score ORDER BY score DESC, id LIMIT $k'
)
_OLD_CONTEXT_TRACES_JUDGED_SHARED = (
    'CYPHER 25 MATCH (rt:ReasoningTrace) SEARCH rt IN (VECTOR INDEX idx_reasoningtrace_task_embedding FOR '
    '$embedding WHERE rt.userId IS NULL LIMIT $fetch) SCORE AS score WHERE rt.completedAt IS NOT NULL RETURN '
    'rt.id AS id, rt.task AS task, rt.outcome AS outcome, rt.success AS success, rt.completedAt AS '
    'completedAt, CASE WHEN rt.judgedTraceUpdatedAt = toString(coalesce(rt.updatedAt, rt.completedAt)) THEN '
    'rt.judgedVerdict ELSE null END AS judgedVerdict, CASE WHEN rt.judgedTraceUpdatedAt = '
    'toString(coalesce(rt.updatedAt, rt.completedAt)) THEN rt.judgedScore ELSE null END AS judgedScore, CASE '
    'WHEN rt.judgedTraceUpdatedAt = toString(coalesce(rt.updatedAt, rt.completedAt)) THEN rt.judgedReason '
    'ELSE null END AS judgedReason, score ORDER BY score DESC, id LIMIT $k'
)
_MESSAGE_VECTOR_LEGS = (
    _MESSAGE_VECTOR_SEARCH.format(where="m.userId = $userId"),
    _MESSAGE_VECTOR_SEARCH.format(where="m.userId IS NULL"),
    _MESSAGE_VECTOR_SEARCH.format(where="m.userId = $userId AND m.conversationId = $conversationId"),
    _MESSAGE_VECTOR_SEARCH.format(where="m.userId IS NULL AND m.conversationId = $conversationId"),
    Q.MESSAGE_VECTOR_SEARCH_USER, Q.MESSAGE_VECTOR_SEARCH_SHARED,
    Q.MESSAGE_VECTOR_SEARCH_USER_CONVERSATION, Q.MESSAGE_VECTOR_SEARCH_SHARED_CONVERSATION,
)
_MESSAGE_LEGS = (*_MESSAGE_VECTOR_LEGS, _MESSAGE_FULLTEXT_SEARCH, Q.MESSAGE_FULLTEXT_PAGED)


_MINTED = {"identifier": "<identifier>", "rev": "<rev>"}


_JUDGED = "4cfa7885-59d1-57dc-80c6-1430962e2055"
_ADDED_ENTITY = "b11c8660-6715-5e89-9072-d49ffb1c9dab"


def _stamp(stage: str, variant: str, *, judged: bool = False) -> dict:
    """A fixture's prompt choices are fixed, including two extractors on identical data."""
    prompts = {
        "extract": ("graphrag-core-properties" if variant.startswith("properties/") else
                    "graphrag-core" if variant == "general" else "extract-v1"),
        "learn": "skills-v2" if variant.startswith("rules/") else "skills-v1",
        "resolve": "judge-v2" if judged else None,
        "distill": "distill-v1",
        "summarize": "summarize-v1",
    }
    prompt = prompts.get(stage)
    return {"stage": stage, "prompt": prompt, "model": "fake-model" if prompt else None,
            "principalId": None, "principalKind": None}


def _mint_rows(field: str, stage: str):
    def rewrite(params, variant=""):
        def stamp(row):
            if stage != "fact":
                return _stamp(stage, variant)
            if row["props"].get("kind") == "property":
                return _stamp("extract", variant)
            return _stamp("distill" if "messageIndex" in row["props"] else "explicit", variant)

        return {**params, field: [{**row, **_MINTED, "stamp": stamp(row)} for row in params[field]]}

    return rewrite


def _review_key(params, variant=""):
    item = keys.derived_id("same_as", params["fromId"], params["toId"])
    return {**params, "sameAs": {**params["sameAs"], "itemId": item}}


def _resolve(params, variant=""):
    return {**params, **_MINTED, "stamp": _stamp("resolve", variant, judged=params["targetId"] == _JUDGED)}


# Historical statements before public identity and revision history.
_OLD_DELETE_SCOPE_STATEMENTS = (
    'MATCH (s:Statement) WHERE (s.userId = $userId OR ($userId IS NULL AND s.userId IS NULL)) AND '
    '($conversationId IS NULL OR s.conversationId = $conversationId) DETACH DELETE s'
)
_OLD_DELETE_SCOPE_ENTITIES = (
    'MATCH (e:Entity) WHERE $conversationId IS NULL AND (e.userId = $userId OR ($userId IS NULL AND '
    'e.userId IS NULL)) DETACH DELETE e'
)
_OLD_ENTITIES_WRITE = (
    'UNWIND $entities AS row MERGE (e:Entity {key: row.key}) ON CREATE SET e.id = row.id, e.name = '
    'row.name, e.canonicalName = row.name, e.normName = row.normName, e.type = row.type, e.userId = '
    '$userId, e.workspaceId = $workspaceId, e.createdAt = $now WITH e, row WHERE (e.userId = $userId OR '
    '($userId IS NULL AND e.userId IS NULL)) OPTIONAL MATCH (t:Entity {id: e.mergedInto}) WHERE (t.userId '
    '= $userId OR ($userId IS NULL AND t.userId IS NULL)) WITH row, coalesce(t, e) AS live SET '
    'live.updatedAt = $now, live.description = coalesce(row.description, live.description), live.embedding '
    '= CASE WHEN row.description IS NULL AND live.embedding IS NOT NULL THEN live.embedding ELSE '
    'row.embedding END, live.aliases = CASE WHEN row.name = live.name OR row.name IN '
    'coalesce(live.aliases, []) THEN live.aliases ELSE coalesce(live.aliases, []) + row.name END'
)
_OLD_ENTITY_BY_KEY = (
    'MATCH (e:Entity {key: $key}) WHERE (e.userId = $userId OR ($userId IS NULL AND e.userId IS NULL)) '
    'RETURN e.id AS id, e.name AS name, e.type AS type, e.description AS description, e.canonicalName AS '
    'canonicalName, e.aliases AS aliases, e.key AS key, e.userId AS userId, e.createdAt AS createdAt, '
    'e.updatedAt AS updatedAt, e.mergedInto AS mergedInto'
)
_OLD_ENTITY_BY_ID = (
    'MATCH (e:Entity {id: $entityId}) WHERE (e.userId = $userId OR ($userId IS NULL AND e.userId IS NULL)) '
    'RETURN e.id AS id, e.name AS name, e.type AS type, e.description AS description, e.canonicalName AS '
    'canonicalName, e.aliases AS aliases, e.key AS key, e.userId AS userId, e.createdAt AS createdAt, '
    'e.updatedAt AS updatedAt, e.mergedInto AS mergedInto'
)
_OLD_ENTITY_MERGE = (
    'MATCH (s:Entity {id: $sourceId}), (t:Entity {id: $targetId}) WHERE (s.userId = $userId OR ($userId IS '
    'NULL AND s.userId IS NULL)) AND (t.userId = $userId OR ($userId IS NULL AND t.userId IS NULL)) AND '
    's.mergedInto IS NULL AND t.mergedInto IS NULL SET s.mergedInto = t.id, s.mergedAt = $now, t.updatedAt '
    '= $now, t.canonicalName = coalesce($canonicalName, t.canonicalName), t.aliases = reduce(acc = [], a '
    'IN coalesce(t.aliases, []) + [s.name] + coalesce(s.aliases, []) | CASE WHEN a = t.name OR a IN acc '
    'THEN acc ELSE acc + a END)'
)
_OLD_FACTS_WRITE = (
    'UNWIND $statements AS row MERGE (s:Statement {id: row.id}) ON CREATE SET s:Fact, s.userId = $userId '
    'WITH s, row WHERE s:Fact AND (s.userId = $userId OR ($userId IS NULL AND s.userId IS NULL)) SET s += '
    'row.props'
)
_OLD_PREFERENCES_WRITE = (
    'UNWIND $statements AS row MERGE (s:Statement {id: row.id}) ON CREATE SET s:Preference, s.userId = '
    '$userId WITH s, row WHERE s:Preference AND (s.userId = $userId OR ($userId IS NULL AND s.userId IS '
    'NULL)) SET s += row.props'
)
_OLD_STATEMENTS_BY_ID = (
    'MATCH (s:Statement) WHERE s.id IN $ids AND (s.userId = $userId OR ($userId IS NULL AND s.userId IS '
    'NULL)) RETURN s.id AS id, labels(s) AS labels, s.userId AS userId, s.conversationId AS '
    'conversationId, s.text AS text, s.subject AS subject, s.predicate AS predicate, s.object AS object, '
    's.category AS category, s.preference AS preference, s.context AS context, s.kind AS kind, s.saidAt AS '
    'saidAt'
)
_OLD_DECISIONS_WRITE = (
    'UNWIND $statements AS row MERGE (s:Statement {id: row.id}) ON CREATE SET s:Decision, s.userId = '
    '$userId WITH s, row WHERE s:Decision AND (s.userId = $userId OR ($userId IS NULL AND s.userId IS '
    'NULL)) SET s += row.props'
)
_OLD_ENTITIES_EXTRACT_WRITE = (
    'UNWIND $entities AS row MERGE (e:Entity {key: row.key}) ON CREATE SET e.id = row.id, e.name = '
    'row.name, e.canonicalName = row.name, e.normName = row.normName, e.type = row.type, e.userId = '
    "$userId, e.workspaceId = $workspaceId, e.createdAt = $now, e.origin = 'extract' WITH e, row WHERE "
    '(e.userId = $userId OR ($userId IS NULL AND e.userId IS NULL)) SET e.updatedAt = $now, e.description '
    '= coalesce(e.description, row.description), e.embedding = CASE WHEN row.embedding IS NULL THEN '
    'e.embedding ELSE row.embedding END, e.aliases = CASE WHEN row.name = e.name OR row.name IN '
    'coalesce(e.aliases, []) THEN e.aliases ELSE coalesce(e.aliases, []) + row.name END'
)
_OLD_RESOLVE_TARGET_DESCRIPTION = (
    'MATCH (t:Entity {id: $targetId}) WHERE (t.userId = $userId OR ($userId IS NULL AND t.userId IS NULL)) '
    'AND t.description IS NULL SET t.description = $description, t.embedding = coalesce($embedding, '
    't.embedding), t.updatedAt = $now'
)
_OLD_CONTEXT_ENTITIES = (
    'MATCH (e:Entity) WHERE e.id IN $entityIds AND (e.userId = $userId OR ($userId IS NULL AND e.userId IS '
    'NULL)) AND e.mergedInto IS NULL RETURN e.id AS id, e.name AS name, e.type AS type, e.description AS '
    'description, e.canonicalName AS canonicalName, e.aliases AS aliases, e.key AS key, e.userId AS '
    'userId, e.createdAt AS createdAt, e.updatedAt AS updatedAt, e.mergedInto AS mergedInto, e.normName AS '
    'normName, e.mentionCount AS mentionCount'
)
_OLD_OBSERVATION_WRITE = (
    'MATCH (c:Conversation {id: $conversationId}) UNWIND $observations AS row MERGE (o:Observation {id: '
    'row.id}) ON CREATE SET o.conversationId = c.id, o.createdAt = $now WITH c, o, row WHERE '
    'o.conversationId = c.id SET o += row.props MERGE (c)-[:HAS_OBSERVATION]->(o)'
)
_OLD_DELETE_SCOPE_SUMMARIES = (
    'MATCH (c:Conversation) WHERE (c.userId = $userId OR ($userId IS NULL AND c.userId IS NULL)) AND '
    '($conversationId IS NULL OR c.id = $conversationId) MATCH (c)-[:HAS_OBSERVATION|HAS_REFLECTION]->(x) '
    'WITH DISTINCT x DETACH DELETE x'
)
_OLD_CLEAR_SCOPE_COMMUNITY_SUMMARIES = (
    'MATCH (c:Community) WHERE $conversationId IS NOT NULL AND $conversationFound AND (c.userId = $userId '
    'OR ($userId IS NULL AND c.userId IS NULL)) REMOVE c.name, c.summary, c.summaryInputHash, '
    'c.summaryPrompt, c.summaryModel, c.summarizedAt, c.summaryFailures, c.summaryError'
)
_OLD_SKILL_WRITE = (
    "UNWIND $skills AS row MERGE (sk:Skill {id: row.id}) ON CREATE SET sk.origin = 'learn', sk.userId = "
    '$userId, sk.workspaceId = $workspaceId, sk.createdAt = $now, sk.leaderTraceId = row.leaderTraceId '
    "WITH sk, row WHERE sk.origin = 'learn' AND (sk.userId = $userId OR ($userId IS NULL AND sk.userId IS "
    'NULL)) SET sk += row.props, sk.updatedAt = $now'
)
_OLD_SKILL_VERSION_WRITE = (
    "MATCH (sk:Skill {id: $skillId}) WHERE sk.origin = 'learn' AND (sk.userId = $userId OR ($userId IS "
    'NULL AND sk.userId IS NULL)) MERGE (sv:SkillVersion {id: $versionId}) ON CREATE SET sv.skillId = '
    'sk.id WITH sk, sv WHERE sv.skillId = sk.id SET sv += $version MERGE (sk)-[:HAS_VERSION]->(sv)'
)
_OLD_RULES_WRITE = (
    'UNWIND $rules AS row MERGE (s:Statement {id: row.id}) ON CREATE SET s:Rule, s.userId = $userId, '
    's.text = row.text, s.category = row.category, s.saidAt = row.saidAt, s.createdAt = $now WITH s, row '
    'WHERE s:Rule AND (s.userId = $userId OR ($userId IS NULL AND s.userId IS NULL)) SET s.embedding = '
    'row.embedding, s.updatedAt = $now'
)
_OLD_DELETE_SCOPE_SKILLS = (
    "MATCH (sk:Skill) WHERE sk.origin = 'learn' AND (sk.userId = $userId OR ($userId IS NULL AND sk.userId "
    'IS NULL)) AND ($conversationId IS NULL OR EXISTS { MATCH '
    '(sk)-[:HAS_VERSION]->(:SkillVersion)-[:DISTILLED_FROM]->(rt:ReasoningTrace) WHERE rt.conversationId = '
    '$conversationId AND (rt.userId = $userId OR ($userId IS NULL AND rt.userId IS NULL)) }) OPTIONAL '
    'MATCH (sk)-[:HAS_VERSION]->(sv:SkillVersion) WITH collect(DISTINCT sk) + collect(DISTINCT sv) AS '
    'doomed UNWIND doomed AS n DETACH DELETE n'
)
_OLD_FORGET_CONVERSATION_RULES = (
    'MATCH (s:Statement)-[:GROUNDED_IN]->(x) WHERE $conversationId IS NOT NULL AND (s.userId = $userId OR '
    '($userId IS NULL AND s.userId IS NULL)) AND s:Rule AND x.conversationId = $conversationId WITH '
    'DISTINCT s WHERE NOT EXISTS { MATCH (s)-[:GROUNDED_IN]->(y) WHERE y.conversationId IS NULL OR '
    'y.conversationId <> $conversationId } DETACH DELETE s'
)
_OLD_FORGET_DRAWN_USER_REFLECTIONS = (
    'MATCH (c:Conversation) WHERE $conversationId IS NOT NULL AND (c.userId = $userId OR ($userId IS NULL '
    'AND c.userId IS NULL)) AND c.id = $conversationId MATCH '
    '(c)-[:HAS_OBSERVATION|HAS_REFLECTION]->(x)<-[:GROUNDED_IN*1..2]-(r:Reflection) WHERE r.conversationId '
    'IS NULL AND r.userId IS NOT NULL AND r.userId = c.userId WITH DISTINCT r DETACH DELETE r'
)

_OLD_TRACE_WRITE = (
    'MERGE (c:Conversation {id: $conversationId}) ON CREATE SET c.userId = $userId, c.workspaceId = '
    '$workspaceId, c.sessionId = $sessionId, c.createdAt = $now WITH c WHERE (c.userId = $userId OR ($userId '
    'IS NULL AND c.userId IS NULL)) SET c.updatedAt = $now, c.sessionId = coalesce(c.sessionId, $sessionId) '
    'MERGE (rt:ReasoningTrace {id: $traceId}) ON CREATE SET rt.conversationId = c.id, rt.userId = c.userId '
    'WITH c, rt WHERE rt.conversationId = c.id SET rt += $trace MERGE (c)-[:HAS_TRACE]->(rt)'
)
_OLD_STEP_WRITE = (
    'MATCH (rt:ReasoningTrace {id: $traceId}) WHERE (rt.userId = $userId OR ($userId IS NULL AND rt.userId IS '
    'NULL)) MATCH (c:Conversation {id: rt.conversationId}) OPTIONAL MATCH (rt)-[:HAS_STEP]->(prev:AgentStep) '
    'WITH rt, c, coalesce(max(prev.stepNumber), 0) + 1 AS n MERGE (s:AgentStep {id: $stepId}) ON CREATE SET '
    's.stepNumber = n, s.traceId = rt.id, s.conversationId = rt.conversationId WITH rt, c, s WHERE s.traceId = '
    'rt.id SET s += $step, rt.updatedAt = $now MERGE (rt)-[h:HAS_STEP]->(s) ON CREATE SET h.order = '
    's.stepNumber MERGE (c)-[:HAS_STEP]->(s)'
)
_OLD_TOOL_CALL_WRITE = (
    'MATCH (rt:ReasoningTrace)-[:HAS_STEP]->(s:AgentStep {id: $stepId}) WHERE (rt.userId = $userId OR ($userId '
    'IS NULL AND rt.userId IS NULL)) MERGE (tc:ToolCall {id: $toolCallId}) ON CREATE SET tc.stepId = s.id, '
    'tc.conversationId = s.conversationId WITH s, tc WHERE tc.stepId = s.id SET tc += $toolCall MERGE '
    '(s)-[:USED_TOOL]->(tc) MERGE (t:Tool {toolName: tc.toolName}) ON CREATE SET t.name = tc.toolName, '
    't.createdAt = $now SET t.lastUsedAt = $now MERGE (tc)-[:INSTANCE_OF]->(t)'
)
_OLD_RELATIONSHIPS_WRITE = (
    'UNWIND $relationships AS row MATCH (s:Entity {id: row.sourceId}), (t:Entity {id: row.targetId}) WHERE '
    '(s.userId = $userId OR ($userId IS NULL AND s.userId IS NULL)) AND (t.userId = $userId OR ($userId IS '
    'NULL AND t.userId IS NULL)) AND s.mergedInto IS NULL AND t.mergedInto IS NULL MERGE '
    '(s)-[r:$(row.type)]->(t) ON CREATE SET r.id = row.id, r.firstSeenAt = $now, r.method = row.method SET r '
    '+= row.props, r.lastSeenAt = $now'
)
_OLD_EXTRACTED_RELATIONSHIPS_WRITE = (
    'UNWIND $relationships AS row MATCH (s:Entity {id: row.sourceId}), (t:Entity {id: row.targetId}) WHERE '
    '(s.userId = $userId OR ($userId IS NULL AND s.userId IS NULL)) AND (t.userId = $userId OR ($userId IS '
    'NULL AND t.userId IS NULL)) AND s.mergedInto IS NULL AND t.mergedInto IS NULL MERGE '
    '(s)-[r:$(row.type)]->(t) ON CREATE SET r.id = row.id, r.firstSeenAt = row.seenAt, r.method = row.method '
    'SET r.lastSeenAt = CASE WHEN r.lastSeenAt IS NULL OR row.seenAt > r.lastSeenAt THEN row.seenAt ELSE '
    'r.lastSeenAt END, r.sourceMessages = reduce(acc = coalesce(r.sourceMessages, []), x IN row.sourceMessages '
    '| CASE WHEN x IN acc THEN acc ELSE acc + x END)'
)
_OLD_STATEMENTS_OF_MESSAGES_EXCEPT_PROPERTIES = (
    'MATCH (m:Message) WHERE m.id IN $messageIds MATCH (s:Statement)-[:EXTRACTED_FROM]->(m) RETURN s.id AS id, '
    'm.id AS messageId, s.text AS text, s.subject AS subject, s.object AS object ORDER BY id, messageId'
)
_OLD_SKILL_COMPONENTS_WRITE = (
    'UNWIND $components AS row MATCH (sv:SkillVersion {id: $versionId}) MERGE (sc:SkillComponent {id: row.id}) '
    'ON CREATE SET sc.skillVersionId = sv.id SET sc += row.props MERGE (sv)-[:HAS_COMPONENT]->(sc)'
)
_OLD_SKILL_STEPS_WRITE = (
    'UNWIND $steps AS row MATCH (sv:SkillVersion {id: $versionId}) MERGE (st:SkillStep {id: row.id}) ON CREATE '
    'SET st.skillVersionId = sv.id SET st += row.props MERGE (sv)-[:HAS_STEP]->(st)'
)

RECORDING_STATEMENTS: tuple[Replacement, ...] = (
    Replacement("0351",
                "MATCH (a:Entity {id: $fromId}), (b:Entity {id: $toId}) WHERE "
                "(a.userId = $userId OR ($userId IS NULL AND a.userId IS NULL)) AND "
                "(b.userId = $userId OR ($userId IS NULL AND b.userId IS NULL)) AND NOT EXISTS { MATCH "
                "(a)-[:SAME_AS]-(b) } CREATE (a)-[r:SAME_AS]->(b) SET r += $sameAs, r.createdAt = $now",
                (Q.SAME_AS_CREATE,), frozenset({"key_scope", "write_stages"}), rewrite=_review_key),
    *(Replacement("0351",
                  f"UNWIND $links AS row MATCH (a:{source} {{id: row.sourceId}}), (x:{target} {{id: row.targetId}}) "
                  "MERGE (a)-[r:GROUNDED_IN]->(x) SET r += row.props",
                  (query,), frozenset({"learn_judged"}))
      for source, target, query in (
          ("Statement", "Message", Q.STATEMENT_GROUNDING_TO_MESSAGE),
          ("Statement", "ToolCall", Q.STATEMENT_GROUNDING_TO_TOOLCALL),
          ("SkillStep", "ToolCall", Q.SKILL_STEP_GROUNDING_TO_TOOLCALL),
          ("SkillComponent", "ToolCall", Q.SKILL_COMPONENT_GROUNDING_TO_TOOLCALL),
      )),
    Replacement("spaces", _OLD_TRACE_WRITE, (Q.TRACE_WRITE,),
                frozenset({"reasoning"})),
    Replacement("spaces", _OLD_STEP_WRITE, (Q.STEP_WRITE,),
                frozenset({"reasoning"})),
    Replacement("spaces", _OLD_TOOL_CALL_WRITE, (Q.TOOL_CALL_WRITE,),
                frozenset({"reasoning"})),
    Replacement("spaces", _OLD_RELATIONSHIPS_WRITE, (Q.RELATIONSHIPS_WRITE,),
                frozenset({"default", "key_scope", "write_stages"})),
    Replacement("spaces", _OLD_EXTRACTED_RELATIONSHIPS_WRITE, (Q.EXTRACTED_RELATIONSHIPS_WRITE,),
                frozenset({"key_scope", "write_stages"})),
    Replacement("spaces", _OLD_STATEMENTS_OF_MESSAGES_EXCEPT_PROPERTIES, (Q.STATEMENTS_OF_MESSAGES_EXCEPT_PROPERTIES,),
                frozenset({"write_stages"})),
    Replacement("spaces", _OLD_SKILL_COMPONENTS_WRITE, (Q.SKILL_COMPONENTS_WRITE,),
                frozenset({"learn_judged"})),
    Replacement("spaces", _OLD_SKILL_STEPS_WRITE, (Q.SKILL_STEPS_WRITE,),
                frozenset({"learn_judged"})),
    # These use the same parameters as the write they accompany.
    Replacement("identity", Q.ENTITY_EXPLICIT_WRITE, (Q.ENTITY_EXPLICIT_WRITE,),
                frozenset({"key_scope"}), rewrite=_mint_rows("entities", "explicit")),
    Replacement("identity", Q.ENTITY_MERGE_REPOINT, (Q.ENTITY_MERGE_REPOINT,),
                frozenset({"key_scope", "write_stages"}), rewrite=_resolve),
    Replacement("identity", _OLD_DELETE_SCOPE_STATEMENTS, (Q.DELETE_SCOPE_STATEMENTS,),
                frozenset({'key_scope'})),
    Replacement("identity", _OLD_DELETE_SCOPE_ENTITIES, (Q.DELETE_SCOPE_ENTITIES,),
                frozenset({'key_scope'})),
    Replacement("identity", _OLD_ENTITIES_WRITE, (Q.ENTITIES_WRITE,),
                frozenset({'default', 'key_scope'}), rewrite=_mint_rows("entities", "explicit")),
    Replacement("identity", _OLD_ENTITY_BY_KEY, (Q.ENTITY_BY_KEY,),
                frozenset({'default', 'key_scope'})),
    Replacement("identity", _OLD_ENTITY_BY_ID, (Q.ENTITY_BY_ID,),
                frozenset({'default'})),
    Replacement("identity", _OLD_ENTITY_MERGE, (Q.ENTITY_MERGE,),
                frozenset({'key_scope', 'write_stages'}), rewrite=_resolve),
    Replacement("identity", _OLD_FACTS_WRITE, (Q.FACTS_WRITE,),
                frozenset({'default', 'key_scope', 'outcome_off', 'write_stages'}), rewrite=_mint_rows("statements", "fact")),
    Replacement("identity", _OLD_PREFERENCES_WRITE, (Q.PREFERENCES_WRITE,),
                frozenset({'default'}), rewrite=_mint_rows("statements", "explicit")),
    Replacement("identity", _OLD_STATEMENTS_BY_ID, (Q.STATEMENTS_BY_ID,),
                frozenset({'default'})),
    Replacement("identity", _OLD_DECISIONS_WRITE, (Q.DECISIONS_WRITE,),
                frozenset({'learn_judged'}), rewrite=_mint_rows("statements", "learn")),
    Replacement("identity", _OLD_ENTITIES_EXTRACT_WRITE, (Q.ENTITIES_EXTRACT_WRITE,),
                frozenset({'key_scope', 'write_stages'}), rewrite=_mint_rows("entities", "extract")),
    Replacement("identity", _OLD_RESOLVE_TARGET_DESCRIPTION, (Q.RESOLVE_TARGET_DESCRIPTION,),
                frozenset({'key_scope'}), rewrite=_resolve),
    Replacement("identity", _OLD_CONTEXT_ENTITIES, (Q.CONTEXT_ENTITIES,),
                frozenset({'key_scope'})),
    Replacement("identity", _OLD_OBSERVATION_WRITE, (Q.OBSERVATION_WRITE,),
                frozenset({'outcome_off'}), rewrite=_mint_rows("observations", "summarize")),
    Replacement("identity", _OLD_DELETE_SCOPE_SUMMARIES, (Q.DELETE_SCOPE_SUMMARIES,),
                frozenset({'key_scope'})),
    Replacement("identity", _OLD_CLEAR_SCOPE_COMMUNITY_SUMMARIES, (Q.CLEAR_SCOPE_COMMUNITY_SUMMARIES,),
                frozenset({'key_scope'})),
    Replacement("identity", _OLD_SKILL_WRITE, (Q.SKILL_WRITE,),
                frozenset({'learn_judged'}), rewrite=_mint_rows("skills", "learn")),
    Replacement("identity", _OLD_SKILL_VERSION_WRITE, (Q.SKILL_VERSION_WRITE,),
                frozenset({'learn_judged'})),
    Replacement("identity", _OLD_RULES_WRITE, (Q.RULES_WRITE,),
                frozenset({'learn_judged'}), rewrite=_mint_rows("rules", "learn")),
    Replacement("identity", _OLD_DELETE_SCOPE_SKILLS, (Q.DELETE_SCOPE_SKILLS,),
                frozenset({'key_scope'})),
    Replacement("identity", _OLD_FORGET_CONVERSATION_RULES, (Q.FORGET_CONVERSATION_RULES,),
                frozenset({'key_scope'})),
    Replacement("identity", _OLD_FORGET_DRAWN_USER_REFLECTIONS, (Q.FORGET_DRAWN_USER_REFLECTIONS,),
                frozenset({'key_scope'})),
    Replacement("0228", _MESSAGE_FULLTEXT_SEARCH, (Q.MESSAGE_FULLTEXT_PAGED,), _READ_PATH),
    Replacement("0228", _STATEMENT_FULLTEXT_SEARCH, (Q.STATEMENT_FULLTEXT_PAGED,), frozenset({"default"})),
    Replacement("0228", _ENTITY_FULLTEXT_SEARCH, (Q.ENTITY_FULLTEXT_PAGED,), frozenset({"default", "key_scope"})),
    Replacement("0246", _TOOL_STATS, (Q.TOOL_STATS,), frozenset({"reasoning"})),
    Replacement("0250", _RESOLVE_ALIASES_WRITE, (Q.RESOLVE_ALIASES_WRITE,), _RESOLVE_RUN, rewrite=_alias_rows),
    Replacement("0250", _DELETE_SCOPE_ALIASES, (Q.DELETE_SCOPE_ALIASES, Q.DELETE_USER_ALIASES),
                frozenset({"default", "reasoning", "key_scope"})),
    Replacement("0247", _MESSAGES_WRITE, (Q.MESSAGES_WRITE,), _REMEMBERED, rewrite=_with_message_ids),
    Replacement("overfetch", _MESSAGE_VECTOR_SEARCH.format(where="m.userId = $userId"), (Q.MESSAGE_VECTOR_SEARCH_USER,),
                frozenset({"key_scope", "outcome_off", "outcome_v1", "reasoning", "traces"}), rewrite=_over_fetched),
    Replacement("overfetch", _MESSAGE_VECTOR_SEARCH.format(where="m.userId IS NULL"), (Q.MESSAGE_VECTOR_SEARCH_SHARED,),
                frozenset({"outcome_off", "traces"}), rewrite=_over_fetched),
    Replacement("overfetch", _MESSAGE_VECTOR_SEARCH.format(where="m.userId = $userId AND m.conversationId = $conversationId"),
                (Q.MESSAGE_VECTOR_SEARCH_USER_CONVERSATION,), frozenset({"default", "outcome_off", "reasoning", "traces"}),
                rewrite=_over_fetched),
    Replacement("overfetch", _STATEMENT_VECTOR_SEARCH_USER, (Q.STATEMENT_VECTOR_SEARCH_USER,), frozenset({"default"})),
    Replacement("overfetch", _ENTITY_VECTOR_SEARCH_USER, (Q.ENTITY_VECTOR_SEARCH_USER,), frozenset({"default"})),
    Replacement("overfetch", _TRACE_VECTOR_SEARCH_USER, (Q.TRACE_VECTOR_SEARCH_USER,), frozenset({"reasoning"})),
    # `learn` still sends the one-row-per-hit form (default and key_scope translate it to the paged one above).
    Replacement("overfetch", _ENTITY_FULLTEXT_SEARCH, (Q.ENTITY_FULLTEXT_SEARCH,), frozenset({"learn_judged"})),
    Replacement("flush-write-barrier", _RECORDED_OUTCOME_CONVERSATIONS, (Q.OUTCOME_CONVERSATIONS,),
                frozenset({"outcome_v1"})),
)


def _always(params: Mapping[str, Any]) -> bool:
    return True


class Placed(Enum):
    """Where a `Before` entry's statement is sent."""

    READ = "a read, sent before the store call that holds the recorded statement"
    BATCHED = "a statement sent before the recorded one, in its write batch"


@dataclass(frozen=True)
class Before:
    adr: str
    recorded: str
    statement: str
    placed: Placed
    recordings: frozenset[str]
    params: Callable[[Mapping[str, Any]], dict[str, Any]]
    first: bool = False  # only before the recording's first occurrence of `recorded`
    occurrence: int | None = None  # or only before its nth occurrence (recordings are fixed scripts)
    when: Callable[[Mapping[str, Any]], bool] | None = None
    unless_seen: tuple[str, ...] = ()  # skip when an earlier call of this recording part used one

    def __post_init__(self) -> None:
        assert self.recordings <= RECORDINGS, self.recordings - RECORDINGS


@dataclass(frozen=True)
class After:
    """A fulltext read sent after a recorded trace vector read."""

    recorded: str
    statement: str
    recordings: frozenset[str]
    params: Callable[[Mapping[str, Any]], dict[str, Any]]
    matches: Callable[[Mapping[str, Any]], bool] = _always

    def __post_init__(self) -> None:
        assert self.recordings <= RECORDINGS, self.recordings - RECORDINGS


def _scope_of(params: Mapping[str, Any]) -> dict[str, Any]:
    """The scope's parameters (`Scope.params()`) of a recorded statement's."""
    return {name: params[name] for name in ("userId", "conversationId", "workspaceId")}


def _forget_job(params: Mapping[str, Any]) -> dict[str, Any]:
    return {"jobId": f"forget:{params.get('userId') or ''}"}


def _outcome_forget_job(params: Mapping[str, Any]) -> dict[str, Any]:
    """The owner in outcome-v1's fixed script; its judged-write parameters do not carry userId."""
    if "conversationId" in params:
        user = "u1"
    else:
        user = "" if params["traceId"] == "fixed-0019" else "u1"
    return {"jobId": f"forget:{user}"}


def _summarize_forget_job(params: Mapping[str, Any]) -> dict[str, Any]:
    """The owner in outcome-off's fixed script (c9 is its shared conversation)."""
    return {"jobId": "forget:" if params["conversationId"] == "c9" else "forget:u1"}


# One separate indexed job read at the entry to every public read or write.
_FORGET_JOB_READ = Q.FORGET_JOB


# The facts and preferences the default recording stores, in conversation c1 of user u1, which
# `remember` created before them, as the recordings hold their two statements.
_FACTS_WRITE = (
    "UNWIND $statements AS row MERGE (s:Statement {id: row.id}) ON CREATE SET s:Fact, s.userId = $userId WITH s, "
    "row WHERE s:Fact AND (s.userId = $userId OR ($userId IS NULL AND s.userId IS NULL)) SET s += row.props"
)
_PREFERENCES_WRITE = (
    "UNWIND $statements AS row MERGE (s:Statement {id: row.id}) ON CREATE SET s:Preference, s.userId = $userId "
    "WITH s, row WHERE s:Preference AND (s.userId = $userId OR ($userId IS NULL AND s.userId IS NULL)) SET s += "
    "row.props"
)
# add_entity's write, in default (two entities) and key_scope (one), unchanged.
_ENTITIES_WRITE = (
    "UNWIND $entities AS row MERGE (e:Entity {key: row.key}) ON CREATE SET e.id = row.id, e.name = row.name, "
    "e.canonicalName = row.name, e.normName = row.normName, e.type = row.type, e.userId = $userId, e.workspaceId = "
    "$workspaceId, e.createdAt = $now WITH e, row WHERE (e.userId = $userId OR ($userId IS NULL AND e.userId IS "
    "NULL)) OPTIONAL MATCH (t:Entity {id: e.mergedInto}) WHERE (t.userId = $userId OR ($userId IS NULL AND t.userId "
    "IS NULL)) WITH row, coalesce(t, e) AS live SET live.updatedAt = $now, live.description = "
    "coalesce(row.description, live.description), live.embedding = CASE WHEN row.description IS NULL AND "
    "live.embedding IS NOT NULL THEN live.embedding ELSE row.embedding END, live.aliases = CASE WHEN row.name = "
    "live.name OR row.name IN coalesce(live.aliases, []) THEN live.aliases ELSE coalesce(live.aliases, []) + "
    "row.name END"
)


def _ensure(params: Mapping[str, Any]) -> dict[str, Any]:
    """CONVERSATION_ENSURE's parameters: the scope's, and the statement's time, one clock read."""
    return {**_scope_of(params), "now": params["statements"][0]["props"]["saidAt"]}


# The statements the caller-ids track sends before a recorded one, written out as they are sent
# (as the old statements above are), so a change to their text is a change the recordings see.
_MESSAGE_IDS_ELSEWHERE = (
    "UNWIND $ids AS heldId OPTIONAL MATCH (x:Message {id: heldId}) WHERE NOT coalesce(x.conversationId = "
    "$conversationId, false) WITH collect(x.id) AS ids OPTIONAL MATCH (c:Conversation {id: $conversationId}) "
    "RETURN c IS NOT NULL AS found, c.userId AS owner, ids"
)
_ENTITY_MERGE_TARGET = (
    "MATCH (e:Entity {key: $key}) WHERE (e.userId = $userId OR ($userId IS NULL AND e.userId IS NULL)) OPTIONAL "
    "MATCH (t:Entity {id: e.mergedInto}) WHERE (t.userId = $userId OR ($userId IS NULL AND t.userId IS NULL)) "
    "RETURN e.mergedInto AS mergedInto, t.id AS targetId, t.mergedInto AS targetMergedInto"
)
_CONVERSATION_OWNER = (
    "OPTIONAL MATCH (c:Conversation {id: $conversationId}) RETURN c IS NOT NULL AS found, c.userId AS owner"
)
_CONVERSATION_ENSURE = Q.CONVERSATION_ENSURE


def _conversation_of(params: Mapping[str, Any]) -> dict[str, Any]:
    return {"conversationId": params["conversationId"]}


# ADR 0255: add_message(s) and add_entity read before their write, under the same lock, and refuse
# there; start_trace reads the conversation's owner before it embeds the task and writes, as the
# refusals before the write do (the behavioural re-check's R5). ADR 0248: a fact or preference
# stored in a conversation reads whether the conversation is another scope's, then sends
# CONVERSATION_ENSURE in its write's transaction; c1 exists, so the store is unchanged.
RECORDING_BEFORE: tuple[Before, ...] = (
    Before("batched-forget", _MESSAGES_WRITE, _FORGET_JOB_READ, Placed.READ, _REMEMBERED, _forget_job),
    Before("batched-forget", _ENTITIES_WRITE, _FORGET_JOB_READ, Placed.READ, frozenset({"default", "key_scope"}), _forget_job),
    Before("batched-forget", _OLD_ENTITY_BY_ID, _FORGET_JOB_READ, Placed.READ, frozenset({"default"}), _forget_job, first=True),
    Before("batched-forget", _FACTS_WRITE, _FORGET_JOB_READ, Placed.READ, frozenset({"default"}), _forget_job),
    Before("batched-forget", _PREFERENCES_WRITE, _FORGET_JOB_READ, Placed.READ, frozenset({"default"}), _forget_job),
    Before("batched-forget", _OLD_TRACE_WRITE, _FORGET_JOB_READ, Placed.READ, frozenset({"reasoning"}), _forget_job),
    Before("batched-forget", Q.TRACE_GET, _FORGET_JOB_READ, Placed.READ, frozenset({"reasoning"}), _forget_job, occurrence=5),
    Before("batched-forget", Q.TRACES_LIST, _FORGET_JOB_READ, Placed.READ, frozenset({"reasoning"}), _forget_job),
    Before("batched-forget", _TOOL_STATS, _FORGET_JOB_READ, Placed.READ, frozenset({"reasoning"}), _forget_job),
    Before("batched-forget", _OLD_STEP_WRITE, _FORGET_JOB_READ, Placed.READ, frozenset({"reasoning"}), _forget_job),
    Before("batched-forget", _OLD_TOOL_CALL_WRITE, _FORGET_JOB_READ, Placed.READ, frozenset({"reasoning"}), _forget_job),
    Before("batched-forget", Q.TRACE_COMPLETE, _FORGET_JOB_READ, Placed.READ, frozenset({"reasoning"}), _forget_job),
    Before("batched-forget", _MESSAGE_VECTOR_SEARCH.format(where="m.userId = $userId AND m.conversationId = $conversationId"),
           _FORGET_JOB_READ, Placed.READ, frozenset({"default", "outcome_off", "reasoning", "traces"}), _forget_job),
    Before("batched-forget", _MESSAGE_VECTOR_SEARCH.format(where="m.userId = $userId"), _FORGET_JOB_READ, Placed.READ,
           frozenset({"key_scope", "outcome_off", "outcome_v1", "reasoning", "traces"}), _forget_job),
    Before("batched-forget", _MESSAGE_VECTOR_SEARCH.format(where="m.userId IS NULL"), _FORGET_JOB_READ, Placed.READ,
           frozenset({"outcome_off", "traces"}), _forget_job),
    Before("batched-forget", _TRACE_VECTOR_SEARCH_USER, _FORGET_JOB_READ, Placed.READ, frozenset({"reasoning"}), _forget_job, first=True),
    Before("batched-forget", _TRACE_VECTOR_SEARCH_USER, _FORGET_JOB_READ, Placed.READ,
           frozenset({"outcome_v1", "traces"}), _forget_job),
    Before("batched-forget", Q.TRACE_VECTOR_SEARCH_USER, _FORGET_JOB_READ, Placed.READ,
           frozenset({"outcome_v1", "traces"}), _forget_job, unless_seen=_MESSAGE_LEGS),
    *(Before("batched-forget", recorded, _FORGET_JOB_READ, Placed.READ,
             frozenset({"outcome_off"}), _forget_job, unless_seen=_MESSAGE_LEGS)
      for recorded in (Q.CONTEXT_TRACES_USER, Q.CONTEXT_TRACES_SHARED,
                       Q.CONTEXT_TRACES_JUDGED_USER, Q.CONTEXT_TRACES_JUDGED_SHARED)),
    *(Before("batched-forget", recorded, _FORGET_JOB_READ, Placed.READ,
             frozenset({"outcome_v1", "traces"}), _forget_job, unless_seen=_MESSAGE_LEGS)
      for recorded in (_OLD_CONTEXT_TRACES_USER, _OLD_CONTEXT_TRACES_SHARED,
                       _OLD_CONTEXT_TRACES_JUDGED_USER, _OLD_CONTEXT_TRACES_JUDGED_SHARED)),
    Before("batched-forget", _MESSAGE_FULLTEXT_SEARCH, _FORGET_JOB_READ, Placed.READ,
           frozenset({"outcome_off", "traces"}), _forget_job, unless_seen=_MESSAGE_VECTOR_LEGS),
    Before("batched-forget", Q.CONVERSATION_GET, _FORGET_JOB_READ, Placed.READ,
           frozenset({"outcome_off", "outcome_v1"}), _forget_job),
    Before("batched-forget", Q.CONVERSATIONS_LIST, _FORGET_JOB_READ, Placed.READ,
           frozenset({"outcome_off", "outcome_v1"}), _forget_job),
    Before("batched-forget", Q.FORGET_CONVERSATION_FOUND, _FORGET_JOB_READ, Placed.READ,
           frozenset({"default", "reasoning", "key_scope"}), _forget_job),
    Before("batched-forget", Q.STAGE_CURSORS, Q.FORGET_JOBS, Placed.READ,
           frozenset({"key_scope", "outcome_off", "write_stages"}), lambda p: {}),
    Before("batched-forget", Q.STAGE_CURSORS_IN_SCOPE, Q.FORGET_JOBS, Placed.READ,
           frozenset({"key_scope", "outcome_off", "write_stages"}), lambda p: {}),
    Before("batched-forget", Q.PENDING_MESSAGES, _FORGET_JOB_READ, Placed.READ,
           frozenset({"key_scope", "outcome_off"}),
           lambda p: {"jobId": "forget:" if p.get("conversationId") in ("c9", "shared") else "forget:u1"},
           when=lambda p: p.get("limit") == 1),
    Before("batched-forget", Q.PENDING_MESSAGES, _FORGET_JOB_READ, Placed.READ,
           frozenset({"write_stages"}),
           lambda p: {"jobId": "forget:" if p.get("conversationId") == "c4" else
                      "forget:u2" if p.get("conversationId") == "c3" else "forget:u1"},
           when=lambda p: p.get("limit") == 1),
    Before("flush-write-barrier", Q.NAME_EMBEDDINGS_WRITE, _FORGET_JOB_READ, Placed.READ,
           frozenset({"key_scope", "write_stages"}), _forget_job),
    Before("flush-write-barrier", Q.SAME_AS_UPDATE, _FORGET_JOB_READ, Placed.READ,
           frozenset({"key_scope", "write_stages"}), _forget_job),
    Before("flush-write-barrier", Q.OUTCOME_TRACE_WRITE, _FORGET_JOB_READ, Placed.READ,
           frozenset({"outcome_v1"}), _outcome_forget_job),
    Before("flush-write-barrier", Q.OUTCOME_CONVERSATION_WRITE, _FORGET_JOB_READ, Placed.READ,
           frozenset({"outcome_v1"}), _outcome_forget_job),
    Before("flush-write-barrier", _OLD_OBSERVATION_WRITE, _FORGET_JOB_READ, Placed.READ,
           frozenset({"outcome_off"}), _summarize_forget_job),
    *(Before("flush-write-barrier", recorded, _FORGET_JOB_READ, Placed.READ, frozenset({"learn_judged"}), _forget_job)
      for recorded in (_OLD_SKILL_WRITE, Q.SKILLS_ARCHIVE, Q.PRECEDENTS_WRITE)),
    *(Before("batched-forget", recorded, _FORGET_JOB_READ, Placed.READ, frozenset({"learn_judged"}), _forget_job)
      for recorded in (Q.LEARN_TRACES_USER, Q.LEARN_TRACES_SHARED,
                       Q.LEARN_TRACES_JUDGED_USER, Q.LEARN_TRACES_JUDGED_SHARED)),
    Before("0255", _MESSAGES_WRITE, _MESSAGE_IDS_ELSEWHERE, Placed.READ, _REMEMBERED,
           lambda p: {**_conversation_of(p), "ids": _message_ids(p)}),
    Before("0255", _ENTITIES_WRITE, _ENTITY_MERGE_TARGET, Placed.READ, frozenset({"default", "key_scope"}),
           lambda p: {**_scope_of(p), "key": p["entities"][0]["key"]}),
    Before("0255", _OLD_TRACE_WRITE, _CONVERSATION_OWNER, Placed.READ, frozenset({"reasoning"}), _conversation_of),
    *(Before("0248", recorded, _CONVERSATION_OWNER, Placed.READ, frozenset({"default"}), _conversation_of)
      for recorded in (_FACTS_WRITE, _PREFERENCES_WRITE)),
    *(Before("0248", recorded, _CONVERSATION_ENSURE, Placed.BATCHED, frozenset({"default"}), _ensure)
      for recorded in (_FACTS_WRITE, _PREFERENCES_WRITE)),
)


def _trace_text(text: str, *, search: bool = False) -> Callable[[Mapping[str, Any]], dict[str, Any]]:
    """The parameters of the fulltext leg beside a recorded trace vector leg."""
    def make(params: Mapping[str, Any]) -> dict[str, Any]:
        out = {"userId": params.get("userId"), "k": params["k"], "fetch": params.get("fetch", params["k"] * 10),
               "text": text}
        if search:
            out["successOnly"] = params["successOnly"]
        return out
    return make


def _axis(index: int) -> Callable[[Mapping[str, Any]], bool]:
    """Tell the reasoning recording's two queries apart by its fixed embedding's one-valued axis."""
    return lambda params: params["embedding"][index] == 1.0


# Each recorded trace vector read gains its fulltext read. The no-embedder
# trace recording has no vector read to anchor; its calls are derived from on/u1 below.
RECORDING_AFTER: tuple[After, ...] = (
    After(_TRACE_VECTOR_SEARCH_USER, Q.TRACE_FULLTEXT_PAGED, frozenset({"reasoning"}),
          _trace_text("move a booking", search=True), _axis(6)),
    After(_TRACE_VECTOR_SEARCH_USER, Q.TRACE_FULLTEXT_PAGED, frozenset({"reasoning"}),
          _trace_text("booking", search=True), _axis(7)),
    *(After(recorded, Q.CONTEXT_TRACES_FULLTEXT_PAGED, frozenset({"traces"}), _trace_text("move my booking"))
      for recorded in (_OLD_CONTEXT_TRACES_USER, _OLD_CONTEXT_TRACES_SHARED)),
    *(After(recorded, Q.CONTEXT_TRACES_FULLTEXT_PAGED, frozenset({"outcome_off"}),
            _trace_text("renew my parking permit"))
      for recorded in (Q.CONTEXT_TRACES_USER, Q.CONTEXT_TRACES_SHARED)),
    After(_OLD_CONTEXT_TRACES_JUDGED_USER, Q.CONTEXT_TRACES_FULLTEXT_JUDGED_PAGED, frozenset({"outcome_v1"}),
          _trace_text("tune the piano")),
)


@dataclass(frozen=True)
class Added:
    adr: str
    recording: str
    path: tuple[str, ...]
    index: int
    call: tuple[tuple[str, Mapping[str, Any]], ...]  # a write_batch's (cypher, params), in order

    def __post_init__(self) -> None:
        assert self.recording in RECORDINGS and self.call, self


@dataclass(frozen=True)
class StoredNode:
    adr: str
    recording: str
    path: tuple[str, ...]
    props: Mapping[str, Any]
    labels: tuple[str, ...] = ("PipelineMeta",)

    def __post_init__(self) -> None:
        assert self.recording in RECORDINGS, self


def _evidence(record: str, model: str, at: str) -> tuple[str, Mapping[str, Any]]:
    """One EVIDENCE_WRITE of a flush, as the recordings hold it (ADR 0235)."""
    return (Q.EVIDENCE_WRITE, {"at": {"$datetime": at}, "id": record, "model": model})


def _record(record: str, model: str, at: str) -> Mapping[str, Any]:
    """An evidence record as a store dump holds it (ADR 0235): written once, so its two times agree."""
    return {"answeredAt": {"$datetime": at}, "id": record, "model": model, "updatedAt": {"$datetime": at},
            "workspaceId": ""}


# ADR 0235 (with ADR 0244): each flush in which a stage's model or its embedder answered a fresh call
# ends with one batch of EVIDENCE_WRITE statements, and the recordings that dump the whole store hold
# the evidence records. Measured on both engines by diffing the recordings the code wrote before and
# after the change (key_scope 6 batches and 14 records; outcome_off 1 batch; write_stages 2 batches
# and 10 records); nothing else in them differs.
RECORDING_ADDED: tuple[Added, ...] = (
    Added("0235", "key_scope", ('properties/judge-on/flush-1', 'calls'), 79, (
        _evidence('evidence:extract', 'fake-model', '2026-04-06T09:00:05+00:00'),
        _evidence('evidence:resolve:embedder', 'fixed-embedder', '2026-04-06T09:00:08+00:00'),
    )),
    Added("0235", "key_scope", ('properties/judge-on/flush-2', 'calls'), 39, (
        _evidence('evidence:extract', 'fake-model', '2026-04-06T09:00:13+00:00'),
        _evidence('evidence:resolve:embedder', 'fixed-embedder', '2026-04-06T09:00:14+00:00'),
    )),
    Added("0235", "key_scope", ('schema-free/judge-off/flush-1', 'calls'), 88, (
        _evidence('evidence:extract', 'fake-model', '2026-04-06T09:00:05+00:00'),
        _evidence('evidence:resolve:embedder', 'fixed-embedder', '2026-04-06T09:00:11+00:00'),
    )),
    Added("0235", "key_scope", ('schema-free/judge-off/flush-2', 'calls'), 37, (
        _evidence('evidence:extract', 'fake-model', '2026-04-06T09:00:15+00:00'),
    )),
    Added("0235", "key_scope", ('schema-free/judge-on/flush-1', 'calls'), 99, (
        _evidence('evidence:extract', 'fake-model', '2026-04-06T09:00:05+00:00'),
        _evidence('evidence:resolve', 'fake-model', '2026-04-06T09:00:12+00:00'),
        _evidence('evidence:resolve:embedder', 'fixed-embedder', '2026-04-06T09:00:12+00:00'),
    )),
    Added("0235", "key_scope", ('schema-free/judge-on/flush-2', 'calls'), 36, (
        _evidence('evidence:extract', 'fake-model', '2026-04-06T09:00:16+00:00'),
    )),
    Added("0235", "write_stages", ('general', 'calls'), 136, (
        _evidence('evidence:distill', 'fake-model', '2030-01-01T00:00:00+00:00'),
        _evidence('evidence:distill:embedder', 'test-embedder', '2030-01-01T00:00:00+00:00'),
        _evidence('evidence:extract', 'fake-model', '2030-01-01T00:00:00+00:00'),
        _evidence('evidence:resolve', 'fake-model', '2030-01-01T00:00:00+00:00'),
        _evidence('evidence:resolve:embedder', 'test-embedder', '2030-01-01T00:00:00+00:00'),
    )),
    Added("0235", "write_stages", ('schema_free', 'calls'), 136, (
        _evidence('evidence:distill', 'fake-model', '2030-01-01T00:00:00+00:00'),
        _evidence('evidence:distill:embedder', 'test-embedder', '2030-01-01T00:00:00+00:00'),
        _evidence('evidence:extract', 'fake-model', '2030-01-01T00:00:00+00:00'),
        _evidence('evidence:resolve', 'fake-model', '2030-01-01T00:00:00+00:00'),
        _evidence('evidence:resolve:embedder', 'test-embedder', '2030-01-01T00:00:00+00:00'),
    )),
)

_ORIGIN = {"id": "store", "workspaceId": "", "origin": "store:recorded"}
RECORDING_STORE: tuple[StoredNode, ...] = (
    *(StoredNode("erasure", name, (part, "nodes"), {
         "forgottenAt": {"$datetime": at}, "id": "<tombstoneId>", "identifier": "<identifier>",
         "origin": "store:recorded", "reason": "user_request", "space": space,
     }, ("Tombstone",)) for name, part, at, space in (
        ("default", "after_conversation_delete", "2026-11-26T09:00:08+00:00", "user:alice"),
        ("default", "after_user_delete", "2026-11-26T09:00:08+00:00", "user:alice"),
        ("default", "after_user_delete", "2026-11-26T09:00:09+00:00", "user:alice"),
        ("key_scope", "properties/judge-on/after_forget", "2026-04-06T09:00:15+00:00", "user:u1"),
    ) for _ in range(2)),
    *(StoredNode("erasure", name, ("after_user_delete", "nodes"), {
         "erasedAt": {"$datetime": at}, "eraseGeneration": 1, "erasureReason": "user_request",
         "id": "forget:alice", "workspaceId": "",
    }) for name, at in (("default", "2026-11-26T09:00:09+00:00"), ("reasoning", "2026-11-26T09:00:10+00:00"))),
    StoredNode("identity", "default", ('after_conversation_delete', 'nodes'), _ORIGIN),
    StoredNode("identity", "default", ('after_user_delete', 'nodes'), _ORIGIN),
    StoredNode("identity", "default", ('before_delete', 'nodes'), _ORIGIN),
    StoredNode("identity", "reasoning", ('after_conversation_delete', 'nodes'), _ORIGIN),
    StoredNode("identity", "reasoning", ('after_user_delete', 'nodes'), _ORIGIN),
    StoredNode("identity", "reasoning", ('before_delete', 'nodes'), _ORIGIN),
    StoredNode("identity", "key_scope", ('properties/judge-on/after_forget', 'nodes'), _ORIGIN),
    StoredNode("identity", "key_scope", ('properties/judge-on/before_forget', 'nodes'), _ORIGIN),
    StoredNode("identity", "key_scope", ('schema-free/judge-off/after_forget', 'nodes'), _ORIGIN),
    StoredNode("identity", "key_scope", ('schema-free/judge-off/before_forget', 'nodes'), _ORIGIN),
    StoredNode("identity", "key_scope", ('schema-free/judge-on/after_forget', 'nodes'), _ORIGIN),
    StoredNode("identity", "key_scope", ('schema-free/judge-on/before_forget', 'nodes'), _ORIGIN),
    StoredNode("identity", "write_stages", ('general', 'store', 'nodes'), _ORIGIN),
    StoredNode("identity", "write_stages", ('schema_free', 'store', 'nodes'), _ORIGIN),
    StoredNode("0235", "key_scope", ('properties/judge-on/after_forget', 'nodes'),
               _record('evidence:extract', 'fake-model', '2026-04-06T09:00:13+00:00')),
    StoredNode("0235", "key_scope", ('properties/judge-on/after_forget', 'nodes'),
               _record('evidence:resolve:embedder', 'fixed-embedder', '2026-04-06T09:00:14+00:00')),
    StoredNode("0235", "key_scope", ('properties/judge-on/before_forget', 'nodes'),
               _record('evidence:extract', 'fake-model', '2026-04-06T09:00:13+00:00')),
    StoredNode("0235", "key_scope", ('properties/judge-on/before_forget', 'nodes'),
               _record('evidence:resolve:embedder', 'fixed-embedder', '2026-04-06T09:00:14+00:00')),
    StoredNode("0235", "key_scope", ('schema-free/judge-off/after_forget', 'nodes'),
               _record('evidence:resolve:embedder', 'fixed-embedder', '2026-04-06T09:00:11+00:00')),
    StoredNode("0235", "key_scope", ('schema-free/judge-off/after_forget', 'nodes'),
               _record('evidence:extract', 'fake-model', '2026-04-06T09:00:15+00:00')),
    StoredNode("0235", "key_scope", ('schema-free/judge-off/before_forget', 'nodes'),
               _record('evidence:resolve:embedder', 'fixed-embedder', '2026-04-06T09:00:11+00:00')),
    StoredNode("0235", "key_scope", ('schema-free/judge-off/before_forget', 'nodes'),
               _record('evidence:extract', 'fake-model', '2026-04-06T09:00:15+00:00')),
    StoredNode("0235", "key_scope", ('schema-free/judge-on/after_forget', 'nodes'),
               _record('evidence:resolve', 'fake-model', '2026-04-06T09:00:12+00:00')),
    StoredNode("0235", "key_scope", ('schema-free/judge-on/after_forget', 'nodes'),
               _record('evidence:resolve:embedder', 'fixed-embedder', '2026-04-06T09:00:12+00:00')),
    StoredNode("0235", "key_scope", ('schema-free/judge-on/after_forget', 'nodes'),
               _record('evidence:extract', 'fake-model', '2026-04-06T09:00:16+00:00')),
    StoredNode("0235", "key_scope", ('schema-free/judge-on/before_forget', 'nodes'),
               _record('evidence:resolve', 'fake-model', '2026-04-06T09:00:12+00:00')),
    StoredNode("0235", "key_scope", ('schema-free/judge-on/before_forget', 'nodes'),
               _record('evidence:resolve:embedder', 'fixed-embedder', '2026-04-06T09:00:12+00:00')),
    StoredNode("0235", "key_scope", ('schema-free/judge-on/before_forget', 'nodes'),
               _record('evidence:extract', 'fake-model', '2026-04-06T09:00:16+00:00')),
    StoredNode("0235", "write_stages", ('general', 'store', 'nodes'),
               _record('evidence:distill', 'fake-model', '2030-01-01T00:00:00+00:00')),
    StoredNode("0235", "write_stages", ('general', 'store', 'nodes'),
               _record('evidence:distill:embedder', 'test-embedder', '2030-01-01T00:00:00+00:00')),
    StoredNode("0235", "write_stages", ('general', 'store', 'nodes'),
               _record('evidence:extract', 'fake-model', '2030-01-01T00:00:00+00:00')),
    StoredNode("0235", "write_stages", ('general', 'store', 'nodes'),
               _record('evidence:resolve', 'fake-model', '2030-01-01T00:00:00+00:00')),
    StoredNode("0235", "write_stages", ('general', 'store', 'nodes'),
               _record('evidence:resolve:embedder', 'test-embedder', '2030-01-01T00:00:00+00:00')),
    StoredNode("0235", "write_stages", ('schema_free', 'store', 'nodes'),
               _record('evidence:distill', 'fake-model', '2030-01-01T00:00:00+00:00')),
    StoredNode("0235", "write_stages", ('schema_free', 'store', 'nodes'),
               _record('evidence:distill:embedder', 'test-embedder', '2030-01-01T00:00:00+00:00')),
    StoredNode("0235", "write_stages", ('schema_free', 'store', 'nodes'),
               _record('evidence:extract', 'fake-model', '2030-01-01T00:00:00+00:00')),
    StoredNode("0235", "write_stages", ('schema_free', 'store', 'nodes'),
               _record('evidence:resolve', 'fake-model', '2030-01-01T00:00:00+00:00')),
    StoredNode("0235", "write_stages", ('schema_free', 'store', 'nodes'),
               _record('evidence:resolve:embedder', 'test-embedder', '2030-01-01T00:00:00+00:00')),
)


@dataclass(frozen=True)
class Changed:
    adr: str
    recordings: frozenset[str]
    before: Mapping[str, Any]
    after: Mapping[str, Any]
    variant: str | None = None

    def __post_init__(self) -> None:
        assert self.recordings <= RECORDINGS and self.before != self.after, self


def _review_change(
    recording: str, source: str, target: str, created: str, method: str, confidence: float,
    evidence: str, reviewed_by: str | None = None,
) -> Changed:
    """ADR 0475 adds only the directed review id to an exact recorded SAME_AS edge."""
    at = {"$datetime": created}
    props = {"createdAt": at, "method": method, "confidence": confidence, "evidence": evidence,
             "status": "pending"}
    if reviewed_by:
        props.update(status="confirmed", reviewedBy=reviewed_by, reviewedAt=at, mergedAt=at)
    before = {"a": ["Entity"], "aid": source, "b": ["Entity"], "bid": target, "type": "SAME_AS", "props": props}
    after = {**before, "props": {**props, "itemId": keys.review_item_id(source, target)}}
    return Changed("0475", frozenset({recording}), before, after)


def _schema_record(model: str, **version: int) -> Mapping[str, Any]:
    """The schema record as a store dump holds it."""
    return {"labels": ["PipelineMeta"], "props": {"embeddingDimensions": 8, "embeddingModel": model, "id": "schema",
                                                   "workspaceId": "", **version}}


def _alias(entity: str, norm: str, **key: str) -> Mapping[str, Any]:
    return {"labels": ["Alias"], "props": {"entityId": entity, "norm": norm, **key}}


def _alias_of(entity: str, alias: str | None) -> Mapping[str, Any]:
    """An ALIAS_OF relationship as a store dump holds it: `aid` is the alias's id (`coalesce(a.id, ...)`)."""
    return {"a": ["Alias"], "aid": alias, "b": ["Entity"], "bid": entity, "props": {}, "type": "ALIAS_OF"}


_STORE_DUMPS = frozenset({"default", "reasoning", "key_scope", "write_stages"})

# (recording, id, stored update or assertion time) -> (revision time, [has parent]).
# A merge or description edit replaces the first revision. A touch does not.
_REVISIONS = {
    ("default", "6ed57a23-2dbd-5dee-96f3-7ac0d6ac40ca", "2026-11-26T09:00:03+00:00"):
        ("2026-11-26T09:00:03+00:00",),
    ("default", "cdc7a7c9-1259-5ef2-a680-5c93e7d4d058", "2026-11-26T09:00:04+00:00"):
        ("2026-11-26T09:00:04+00:00",),
    ("default", "fixed-000", "2026-11-26T09:00:06+00:00"):
        ("2026-11-26T09:00:06+00:00",),
    ("default", "fixed-001", "2026-11-26T09:00:07+00:00"):
        ("2026-11-26T09:00:07+00:00",),
    ("key_scope", "0760c1b1-aa2d-5962-96ab-6ae751dc50a3", "2026-04-06T09:02:00+00:00"):
        ("2026-04-06T09:02:00+00:00",),
    ("key_scope", "0f1e6ab6-da24-51c4-9b2e-1d21e24abbe5", "2026-04-06T09:00:06+00:00"):
        ("2026-04-06T09:00:06+00:00", True,),
    ("key_scope", "2b9d0383-a02b-5534-a357-b154b4939317", "2026-04-06T09:00:00+00:00"):
        ("2026-04-06T09:00:00+00:00",),
    ("key_scope", "3e06298a-5f70-5764-b192-7cf0d44b8588", "2026-04-06T09:00:12+00:00"):
        ("2026-04-06T09:00:02+00:00",),
    ("key_scope", "413e926e-4030-5e3d-8212-37960269ffba", "2026-04-06T09:00:04+00:00"):
        ("2026-04-06T09:00:04+00:00",),
    ("key_scope", "43a1683e-d960-5a1f-95ae-1763039242f6", "2026-04-06T09:00:06+00:00"):
        ("2026-04-06T09:00:06+00:00", True,),
    ("key_scope", "4cfa7885-59d1-57dc-80c6-1430962e2055", "2026-04-06T09:00:14+00:00"):
        ("2026-04-06T09:00:04+00:00",),
    ("key_scope", "4cfa7885-59d1-57dc-80c6-1430962e2055", "2026-04-06T09:00:15+00:00"):
        ("2026-04-06T09:00:10+00:00", True,),
    ("key_scope", "6975c38c-75cd-5768-9180-4ad622bb8c21", "2026-04-06T09:00:02+00:00"):
        ("2026-04-06T09:00:02+00:00",),
    ("key_scope", "7b491e73-4008-566a-8b3e-0703e9321614", "2026-04-06T09:03:00+00:00"):
        ("2026-04-06T09:03:00+00:00",),
    ("key_scope", "90bdc41f-d827-5ef2-85ff-04db5ddb82ce", "2026-04-06T09:00:04+00:00"):
        ("2026-04-06T09:00:04+00:00",),
    ("key_scope", "955ae8da-cd3f-5117-beff-a6472eaa2cef", "2026-04-06T09:00:02+00:00"):
        ("2026-04-06T09:00:02+00:00",),
    ("key_scope", "9a2215ad-cd6d-583f-ba79-3c52823cc2a5", "2026-04-06T09:00:02+00:00"):
        ("2026-04-06T09:00:02+00:00",),
    ("key_scope", "b11c8660-6715-5e89-9072-d49ffb1c9dab", "2026-04-06T09:00:12+00:00"):
        ("2026-04-06T09:00:10+00:00",),
    ("key_scope", "b11c8660-6715-5e89-9072-d49ffb1c9dab", "2026-04-06T09:00:14+00:00"):
        ("2026-04-06T09:00:12+00:00", True,),
    ("key_scope", "b11c8660-6715-5e89-9072-d49ffb1c9dab", "2026-04-06T09:00:15+00:00"):
        ("2026-04-06T09:00:13+00:00", True,),
    ("key_scope", "d34a5a68-f562-5638-a1ad-62d5facbfbd7", "2026-04-06T09:01:00+00:00"):
        ("2026-04-06T09:01:00+00:00",),
    ("key_scope", "da8f100c-01e6-581a-ad89-00e6f50014e0", "2026-04-06T09:00:14+00:00"):
        ("2026-04-06T09:00:04+00:00",),
    ("key_scope", "da8f100c-01e6-581a-ad89-00e6f50014e0", "2026-04-06T09:00:15+00:00"):
        ("2026-04-06T09:00:04+00:00",),
    ("write_stages", "2b9ffe0b-cab3-597f-941f-ccb2dad906e4", "2030-01-01T00:00:00+00:00"):
        ("2030-01-01T00:00:00+00:00",),
    ("write_stages", "3e06298a-5f70-5764-b192-7cf0d44b8588", "2030-01-01T00:00:00+00:00"):
        ("2030-01-01T00:00:00+00:00",),
    ("write_stages", "3e0a1756-9c3a-5f36-a394-00e83d6e229e", "2023-05-10T10:00:00+00:00"):
        ("2023-05-10T10:00:00+00:00",),
    ("write_stages", "43a1683e-d960-5a1f-95ae-1763039242f6", "2030-01-01T00:00:00+00:00"):
        ("2030-01-01T00:00:00+00:00", True,),
    ("write_stages", "4de1bbc1-5673-59e7-b3fa-4981d835d307", "2023-05-10T11:00:00+00:00"):
        ("2023-05-10T11:00:00+00:00",),
    ("write_stages", "54e820fb-5b18-5b6c-a9c6-e5dee13d18bf", "2030-01-01T00:00:00+00:00"):
        ("2030-01-01T00:00:00+00:00",),
    ("write_stages", "63231adb-2fdd-5a7d-96db-aea690212fd1", "2030-01-01T00:00:00+00:00"):
        ("2030-01-01T00:00:00+00:00",),
    ("write_stages", "6975c38c-75cd-5768-9180-4ad622bb8c21", "2030-01-01T00:00:00+00:00"):
        ("2030-01-01T00:00:00+00:00",),
    ("write_stages", "80061a54-4021-59e0-9622-990e1718622d", "2030-01-01T00:00:00+00:00"):
        ("2030-01-01T00:00:00+00:00",),
    ("write_stages", "80d969a8-5918-54b6-8eb1-df859c24830b", "2030-01-01T00:00:00+00:00"):
        ("2030-01-01T00:00:00+00:00",),
    ("write_stages", "8cc4f42f-6cbd-5164-9cd8-ad32bcdce478", "2023-05-10T15:00:00+00:00"):
        ("2023-05-10T15:00:00+00:00",),
    ("write_stages", "955ae8da-cd3f-5117-beff-a6472eaa2cef", "2030-01-01T00:00:00+00:00"):
        ("2030-01-01T00:00:00+00:00",),
    ("write_stages", "96f029f1-2264-53b6-b3ac-339a18276a36", "2023-05-10T13:00:00+00:00"):
        ("2023-05-10T13:00:00+00:00",),
    ("write_stages", "c503951f-2ce8-59d2-9342-59abc82af0a3", "2023-05-10T14:00:00+00:00"):
        ("2023-05-10T14:00:00+00:00",),
    ("write_stages", "d62513f5-9d1b-5439-8704-2b58f413050d", "2030-01-01T00:00:00+00:00"):
        ("2030-01-01T00:00:00+00:00",),
    ("write_stages", "e7dea8ac-2192-5c72-abde-e9c71554997e", "2023-05-10T09:00:00+00:00"):
        ("2023-05-10T09:00:00+00:00",),
    ("write_stages", "ecffa4df-0e1f-5490-82e2-5a8f6028ee08", "2023-05-10T12:00:00+00:00"):
        ("2023-05-10T12:00:00+00:00",),
    ("write_stages", "f3f511c7-9f46-570e-a6ea-8a5d0c21202e", "2030-01-01T00:00:00+00:00"):
        ("2030-01-01T00:00:00+00:00",),
    ("write_stages", "fff75cf0-0ebb-598f-ab35-746adfee415e", "2030-01-01T00:00:00+00:00"):
        ("2030-01-01T00:00:00+00:00",),
}


def _identity_changes():
    """Add only the routing, revision and writer fields that changed in these fixtures."""
    from pathlib import Path

    loaded = {}
    seen = set()
    for entry in RECORDING_STORE:
        if entry.adr != "identity" or entry.recording not in LEGACY_RECORDING_FILES:
            continue
        source = Path(__file__).parents[1] / "fixtures" / LEGACY_RECORDING_FILES[entry.recording]
        if source not in loaded:
            loaded[source] = json.loads(source.read_text())
        dump = loaded[source]
        for key in entry.path[:-1]:
            dump = dump[key]
        spaces = {n["props"].get("id"): "user:" + n["props"]["userId"] if n["props"].get("userId") else "org:"
                  for n in dump["nodes"]}
        for node in (*dump["nodes"], *dump["relationships"]):
            props = node["props"]
            stamp = props.get("updatedAt") or props.get("saidAt")
            key = (entry.recording, props.get("id"), stamp and stamp["$datetime"])
            labels = node.get("labels", [])
            space = spaces.get(props.get("id"))
            variant = None
            if key in _REVISIONS:
                at, *parent = _REVISIONS[key]
                extra = {**_MINTED, "revAt": {"$datetime": at}, "space": space}
                if parent:
                    extra["parentRevs"] = ["<rev>"]
                if props["id"] == _ADDED_ENTITY:
                    stage = "explicit"
                elif "Entity" in labels:
                    stage = "resolve" if props.get("aliases") else "extract"
                    if entry.recording == "write_stages" and stage == "extract":
                        variant = entry.path[0]
                else:
                    stage = "extract" if props.get("kind") == "property" else "distill"
                writer = _stamp(stage, entry.path[0], judged=props["id"] == _JUDGED)
                extra.update({k: v for k, v in writer.items() if v is not None})
                adr = "identity"
            elif labels and labels[0] in ("Conversation", "Message", "ReasoningTrace", "AgentStep", "ToolCall"):
                extra = {"space": spaces[props["conversationId"]] if props.get("conversationId") else space}
                adr = "spaces"
            elif node.get("type") in ("LIVES_IN", "KNOWS"):
                extra = {"space": spaces[node["aid"]]}
                adr = "spaces"
            else:
                continue
            unique = (entry.recording, variant, json.dumps(node, sort_keys=True))
            if unique not in seen:
                seen.add(unique)
                yield Changed(adr, frozenset({entry.recording}), node, {**node, "props": {**props, **extra}}, variant)


# ADR 0355: the schema record of a store setup() makes is at version 2. ADR 0250: each alias
# holds its id and its entity's userId, so its ALIAS_OF relationship is dumped with the alias's id.
RECORDING_CHANGED: tuple[Changed, ...] = (
    *_identity_changes(),
    Changed("0241", _STORE_DUMPS - {"write_stages"}, _schema_record("fixed-embedder", schemaVersion=1),
            _schema_record("fixed-embedder", schemaVersion=2)),
    Changed("0241", frozenset({"write_stages"}), _schema_record("test-embedder", schemaVersion=1),
            _schema_record("test-embedder", schemaVersion=2)),
    *(Changed("0250", stored, _alias(entity, norm), _alias(entity, norm, id=alias, userId=_ALIAS_USER, space="user:" + _ALIAS_USER))
      for (entity, norm), alias, stored in _ALIASES),
    *(Changed("0250", stored, _alias_of(entity, None), _alias_of(entity, alias))
      for (entity, _), alias, stored in _ALIASES),
)


# --- Earlier statement texts, for the tests that compare old and new ----------------------------
#
# Every read-path paged statement the library replaced, the recorded ones above and those no recording holds
# below; `old_statement(new)` gives the old text for a new statement.

_CURRENT_STATEMENT_FULLTEXT_SEARCH = (
    'CYPHER 25 MATCH (s:Statement) SEARCH s IN (FULLTEXT INDEX idx_statement_fulltext FOR $text '
    'LIMIT $fetch) SCORE AS score WHERE (s.userId = $userId OR ($userId IS NULL AND s.userId IS '
    'NULL)) AND $label IN labels(s) AND ($category IS NULL OR s.category = $category) AND NOT '
    'EXISTS { MATCH (s)-[x:SUPERSEDED_BY]->(:Statement) WHERE x.closed = true } RETURN s.id AS '
    'id, labels(s) AS labels, s.userId AS userId, s.conversationId AS conversationId, s.text AS '
    'text, s.subject AS subject, s.predicate AS predicate, s.object AS object, s.category AS '
    'category, s.preference AS preference, s.context AS context, s.kind AS kind, s.saidAt AS '
    'saidAt, score ORDER BY score DESC LIMIT $k'
)
_RECALL_SKILL_FULLTEXT_SEARCH = (
    'CYPHER 25 MATCH (sk:Skill) SEARCH sk IN (FULLTEXT INDEX idx_skill_fulltext FOR $text LIMIT '
    '$fetch) SCORE AS score WHERE (sk.userId = $userId OR ($userId IS NULL AND sk.userId IS '
    "NULL)) AND sk.status = 'published' AND sk.namespace IS NULL RETURN sk.id AS id, sk.name AS "
    'name, sk.description AS description, sk.publishedVersionId AS versionId, sk.userId AS '
    'userId, score ORDER BY score DESC, id LIMIT $k'
)
# ADR 0258: recall's vector skill leg sent these two (the second only when the first came back short);
# it now sends RECALL_SKILL_VECTOR_PAGED alone, which returns both.
_RECALL_SKILL_VECTOR_SEARCH = (
    'CYPHER 25 MATCH (sk:Skill) SEARCH sk IN (VECTOR INDEX idx_skill_embedding FOR $embedding WHERE '
    'sk.namespace IS NULL LIMIT $fetch) SCORE AS score WHERE (sk.userId = $userId OR ($userId IS NULL '
    "AND sk.userId IS NULL)) AND sk.status = 'published' RETURN sk.id AS id, sk.name AS name, "
    'sk.description AS description, sk.publishedVersionId AS versionId, sk.userId AS userId, score '
    'ORDER BY score DESC, id LIMIT $k'
)
RECALL_SKILL_VECTOR_PAGE = (
    'CYPHER 25 MATCH (sk:Skill) SEARCH sk IN (VECTOR INDEX idx_skill_embedding FOR $embedding WHERE '
    'sk.namespace IS NULL LIMIT $fetch) SCORE AS score RETURN count(sk) AS n'
)
_CONTEXT_STATEMENT_FULLTEXT_SEARCH = (
    'CYPHER 25 MATCH (s:Statement) SEARCH s IN (FULLTEXT INDEX idx_statement_fulltext FOR $text LIMIT $fetch) SCORE '
    'AS score WHERE (s.userId = $userId OR ($userId IS NULL AND s.userId IS NULL)) RETURN s.id AS id, labels(s) AS '
    'labels, s.userId AS userId, s.conversationId AS conversationId, s.text AS text, s.subject AS subject, '
    's.predicate AS predicate, s.object AS object, s.category AS category, s.preference AS preference, s.context AS '
    'context, s.kind AS kind, s.saidAt AS saidAt, s.eventDate AS eventDate, s.effectiveDate AS effectiveDate, '
    's.denial AS denial, s.messageIndex AS messageIndex, score ORDER BY score DESC LIMIT $k'
)
_UNRECORDED = {Q.CURRENT_STATEMENT_FULLTEXT_PAGED: _CURRENT_STATEMENT_FULLTEXT_SEARCH,
               Q.RECALL_SKILL_FULLTEXT_PAGED: _RECALL_SKILL_FULLTEXT_SEARCH,
               Q.RECALL_SKILL_VECTOR_PAGED: _RECALL_SKILL_VECTOR_SEARCH,
                # Still sent by `reconcile` (over-fetch keyed); `context()` sends the paged one.
               Q.CONTEXT_STATEMENT_FULLTEXT_PAGED: _CONTEXT_STATEMENT_FULLTEXT_SEARCH}


# The two context-statement reads no recording holds, with the message legs above, are the six reads
# that now over-fetch. `before_overfetch` gives each in its earlier form, for the digests taken before
# for the digests tests/test_write_reconcile.py took before the change (reconcile's vector lane).
_CONTEXT_STATEMENT_VECTOR_SEARCH = (
    'CYPHER 25 MATCH (s:Statement) SEARCH s IN (VECTOR INDEX idx_statement_embedding FOR $embedding WHERE {where} '
    'LIMIT $k) SCORE AS score RETURN s.id AS id, labels(s) AS labels, s.userId AS userId, s.conversationId AS '
    'conversationId, s.text AS text, s.subject AS subject, s.predicate AS predicate, s.object AS object, s.category '
    'AS category, s.preference AS preference, s.context AS context, s.kind AS kind, s.saidAt AS saidAt, s.eventDate '
    'AS eventDate, s.effectiveDate AS effectiveDate, s.denial AS denial, s.messageIndex AS messageIndex, score '
    'ORDER BY score DESC'
)
_OVERFETCH_STATEMENTS = {
    **{r.new[0]: r.old for r in RECORDING_STATEMENTS if r.adr == "overfetch" and r.rewrite is _over_fetched},
    Q.MESSAGE_VECTOR_SEARCH_SHARED_CONVERSATION: _MESSAGE_VECTOR_SEARCH.format(
        where="m.userId IS NULL AND m.conversationId = $conversationId"),
    Q.CONTEXT_STATEMENT_VECTOR_SEARCH_USER: _CONTEXT_STATEMENT_VECTOR_SEARCH.format(where="s.userId = $userId"),
    Q.CONTEXT_STATEMENT_VECTOR_SEARCH_SHARED: _CONTEXT_STATEMENT_VECTOR_SEARCH.format(where="s.userId IS NULL"),
}

# Preserve historical query text for query-level regression tests. Only the
# remaining legacy fixture entries participate in translation.
HISTORICAL_STATEMENTS = {query: rule.old for rule in RECORDING_STATEMENTS for query in rule.new}


def _legacy_rules(rules):
    return tuple(replace(rule, recordings=names)
                 for rule in rules if (names := rule.recordings.intersection(LEGACY_RECORDING_FILES)))


# The default recording already includes the older changes. Its statement vector
# leg (once for facts and once for preferences) needs the projected labels alias.
_BEFORE_LABELS_ALIAS = (
    'CYPHER 25 MATCH (s:Statement) SEARCH s IN (VECTOR INDEX idx_statement_embedding FOR $embedding WHERE '
    's.userId = $userId LIMIT $fetch) SCORE AS score WHERE $label IN labels(s) AND ($category IS NULL OR '
    's.category = $category) RETURN s.id AS id, labels(s) AS labels, s.userId AS userId, s.conversationId AS '
    'conversationId, s.text AS text, s.subject AS subject, s.predicate AS predicate, s.object AS object, '
    's.category AS category, s.preference AS preference, s.context AS context, s.kind AS kind, s.saidAt AS '
    'saidAt, s.identifier AS identifier, s.rev AS rev, score ORDER BY score DESC, s.saidAt, CASE WHEN '
    "'Decision' IN labels(s) THEN 0 WHEN 'Fact' IN labels(s) THEN 1 WHEN 'Preference' IN labels(s) THEN 2 "
    "WHEN 'Rule' IN labels(s) THEN 3 ELSE 4 END, s.text, s.id LIMIT $k"
)
_BEFORE_COMMUNITY_REVISION = (
    "MATCH (c:Community) WHERE $conversationId IS NOT NULL AND $conversationFound AND "
    "(c.userId = $userId OR ($userId IS NULL AND c.userId IS NULL)) "
    "OPTIONAL MATCH (c)-[:EARLIER_REVISION]->(prior:MemoryRevision) DETACH DELETE prior "
    "REMOVE c.conflictId, c.name, c.summary, c.summaryInputHash, c.summaryPrompt, c.summaryModel, c.summarizedAt, "
    "c.summaryFailures, c.summaryError"
)
RECORDING_STATEMENTS = (
    *_legacy_rules(RECORDING_STATEMENTS),
    Replacement("0475", Q.SAME_AS_CREATE, (Q.SAME_AS_CREATE,), frozenset({"key_scope"}), rewrite=_review_key),
    Replacement("0468", _BEFORE_COMMUNITY_REVISION, (Q.CLEAR_SCOPE_COMMUNITY_SUMMARIES,), _REMEMBERED,
                added={"rows": []}),
    Replacement("0447", _BEFORE_LABELS_ALIAS, (Q.STATEMENT_VECTOR_SEARCH_USER,), frozenset({"default"})),
    Replacement("past-run-order", _OLD_CONTEXT_TRACES_USER, (Q.CONTEXT_TRACES_USER,), frozenset({"traces"})),
    Replacement("past-run-order", _OLD_CONTEXT_TRACES_SHARED, (Q.CONTEXT_TRACES_SHARED,), frozenset({"traces"})),
    Replacement("past-run-order", _OLD_CONTEXT_TRACES_JUDGED_USER, (Q.CONTEXT_TRACES_JUDGED_USER,),
                frozenset({"outcome_v1"})),
)
RECORDING_BEFORE = _legacy_rules(RECORDING_BEFORE)
RECORDING_AFTER = _legacy_rules(RECORDING_AFTER)
RECORDING_CHANGED = (
    *_legacy_rules(RECORDING_CHANGED),
    _review_change("key_scope", "90bdc41f-d827-5ef2-85ff-04db5ddb82ce", "0f1e6ab6-da24-51c4-9b2e-1d21e24abbe5",
                   "2026-04-06T09:00:07+00:00", "property", 1.0,
                   '[{"method": "fuzzy", "score": 0.761905}, '
                   '{"agree": true, "class": "unique", "method": "property", "property": "email", "weight": 1.0}]', reviewed_by="resolver"),
    _review_change("key_scope", "4cfa7885-59d1-57dc-80c6-1430962e2055", "6975c38c-75cd-5768-9180-4ad622bb8c21",
                   "2026-04-06T09:00:10+00:00", "semantic", 0.843333,
                   '[{"method": "fuzzy", "score": 0.833333}, {"method": "semantic", "score": 0.85}]'),
    _review_change("key_scope", "955ae8da-cd3f-5117-beff-a6472eaa2cef", "43a1683e-d960-5a1f-95ae-1763039242f6",
                   "2026-04-06T09:00:07+00:00", "semantic", 0.9997,
                   '[{"method": "fuzzy", "score": 1.0}, {"method": "semantic", "score": 0.9995}]', reviewed_by="resolver"),
    _review_change("key_scope", "9a2215ad-cd6d-583f-ba79-3c52823cc2a5", "da8f100c-01e6-581a-ad89-00e6f50014e0",
                   "2026-04-06T09:00:08+00:00", "semantic", 0.966367,
                   '[{"method": "fuzzy", "score": 0.916667}, {"method": "semantic", "score": 0.9995}]'),
    _review_change("key_scope", "6975c38c-75cd-5768-9180-4ad622bb8c21", "4cfa7885-59d1-57dc-80c6-1430962e2055",
                   "2026-04-06T09:00:11+00:00", "llm", 0.843333,
                   '[{"method": "fuzzy", "score": 0.833333}, {"method": "semantic", "score": 0.85}, '
                   '{"answer": "yes", "confidence": 0.9, "method": "llm"}]', reviewed_by="judge"),
    _review_change("key_scope", "9a2215ad-cd6d-583f-ba79-3c52823cc2a5", "da8f100c-01e6-581a-ad89-00e6f50014e0",
                   "2026-04-06T09:00:08+00:00", "semantic", 0.966367,
                   '[{"method": "fuzzy", "score": 0.916667}, {"method": "semantic", "score": 0.9995}, '
                   '{"answer": "no", "confidence": 0.6, "method": "llm"}]'),
    _review_change("write_stages", "2b9ffe0b-cab3-597f-941f-ccb2dad906e4", "3e06298a-5f70-5764-b192-7cf0d44b8588",
                   "2030-01-01T00:00:00+00:00", "semantic", 0.975947,
                   '[{"method": "fuzzy", "score": 0.947368}, {"method": "semantic", "score": 0.995}, '
                   '{"answer": "no", "confidence": 0.6, "method": "llm"}]'),
    _review_change("write_stages", "955ae8da-cd3f-5117-beff-a6472eaa2cef", "43a1683e-d960-5a1f-95ae-1763039242f6",
                   "2030-01-01T00:00:00+00:00", "semantic", 0.9997,
                   '[{"method": "fuzzy", "score": 1.0}, {"method": "semantic", "score": 0.9995}]', reviewed_by="resolver"),
)
RECORDING_ADDED = tuple(rule for rule in RECORDING_ADDED if rule.recording in LEGACY_RECORDING_FILES)
RECORDING_STORE = tuple(rule for rule in RECORDING_STORE if rule.recording in LEGACY_RECORDING_FILES)
