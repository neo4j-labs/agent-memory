"""Translate the eight committed compatibility recordings to the library's current behaviour.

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
  a statement. The trace output translations below account for the new leg's reports and hits.

One kind of entry holds what a change alters in stored data (schema draft changes):

- `RECORDING_CHANGED`: one `Changed` per stored item a change alters: wherever a store dump of the
  recordings it names holds `before` (a node or a relationship, exactly as `dump` writes it), it
  is expected as `after`, and the dump's list is ordered again as the recordings order it.
  Matched by content, every value written out, so a dump that holds `before` nowhere fails
  `tests/test_recording_compatibility.py`.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Mapping

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.scope import Scope

RECORDINGS = frozenset({"default", "reasoning", "key_scope", "learn_judged", "outcome_off", "outcome_v1", "traces",
                        "write_stages"})


def _unchanged(params: Mapping[str, Any]) -> dict[str, Any]:
    return dict(params)


@dataclass(frozen=True)
class Replacement:
    adr: str
    old: str
    new: tuple[str, ...]
    recordings: frozenset[str]
    added: Mapping[str, Any] = field(default_factory=dict)
    rewrite: Callable[[Mapping[str, Any]], dict[str, Any]] = _unchanged

    def __post_init__(self) -> None:
        assert self.recordings <= RECORDINGS, self.recordings - RECORDINGS
        assert self.new != (self.old,)  # a statement kept is listed with what it is now sent with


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


def _alias_rows(params: Mapping[str, Any]) -> dict[str, Any]:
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


def _over_fetched(params: Mapping[str, Any]) -> dict[str, Any]:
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


def _with_message_ids(params: Mapping[str, Any]) -> dict[str, Any]:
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

_MESSAGE_VECTOR_LEGS = (
    _MESSAGE_VECTOR_SEARCH.format(where="m.userId = $userId"),
    _MESSAGE_VECTOR_SEARCH.format(where="m.userId IS NULL"),
    _MESSAGE_VECTOR_SEARCH.format(where="m.userId = $userId AND m.conversationId = $conversationId"),
    _MESSAGE_VECTOR_SEARCH.format(where="m.userId IS NULL AND m.conversationId = $conversationId"),
    Q.MESSAGE_VECTOR_SEARCH_USER, Q.MESSAGE_VECTOR_SEARCH_SHARED,
    Q.MESSAGE_VECTOR_SEARCH_USER_CONVERSATION, Q.MESSAGE_VECTOR_SEARCH_SHARED_CONVERSATION,
)
_MESSAGE_LEGS = (*_MESSAGE_VECTOR_LEGS, _MESSAGE_FULLTEXT_SEARCH, Q.MESSAGE_FULLTEXT_PAGED)

RECORDING_STATEMENTS: tuple[Replacement, ...] = (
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


# One separate indexed job read at the entry to every public read or write.
_FORGET_JOB_READ = "MATCH (j:PipelineMeta {id: $jobId, workspaceId: ''}) RETURN j.nextStatement AS nextStatement"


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
_CONVERSATION_ENSURE = (
    "MERGE (c:Conversation {id: $conversationId}) ON CREATE SET c.userId = $userId, c.workspaceId = $workspaceId, "
    "c.createdAt = $now, c.updatedAt = $now"
)


# start_trace's write, which the reasoning recording holds twice, unchanged.
_TRACE_WRITE = (
    "MERGE (c:Conversation {id: $conversationId}) ON CREATE SET c.userId = $userId, c.workspaceId = $workspaceId, "
    "c.sessionId = $sessionId, c.createdAt = $now WITH c WHERE (c.userId = $userId OR ($userId IS NULL AND c.userId "
    "IS NULL)) SET c.updatedAt = $now, c.sessionId = coalesce(c.sessionId, $sessionId) MERGE (rt:ReasoningTrace {id: "
    "$traceId}) ON CREATE SET rt.conversationId = c.id, rt.userId = c.userId WITH c, rt WHERE rt.conversationId = "
    "c.id SET rt += $trace MERGE (c)-[:HAS_TRACE]->(rt)"
)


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
    Before("batched-forget", Q.ENTITY_BY_ID, _FORGET_JOB_READ, Placed.READ, frozenset({"default"}), _forget_job, first=True),
    Before("batched-forget", _FACTS_WRITE, _FORGET_JOB_READ, Placed.READ, frozenset({"default"}), _forget_job),
    Before("batched-forget", _PREFERENCES_WRITE, _FORGET_JOB_READ, Placed.READ, frozenset({"default"}), _forget_job),
    Before("batched-forget", _TRACE_WRITE, _FORGET_JOB_READ, Placed.READ, frozenset({"reasoning"}), _forget_job),
    Before("batched-forget", Q.TRACE_GET, _FORGET_JOB_READ, Placed.READ, frozenset({"reasoning"}), _forget_job, occurrence=5),
    Before("batched-forget", Q.TRACES_LIST, _FORGET_JOB_READ, Placed.READ, frozenset({"reasoning"}), _forget_job),
    Before("batched-forget", _TOOL_STATS, _FORGET_JOB_READ, Placed.READ, frozenset({"reasoning"}), _forget_job),
    Before("batched-forget", Q.STEP_WRITE, _FORGET_JOB_READ, Placed.READ, frozenset({"reasoning"}), _forget_job),
    Before("batched-forget", Q.TOOL_CALL_WRITE, _FORGET_JOB_READ, Placed.READ, frozenset({"reasoning"}), _forget_job),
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
             frozenset({"outcome_off", "outcome_v1", "traces"}), _forget_job, unless_seen=_MESSAGE_LEGS)
      for recorded in (Q.CONTEXT_TRACES_USER, Q.CONTEXT_TRACES_SHARED,
                       Q.CONTEXT_TRACES_JUDGED_USER, Q.CONTEXT_TRACES_JUDGED_SHARED)),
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
    *(Before("batched-forget", recorded, _FORGET_JOB_READ, Placed.READ, frozenset({"learn_judged"}), _forget_job)
      for recorded in (Q.LEARN_TRACES_USER, Q.LEARN_TRACES_SHARED,
                       Q.LEARN_TRACES_JUDGED_USER, Q.LEARN_TRACES_JUDGED_SHARED)),
    Before("0255", _MESSAGES_WRITE, _MESSAGE_IDS_ELSEWHERE, Placed.READ, _REMEMBERED,
           lambda p: {**_conversation_of(p), "ids": _message_ids(p)}),
    Before("0255", _ENTITIES_WRITE, _ENTITY_MERGE_TARGET, Placed.READ, frozenset({"default", "key_scope"}),
           lambda p: {**_scope_of(p), "key": p["entities"][0]["key"]}),
    Before("0255", _TRACE_WRITE, _CONVERSATION_OWNER, Placed.READ, frozenset({"reasoning"}), _conversation_of),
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
      for recorded in (Q.CONTEXT_TRACES_USER, Q.CONTEXT_TRACES_SHARED)),
    *(After(recorded, Q.CONTEXT_TRACES_FULLTEXT_PAGED, frozenset({"outcome_off"}),
            _trace_text("renew my parking permit"))
      for recorded in (Q.CONTEXT_TRACES_USER, Q.CONTEXT_TRACES_SHARED)),
    After(Q.CONTEXT_TRACES_JUDGED_USER, Q.CONTEXT_TRACES_FULLTEXT_JUDGED_PAGED, frozenset({"outcome_v1"}),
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
    Added("0235", "outcome_off", ('flush-stages', 'calls'), 54, (
        _evidence('evidence:distill', 'fake-model', '2026-03-02T09:00:36+00:00'),
        _evidence('evidence:distill:embedder', 'fixed-embedder', '2026-03-02T09:00:36+00:00'),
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

RECORDING_STORE: tuple[StoredNode, ...] = (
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

    def __post_init__(self) -> None:
        assert self.recordings <= RECORDINGS and self.before != self.after, self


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

# ADR 0241: the schema record of a store setup() makes is at version 2, draft 2. ADR 0250: each alias
# holds its id and its entity's userId, so its ALIAS_OF relationship is dumped with the alias's id.
RECORDING_CHANGED: tuple[Changed, ...] = (
    Changed("0241", _STORE_DUMPS - {"write_stages"}, _schema_record("fixed-embedder", schemaVersion=1),
            _schema_record("fixed-embedder", schemaDraft=2, schemaVersion=2)),
    Changed("0241", frozenset({"write_stages"}), _schema_record("test-embedder", schemaVersion=1),
            _schema_record("test-embedder", schemaDraft=2, schemaVersion=2)),
    *(Changed("0250", stored, _alias(entity, norm), _alias(entity, norm, id=alias, userId=_ALIAS_USER))
      for (entity, norm), alias, stored in _ALIASES),
    *(Changed("0250", stored, _alias_of(entity, None), _alias_of(entity, alias))
      for (entity, _), alias, stored in _ALIASES),
)


_LEGACY_LEARN_PREFIX = "row" + "9/"


def _renamed_keys(recording: str, expected: Any) -> Any:
    """`expected` with the learn recording's earlier key names in their current form."""
    if recording != "learn_judged":
        return expected

    def rename(value: Any) -> Any:
        if isinstance(value, dict):
            return {"learn/" + key[len(_LEGACY_LEARN_PREFIX):] if key.startswith(_LEGACY_LEARN_PREFIX)
                    else key: rename(item) for key, item in value.items()}
        if isinstance(value, list):
            return [rename(item) for item in value]
        return value

    return rename(expected)


def _map_lists(value: Any, on_list: Callable[[list[Any]], list[Any]]) -> Any:
    """`value` with each list in it, from the innermost out, replaced by `on_list` of its items."""
    if isinstance(value, dict):
        return {key: _map_lists(item, on_list) for key, item in value.items()}
    if isinstance(value, list):
        return on_list([_map_lists(item, on_list) for item in value])
    return value


def _changed(recording: str, expected: Any) -> Any:
    """`expected` with every stored item a `RECORDING_CHANGED` entry of this recording names altered, each
    list that held one ordered again as the recordings order a dump (by its JSON)."""
    afters = [(c.before, json.loads(json.dumps(c.after, sort_keys=True))) for c in RECORDING_CHANGED if recording in c.recordings]

    def alter(items: list[Any]) -> list[Any]:
        out, changed = [], False
        for item in items:
            after = next((after for before, after in afters if item == before), None)
            changed = changed or after is not None
            out.append(item if after is None else after)
        return sorted(out, key=json.dumps) if changed else out

    return _map_lists(expected, alter)


def _replacements(recording: str) -> dict[str, Replacement]:
    assert recording in RECORDINGS, recording
    return {r.old: r for r in RECORDING_STATEMENTS if recording in r.recordings}


def _added(recording: str, expected: Any, at: tuple[str, ...]) -> Any:
    """`expected` with the calls (`RECORDING_ADDED`) and stored nodes (`RECORDING_STORE`) a change adds put in, by path:
    only the entries in the part of the recording passed (`at`)."""
    import copy

    expected = copy.deepcopy(expected)

    def target(path: tuple[str, ...]) -> list[Any]:
        node = expected
        for key in path[len(at):]:
            node = node[key]
        assert isinstance(node, list), path
        return node

    def here(entry: Added | StoredNode) -> bool:
        return entry.recording == recording and entry.path[:len(at)] == at

    for entry in sorted(filter(here, RECORDING_ADDED), key=lambda a: a.index, reverse=True):  # later first: indexes hold
        calls = target(entry.path)
        assert entry.index <= len(calls), entry
        calls.insert(entry.index, ["write_batch", [[cypher, dict(params)] for cypher, params in entry.call]])
    for node in filter(here, RECORDING_STORE):
        nodes = target(node.path)
        nodes.append({"labels": sorted(node.labels), "props": json.loads(json.dumps(node.props, sort_keys=True))})
        nodes.sort(key=json.dumps)  # as the recordings order a dump's nodes
    return expected


_BATCH = "write_batch"


def _recorded_call(item: Any) -> tuple[str, list[tuple[str, dict[str, Any]]]] | None:
    """A recorded store call, told by its tag (`RecordingStore`'s three forms: `["read" | "write",
    cypher, params]` and `["write_batch", [[cypher, params], ...]]`), as its tag and its statements;
    None for anything else."""
    if not (isinstance(item, list) and item and item[0] in ("read", "write", _BATCH)):
        return None
    pairs = item[1] if item[0] == _BATCH else [item[1:]]
    return item[0], [(cypher, params) for cypher, params in pairs]


def _share_flush_discovery(items: list[Any]) -> list[Any]:
    """The old recordings' stage-by-stage discovery reads as the shared pass now sends them.

    A pass used to read FLUSH_CONVERSATIONS for every window or unit stage, and a unit stage
    reread its upstream cursors. The stage order in the old calls marks where each pass wraps.
    Reports, writes, translated results and stored cursors are not altered here.
    """
    from neo4j_agent_memory.config import WRITE_STAGES

    out = []
    previous: str | None = None
    seen: set[str] = set()
    jobs_seen = False
    for i, item in enumerate(items):
        call = _recorded_call(item)
        if call is None:
            out.append(item)
            continue
        tag, ops = call
        if not ops:
            out.append(item)
            continue
        cypher, params = ops[0]
        if tag == "read" and cypher == Q.FLUSH_CONVERSATIONS:
            following = _recorded_call(items[i + 1]) if i + 1 < len(items) else None
            if following is not None and following[1] and following[1][0][0] == Q.FORGET_JOBS:
                following = _recorded_call(items[i + 2]) if i + 2 < len(items) else None
            stage = following[1][0][1].get("stage") if following is not None and following[0] == "read" \
                and following[1][0][0] == Q.STAGE_CURSORS else previous
            known = stage in WRITE_STAGES and previous in WRITE_STAGES
            new_pass = previous is None or stage == previous or (
                known and WRITE_STAGES.index(stage) <= WRITE_STAGES.index(previous)
            )
            if new_pass:
                seen = set()
                jobs_seen = False
                out.append(item)
            previous = stage
        elif tag == "read" and cypher == Q.FORGET_JOBS:
            if not jobs_seen:
                out.append(item)
                jobs_seen = True
        elif tag == "read" and cypher == Q.STAGE_CURSORS and previous is not None:
            stage = params["stage"]
            if stage not in seen:
                out.append(item)
                seen.add(stage)
        else:
            out.append(item)
    return out


def _merged_trace_ids(vector: list[str], fulltext: list[str]) -> list[str]:
    """The two recorded legs merged as search interleaves them, each id once."""
    out: list[str] = []
    for rank in range(max((len(vector), len(fulltext)), default=0)):
        for ids in (vector, fulltext):
            if rank < len(ids) and ids[rank] not in out:
                out.append(ids[rank])
    return out


def _recorded_fulltext_ids(recording: str, key: str, vector: list[str]) -> list[str]:
    """The fulltext leg's ids in its own order, measured against the unchanged fixtures."""
    if recording == "outcome_v1":
        return [id_ for id_ in ("fixed-0000", "fixed-0013", "fixed-0005", "fixed-0010") if id_ in vector]
    ids = sorted(vector)
    if recording == "traces" and key.endswith(("/u1", "/u1-c1")):
        ids = [id_ for id_ in ids if id_ != "fixed-0040"]  # unrelated chore: no query word matches
    return ids


def _translate_trace_part(recording: str, key: str, part: dict[str, Any]) -> None:
    """One context or recall part: its new fulltext report and the merged ids of its step read."""
    calls = part.get("calls", [])
    steps = next((call for call in calls if call[0] == "read" and call[1] == Q.TRACES_STEPS), None)
    vector = list(steps[2]["ids"]) if steps is not None else []
    fulltext = _recorded_fulltext_ids(recording, key, vector)
    if steps is not None:
        steps[2]["ids"] = _merged_trace_ids(vector, fulltext)
    for leg in part.get("legs", []):
        if leg[:2] == ["trace", "fulltext"]:
            leg[2:] = ["ran", len(fulltext), None]


def _replace_recorded_trace(line: list[Any]) -> list[Any]:
    """booking!!!! (fixed-0004) takes the place booking!!! (fixed-0015) had in the traces fixture."""
    text = line[0].replace("Past run (succeeded): booking!!! ", "Past run (succeeded): booking!!!! ", 1)
    sources = [{"fixed-0015": "fixed-0004", "fixed-0016": "fixed-0005", "fixed-0018": "fixed-0007"}.get(id_, id_)
               for id_ in line[1]]
    return [text, sources, *line[2:]]


def _render_recorded_sections(part: dict[str, Any]) -> None:
    """Re-render a recording part after its trace lines changed, leaving every other line as held."""
    sections = []
    for _, lines in part["sections"]:
        text = "\n\n".join(line[0] for line in lines)
        if text:
            sections.append(text)
    part["text"] = "\n\n".join(sections)
    if "tokens" in part:
        from neo4j_agent_memory.model_calls import estimate_tokens

        part["tokens"] = estimate_tokens(part["text"])


def _trace_fulltext_outputs(recording: str, expected: Any) -> Any:
    """The result differences the trace fulltext legs make, and no others."""
    if recording == "reasoning":
        for key in ("search", "similar"):
            for hit in expected[key]:
                if hit[0] == "trace":
                    hit[2] = sorted({*hit[2], "fulltext"})
        return expected
    if recording not in ("traces", "outcome_off", "outcome_v1"):
        return expected
    for key, part in expected.items():
        if isinstance(part, dict) and key != "no-embedder/u1":
            _translate_trace_part(recording, key, part)
    if recording != "traces":
        return expected

    for key, part in expected.items():
        if key == "no-embedder/u1" or "sections" not in part:
            continue
        changed = False
        for section in part["sections"]:
            if section[0] != "traces":
                continue
            if key.startswith("no-dedupe/") and key.endswith(("/u1", "/u1-c1")):
                section[1][:2] = reversed(section[1][:2])
                changed = True
            else:
                lines = [_replace_recorded_trace(line) if line[1] and line[1][0] == "fixed-0015" else line
                         for line in section[1]]
                changed = changed or lines != section[1]
                section[1] = lines
        if changed:
            _render_recorded_sections(part)

    # With no embedder only the fulltext leg runs. Its candidates are on/u1's less the vector-only
    # unrelated chore; pool-2/u1 holds the rendered unknown-outcome line that takes its place.
    base = expected["on/u1"]
    plain = expected["no-embedder/u1"]
    unknown = next(line for section in expected["pool-2/u1"]["sections"] if section[0] == "traces"
                   for line in section[1] if line[1][0] == "fixed-0001")
    trace_lines = [unknown if line[1][0] == "fixed-0040" else line
                   for section in base["sections"] if section[0] == "traces" for line in section[1]]
    plain["text"] = "\n\n".join([*(line[0] for line in trace_lines), plain["text"]])
    import copy

    plain["calls"] = copy.deepcopy([call for call in base["calls"]
                                    if call[1] not in (Q.MESSAGE_VECTOR_SEARCH_USER, Q.CONTEXT_TRACES_USER)])
    fulltext = _recorded_fulltext_ids("traces", "on/u1", next(call[2]["ids"] for call in plain["calls"]
                                                             if call[1] == Q.TRACES_STEPS))
    for call in plain["calls"]:
        if call[1] == Q.TRACES_STEPS:
            call[2]["ids"] = fulltext
    for leg in plain["legs"]:
        if leg[:2] == ["trace", "fulltext"]:
            leg[2:] = ["ran", len(fulltext), None]
    return expected


# The statements with rows left when each recording forgets its whole user. Each gets a second
# bounded execution, the zero-delete one that ends its loop; all the others get only that zero one.
_FORGET_NONEMPTY = {
    "default": {Q.DELETE_SCOPE_MESSAGES, Q.DELETE_SCOPE_ENTITIES, Q.DELETE_SCOPE_CONVERSATIONS},
    "reasoning": {Q.DELETE_SCOPE_TRACES, Q.DELETE_SCOPE_CONVERSATIONS},
}


def batched_user_forget(ops: list[tuple[str, dict[str, Any]]], recording: str = "default") -> list[Any] | None:
    """The deterministic two quiet-pass call sequence replacing a recorded whole-user forget."""
    if not ops or ops[0][0] != Q.DELETE_SCOPE_SKILL_STEPS or ops[0][1].get("conversationId") is not None:
        return None
    recorded = ops[0][1]
    scope = Scope(recorded["userId"] or "")
    params = {**recorded, "conversationId": None, "conversationFound": True, "batchNodes": 10_000}
    job = {"jobId": f"forget:{scope.user_id}"}
    out: list[Any] = [["write_batch", [[Q.FORGET_JOB_START, job]]], ["read", Q.FORGET_JOB, job]]
    for pass_index in range(2):
        for index, statement in enumerate(Q.forget_statements(scope)):
            nonempty = pass_index == 0 and statement in _FORGET_NONEMPTY.get(recording, set())
            for _ in range(2 if nonempty else 1):
                out.append(["read", Q.bounded_forget_statement(statement, remaining=True), params])
                out.append(["write_batch", [[Q.bounded_forget_statement(statement), params]]])
            out.append(["write_batch", [[Q.FORGET_JOB_ADVANCE, {**job, "nextStatement": index + 1}]]])
    out.append(["write_batch", [[Q.FORGET_JOB_DELETE, job]]])
    return out


def translate(recording: str, expected: Any, at: tuple[str, ...] = ()) -> Any:
    """`expected` (a recording, or the part of one at `at`) with what a change adds put in (`RECORDING_ADDED`,
    `RECORDING_STORE`), the stored items it alters altered (`RECORDING_CHANGED`), what it sends before a recorded
    statement put before it (`RECORDING_BEFORE`), and every recorded call of a replaced statement changed
    to its replacement: `["read" | "write", cypher, params]` and, inside a `write_batch`,
    `[cypher, params]`. Nothing else changes."""
    table = _replacements(recording)
    expected = _renamed_keys(recording, expected)
    before = [b for b in RECORDING_BEFORE if recording in b.recordings]
    after = [a for a in RECORDING_AFTER if recording in a.recordings]
    occurrences: dict[int, int] = {}
    seen_statements: set[str] = set()

    def sent_before(placed: Placed, cypher: str, params: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        out = []
        for b in before:
            if (b.placed is not placed or b.recorded != cypher or (b.when is not None and not b.when(params))
                    or seen_statements.intersection(b.unless_seen)):
                continue
            occurrence = occurrences.get(id(b), 0) + 1
            occurrences[id(b)] = occurrence
            if (b.first and occurrence != 1) or (b.occurrence is not None and occurrence != b.occurrence):
                continue
            out.append((b.statement, b.params(params)))
        return out

    def sent_after(cypher: str, params: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        return [(a.statement, a.params(params)) for a in after if a.recorded == cypher and a.matches(params)]

    def rewritten(cypher: str, params: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        r = table.get(cypher)
        replaced = [(cypher, params)] if r is None else [(new, {**r.rewrite(params), **r.added}) for new in r.new]
        return [*sent_before(Placed.BATCHED, cypher, params), *replaced]

    def translate_calls(items: list[Any]) -> list[Any]:
        out: list[Any] = []
        seen_statements.clear()
        for item in items:
            call = _recorded_call(item)
            if call is None:
                out.append(item)
                continue
            tag, ops = call
            if tag == _BATCH and (batched := batched_user_forget(ops, recording)) is not None:
                out.extend(batched)
                continue
            cursor = next((params["cursor"] for cypher, params in ops if cypher == Q.CURSOR_WRITE), None)
            if cursor is not None and (len(ops) > 1 or cursor["stage"] in ("distill", "extract")):
                out.append(["read", Q.FORGET_JOB, {"jobId": f"forget:{cursor['userId'] or ''}"}])
            out.extend(["read", c, p] for cypher, params in ops for c, p in sent_before(Placed.READ, cypher, params))
            new = [op for cypher, params in ops for op in rewritten(cypher, params)]
            out.extend([[tag, [[c, p] for c, p in new]]] if tag == _BATCH else [[tag, c, p] for c, p in new])
            if tag != _BATCH:
                out.extend(["read", c, p] for cypher, params in ops for c, p in sent_after(cypher, params))
            seen_statements.update(cypher for cypher, _ in ops)
        return _share_flush_discovery(out)

    translated = _map_lists(_changed(recording, _added(recording, expected, at)), translate_calls)
    return _trace_fulltext_outputs(recording, translated)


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


def before_overfetch(calls: list[Any]) -> list[Any]:
    """Recorded store calls (`RecordingStore.calls`) with each of the six over-fetching reads in its
    earlier form: the old text, without `fetch`."""
    out = []
    for call in calls:
        if call[0] == "read" and call[1] in _OVERFETCH_STATEMENTS:
            call = ["read", _OVERFETCH_STATEMENTS[call[1]], {k: v for k, v in call[2].items() if k != "fetch"}]
        out.append(call)
    return out


def old_statement(new: str) -> str:
    """The earlier statement sent where `new` is sent now."""
    return _UNRECORDED.get(new) or next(r.old for r in RECORDING_STATEMENTS if new in r.new)


# --- Comparing a run with its recording --------------------------------------------------------


def expected_recording(name: str, fixture: Path, recording: dict, env: str, backend: str | None = None) -> dict:
    """The recording `name`'s test compares with, translated (`translate`). With the variable
    `env` set to 1 the fixture is first rewritten from this run: whole, or, with `backend`,
    that backend's entry only. Do not rewrite a recording to make a test pass."""
    if os.environ.get(env) == "1":
        if backend is None:
            saved: Any = recording
        else:
            saved = json.loads(fixture.read_text()) if fixture.is_file() else {}
            saved[backend] = recording
        fixture.parent.mkdir(exist_ok=True)
        fixture.write_text(json.dumps(saved, indent=1, sort_keys=True) + "\n")
    loaded = json.loads(fixture.read_text())
    return translate(name, loaded if backend is None else loaded[backend])


def assert_as_recorded(recording: dict, expected: dict) -> None:
    """The run holds the recording's parts, and each is equal to the recorded one."""
    assert sorted(recording) == sorted(expected)
    for key in expected:
        assert recording[key] == expected[key], key
