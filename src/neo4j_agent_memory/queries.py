"""Every Cypher statement the core runs, as named constants.

All of it is in the portable subset that runs on both Neo4j 2026.x and
embedded Relate 1.2: `UNWIND ... MERGE ...
SET +=` writes, client-generated ids, the `SEARCH` clause for vector and
fulltext search, no APOC, no elementId, no `CALL ... IN TRANSACTIONS`, bounded
paths only. Schema DDL lives in `schema/v1.py`.

Parameters use the stored camelCase names. `tests/test_query_conformance.py`
runs every constant here on both engines, checks what the main reads return,
and compares every deterministic read's rows between the engines; a new
constant needs only a sample value there for any parameter name not used
before. Three forms beyond the subset listed above are verified there too: the
`COUNT { ... }` subquery (`messageCount`), `reduce(...)` (ENTITY_MERGE's
aliases) and `all(x IN list WHERE ...)` (RELATED_ENTITIES).

A vector `SEARCH` accepts only a conjunction of `n.prop = $param` and
`n.prop IS NULL` inside the index query: no OR, no `$param IS NULL`, no
functions (checked on both engines). So each scoped vector search comes in four
variants, one per scope shape, and `for_scope` picks one. A fulltext `SEARCH`
accepts no WHERE at all, so its scope filter runs afterwards and the leg
over-fetches.
"""

from __future__ import annotations

import re

from neo4j_agent_memory import _identity as identity
from neo4j_agent_memory._forget_queries import ForgetStep, RevisionOwner, delete_with_revisions
from neo4j_agent_memory._write_batch import WRITE_GUARD_REASONS
from neo4j_agent_memory.stores.base import abort_on_refusal
from neo4j_agent_memory._scope_filter import RUN_SPACE as _RUN_SPACE, _rewrite, in_conversation, in_user, scoped
from neo4j_agent_memory.schema import v1, v2
from neo4j_agent_memory.schema.erasure_records import ERASURE_PREFIX as _ERASURE_PREFIX
from neo4j_agent_memory.schema.erasure_records import PUBLICATION_PREFIX as _PUBLICATION_PREFIX
from neo4j_agent_memory.schema.sync_records import SYNC_RECORDS
from neo4j_agent_memory.schema.shared import grounding_id, through_id
from neo4j_agent_memory.scope import Scope

# Named slots identify the clauses that own local stage filtering.
_local_reads: dict[str, str] = {}
_local_writes: dict[str, str] = {}
_STAGE_SLOT = re.compile(r"<<([a-z_]+)>>")
_STEPS = "COUNT { (rt)-[:HAS_STEP]->(:AgentStep) }"
_LOCAL_PREDICATES = {
    "message_owner": "m.space = 'user:' + m.userId AND ",
    "run_owner": _RUN_SPACE + " AND ",
    "message_in_run": "m.space = c.space AND ",
    "run_filter": "WHERE " + _RUN_SPACE + " ",
    "with_run_filter": "WITH c WHERE " + _RUN_SPACE + " ",
    "last_in_run": "AND last.space = c.space ",
    "trace_owner": "rt.space = 'user:' + rt.userId AND ",
    "step_in_trace": "s.space = rt.space AND ",
    "tool_in_step": "WHERE tc.space = s.space ",
    "derived_entity": "coalesce(e.syncState,'derived') = 'derived' AND ",
    "derived_live": "WHERE coalesce(live.syncState,'derived') = 'derived' ",
    "derived_statement": "coalesce(s.syncState,'derived') = 'derived' AND ",
    "derived_peer": "coalesce(p.syncState,'derived') = 'derived' AND ",
    "derived_observation": "coalesce(o.syncState,'derived') = 'derived' AND ",
    "derived_reflection": "coalesce(r.syncState,'derived') = 'derived' AND ",
    "derived_superseded": "coalesce(x.syncState,'derived') = 'derived' AND ",
    "steps": "COUNT { MATCH (rt)-[:HAS_STEP]->(child:AgentStep) WHERE child.space=rt.space }",
}


def _stage(text: str, *, bound: bool = False, write: bool = False) -> str:
    base = _rewrite(text, _STAGE_SLOT, lambda slot: _STEPS if slot[1] == "steps" else "", at_least=1)
    local = _rewrite(text, _STAGE_SLOT, lambda slot: _LOCAL_PREDICATES[slot[1]], at_least=1)
    if bound:
        base, local = scoped(base), scoped(local)
    (_local_writes if write else _local_reads)[base] = local
    return base


# --- Schema record and introspection ------------------------------------------

META_READ = (
    "MATCH (m:PipelineMeta {id: $id, workspaceId: $workspaceId}) "
    "RETURN m.schemaVersion AS schemaVersion, m.schemaDraft AS schemaDraft, m.embeddingModel AS embeddingModel, "
    "m.embeddingDimensions AS embeddingDimensions"
)

META_WRITE = "MERGE (m:PipelineMeta {id: $id, workspaceId: $workspaceId}) SET m += $meta"

SHOW_INDEXES = "SHOW INDEXES YIELD name, type, state RETURN name, type, state"

SHOW_CONSTRAINTS = "SHOW CONSTRAINTS YIELD name RETURN name"

# `properties` lists the indexed property first, then the filterable ones.
SHOW_VECTOR_INDEXES = "SHOW VECTOR INDEXES YIELD name, properties, options RETURN name, properties, options"

# Whether the store holds anything besides bookkeeping.
ANY_DATA = "MATCH (n) WHERE NOT n:PipelineMeta RETURN 1 AS found LIMIT 1"

# --- Migration steps -----------------------------------------------------------

# NAMS stores a conversation created without a user with `userId: ''` (its
# queries read `coalesce(x.userId, '')`). The core stores shared items with no
# userId, so the upgrade removes the empty string first, in batches, from every
# label NAMS scopes by user. Pairs of (batch write, count of what is left).
def _clear_empty_user(label: str) -> tuple[str, str]:
    match = f"MATCH (n:{label}) WHERE n.userId = '' "
    return match + "WITH n LIMIT $limit REMOVE n.userId", match + "RETURN count(n) AS n"


CLEAR_EMPTY_USER_CONVERSATION, COUNT_EMPTY_USER_CONVERSATION = _clear_empty_user("Conversation")
CLEAR_EMPTY_USER_MESSAGE, COUNT_EMPTY_USER_MESSAGE = _clear_empty_user("Message")
CLEAR_EMPTY_USER_ENTITY, COUNT_EMPTY_USER_ENTITY = _clear_empty_user("Entity")
CLEAR_EMPTY_USER_TRACE, COUNT_EMPTY_USER_TRACE = _clear_empty_user("ReasoningTrace")
EMPTY_USER_CLEANUPS = (
    (CLEAR_EMPTY_USER_CONVERSATION, COUNT_EMPTY_USER_CONVERSATION),
    (CLEAR_EMPTY_USER_MESSAGE, COUNT_EMPTY_USER_MESSAGE),
    (CLEAR_EMPTY_USER_ENTITY, COUNT_EMPTY_USER_ENTITY),
    (CLEAR_EMPTY_USER_TRACE, COUNT_EMPTY_USER_TRACE),
)

# NAMS writes `userId` on the conversation, not the message. Scoped message
# search filters on `Message.userId`, so the upgrade copies it down in batches.
BACKFILL_MESSAGE_USER = (
    "MATCH (c:Conversation)-[:HAS_MESSAGE]->(m:Message) "
    "WHERE m.userId IS NULL AND c.userId IS NOT NULL AND c.userId <> '' "
    "WITH c, m LIMIT $limit "
    "SET m.userId = c.userId"
)

COUNT_MESSAGES_MISSING_USER = (
    "MATCH (c:Conversation)-[:HAS_MESSAGE]->(m:Message) "
    "WHERE m.userId IS NULL AND c.userId IS NOT NULL AND c.userId <> '' "
    "RETURN count(m) AS n"
)

# --- Shared fragments ------------------------------------------------------------


# The two halves of the scope filter (`_scope_filter`). A statement that holds either is declared
# with `scoped(...)`, so the shipped stores bind it to its equality form for the scope it is sent
# with; `tests/test_scoped_bind.py` checks that none is left undeclared.
_in_user = in_user
_in_conversation = in_conversation


# A row's fields as (name, expression) pairs, in RETURN order: rendered as a RETURN list
# (`_returns`) for the one-row-per-hit statements and as a map (`_as_map`) for the paged ones.
Fields = tuple[tuple[str, str], ...]


def _returns(fields: Fields) -> str:
    """`v.x AS x, f(v) AS y`."""
    return ", ".join(f"{expression} AS {name}" for name, expression in fields)


def _as_map(fields: Fields) -> str:
    """`{x: v.x, y: f(v)}`."""
    return "{" + ", ".join(f"{name}: {expression}" for name, expression in fields) + "}"


def _props(v: str, *names: str) -> Fields:
    """Fields read straight from properties of `v`, each named as its property."""
    return tuple((name, f"{v}.{name}") for name in names)


_MESSAGE_ROW_FIELDS = (*_props("m", "id", "conversationId", "userId", "role", "content", "metadata"),
                          ("`index`", "m.index"), *_props("m", "createdAt"))
_MESSAGE_ROW = _returns(_MESSAGE_ROW_FIELDS)


def _entity_content(v: str) -> Fields:
    return _props(v, "id", "name", "type", "description", "canonicalName", "aliases", "key", "userId", "createdAt",
                  "updatedAt", "mergedInto")


def _entity_fields(v: str) -> Fields:
    return (*_entity_content(v), *_props(v, "identifier", "rev"))


def _entity_row(v: str) -> str:
    return _returns(_entity_fields(v))


_ENTITY_ROW = _entity_row("e")

_STATEMENT_CONTENT = (("id", "s.id"), ("labels", "labels(s)"),
                     *_props("s", "userId", "conversationId", "text", "subject", "predicate", "object", "category",
                             "preference", "context", "kind", "saidAt"))
_STATEMENT_FIELDS = (*_STATEMENT_CONTENT, *_props("s", "identifier", "rev"))
_STATEMENT_ROW = _returns(_STATEMENT_FIELDS)

_CONVERSATION_ROW = (
    "c.id AS id, c.sessionId AS sessionId, c.userId AS userId, c.title AS title, c.createdAt AS createdAt, "
    "c.updatedAt AS updatedAt, COUNT { (c)-[:HAS_MESSAGE]->(:Message) } AS messageCount"
)

_TRACE_FIELDS: Fields = (
    *_props("rt", "id", "conversationId"), ("sessionId", "c.sessionId"),
    *_props("rt", "userId", "task", "outcome", "success", "startedAt", "completedAt"),
)
_TRACE_ROW = _returns(_TRACE_FIELDS)

_STEP_ROW = (
    "s.id AS id, s.traceId AS traceId, s.stepNumber AS stepNumber, s.reasoning AS reasoning, "
    "s.actionTaken AS actionTaken, s.result AS result, s.createdAt AS createdAt"
)

_TOOL_CALL_ROW = (
    "tc.id AS id, tc.stepId AS stepId, tc.toolName AS toolName, tc.input AS input, tc.output AS output, "
    "tc.status AS status, tc.durationMs AS durationMs, tc.error AS error, tc.createdAt AS createdAt, "
    "tc.payloadFormat AS payloadFormat"
)

# Creates the scope's conversation on first use. A conversation id that
# belongs to another user matches no row, so nothing after it is written; the
# caller reads back and reports that as a ScopeError.
_CONVERSATION_FOUND = (
    "MERGE (c:Conversation {id: $conversationId}) "
    "ON CREATE SET c.userId = $userId, c.space = coalesce('user:' + $userId, 'org:'), c.workspaceId = $workspaceId, c.sessionId = $sessionId, c.createdAt = $now "
    f"WITH c WHERE {_in_user('c')} "
)
_CONVERSATION_TOUCH = "c.updatedAt = $now, c.sessionId = coalesce(c.sessionId, $sessionId)"
_CONVERSATION_MERGE = _CONVERSATION_FOUND + f"SET {_CONVERSATION_TOUCH} "

# Creates the scope's conversation on first use and touches nothing of one that exists (no SET
# on match), for the writes that name a conversation without writing into it: facts,
# preferences and decisions. The caller reads CONVERSATION_OWNER first and sends this only
# when the conversation is the scope user's or does not exist yet.
CONVERSATION_ENSURE = (
    "MERGE (c:Conversation {id: $conversationId}) "
    "ON CREATE SET c.userId = $userId, c.space = coalesce('user:' + $userId, 'org:'), c.workspaceId = $workspaceId, c.createdAt = $now, c.updatedAt = $now"
)

SESSION_CONVERSATION_ENSURE = CONVERSATION_ENSURE + ", c.sessionId = $conversationId"

# Whether the scope's conversation exists, and its user (null for a shared one), found by its id.
# Not scoped, as the `*_HELD` reads below: the caller compares the user with the scope's
# (`ConversationOwner`), so a conversation of another scope is told from one that is free.
_CONVERSATION_OWNER = "OPTIONAL MATCH (c:Conversation {id: $conversationId}) RETURN c IS NOT NULL AS found, c.userId AS owner"

CONVERSATION_OWNER = _CONVERSATION_OWNER

# --- Short-term memory -------------------------------------------------------------

# A message of the batch (`$ids`) whose id another conversation's message holds, any user's.
_HELD_ELSEWHERE = (
    "UNWIND $ids AS heldId OPTIONAL MATCH (x:Message {id: heldId}) "
    "WHERE NOT coalesce(x.conversationId = $conversationId, false) "
)

# Read before MESSAGES_WRITE, under the same lock: the batch's ids that another conversation's
# message holds, and the conversation's owner (as CONVERSATION_OWNER). Ids are returned only for
# the batch the caller sent, which the refusal names anyway.
MESSAGE_IDS_ELSEWHERE = _HELD_ELSEWHERE + "WITH collect(x.id) AS ids " + _CONVERSATION_OWNER + ", ids"

# Messages are ordered by createdAt, then index: one more than the highest
# index in the conversation. The index and `row.createProps` (the default
# createdAt, ingestedAt, extractionStatus) are set only when the message is
# first written, so re-sending the batch moves nothing and does not reset the
# processing status. `row.props` (role, content, metadata, embedding, an
# explicit createdAt) is set every time. The conversation's updatedAt moves
# only when the batch creates a message. There is no NEXT_MESSAGE chain.
# All or nothing: when any id of the batch is held by another conversation's
# message, nothing at all is written, not even the conversation.
MESSAGES_WRITE = scoped(
    _HELD_ELSEWHERE + "WITH count(x) AS elsewhere WHERE elsewhere = 0 "
    + _CONVERSATION_FOUND + "SET c.sessionId = coalesce(c.sessionId, $sessionId) "
    "WITH c OPTIONAL MATCH (c)-[:HAS_MESSAGE]->(x:Message) "
    "WITH c, coalesce(max(x.index), -1) AS last "
    "UNWIND $messages AS row "
    "MERGE (m:Message {id: row.id}) "
    "ON CREATE SET m.index = last + 1 + row.offset, m.conversationId = c.id, m += row.createProps "
    "WITH c, m, row WHERE m.conversationId = c.id "
    "SET m += row.props, m.userId = c.userId, m.space = c.space, m.agentId = c.agentId "
    "MERGE (c)-[:HAS_MESSAGE]->(m) "
    "WITH c, m WHERE m.ingestedAt = $now SET c.updatedAt = $now"
)

MESSAGES_BY_ID = _stage(f"MATCH (m:Message) WHERE <<message_owner>>m.id IN $ids AND {_in_user('m')} RETURN {_MESSAGE_ROW}", bound=True)

CONVERSATION_GET = scoped(
    f"MATCH (c:Conversation {{id: $conversationId}}) WHERE {_in_user('c')} RETURN {_CONVERSATION_ROW}"
)

CONVERSATION_MESSAGES = _stage(
    f"MATCH (c:Conversation {{id: $conversationId}})-[:HAS_MESSAGE]->(m:Message) WHERE <<run_owner>><<message_in_run>>{_in_user('c')} "
    f"RETURN {_MESSAGE_ROW} ORDER BY createdAt, `index`, id", bound=True
)

# The most recent $limit messages, returned oldest first.
CONVERSATION_RECENT_MESSAGES = scoped(
    f"MATCH (c:Conversation {{id: $conversationId}})-[:HAS_MESSAGE]->(m:Message) WHERE {_in_user('c')} "
    "WITH m ORDER BY m.createdAt DESC, m.index DESC, m.id DESC LIMIT $limit "
    f"RETURN {_MESSAGE_ROW} ORDER BY createdAt, `index`, id"
)

CONVERSATIONS_LIST = scoped(
    f"MATCH (c:Conversation) WHERE {_in_user('c')} RETURN {_CONVERSATION_ROW} ORDER BY createdAt DESC, id LIMIT $limit"
)

# Each of the user's conversations that holds a message, with its earliest
# message's time: what orders conversations (sessions) in a context, since
# Conversation.createdAt is when the conversation was first written. The caller
# sorts, with createdAt (ingest order) only as a tie-break.
_CONVERSATION_STARTS = (
    "MATCH (c:Conversation)-[:HAS_MESSAGE]->(m:Message) WHERE {where} "
    "WITH c, min(m.createdAt) AS startedAt "
    "RETURN {fields}c.id AS id, startedAt, c.createdAt AS createdAt"
)
CONVERSATION_STARTS = scoped(_CONVERSATION_STARTS.format(where=_in_user("c"), fields=""))

_SCOPE_MESSAGE = f"MATCH (m:Message {{id: $messageId}}) WHERE {_in_user('m')} AND {_in_conversation('m')} "

MESSAGE_FIND = scoped(_SCOPE_MESSAGE + "RETURN m.id AS id")

MESSAGE_DELETE = scoped(_SCOPE_MESSAGE + "DETACH DELETE m")

# --- Deleting a scope ------------------------------------------------------------
#
# Run in this order, in one transaction. With a conversation in the scope they
# remove that conversation and everything recorded in it; without one, all of
# the user's memory. Entities are user-level and go only with the whole user.

_SCOPE_CONVERSATIONS = f"MATCH (c:Conversation) WHERE {_in_user('c')} AND {_in_conversation('c', 'id')} "

_DELETE_SCOPE_TOOL_CALLS = ForgetStep(
    _SCOPE_CONVERSATIONS + "MATCH (c)-[:HAS_STEP]->(:AgentStep)-[:USED_TOOL]->(tc:ToolCall) "
    "WITH DISTINCT tc",
    "tc", "DETACH DELETE tc", scoped_match=True,
)
DELETE_SCOPE_TOOL_CALLS = _DELETE_SCOPE_TOOL_CALLS.statement
_DELETE_SCOPE_STEPS = ForgetStep(
    _SCOPE_CONVERSATIONS + "MATCH (c)-[:HAS_STEP]->(s:AgentStep) WITH DISTINCT s",
    "s", "DETACH DELETE s", scoped_match=True,
)
DELETE_SCOPE_STEPS = _DELETE_SCOPE_STEPS.statement
_DELETE_SCOPE_TRACES = ForgetStep(
    f"MATCH (rt:ReasoningTrace) WHERE {_in_user('rt')} AND {_in_conversation('rt')}",
    "rt", "DETACH DELETE rt", scoped_match=True,
)
DELETE_SCOPE_TRACES = _DELETE_SCOPE_TRACES.statement
_DELETE_SCOPE_MESSAGES = ForgetStep(
    f"MATCH (m:Message) WHERE {_in_user('m')} AND {_in_conversation('m')}",
    "m", "DETACH DELETE m", scoped_match=True,
)
DELETE_SCOPE_MESSAGES = _DELETE_SCOPE_MESSAGES.statement
_DELETE_SCOPE_STATEMENTS = ForgetStep(
    f"MATCH (s:Statement) WHERE {_in_user('s')} AND {_in_conversation('s')}",
    "s", "DETACH DELETE s", scoped_match=True,
    owners=(RevisionOwner("Statement", f"{_in_user('owner')} AND {_in_conversation('owner')}"),),
)
DELETE_SCOPE_STATEMENTS = _DELETE_SCOPE_STATEMENTS.statement
# Forgetting a user removes every alias of one of the user's entities, whatever the alias's own
# userId (the hosted service writes aliases without one), and every alias holding the user's userId
# (ADR 0250), whether or not its entity is still there. The second is a plain equality, not the
# scope's user fragment: in the shared scope that fragment would be `userId IS NULL`, which would
# reach every alias written without a userId, other users' included; so it reaches nothing there.
_DELETE_SCOPE_ALIASES = ForgetStep(
    f"MATCH (a:Alias)-[:ALIAS_OF]->(e:Entity) WHERE $conversationId IS NULL AND {_in_user('e')} "
    "WITH DISTINCT a",
    "a", "DETACH DELETE a", scoped_match=True,
)
DELETE_SCOPE_ALIASES = _DELETE_SCOPE_ALIASES.statement
_DELETE_USER_ALIASES = ForgetStep(
    "MATCH (a:Alias) WHERE $conversationId IS NULL AND a.userId = $userId",
    "a", "DETACH DELETE a",
)
DELETE_USER_ALIASES = _DELETE_USER_ALIASES.statement
_DELETE_SCOPE_ENTITIES = ForgetStep(
    f"MATCH (e:Entity) WHERE $conversationId IS NULL AND {_in_user('e')}",
    "e", "DETACH DELETE e", scoped_match=True,
    owners=(RevisionOwner("Entity", f"$conversationId IS NULL AND {_in_user('owner')}"),),
)
DELETE_SCOPE_ENTITIES = _DELETE_SCOPE_ENTITIES.statement
_DELETE_SCOPE_CONVERSATIONS = ForgetStep(
    _SCOPE_CONVERSATIONS.rstrip(),
    "c", "DETACH DELETE c", scoped_match=True,
)
DELETE_SCOPE_CONVERSATIONS = _DELETE_SCOPE_CONVERSATIONS.statement

# forget(Scope(u, c)) reads this first: whether the store holds anything of the conversation for
# the scope's user (the conversation, or a message, statement or trace that names it). The
# statements of forget's lists that reset something of the whole user (community summaries, the
# graph analyses' results) take `$conversationFound` and do nothing when it is false, so forgetting a
# conversation that never existed, was already forgotten or is another user's leaves the user's
# derived data alone. With no conversation in the scope `$conversationFound` is true.
FORGET_CONVERSATION_FOUND = scoped(
    f"RETURN COUNT {{ MATCH (c:Conversation) WHERE c.id = $conversationId AND {_in_user('c')} }} "
    f"+ COUNT {{ MATCH (m:Message) WHERE m.conversationId = $conversationId AND {_in_user('m')} }} "
    f"+ COUNT {{ MATCH (s:Statement) WHERE s.conversationId = $conversationId AND {_in_user('s')} }} "
    f"+ COUNT {{ MATCH (rt:ReasoningTrace) WHERE rt.conversationId = $conversationId AND {_in_user('rt')} }} AS n"
)
_FORGET_FOUND = "($conversationId IS NULL OR $conversationFound)"

# --- Long-term memory --------------------------------------------------------------

# Entities merge on `key` (scope, type, normalised name). The first surface form
# is the name; later ones are kept in `aliases`. A description given later
# replaces the old one, and the embedding follows the description.
# A key that belongs to another user matches no row after the MERGE, so nothing
# is changed. A key whose entity was merged away updates the entity it was
# merged into, not the tombstone (merges re-point tombstones, so there is at
# most one hop).
_ENTITIES_WRITE = (
    "UNWIND $entities AS row "
    "MERGE (e:Entity {key: row.key}) "
    "ON CREATE SET e.id = row.id, e.name = row.name, e.canonicalName = row.name, e.normName = row.normName, "
    "e.type = row.type, e.userId = $userId, e.space = coalesce('user:' + $userId, 'org:'), e.createdByAgent = row.createdByAgent, e.workspaceId = $workspaceId, e.createdAt = $now "
    f"WITH e, row WHERE {_in_user('e')} "
    f"OPTIONAL MATCH (t:Entity {{id: e.mergedInto}}) WHERE {_in_user('t')} "
    "WITH row, coalesce(t, e) AS live <<derived_live>>"
    f"{identity.entity('live', extract=False)}"
    "SET live.updatedAt = $now, live.description = coalesce(row.description, live.description), "
    "live.embedding = CASE WHEN row.description IS NULL AND live.embedding IS NOT NULL THEN live.embedding "
    "ELSE row.embedding END, "
    "live.aliases = CASE WHEN row.name = live.name OR row.name IN coalesce(live.aliases, []) THEN live.aliases "
    "ELSE coalesce(live.aliases, []) + row.name END"
)

ENTITIES_WRITE = scoped(_rewrite(_ENTITIES_WRITE, _STAGE_SLOT, "", at_least=1))

# Sent by add_entity after ENTITIES_WRITE, only while a write stage is enabled (ADR 0084):
# an entity a caller stores is explicit, so the extract stage's origin marker is cleared on
# the keyed entity and on the live one ENTITIES_WRITE updated.
ENTITY_EXPLICIT_WRITE = scoped(
    f"UNWIND $entities AS row MATCH (e:Entity {{key: row.key}}) WHERE {_in_user('e')} "
    f"OPTIONAL MATCH (t:Entity {{id: e.mergedInto}}) WHERE {_in_user('t')} "
    f"WITH e, coalesce(t, e) AS live SET e.{v1.ENTITY_ORIGIN_PROPERTY} = null, live.{v1.ENTITY_ORIGIN_PROPERTY} = null"
)

ENTITY_BY_KEY = scoped(f"MATCH (e:Entity {{key: $key}}) WHERE {_in_user('e')} RETURN {_ENTITY_ROW}")

# Read by add_entity before ENTITIES_WRITE: where the keyed entity was merged, and whether that
# entity is live, so that an update that would reach a tombstone is refused before it is written.
ENTITY_MERGE_TARGET = scoped(
    f"MATCH (e:Entity {{key: $key}}) WHERE {_in_user('e')} "
    f"OPTIONAL MATCH (t:Entity {{id: e.mergedInto}}) WHERE {_in_user('t')} "
    "RETURN e.mergedInto AS mergedInto, t.id AS targetId, t.mergedInto AS targetMergedInto"
)

ENTITY_BY_ID = scoped(f"MATCH (e:Entity {{id: $entityId}}) WHERE {_in_user('e')} RETURN {_ENTITY_ROW}")

# Exact name first, then a surface form kept as an alias (a merged entity's name).
ENTITIES_BY_NAME = scoped(
    f"MATCH (e:Entity) WHERE {_in_user('e')} AND e.mergedInto IS NULL "
    "AND (e.name = $name OR $name IN coalesce(e.aliases, [])) "
    f"RETURN {_ENTITY_ROW} ORDER BY CASE WHEN name = $name THEN 0 ELSE 1 END, createdAt, id"
)

# $relationships rows: {sourceId, targetId, type, id, method, props}. The type is
# validated against the allowlist before it gets here (keys.relation_type).
# Explicit writes require two live ends. A workspace merge also copies the
# other end's tombstone edges so undo can restore either end independently.
def _relationship_write(*, fallback: bool, workspace_merge: bool = False) -> str:
    relation = f"{v1.NAMS_FALLBACK_RELATION} {{predicate: row.predicate}}" if fallback else "$(row.type)"
    if workspace_merge:
        ends = ("s.space='org:' AND t.space='org:' AND "
                "((s.id=$targetId AND s.mergedInto IS NULL) OR (t.id=$targetId AND t.mergedInto IS NULL))")
    else:
        ends = f"{_in_user('s')} AND {_in_user('t')} AND s.mergedInto IS NULL AND t.mergedInto IS NULL"
    return scoped(
        "UNWIND $relationships AS row "
        "MATCH (s:Entity {id: row.sourceId}), (t:Entity {id: row.targetId}) "
        f"WHERE {ends} MERGE (s)-[r:{relation}]->(t) "
        "ON CREATE SET r.id = row.id, r.firstSeenAt = $now, r.method = row.method, r.space = s.space, r.createdByAgent = row.createdByAgent "
        "SET r += row.props, r.lastSeenAt = $now", exact=workspace_merge
    )


RELATIONSHIPS_WRITE = _relationship_write(fallback=False)
RELATED_TO_WRITE = _relationship_write(fallback=True)
MERGED_RELATIONSHIPS_WRITE = _relationship_write(fallback=False, workspace_merge=True)
MERGED_RELATED_TO_WRITE = _relationship_write(fallback=True, workspace_merge=True)

RELATIONSHIP_GET = scoped(
    "MATCH (s:Entity {id: $sourceId})-[r]->(t:Entity {id: $targetId}) "
    f"WHERE {_in_user('s')} AND s.mergedInto IS NULL AND t.mergedInto IS NULL AND type(r) = $type "
    "AND (r.predicate = $predicate OR ($predicate IS NULL AND r.predicate IS NULL)) "
    "RETURN r.id AS id, s.id AS sourceId, t.id AS targetId, type(r) AS type, r.predicate AS predicate, "
    "properties(r) AS properties"
)

# An entity's own relationships to other entities, both directions.
ENTITY_RELATIONSHIPS = scoped(
    "MATCH (s:Entity {id: $entityId})-[r]-(o:Entity) "
    f"WHERE {_in_user('s')} AND type(r) IN $relationTypes "
    "RETURN type(r) AS type, r.predicate AS predicate, startNode(r).id = s.id AS outgoing, o.id AS otherId, "
    "properties(r) AS properties"
)

# Paths are bounded: callers clamp $depth to MAX_RELATION_DEPTH. Every node on
# the path is a live entity in the scope, and every edge an entity relation;
# with $relationType or $predicate set, every edge is of that relation.
MAX_RELATION_DEPTH = 3
RELATED_ENTITIES = scoped(
    f"MATCH p = (e:Entity {{id: $entityId}})-[rels*1..{MAX_RELATION_DEPTH}]-(o:Entity) "
    f"WHERE {_in_user('e')} AND length(p) <= $depth AND o.id <> e.id "
    f"AND all(n IN nodes(p) WHERE n:Entity AND n.mergedInto IS NULL AND {_in_user('n')}) "
    "AND all(r IN rels WHERE type(r) IN $relationTypes AND "
    "(($relationType IS NULL AND $predicate IS NULL) OR type(r) = $relationType OR r.predicate = $predicate)) "
    f"WITH DISTINCT o RETURN {_entity_row('o')} ORDER BY name, id"
)

# The source becomes a tombstone pointing at the target, as NAMS records a
# merge; its names become the target's aliases. Its relationships are copied
# onto the target first, through RELATIONSHIPS_WRITE and RELATED_TO_WRITE.
ENTITY_MERGE = scoped(
    "MATCH (s:Entity {id: $sourceId}), (t:Entity {id: $targetId}) "
    f"WHERE {_in_user('s')} AND {_in_user('t')} AND s.mergedInto IS NULL AND t.mergedInto IS NULL "
    "WITH s, t, coalesce($canonicalName, t.canonicalName) AS canonical, "
    "reduce(acc = [], a IN coalesce(t.aliases, []) + [s.name] + coalesce(s.aliases, []) | "
    "CASE WHEN a = t.name OR a IN acc THEN acc ELSE acc + a END) AS aliases "
    + identity.update("t", "Entity", changed=identity.differs("t.canonicalName", "canonical") + " OR "
                      + identity.differs("t.aliases", "aliases"))
    + "SET s.mergedInto = t.id, s.mergedAt = $now, t.updatedAt = $now, "
    "t.canonicalName = canonical, t.aliases = aliases"
)

# Run after ENTITY_MERGE: entities merged into the source earlier now point at
# the target, so every tombstone points at a live entity.
ENTITY_MERGE_REPOINT = scoped(
    f"MATCH (s:Entity {{id: $sourceId}}) WHERE {_in_user('s')} AND s.mergedInto = $targetId "
    f"MATCH (x:Entity) WHERE x.mergedInto = s.id AND {_in_user('x')} "
    "SET x.mergedInto = s.mergedInto"
)

# The caller-id writes (`*_CREATE`, sent only when the caller gives the record's id) set the
# record's values only when its MERGE creates it, so a second writer of the same id changes
# nothing; the uniqueness constraint on the id makes the MERGE atomic, and the writer's read back
# finds the first writer's values (`namespaces._ids.write_once`). Each is built from the same text
# as the statement sent without a caller id, which is unchanged.


def _statement_write(label: str, *, create_only: bool) -> str:
    """Facts and preferences share the Statement label, so one vector index and one fulltext
    index cover both. The MERGE is on the constrained label; an id that belongs to another user,
    or to the other kind of statement, matches no row (without `create_only`) or keeps its values
    (with it)."""
    merge = f"UNWIND $statements AS row MERGE (s:Statement {{id: row.id}}) ON CREATE SET s:{label}, s.userId = $userId"
    merge += ", s.space = coalesce(row.props.space, 'user:' + $userId, 'org:')"
    if create_only:
        return merge + ", s.identifier = row.identifier, s.rev = row.rev, s.revAt = row.props.saidAt, s += coalesce(row.stamp, {}), s += row.props"
    return _stage(merge + f" WITH s, row WHERE <<derived_statement>>s:{label} AND {_in_user('s')} "
                  + identity.update("s", label, row=True, at="row.props.saidAt") + "SET s += row.props",
                  bound=True, write=True)


FACTS_WRITE = _statement_write("Fact", create_only=False)
FACT_CREATE = _statement_write("Fact", create_only=True)
PREFERENCES_WRITE = _statement_write("Preference", create_only=False)
PREFERENCE_CREATE = _statement_write("Preference", create_only=True)

STATEMENTS_BY_ID = scoped(f"MATCH (s:Statement) WHERE s.id IN $ids AND {_in_user('s')} RETURN {_STATEMENT_ROW}")

# The `*_HELD` reads: sent before a write that names its own id (a caller's statement, trace,
# step or tool call id), to tell a free id, a replay of the scope's own record, a clash with it
# and an id another scope holds apart. Not scoped, as DECISION_EXISTING: each returns the
# record's `owner`, which the caller compares with the scope's user before it reads anything
# else of the row.
STATEMENT_HELD = (
    "MATCH (s:Statement {id: $id}) RETURN s.userId AS owner, s.space AS space, s.boundUserId AS boundUserId, "
    f"{_STATEMENT_ROW}"
)
STATEMENT_WRITTEN = (
    "MATCH (s:Statement {id: $id}) WHERE s.space = $space AND (s.boundUserId IS NULL OR s.boundUserId = $boundUserId) "
    f"RETURN {_STATEMENT_ROW}"
)

# --- Reasoning memory ----------------------------------------------------------------

def _setting(values: str, *, create_only: bool) -> tuple[str, str]:
    """Where a write sets `values`: in its ON CREATE SET and nowhere after (`create_only`, a
    caller's id: see FACT_CREATE), or after its MERGE every time. Returns the text that ends the
    ON CREATE SET and the text after the guard."""
    return (f", {values}", "") if create_only else ("", f"SET {values} ")


def _trace_write(*, create_only: bool) -> str:
    """Create-only, the conversation is touched (`updatedAt`, `sessionId`) only with the trace's
    creation, so a second writer of the trace's id changes nothing at all."""
    if create_only:
        on_create, after, merge = f", rt += $trace, {_CONVERSATION_TOUCH}", "", _CONVERSATION_FOUND
    else:
        (on_create, after), merge = _setting("rt += $trace", create_only=False), _CONVERSATION_MERGE
    return scoped(
        merge + "MERGE (rt:ReasoningTrace {id: $traceId}) "
        f"ON CREATE SET rt.conversationId = c.id, rt.userId = c.userId, rt.space = c.space, rt.agentId = c.agentId{on_create} "
        f"WITH c, rt WHERE rt.conversationId = c.id {after}MERGE (c)-[:HAS_TRACE]->(rt)"
    )


TRACE_WRITE = _trace_write(create_only=False)
TRACE_CREATE = _trace_write(create_only=True)


# Agent-aware creation also guards the write itself against an agent taking the conversation
# after the preflight. An agentless writer joins the conversation's recorded run.
def _with_agent(statement: str) -> str:
    new = _rewrite(statement, "ON CREATE SET c.userId", "ON CREATE SET c.agentId = $agentId, c.userId")
    guard = f"WITH c WHERE {_in_user('c')}"
    return scoped(_rewrite(new, guard, guard + " AND ($agentId = '' OR c.agentId = $agentId)"))


MESSAGES_WRITE_AGENT = _with_agent(MESSAGES_WRITE)
TRACE_WRITE_AGENT = _with_agent(TRACE_WRITE)
TRACE_CREATE_AGENT = _with_agent(TRACE_CREATE)
CONVERSATION_ENSURE_AGENT = CONVERSATION_ENSURE + ", c.agentId = $agentId"
SESSION_CONVERSATION_ENSURE_AGENT = SESSION_CONVERSATION_ENSURE + ", c.agentId = $agentId"
CONVERSATION_AGENT = "MATCH (c:Conversation {id: $conversationId}) RETURN c.agentId AS agentId"
TRACE_AGENT = scoped(
    f"MATCH (rt:ReasoningTrace {{id: $traceId}}) WHERE {_in_user('rt')} "
    "MATCH (c:Conversation {id: rt.conversationId}) RETURN c.agentId AS agentId"
)
STEP_AGENT = scoped(
    f"MATCH (s:AgentStep {{id: $stepId}})<-[:HAS_STEP]-(rt:ReasoningTrace) WHERE {_in_user('rt')} "
    "MATCH (c:Conversation {id: rt.conversationId}) RETURN c.agentId AS agentId"
)

TRACE_GET = scoped(
    f"MATCH (rt:ReasoningTrace {{id: $traceId}}) WHERE {_in_user('rt')} "
    f"OPTIONAL MATCH (c:Conversation {{id: rt.conversationId}}) RETURN {_TRACE_ROW}"
)

# As STATEMENT_HELD.
TRACE_HELD = (
    "MATCH (rt:ReasoningTrace {id: $traceId}) OPTIONAL MATCH (c:Conversation {id: rt.conversationId}) "
    f"RETURN rt.userId AS owner, {_TRACE_ROW}"
)

# Step numbers are one more than the trace's highest, fixed on first write.
def _step_write(*, create_only: bool) -> str:
    on_create, after = _setting("s += $step, rt.updatedAt = $now", create_only=create_only)
    return scoped(
        f"MATCH (rt:ReasoningTrace {{id: $traceId}}) WHERE {_in_user('rt')} "
        "MATCH (c:Conversation {id: rt.conversationId}) "
        "OPTIONAL MATCH (rt)-[:HAS_STEP]->(prev:AgentStep) "
        "WITH rt, c, coalesce(max(prev.stepNumber), 0) + 1 AS n "
        "MERGE (s:AgentStep {id: $stepId}) "
        f"ON CREATE SET s.stepNumber = n, s.traceId = rt.id, s.conversationId = rt.conversationId, s.space = rt.space, s.agentId = rt.agentId{on_create} "
        f"WITH rt, c, s WHERE s.traceId = rt.id {after}"
        "MERGE (rt)-[h:HAS_STEP]->(s) ON CREATE SET h.order = s.stepNumber "
        "MERGE (c)-[:HAS_STEP]->(s)"
    )


STEP_WRITE = _step_write(create_only=False)
STEP_CREATE = _step_write(create_only=True)

STEP_GET = scoped(
    f"MATCH (rt:ReasoningTrace)-[:HAS_STEP]->(s:AgentStep {{id: $stepId}}) WHERE {_in_user('rt')} RETURN {_STEP_ROW}"
)

# As STATEMENT_HELD; a step's owner is its trace's.
STEP_HELD = f"MATCH (rt:ReasoningTrace)-[:HAS_STEP]->(s:AgentStep {{id: $stepId}}) RETURN rt.userId AS owner, {_STEP_ROW}"

# Tool usage is counted from the scope's ToolCall nodes, not kept as counters
# on the shared Tool node: counters would be workspace-wide and would count a
# re-sent write twice.
def _tool_call_write(*, create_only: bool) -> str:
    on_create, after = _setting("tc += $toolCall", create_only=create_only)
    if create_only:
        # Only the writer whose MERGE creates the tool call updates the shared Tool node's
        # `lastUsedAt`: a writer that lost the race for the id (its MERGE matched an existing
        # call, or its guard filtered the row) changes nothing on the Tool. The read of the id
        # before the MERGE tells the two apart, which the MERGE cannot.
        fresh = "OPTIONAL MATCH (tc0:ToolCall {id: $toolCallId}) WITH s, tc0 IS NULL AS fresh "
        last_used = "SET t.lastUsedAt = CASE WHEN fresh THEN $now ELSE t.lastUsedAt END "
    else:
        fresh, last_used = "", "SET t.lastUsedAt = $now "  # without a caller's id the call is new
    return scoped(
        f"MATCH (rt:ReasoningTrace)-[:HAS_STEP]->(s:AgentStep {{id: $stepId}}) WHERE {_in_user('rt')} "
        + fresh +
        "MERGE (tc:ToolCall {id: $toolCallId}) "
        f"ON CREATE SET tc.stepId = s.id, tc.conversationId = s.conversationId, tc.space = s.space, tc.agentId = s.agentId{on_create} "
        f"WITH s, tc{', fresh' if fresh else ''} WHERE tc.stepId = s.id {after}"
        "MERGE (s)-[:USED_TOOL]->(tc) "
        "MERGE (t:Tool {toolName: tc.toolName}) ON CREATE SET t.name = tc.toolName, t.createdAt = $now "
        + last_used +
        "MERGE (tc)-[:INSTANCE_OF]->(t)"
    )


TOOL_CALL_WRITE = _tool_call_write(create_only=False)
TOOL_CALL_CREATE = _tool_call_write(create_only=True)

TOOL_CALL_GET = scoped(
    "MATCH (rt:ReasoningTrace)-[:HAS_STEP]->(:AgentStep)-[:USED_TOOL]->(tc:ToolCall {id: $toolCallId}) "
    f"WHERE {_in_user('rt')} RETURN {_TOOL_CALL_ROW}"
)

# As STATEMENT_HELD; a tool call's owner is its trace's.
TOOL_CALL_HELD = (
    "MATCH (rt:ReasoningTrace)-[:HAS_STEP]->(:AgentStep)-[:USED_TOOL]->(tc:ToolCall {id: $toolCallId}) "
    f"RETURN rt.userId AS owner, {_TOOL_CALL_ROW}"
)

TRACE_COMPLETE = scoped(
    f"MATCH (rt:ReasoningTrace {{id: $traceId}}) WHERE {_in_user('rt')} "
    "SET rt.outcome = $outcome, rt.success = $success, rt.completedAt = $now, rt.updatedAt = $now"
)

# The replayable completion (`complete_trace` with `completed_at`). The first statement's no-op
# SET takes the trace's write lock and writes nothing, so the second re-reads the trace under it:
# of two writers completing one trace at the same moment on Neo4j, the second re-reads the
# first's values and writes nothing, and its read back raises IdConflictError. Both statements
# run in one transaction, so the lock is held to the end.
TRACE_COMPLETE_LOCK = scoped(
    f"MATCH (rt:ReasoningTrace {{id: $traceId}}) WHERE {_in_user('rt')} SET rt.updatedAt = rt.updatedAt"
)
TRACE_COMPLETE_REPLAY = scoped(
    f"MATCH (rt:ReasoningTrace {{id: $traceId}}) WHERE {_in_user('rt')} "
    "WITH rt WHERE rt.completedAt IS NULL OR (rt.completedAt = $now AND rt.outcome = $outcome AND "
    "(rt.success = $success OR (rt.success IS NULL AND $success IS NULL))) "
    "SET rt.outcome = $outcome, rt.success = $success, rt.completedAt = $now, rt.updatedAt = $now"
)

TRACE_STEPS = scoped(
    f"MATCH (rt:ReasoningTrace {{id: $traceId}})-[:HAS_STEP]->(s:AgentStep) WHERE {_in_user('rt')} "
    "OPTIONAL MATCH (s)-[:USED_TOOL]->(tc:ToolCall) "
    "WITH s, tc ORDER BY tc.createdAt, tc.id "
    "WITH s, collect(CASE WHEN tc IS NULL THEN null ELSE {id: tc.id, stepId: tc.stepId, toolName: tc.toolName, "
    "input: tc.input, output: tc.output, status: tc.status, durationMs: tc.durationMs, error: tc.error, "
    "createdAt: tc.createdAt, payloadFormat: tc.payloadFormat} END) AS calls "
    f"RETURN {_STEP_ROW}, [x IN calls WHERE x IS NOT NULL] AS toolCalls ORDER BY stepNumber, createdAt"
)

TRACES_LIST = scoped(
    f"MATCH (rt:ReasoningTrace) WHERE {_in_user('rt')} AND {_in_conversation('rt')} "
    f"OPTIONAL MATCH (c:Conversation {{id: rt.conversationId}}) "
    f"RETURN {_TRACE_ROW} ORDER BY startedAt DESC, id LIMIT $limit"
)

TOOL_STATS = scoped(
    "MATCH (rt:ReasoningTrace)-[:HAS_STEP]->(:AgentStep)-[:USED_TOOL]->(tc:ToolCall) "
    f"WHERE {_in_user('rt')} AND {_in_conversation('rt')} AND ($toolName IS NULL OR tc.toolName = $toolName) "
    "WITH DISTINCT tc "
    "WITH tc.toolName AS name, count(tc) AS totalCalls, "
    "sum(CASE WHEN tc.status = 'success' THEN 1 ELSE 0 END) AS successfulCalls, "
    "sum(CASE WHEN tc.status IN ['failure', 'error', 'timeout'] THEN 1 ELSE 0 END) AS failedCalls, "
    "avg(tc.durationMs) AS avgDurationMs "
    "RETURN name, totalCalls, successfulCalls, failedCalls, avgDurationMs ORDER BY totalCalls DESC, name"
)

# --- Search -----------------------------------------------------------------------
#
# Vector legs filter on the scope inside the index. Any further filter (the
# statement label, a category, merged entities, successful traces) can only run
# after the index, so those legs over-fetch $fetch rows and cut to $k. Fulltext
# legs always filter afterwards ($text must come from checks.sanitise_fulltext).
#
# The read path's fulltext statements (`*_FULLTEXT_PAGED`, ADR 0228) return one row: `pageSize`,
# how many rows the index returned for $fetch, and `rows`, the first $k of those that pass the
# scope's filter, best first, each a map with the leg's fields and its `score`. A full page
# (`pageSize = $fetch`) with fewer than $k kept rows is how a leg looks when other rows may have
# crowded the scope's out; the row is there also when none was kept. The write path's fulltext
# reads (`ENTITY_FULLTEXT_SEARCH` from `learn`, `CONTEXT_STATEMENT_FULLTEXT_SEARCH` from
# `reconcile`, `RESOLVE_FULLTEXT_CANDIDATES`) keep the one-row-per-hit shape.



def _fulltext_paged(v: str, label: str, index: str, where: str, fields: Fields, order: str,
                    join: str = "") -> str:
    """One read-path fulltext statement: the index's page for $text and $fetch, and the first
    $k rows of it that pass `where` by `order`, with their `fields` and score. The kept rows
    are filtered, ordered and cut exactly as a one-row-per-hit statement cuts them (`WHERE`,
    then `ORDER BY ... LIMIT $k` over the index's rows in its own order), so
    rows of equal score come out in the same order on each engine. `join` adds a read a row's
    fields need, after the cut."""
    return _paged(v, label, f"FULLTEXT INDEX {index} FOR $text", where, fields, order, join)


def _paged(v: str, label: str, source: str, where: str, fields: Fields, order: str, join: str = "") -> str:
    """A statement in the paged shape: the page `source` (an index and what it is searched for)
    gives for $fetch, and the first $k rows of it that pass `where` by `order`."""
    return (
        f"CYPHER 25 MATCH ({v}:{label}) "
        f"SEARCH {v} IN ({source} LIMIT $fetch) SCORE AS score "
        f"WITH collect({{{v}: {v}, score: score}}) AS page "
        f"CALL (page) {{ UNWIND page AS hit WITH hit.{v} AS {v}, hit.score AS score WHERE {where} "
        f"WITH {v}, score ORDER BY {order} LIMIT $k "
        f"{join}"
        f"RETURN collect({_as_map((*fields, ('score', 'score')))}) AS rows }} "
        "RETURN size(page) AS pageSize, rows"
    )


_MESSAGE_FIELDS = f"{_MESSAGE_ROW}, score"

# ADR 0271: rows that tie on score. Every search orders its rows by score and then, among rows of
# equal score, the older first: by when a message was written (then its place in its conversation and
# its id), when a statement was said (then its kind, its text
# and its id), when an entity was made (then its id), when a trace started
# (then its id). Where the vector index itself cut to $k, it picked which tied rows came back, and the
# engines picked differently; so every vector leg asks the index for $fetch rows ($k times
# `search.fulltext_overfetch`) and cuts to $k after this order. A tie wider than $fetch is still the
# index's choice.
_STATEMENT_KIND_ORDER = ("CASE WHEN 'Decision' IN {labels} THEN 0 WHEN 'Fact' IN {labels} THEN 1 "
                         "WHEN 'Preference' IN {labels} THEN 2 WHEN 'Rule' IN {labels} THEN 3 ELSE 4 END")
_TIME_ORDER = {"m": "m.createdAt, m.index, m.id", "s": f"s.saidAt, {_STATEMENT_KIND_ORDER}, s.text, s.id",
               "e": "e.createdAt, e.id", "rt": "rt.startedAt, rt.id"}


def _by_score(v: str, projected: Fields = ()) -> str:
    """Order by score, then older first. Use the labels alias only when already projected.
    Paged searches order before projection and the decision rows omit labels entirely."""
    labels = "labels" if ("labels", "labels(s)") in projected else "labels(s)"
    return "score DESC, " + _TIME_ORDER[v].format(labels=labels)


_MESSAGE_VECTOR_SEARCH = (
    "CYPHER 25 MATCH (m:Message) "
    "SEARCH m IN (VECTOR INDEX idx_message_embedding FOR $embedding WHERE {where} LIMIT $fetch) SCORE AS score "
    f"RETURN {_MESSAGE_FIELDS} ORDER BY {_by_score('m')} LIMIT $k"
)

MESSAGE_VECTOR_SEARCH_USER = _MESSAGE_VECTOR_SEARCH.format(where="m.userId = $userId")
MESSAGE_VECTOR_SEARCH_SHARED = _MESSAGE_VECTOR_SEARCH.format(where="m.userId IS NULL")
MESSAGE_VECTOR_SEARCH_USER_CONVERSATION = _MESSAGE_VECTOR_SEARCH.format(
    where="m.userId = $userId AND m.conversationId = $conversationId"
)
MESSAGE_VECTOR_SEARCH_SHARED_CONVERSATION = _MESSAGE_VECTOR_SEARCH.format(
    where="m.userId IS NULL AND m.conversationId = $conversationId"
)

# $fetch is k times the over-fetch.
MESSAGE_FULLTEXT_PAGED = scoped(_fulltext_paged(
    "m", "Message", "idx_message_fulltext", f"{_in_user('m')} AND {_in_conversation('m')}", _MESSAGE_ROW_FIELDS,
    _by_score("m"),
))

_STATEMENT_FILTER = "$label IN labels(s) AND ($category IS NULL OR s.category = $category)"


def _statement_vector_search(where: str, fields: Fields) -> str:
    """The statement vector leg for the scope's `where` inside the index, returning `fields`."""
    return (
        "CYPHER 25 MATCH (s:Statement) "
        f"SEARCH s IN (VECTOR INDEX idx_statement_embedding FOR $embedding WHERE {where} LIMIT $fetch) SCORE AS score "
        f"WHERE {_STATEMENT_FILTER} RETURN {_returns(fields)}, score ORDER BY {_by_score('s', fields)} LIMIT $k"
    )


STATEMENT_VECTOR_SEARCH_USER = _statement_vector_search("s.userId = $userId", _STATEMENT_FIELDS)
STATEMENT_VECTOR_SEARCH_SHARED = _statement_vector_search("s.userId IS NULL", _STATEMENT_FIELDS)
STATEMENT_FULLTEXT_PAGED = scoped(_fulltext_paged(
    "s", "Statement", "idx_statement_fulltext", f"{_in_user('s')} AND {_STATEMENT_FILTER}", _STATEMENT_FIELDS,
    _by_score("s"),
))

# `reasoning.get_precedents` (ADR 0256): the statement legs over decisions, each hit with every field
# a Decision holds, its edges among them (`links`, the rows Decision.from_row joins and
# `recall._precedent_items` renders), so no read follows the search. The same filters, order and cut
# as the statement legs.
_DECISION_FIELDS = (
    *_props("s", "id", "text", "chosen", "alternatives", "saidAt", "reason", "outcome", "status", "conversationId",
            "userId", "traceId", "origin", "identifier", "rev"),
    ("links", "COLLECT { MATCH (s)-[r]->(x) WHERE type(r) IN ['GROUNDED_IN', 'EXTRACTED_FROM', 'GOVERNED_BY', "
              "'HAS_PRECEDENT'] RETURN {type: type(r), targetId: x.id, method: r.method, score: r.score, "
              "targetText: x.text, createdAt: x.createdAt} }"),
)
DECISION_VECTOR_SEARCH_USER = _statement_vector_search("s.userId = $userId", _DECISION_FIELDS)
DECISION_VECTOR_SEARCH_SHARED = _statement_vector_search("s.userId IS NULL", _DECISION_FIELDS)
DECISION_FULLTEXT_PAGED = scoped(_fulltext_paged(
    "s", "Statement", "idx_statement_fulltext", f"{_in_user('s')} AND {_STATEMENT_FILTER}", _DECISION_FIELDS,
    _by_score("s"),
))

_ENTITY_VECTOR_SEARCH = (
    "CYPHER 25 MATCH (e:Entity) "
    "SEARCH e IN (VECTOR INDEX idx_entity_embedding FOR $embedding WHERE {where} LIMIT $fetch) SCORE AS score "
    f"WHERE e.mergedInto IS NULL RETURN {_ENTITY_ROW}, score ORDER BY {_by_score('e')} LIMIT $k"
)
ENTITY_VECTOR_SEARCH_USER = _ENTITY_VECTOR_SEARCH.format(where="e.userId = $userId")
ENTITY_VECTOR_SEARCH_SHARED = _ENTITY_VECTOR_SEARCH.format(where="e.userId IS NULL")
# The write path's form (`learn`'s decision entities), one row per hit.
ENTITY_FULLTEXT_SEARCH = scoped(
    "CYPHER 25 MATCH (e:Entity) "
    "SEARCH e IN (FULLTEXT INDEX idx_entity_fulltext FOR $text LIMIT $fetch) SCORE AS score "
    f"WHERE {_in_user('e')} AND e.mergedInto IS NULL RETURN {_ENTITY_ROW}, score ORDER BY {_by_score('e')} LIMIT $k"
)
ENTITY_FULLTEXT_PAGED = scoped(_fulltext_paged(
    "e", "Entity", "idx_entity_fulltext", f"{_in_user('e')} AND e.mergedInto IS NULL", _entity_fields("e"),
    _by_score("e"),
))

# Trace tasks have vector and fulltext legs (schema version 2, draft 2).
_TRACE_VECTOR_SEARCH = (
    "CYPHER 25 MATCH (rt:ReasoningTrace) "
    "SEARCH rt IN (VECTOR INDEX idx_reasoningtrace_task_embedding FOR $embedding WHERE {where} LIMIT $fetch) "
    "SCORE AS score WHERE ($successOnly = false OR rt.success = true) "
    "OPTIONAL MATCH (c:Conversation {{id: rt.conversationId}}) "
    f"RETURN {_TRACE_ROW}, score ORDER BY {_by_score('rt')} LIMIT $k"
)
TRACE_VECTOR_SEARCH_USER = _TRACE_VECTOR_SEARCH.format(where="rt.userId = $userId")
TRACE_VECTOR_SEARCH_SHARED = _TRACE_VECTOR_SEARCH.format(where="rt.userId IS NULL")
TRACE_FULLTEXT_PAGED = scoped(_fulltext_paged(
    "rt", "ReasoningTrace", "idx_reasoningtrace_task_fulltext",
    f"{_in_user('rt')} AND ($successOnly = false OR rt.success = true)", _TRACE_FIELDS, _by_score("rt"),
    join="OPTIONAL MATCH (c:Conversation {id: rt.conversationId}) ",
))


def for_scope(scope: Scope, *, user: str, shared: str, user_conversation: str, shared_conversation: str) -> str:
    """Pick the variant of a scoped vector search that matches the scope's shape."""
    if scope.conversation_id is None:
        return shared if scope.shared else user
    return shared_conversation if scope.shared else user_conversation


def for_user(scope: Scope, *, user: str, shared: str) -> str:
    """Pick the variant of a user-level vector search (statements, entities, traces)."""
    return shared if scope.shared else user


# --- Snapshot and restore (plain Cypher; used for Neo4j, portable) -------------------
#
# Nodes are exported label by label in keyset pages, each node under the first
# label of SNAPSHOT_LABELS it has (its primary label), together with its
# outgoing relationships. A node is identified by `id`, or `toolName` for Tool.

SNAPSHOT_KEYS = {"Tool": "toolName"}  # every other label is keyed on `id`
SNAPSHOT_LABELS = tuple(label for label in v2.LIBRARY_LABELS if label not in (v1.META_LABEL, v2.GUARD_ABORT_LABEL))

SNAPSHOT_COUNT_NODES = "MATCH (n) WHERE NOT n:PipelineMeta RETURN count(n) AS n"
SNAPSHOT_COUNT_RELATIONSHIPS = "MATCH ()-[r]->() RETURN count(r) AS n"


def snapshot_key(label: str) -> str:
    return SNAPSHOT_KEYS.get(label, "id")


def primary_label(labels: list[str]) -> str:
    """The first of SNAPSHOT_LABELS the node has."""
    for label in SNAPSHOT_LABELS:
        if label in labels:
            return label
    raise ValueError(f"a node with labels {sorted(labels)} has none of the labels a snapshot can hold")


def _checked_label(label: str) -> str:
    if label not in SNAPSHOT_LABELS:
        raise ValueError(f"{label!r} is not a label a snapshot can hold")
    return label


def snapshot_unknown_labels() -> str:
    """Nodes with any label a snapshot cannot hold, including an extra label on a known node."""
    known = ", ".join(f"'{label}'" for label in (*SNAPSHOT_LABELS, v1.META_LABEL))
    return f"MATCH (n) WHERE any(l IN labels(n) WHERE NOT l IN [{known}]) RETURN DISTINCT labels(n) AS labels LIMIT 5"


def snapshot_nodes_read(label: str) -> str:
    """A page of nodes whose primary label is `label`, after key `$after`, at most `$limit`."""
    key = snapshot_key(_checked_label(label))
    earlier = SNAPSHOT_LABELS[: SNAPSHOT_LABELS.index(label)]
    exclude = "".join(f" AND NOT n:{other}" for other in earlier)
    return (
        f"MATCH (n:{label}) WHERE ($after IS NULL OR n.{key} > $after){exclude} "
        f"WITH n ORDER BY n.{key} LIMIT $limit "
        f"RETURN labels(n) AS labels, n.{key} AS key, properties(n) AS props ORDER BY key"
    )


def snapshot_relationships_read(label: str) -> str:
    """The outgoing relationships of the `label` nodes with keys `$keys`."""
    key = snapshot_key(_checked_label(label))
    target_key = "coalesce(" + ", ".join(dict.fromkeys(["b.id", *(f"b.{k}" for k in SNAPSHOT_KEYS.values())])) + ")"
    return (
        f"MATCH (a:{label}) WHERE a.{key} IN $keys MATCH (a)-[r]->(b) "
        f"RETURN a.{key} AS source, type(r) AS type, properties(r) AS props, "
        f"labels(b) AS targetLabels, {target_key} AS target"
    )


def snapshot_nodes_write(label: str, extra_labels: tuple[str, ...]) -> str:
    """Rows `{key, props}`: merge on the primary label's key, then add the other labels."""
    key = snapshot_key(_checked_label(label))
    more = "".join(f":{_checked_label(extra)}" for extra in extra_labels)
    add = f", n{more}" if more else ""
    return f"UNWIND $rows AS row MERGE (n:{label} {{{key}: row.key}}) SET n += row.props{add}"


def snapshot_relationships_write(source_label: str, target_label: str) -> str:
    """Rows `{source, target, type, props}`. CREATE, not MERGE: a restore runs only into a
    store with no data, and two relationships of one type between the same pair both survive."""
    source_key = snapshot_key(_checked_label(source_label))
    target_key = snapshot_key(_checked_label(target_label))
    return (
        f"UNWIND $rows AS row MATCH (a:{source_label} {{{source_key}: row.source}}), "
        f"(b:{target_label} {{{target_key}: row.target}}) "
        "CREATE (a)-[r:$(row.type)]->(b) SET r += row.props"
    )


# --- Neo4j Graph Data Science, through the store's connection ------------------------
#
# Neo4j only, so these are grouped under a class and are not part of the portable
# subset that tests/test_query_conformance.py runs on both engines. The plugin is
# called with `CALL gds.*` through the store, never through the graphdatascience
# client (DESIGN.md section 5.2).


class Gds:
    VERSION = "RETURN gds.version() AS version"

    # One user's Statement, Entity and Message nodes and the relationships among them,
    # undirected. An isolated node projects with a null target and a null relationship type.
    # As in the spreading projection, omit the graph analyses' own outputs.
    # A suggested relation is never a fact.
    PROJECT_TOPOLOGY = (
        "CYPHER 25 "
        "CALL () { MATCH (s:Statement|Entity|Message {userId: $userId}) RETURN s } "
        "OPTIONAL MATCH (s)-[r]->(t) WHERE t:Statement|Entity|Message AND t.userId = $userId "
        "AND NOT type(r) IN ['STRUCT_SIMILAR', 'SUGGESTED_RELATION'] "
        "RETURN gds.graph.project($name, s, t, "
        "{sourceNodeLabels: labels(s), targetNodeLabels: labels(t), relationshipType: type(r)}, "
        "{undirectedRelationshipTypes: ['*']}) AS g"
    )

    DROP = "CALL gds.graph.drop($name, false) YIELD graphName RETURN graphName"

    @staticmethod
    def project_nodes(label: str, properties: tuple[str, ...]) -> str:
        """One user's `label` nodes, no relationships, with node properties. A node-only
        projection needs the explicit NULL target and NULL target keys."""
        for name in (label, *properties):
            if not name.isidentifier():
                raise ValueError(f"{name!r} is not a valid label or property name")
        loaded = f"s {{{', '.join('.' + p for p in properties)}}}" if properties else "NULL"
        return (
            f"MATCH (s:{label} {{userId: $userId}}) "
            "RETURN gds.graph.project($name, s, null, "
            f"{{sourceNodeLabels: ['{label}'], targetNodeLabels: NULL, "
            f"sourceNodeProperties: {loaded}, targetNodeProperties: NULL}}) AS g"
        )


# --- Write path: the stage runner ----------------------------------------------------
#
# A stage's progress through a conversation is a cursor: a PipelineMeta node with id "stage:<stage>:<conversationId>" and
# workspaceId '' (schema/v1.py, STAGE_CURSOR_PROPERTIES). Messages are ordered by
# (index, id), compared written out, never as a tuple; a message with no index
# is in no window. Stages run over the whole store, or over one flush's selected scope.

_CURSOR = "p.workspaceId = '' AND p.id STARTS WITH 'stage:'"

# Every conversation with indexed messages: its highest index and their number.
FLUSH_CONVERSATIONS = _stage(
    "MATCH (m:Message) WHERE <<message_owner>>m.index IS NOT NULL "
    "WITH m.conversationId AS conversationId, max(m.index) AS lastIndex, count(m) AS messages "
    "MATCH (c:Conversation {id: conversationId}) <<run_filter>>"
    "RETURN c.id AS id, c.userId AS userId, c.workspaceId AS workspaceId, c.createdAt AS createdAt, "
    "lastIndex, messages ORDER BY id"
)
# The conversations of one flush scope, including one with no indexed message so a conversation
# scope can be validated. The unscoped discovery above stays unchanged for an unscoped flush.
FLUSH_SCOPED_CONVERSATIONS = _stage(
    f"MATCH (c:Conversation) WHERE <<run_owner>>{_in_user('c')} AND {_in_conversation('c', 'id')} "
    "OPTIONAL MATCH (c)-[:HAS_MESSAGE]->(m:Message) WHERE <<message_in_run>>m.index IS NOT NULL "
    "RETURN c.id AS id, c.userId AS userId, c.workspaceId AS workspaceId, c.createdAt AS createdAt, "
    "max(m.index) AS lastIndex, count(m) AS messages ORDER BY id", bound=True
)
# A conversation id held by more than one Conversation node (concurrent first writes from
# separate writers on Neo4j, which has no uniqueness on Conversation.id) gives FLUSH_CONVERSATIONS
# a row per node; the runner keeps the first row of each id (`write.discovery.conversation_rows`).

# Whether any Conversation node has this id. Read by the runner for a stage cursor whose
# conversation FLUSH_CONVERSATIONS did not return: a cursor with no conversation is what a
# window wrote after a forget() from another Memory or process had deleted the conversation,
# and the runner forgets that conversation again (`write.runner.forget_gone`).
CONVERSATION_EXISTS = "MATCH (c:Conversation) WHERE c.id = $conversationId RETURN count(c) AS n"

# One conversation, for a single-stage call (`write.runner.run_stage`).
STAGE_CONVERSATION = _stage(
    f"MATCH (c:Conversation {{id: $conversationId}}) WHERE <<run_owner>>{_in_user('c')} "
    "RETURN c.id AS id, c.userId AS userId, c.workspaceId AS workspaceId, c.createdAt AS createdAt", bound=True
)

UNINDEXED_MESSAGES = _stage("MATCH (m:Message) WHERE <<message_owner>>m.index IS NULL RETURN count(m) AS n")
UNINDEXED_MESSAGES_IN_SCOPE = _stage(
    f"MATCH (m:Message) WHERE <<message_owner>>m.index IS NULL AND {_in_user('m')} AND {_in_conversation('m')} "
    "RETURN count(m) AS n", bound=True
)

_CURSOR_COLUMNS = (
    "p.id AS id, p.conversationId AS conversationId, p.userId AS userId, "
    "p.conversationCreatedAt AS conversationCreatedAt, p.throughIndex AS throughIndex, p.throughId AS throughId, "
    "p.throughCount AS throughCount, p.failures AS failures, p.lastError AS lastError, p.skipped AS skipped, "
    "p.prompt AS prompt"
)
_STAGE_CURSORS = f"MATCH (p:PipelineMeta) WHERE {_CURSOR} AND p.stage = $stage "
_STAGE_CURSORS_SCOPE = f"AND {_in_user('p')} AND {_in_conversation('p')} "
_CURSOR_ORDER = " ORDER BY conversationId"
STAGE_CURSORS = _STAGE_CURSORS + "RETURN " + _CURSOR_COLUMNS + _CURSOR_ORDER
# Include cursors left by a conversation deleted during a racing flush.
STAGE_CURSORS_IN_SCOPE = scoped(_STAGE_CURSORS + _STAGE_CURSORS_SCOPE + "RETURN " + _CURSOR_COLUMNS + _CURSOR_ORDER)
_SUMMARY_CURSOR_COLUMNS = _CURSOR_COLUMNS + ", p.unitState AS unitState"
SUMMARY_CURSORS = _STAGE_CURSORS + "RETURN " + _SUMMARY_CURSOR_COLUMNS + _CURSOR_ORDER
SUMMARY_CURSORS_IN_SCOPE = scoped(_STAGE_CURSORS + _STAGE_CURSORS_SCOPE + "RETURN " + _SUMMARY_CURSOR_COLUMNS + _CURSOR_ORDER)

_AFTER_CURSOR = "($afterIndex IS NULL OR m.index > $afterIndex OR (m.index = $afterIndex AND m.id > $afterId))"

# One page of a conversation's messages after a cursor ($afterIndex null: from the start).
PENDING_MESSAGES = _stage(
    f"MATCH (m:Message) WHERE <<message_owner>>m.conversationId = $conversationId AND m.index IS NOT NULL AND {_AFTER_CURSOR} "
    f"RETURN {_MESSAGE_ROW} ORDER BY `index`, id LIMIT $limit"
)
_THROUGH_CURSOR = "(m.index < $throughIndex OR (m.index = $throughIndex AND m.id <= $throughId))"
PENDING_MESSAGES_THROUGH = _stage(
    f"MATCH (m:Message) WHERE <<message_owner>>m.conversationId = $conversationId AND m.index IS NOT NULL "
    f"AND {_AFTER_CURSOR} AND {_THROUGH_CURSOR} RETURN {_MESSAGE_ROW} ORDER BY `index`, id LIMIT $limit"
)

# The last $limit messages before a position: a window's lead context.
MESSAGES_BEFORE = _stage(
    "MATCH (m:Message) WHERE <<message_owner>>m.conversationId = $conversationId AND m.index IS NOT NULL "
    "AND (m.index < $beforeIndex OR (m.index = $beforeIndex AND m.id < $beforeId)) "
    f"WITH m ORDER BY m.index DESC, m.id DESC LIMIT $limit RETURN {_MESSAGE_ROW} ORDER BY `index`, id"
)

# Messages at or before a cursor. More than the cursor's throughCount means one
# arrived behind it (two concurrent writers can give overlapping indexes).
MESSAGES_THROUGH_COUNT = _stage(
    "MATCH (m:Message) WHERE <<message_owner>>m.conversationId = $conversationId AND m.index IS NOT NULL "
    "AND (m.index < $throughIndex OR (m.index = $throughIndex AND m.id <= $throughId)) RETURN count(m) AS n"
)

# Write a property in terms of itself to acquire the node lock *before* reading the
# lease predicate. Two writers can find the same existing MERGE target concurrently.
# The first claim may precede any progress. Keep identity for reset and erasure.
_LEASE_ROW = (
    # An erase job can start after discovery and before this claim. Check again
    # in the claim statement so the worker does not start stale delayed work.
    "WITH p OPTIONAL MATCH (job:PipelineMeta {id: $jobId, workspaceId: ''}) "
    "RETURN job.nextStatement AS erasing, job.erasedAt AS erasedAt, "
    "coalesce(job.eraseGeneration,0) AS generation, "
    "p.leaseHolder AS leaseHolder, p.leaseUntil AS leaseUntil, p.userId AS userId, "
    "p.conversationCreatedAt AS conversationCreatedAt, p.throughIndex AS throughIndex, p.throughId AS throughId, "
    "p.throughCount AS throughCount, p.failures AS failures, p.lastError AS lastError, p.skipped AS skipped, "
    "p.runConfig AS runConfig, p.runSize AS runSize, p.runHash AS runHash"
)
FLUSH_CLAIM = (
    "MERGE (p:PipelineMeta {id: $recordId, workspaceId: ''}) ON CREATE SET p += $identity "
    "SET p.id = p.id WITH p "
    "WHERE p.leaseUntil IS NULL OR p.leaseUntil <= $now OR p.leaseHolder = $leaseHolder "
    "SET p.leaseHolder = $leaseHolder, p.leaseUntil = $leaseUntil " + _LEASE_ROW
)
# A GraphStore wrapper with only the public protocol has no write-with-result.
FLUSH_CLAIM_READ = (
    "MATCH (p:PipelineMeta {id: $recordId, workspaceId: ''}) WHERE p.leaseHolder = $leaseHolder " + _LEASE_ROW
)
FLUSH_UNIT_CLAIM = FLUSH_CLAIM + ", p.unitState AS unitState"
FLUSH_UNIT_CLAIM_READ = FLUSH_CLAIM_READ + ", p.unitState AS unitState"


def _erasure_unchanged(prior: str) -> str:
    # An offset read back through Bolt may now carry a zone name. Compare
    # the instant at full precision, including the no-erasure case.
    return (
        f"((j.erasedAt.epochSeconds = {prior}.epochSeconds AND "
        f"j.erasedAt.nanosecond = {prior}.nanosecond) OR (j.erasedAt IS NULL AND {prior} IS NULL))"
    )


# Lock the same job key as whole-user forget, then the claimed cursor. A
# failed predicate must abort *all* subsequent statements in write_batch.
# The existing PipelineMeta unique key provides the same transaction abort
# as replay's head check. A lock with no erasure history is transient.
_FLUSH_GUARD_LOCKS = (
    "MERGE (j:PipelineMeta {id: $jobId, workspaceId: ''}) SET j.id = j.id WITH j "
    "OPTIONAL MATCH (p:PipelineMeta {id: $recordId, workspaceId: ''}) "
    "FOREACH (_ IN CASE WHEN p IS NULL THEN [] ELSE [1] END | SET p.id = p.id) "
    "WITH j, p "
)
_FLUSH_ERASURE_UNCHANGED = _erasure_unchanged("$priorErasure")
_FLUSH_GUARD_CLEANUP = (
    "FOREACH (_ IN CASE WHEN j.erasedAt IS NULL AND j.nextStatement IS NULL THEN [1] ELSE [] END | DELETE j)"
)
_GENERATION_GUARD = (
    "MERGE (j:PipelineMeta {id:$jobId, workspaceId:''}) SET j.id=j.id WITH j "
    "WITH j, CASE WHEN j.nextStatement IS NULL AND coalesce(j.eraseGeneration,0)=$jobGeneration"
)
_GENERATION_OUTCOME = " THEN 'committed' ELSE 'erased' END AS outcome " + _FLUSH_GUARD_CLEANUP + " RETURN outcome"
FORGET_WRITE_GUARD = _GENERATION_GUARD + f" AND {_FLUSH_ERASURE_UNCHANGED}" + _GENERATION_OUTCOME
FLUSH_GUARD_RESULT = _FLUSH_GUARD_LOCKS + (
    "WITH j, CASE "
    f"WHEN j.nextStatement IS NOT NULL OR coalesce(j.eraseGeneration,0)<>$jobGeneration "
    f"OR NOT coalesce({_FLUSH_ERASURE_UNCHANGED},false) THEN 'erased' "
    "WHEN p.leaseHolder = $leaseHolder THEN 'committed' ELSE 'superseded' END AS outcome "
    + _FLUSH_GUARD_CLEANUP + " RETURN outcome"
)
FLUSH_GUARD = abort_on_refusal(FLUSH_GUARD_RESULT, WRITE_GUARD_REASONS)
_RELEASE_CLAIM = (
    "REMOVE p.leaseHolder, p.leaseUntil WITH p "
    "WHERE p.updatedAt IS NULL AND p.lockedAt IS NULL AND p.throughIndex IS NULL AND p.runConfig IS NULL "
    "DELETE p"
)
FLUSH_RELEASE = (
    "UNWIND $ids AS id MATCH (p:PipelineMeta {id: id, workspaceId: ''}) "
    "SET p.id = p.id WITH p WHERE p.leaseHolder = $leaseHolder " + _RELEASE_CLAIM
)
FLUSH_USER_LEASES = scoped(" UNION ALL ".join(
    f"MATCH (p:PipelineMeta) WHERE p.workspaceId = '' AND p.id STARTS WITH '{prefix}' AND {_in_user('p')} "
    "AND p.leaseHolder IS NOT NULL AND p.leaseUntil IS NOT NULL "
    "RETURN p.leaseHolder AS leaseHolder, p.leaseUntil AS leaseUntil"
    for prefix in (v1.STAGE_CURSOR_ID_PREFIX, v1.ANALYSIS_ID_PREFIX)
))

# Every cursor property is set from $cursor; a null value removes the property.
CURSOR_WRITE = "MERGE (p:PipelineMeta {id: $cursorId, workspaceId: ''}) SET p += $cursor"

CURSORS_IN_SCOPE = scoped(
    f"MATCH (p:PipelineMeta) WHERE {_CURSOR} AND p.stage = $stage AND {_in_user('p')} AND {_in_conversation('p')} "
    "RETURN count(p) AS n"
)
CURSORS_RESET = scoped(
    f"MATCH (p:PipelineMeta) WHERE {_CURSOR} AND p.stage = $stage AND {_in_user('p')} AND {_in_conversation('p')} "
    "DETACH DELETE p"
)

# Sent by every forget(), after DELETE_SCOPE_CONVERSATIONS (ADR 0100).
_DELETE_SCOPE_CURSORS = ForgetStep(
    f"MATCH (p:PipelineMeta) WHERE {_CURSOR} AND p.stage IS NOT NULL AND {_in_user('p')} AND {_in_conversation('p')}",
    "p", "DETACH DELETE p", scoped_match=True,
)
DELETE_SCOPE_CURSORS = _DELETE_SCOPE_CURSORS.statement

# Retain durable progress, erasures, local access boundaries and delivery state.
_SNAPSHOT_SYNC_RECORDS = " OR ".join(record.predicate("p") for record in SYNC_RECORDS)
SNAPSHOT_CURSORS_READ = (
    f"MATCH (p:PipelineMeta) WHERE (({_CURSOR}) OR (p.id STARTS WITH '{_ERASURE_PREFIX}' AND p.erasedAt IS NOT NULL) "
    f"OR (p.workspaceId = '' AND ({_SNAPSHOT_SYNC_RECORDS}))) "
    "AND ($after IS NULL OR p.id > $after OR (p.id = $after AND coalesce(p.workspaceId,'') > $afterWorkspace)) "
    "RETURN p.id AS id, properties(p) AS props ORDER BY id, p.workspaceId LIMIT $limit"
)
SNAPSHOT_CURSORS_WRITE = "UNWIND $rows AS row MERGE (p:PipelineMeta {id: row.id, workspaceId: ''}) SET p += row.props"

# Evidence that a stage's model, or its embedder, works (ADR 0235): per stage, `evidence:<stage>`
# for its model and `evidence:<stage>:embedder` for its embedder, holding when it last answered a
# fresh call and under which model (`embedding.model` for the embedder, which may be unset: unset
# equals unset). Written at most once per record per flush; an older answer for the same model never
# replaces a newer one. Read only when a window fails with no evidence in its own flush: the record,
# and whether it answered after the window's previous failure (the time its cursor was last written
# with an error).
EVIDENCE_WRITE = (
    "MERGE (p:PipelineMeta {id: $id, workspaceId: ''}) "
    "SET p.answeredAt = CASE WHEN p.answeredAt IS NULL OR p.answeredAt < $at "
    "OR NOT coalesce(p.model = $model, p.model IS NULL AND $model IS NULL) THEN $at ELSE p.answeredAt END, "
    "p.model = $model, p.updatedAt = $at"
)
EVIDENCE_READ = (
    "OPTIONAL MATCH (e:PipelineMeta {id: $id, workspaceId: ''}) "
    "OPTIONAL MATCH (c:PipelineMeta {id: $cursorId, workspaceId: ''}) "
    "RETURN e.answeredAt IS NOT NULL AS found, e.model AS model, "
    "coalesce(c.lastError IS NOT NULL AND e.answeredAt > c.updatedAt, false) AS newer"
)

# --- Write path: what the stages derive -----------------------------------------------
#
# A statement with an EXTRACTED_FROM edge to a message was derived from it by a
# stage; one without was stored explicitly (add_fact, add_preference).

# Decisions are statements like facts and preferences, of the same shape as FACTS_WRITE.
DECISIONS_WRITE = _statement_write("Decision", create_only=False)

# The statements derived from these messages.
# Not sent by the stages: distillation and extraction always send the *_EXCEPT_PROPERTIES
# variants below. Kept for the conformance test and the recorded fixtures that hold it.
STATEMENTS_OF_MESSAGES = (
    "MATCH (m:Message) WHERE m.id IN $messageIds MATCH (s:Statement)-[:EXTRACTED_FROM]->(m) "
    "RETURN s.id AS id, m.id AS messageId, s.text AS text, s.subject AS subject, s.object AS object "
    "ORDER BY id, messageId"
)

# A window's earlier output that its new output does not keep: the statements
# derived from its target messages whose ids are not in $keep. It takes every
# statement with an EXTRACTED_FROM edge to them for distill's own, which holds while
# STATEMENT_SOURCES_WRITE, sent by write/distill.py alone, is the only writer of
# that edge from a Statement (tests/test_write_distill.py checks it). A second
# writer must mark its statements, and this query and STATEMENTS_OF_MESSAGES must
# then leave them out.
# Property facts are such a writer (write/extract.py): they carry
# kind 'property' (ADR 0088), and while extract.properties is on the stages send the
# *_EXCEPT_PROPERTIES variants below instead of these two.
DISTILLED_STATEMENTS_PRUNE = (
    "MATCH (m:Message) WHERE m.id IN $messageIds MATCH (s:Statement)-[:EXTRACTED_FROM]->(m) "
    "WHERE NOT s.id IN $keep " + delete_with_revisions("s")
)

# $links rows: {statementId, messageId}.
STATEMENT_SOURCES_WRITE = (
    "UNWIND $links AS row MATCH (s:Statement {id: row.statementId}), (m:Message {id: row.messageId}) "
    "MERGE (s)-[:EXTRACTED_FROM]->(m)"
)

# The entities these messages mention, for ABOUT links (write.linking).
MENTIONED_ENTITIES = scoped(
    "MATCH (m:Message) WHERE m.id IN $messageIds MATCH (m)-[:MENTIONS]->(e:Entity) "
    f"WHERE {_in_user('e')} "
    "RETURN m.id AS messageId, e.id AS entityId, e.name AS name, e.normName AS normName, e.aliases AS aliases, "
    "e.type AS type ORDER BY messageId, entityId"
)

# ADR 0154: MENTIONED_ENTITIES' shape over EXTRACTED_FROM, for `run_stage`'s
# resolution while `extract.key_scope = "conversation"`.
EXTRACTED_ENTITIES = scoped(
    "MATCH (m:Message) WHERE m.id IN $messageIds MATCH (e:Entity)-[:EXTRACTED_FROM]->(m) "
    f"WHERE {_in_user('e')} "
    "RETURN m.id AS messageId, e.id AS entityId, e.name AS name, e.normName AS normName, e.aliases AS aliases, "
    "e.type AS type ORDER BY messageId, entityId"
)

# $links rows: {statementId, entityId}.
ABOUT_WRITE = (
    "UNWIND $links AS row MATCH (s:Statement {id: row.statementId}), (e:Entity {id: row.entityId}) "
    "MERGE (s)-[:ABOUT]->(e)"
)

# --- Write path: entity and relation extraction -----------------------------------------
#
# Provenance edges (MENTIONS, EXTRACTED_FROM, ABOUT) go to the entity node
# the extracted name keys, even one merged away since (a tombstone); relations go between
# live entities only. `(Message)-[:MENTIONS]->(Entity)` says the message names the entity;
# `(Entity)-[:EXTRACTED_FROM]->(Message)` that the entity was derived from it.

# The entities these keys name, tombstones included, as one window's write phase needs them.
ENTITIES_BY_KEYS = scoped(
    f"UNWIND $keys AS key MATCH (e:Entity {{key: key}}) WHERE {_in_user('e')} "
    "RETURN e.key AS key, e.id AS id, e.name AS name, e.normName AS normName, e.type AS type, "
    "e.description AS description, e.aliases AS aliases, e.embedding IS NOT NULL AS embedded, "
    "e.mergedInto AS mergedInto ORDER BY key"
)

# Unlike ENTITIES_WRITE, the first description is kept (one window's summary must not churn
# the description and its embedding), and the keyed node itself is written even when it is
# a tombstone, so its own surface forms stay on it and a merge can be undone. A null
# `row.embedding` keeps the stored one.
ENTITIES_EXTRACT_WRITE = _stage(
    "UNWIND $entities AS row "
    "MERGE (e:Entity {key: row.key}) "
    "ON CREATE SET e.id = row.id, e.name = row.name, e.canonicalName = row.name, e.normName = row.normName, "
    "e.type = row.type, e.userId = $userId, e.space = coalesce('user:' + $userId, 'org:'), e.createdByAgent = row.createdByAgent, e.workspaceId = $workspaceId, e.createdAt = $now, "
    f"e.{v1.ENTITY_ORIGIN_PROPERTY} = '{v1.ENTITY_ORIGIN_EXTRACT}' "  # ADR 0084: created by the extract stage
    f"WITH e, row WHERE <<derived_entity>>{_in_user('e')} "
    f"{identity.entity('e', extract=True)}"
    "SET e.updatedAt = $now, e.description = coalesce(e.description, row.description), "
    "e.embedding = CASE WHEN row.embedding IS NULL THEN e.embedding ELSE row.embedding END, "
    "e.aliases = CASE WHEN row.name = e.name OR row.name IN coalesce(e.aliases, []) THEN e.aliases "
    "ELSE coalesce(e.aliases, []) + row.name END", bound=True, write=True
)

# $mentions and $sources rows: {messageId, key}.
MENTIONS_WRITE = scoped(
    "UNWIND $mentions AS row MATCH (m:Message {id: row.messageId}) "
    f"MATCH (e:Entity {{key: row.key}}) WHERE {_in_user('e')} MERGE (m)-[:MENTIONS]->(e)"
)
ENTITY_SOURCES_WRITE = scoped(
    "UNWIND $sources AS row MATCH (m:Message {id: row.messageId}) "
    f"MATCH (e:Entity {{key: row.key}}) WHERE {_in_user('e')} MERGE (e)-[:EXTRACTED_FROM]->(m)"
)

# $relationships rows: {sourceId, targetId, type, predicate, id, method, seenAt, sourceMessages}.
# Seen times are the messages' own; `sourceMessages` is a union over every observation
# (NAMS's property). `method` is set on create only, so an explicit edge stays explicit.
_EXTRACTED_RELATION_ENDS = (
    "UNWIND $relationships AS row "
    "MATCH (s:Entity {id: row.sourceId}), (t:Entity {id: row.targetId}) "
    f"WHERE {_in_user('s')} AND {_in_user('t')} AND s.mergedInto IS NULL AND t.mergedInto IS NULL "
)
_EXTRACTED_RELATION_SET = (
    "ON CREATE SET r.id = row.id, r.firstSeenAt = row.seenAt, r.method = row.method, r.space = s.space "
    "SET r.lastSeenAt = CASE WHEN r.lastSeenAt IS NULL OR row.seenAt > r.lastSeenAt THEN row.seenAt "
    "ELSE r.lastSeenAt END, "
    "r.sourceMessages = reduce(acc = coalesce(r.sourceMessages, []), x IN row.sourceMessages | "
    "CASE WHEN x IN acc THEN acc ELSE acc + x END)"
)
EXTRACTED_RELATIONSHIPS_WRITE = scoped(
    _EXTRACTED_RELATION_ENDS + "MERGE (s)-[r:$(row.type)]->(t) " + _EXTRACTED_RELATION_SET
)
EXTRACTED_RELATED_TO_WRITE = scoped(
    _EXTRACTED_RELATION_ENDS + f"MERGE (s)-[r:{v1.NAMS_FALLBACK_RELATION} {{predicate: row.predicate}}]->(t) "
    + _EXTRACTED_RELATION_SET
)


def _mention_counts(tombstones: str) -> str:
    """`mentionCount`: the distinct messages that mention the entity or one of its tombstones.
    Recomputed, not incremented, so writing a window twice does not count it twice. Two
    steps with no OR, so the tombstone lookup seeks idx_entity_user_id."""
    return (
        f"UNWIND $entityIds AS id MATCH (e:Entity {{id: id}}) WHERE <<derived_entity>>{_in_user('e')} "
        "OPTIONAL MATCH (m1:Message)-[:MENTIONS]->(e) "
        "WITH e, collect(DISTINCT m1.id) AS own "
        f"OPTIONAL MATCH (x:Entity) WHERE {tombstones} AND x.mergedInto = e.id "
        "OPTIONAL MATCH (m2:Message)-[:MENTIONS]->(x) "
        "WITH e, own, collect(DISTINCT m2.id) AS viaTombstones "
        "SET e.mentionCount = size(reduce(acc = own, i IN viaTombstones | CASE WHEN i IN acc THEN acc ELSE acc + i END))"
    )


MENTION_COUNTS_WRITE_USER = _stage(_mention_counts("x.userId = $userId"), bound=True, write=True)
MENTION_COUNTS_WRITE_SHARED = _stage(_mention_counts("x.userId IS NULL"), bound=True, write=True)

# --- Write path: entity resolution ------------------------------------------------------
#
# Type-strict: candidates have the entity's type,
# compared lower-cased (`add_entity` stores the type as the caller wrote it). Alias nodes are found
# by norm (idx_alias_norm is global) and scoped by the entity they reach: an alias the hosted
# service writes carries no userId, so filtering by the alias's own would miss it.

_RESOLVE_FIELDS = (
    "x.normName AS normName, x.mentionCount AS mentionCount, x.nameEmbedding IS NOT NULL AS hasNameEmbedding"
)

# A unit's work list: the live entities that messages of the range (after resolve's cursor,
# up to extract's) mention, in the order they are first mentioned.
RESOLVE_WORK = _stage(
    "MATCH (m:Message)-[:MENTIONS]->(x:Entity) "
    f"WHERE <<message_owner>>m.conversationId = $conversationId AND m.index IS NOT NULL AND {_AFTER_CURSOR} "
    "AND (m.index < $throughIndex OR (m.index = $throughIndex AND m.id <= $throughId)) AND x.mergedInto IS NULL "
    "WITH x, min(m.index) AS first "
    f"RETURN {_returns(_entity_content('x'))}, {_RESOLVE_FIELDS}, first ORDER BY first, id"
)

# ADR 0154, read only while `extract.key_scope = "conversation"`: RESOLVE_WORK over
# `EXTRACTED_FROM`, so an entity no target names (EXTRACTED_FROM alone) is examined too. Every
# MENTIONS edge has an EXTRACTED_FROM twin.
RESOLVE_WORK_EXTRACTED = (
    "MATCH (x:Entity)-[:EXTRACTED_FROM]->(m:Message) "
    f"WHERE m.conversationId = $conversationId AND m.index IS NOT NULL AND {_AFTER_CURSOR} "
    "AND (m.index < $throughIndex OR (m.index = $throughIndex AND m.id <= $throughId)) AND x.mergedInto IS NULL "
    "WITH x, min(m.index) AS first "
    f"RETURN {_returns(_entity_content('x'))}, {_RESOLVE_FIELDS}, first ORDER BY first, id"
)

# One entity as it is now, its name embedding included.
RESOLVE_ENTITY = scoped(
    f"MATCH (x:Entity {{id: $entityId}}) WHERE {_in_user('x')} "
    f"RETURN {_returns(_entity_content('x'))}, {_RESOLVE_FIELDS}, x.nameEmbedding AS nameEmbedding, "
    "x.embedding IS NOT NULL AS embedded"
)

RESOLVE_ENTITIES_BY_IDS = scoped(
    f"MATCH (x:Entity) WHERE x.id IN $entityIds AND {_in_user('x')} RETURN {_returns(_entity_content('x'))}, {_RESOLVE_FIELDS} ORDER BY id"
)

# Each entity's origin marker (ADR 0084), for the survivor of a merge (ADR 0082).
RESOLVE_ORIGINS = scoped(
    f"MATCH (x:Entity) WHERE x.id IN $entityIds AND {_in_user('x')} "
    f"RETURN x.id AS id, x.{v1.ENTITY_ORIGIN_PROPERTY} AS origin ORDER BY id"
)

# The entities merged into this one.
RESOLVE_TOMBSTONES = scoped(
    f"MATCH (x:Entity) WHERE x.mergedInto = $entityId AND {_in_user('x')} RETURN {_returns(_entity_content('x'))} ORDER BY id"
)

_CANDIDATE = "toLower(x.type) = $entityType AND x.mergedInto IS NULL AND x.id <> $entityId"

# An Alias whose norm is the entity's normName.
RESOLVE_ALIAS_CANDIDATES = scoped(
    "MATCH (a:Alias {norm: $norm})-[:ALIAS_OF]->(x:Entity) "
    f"WHERE {_in_user('x')} AND {_CANDIDATE} "
    f"RETURN DISTINCT {_returns(_entity_content('x'))}, {_RESOLVE_FIELDS} ORDER BY id"
)

# An entity whose normName is the entity's own or one of its aliases, normalised.
RESOLVE_NORM_CANDIDATES = scoped(
    f"MATCH (x:Entity) WHERE x.normName IN $norms AND {_in_user('x')} AND {_CANDIDATE} "
    f"RETURN {_returns(_entity_content('x'))}, {_RESOLVE_FIELDS} ORDER BY id"
)

# The entity fulltext index, filtered after it as ENTITY_FULLTEXT_SEARCH is.
RESOLVE_FULLTEXT_CANDIDATES = scoped(
    "CYPHER 25 MATCH (x:Entity) "
    "SEARCH x IN (FULLTEXT INDEX idx_entity_fulltext FOR $text LIMIT $fetch) SCORE AS score "
    f"WHERE {_in_user('x')} AND {_CANDIDATE} "
    f"RETURN {_returns(_entity_content('x'))}, {_RESOLVE_FIELDS}, score ORDER BY score DESC, id LIMIT $k"
)

# The name-embedding index filters on userId (schema version 1); the rest runs after it.
_ENTITY_NAME_VECTOR_SEARCH = (
    "CYPHER 25 MATCH (x:Entity) "
    "SEARCH x IN (VECTOR INDEX idx_entity_name_embedding FOR $embedding WHERE {where} LIMIT $fetch) SCORE AS score "
    "WHERE " + _CANDIDATE + " "
    "RETURN " + _returns(_entity_content("x")) + ", " + _RESOLVE_FIELDS + ", score ORDER BY score DESC, id LIMIT $k"
)
ENTITY_NAME_VECTOR_SEARCH_USER = _ENTITY_NAME_VECTOR_SEARCH.format(where="x.userId = $userId")
ENTITY_NAME_VECTOR_SEARCH_SHARED = _ENTITY_NAME_VECTOR_SEARCH.format(where="x.userId IS NULL")

# $nameEmbeddings rows: {id, nameEmbedding}, the embedding of the name alone.
NAME_EMBEDDINGS_WRITE = scoped(
    f"UNWIND $nameEmbeddings AS row MATCH (x:Entity {{id: row.id}}) WHERE {_in_user('x')} "
    "SET x.nameEmbedding = row.nameEmbedding"
)

# A reviewer can see a pair only when both endpoints belong to the selected partition.
_pair_match = "MATCH (a:Entity)-[r:SAME_AS]->(b:Entity) WHERE "
_workspace_pair = "a.space = $space AND b.space = $space "
_personal_pair = (
    "a.userId = $userId AND b.userId = $userId AND a.space = 'user:' + $userId AND b.space = a.space "
)
_live_pair = "a.mergedInto IS NULL AND b.mergedInto IS NULL"
_pair_fields = (
    "RETURN a.id AS aid, a.name AS aname, a.type AS atype, b.id AS bid, b.name AS bname, b.type AS btype, "
    "properties(r) AS pair "
)
_eligible = f"AND r.status = 'pending' AND {_live_pair} AND coalesce(r.confidence, 0.0) >= $minSimilarity "
_pending = _eligible + _pair_fields + "ORDER BY r.createdAt DESC, r.itemId LIMIT $limit"
REVIEW_WORKSPACE_PAIRS = scoped(_pair_match + _workspace_pair + _pending, exact=True)
REVIEW_USER_PAIRS = scoped(_pair_match + _personal_pair + _pending, exact=True)
REVIEW_BULK = scoped(
    _pair_match + _workspace_pair + _eligible +
    "WITH a, b, r, coalesce(r.confidence, 0.0) AS confidence "
    "WHERE $afterConfidence IS NULL OR confidence < $afterConfidence OR "
    "(confidence = $afterConfidence AND r.itemId > $afterId) "
    "RETURN a.id AS aid, b.id AS bid, r.itemId AS itemId, confidence, r.method AS method "
    "ORDER BY confidence DESC, itemId LIMIT $limit", exact=True
)
_review_pairs = (
    "UNWIND $reviewPairs AS row MATCH (a:Entity {id:row.aid})-[r:SAME_AS]->(b:Entity {id:row.bid}) "
    "WHERE " + _workspace_pair + "AND r.itemId = row.itemId "
)
# Lock both endpoints and the directed link before checking the pending state. A
# changed pair refuses the whole transaction, including any planned merge edits.
REVIEW_PENDING_GUARD = scoped(
    _review_pairs + "SET a.mergedInto=a.mergedInto, b.mergedInto=b.mergedInto, r.status=r.status "
    "WITH a, b, r WHERE " + _workspace_pair + _eligible +
    "WITH CASE WHEN count(r) = size($reviewPairs) THEN 'committed' ELSE 'changed' END AS outcome RETURN outcome",
    exact=True
)
REVIEW_DECISION = scoped(
    _review_pairs + "SET r += $sameAs, r.createdAt = coalesce(r.createdAt, $now)", exact=True
)
REVIEW_HISTORY = scoped(
    _pair_match + _workspace_pair + "AND r.status IN ['confirmed', 'rejected'] " + _pair_fields +
    "ORDER BY coalesce(r.reviewedAt, r.createdAt) DESC, r.itemId LIMIT $limit", exact=True
)
REVIEW_COUNTS = scoped(
    _pair_match + _workspace_pair +
    f"AND (r.status <> 'pending' OR ({_live_pair})) "
    "WITH r.status AS status, r.reviewedByKind IS NULL AND coalesce(r.reviewedBy,'') IN ['resolver','judge'] AS auto "
    "RETURN count(CASE WHEN status = 'pending' THEN 1 END) AS pending, "
    "count(CASE WHEN status = 'confirmed' AND NOT auto THEN 1 END) AS confirmed, "
    "count(CASE WHEN status = 'rejected' AND NOT auto THEN 1 END) AS rejected, "
    "count(CASE WHEN status = 'confirmed' AND auto THEN 1 END) AS auto_merged", exact=True
)
# The two engines seek a quoted UUID via the fulltext index. Bind only the relationship
# in SEARCH. Parenthesize both label checks so the scope filter recognizes the endpoints.
_pair_lookup = (
    "CYPHER 25 MATCH ()-[r:SAME_AS]->() SEARCH r IN (FULLTEXT INDEX idx_sameas_itemid_ft FOR $text LIMIT 1) "
    "SCORE AS score WITH startNode(r) AS a, endNode(r) AS b, r "
    "WHERE (a:Entity) AND (b:Entity) AND r.itemId = $id "
    f"AND (r.status <> 'pending' OR ({_live_pair})) AND "
)
REVIEW_WORKSPACE_ITEM = scoped(_pair_lookup + _workspace_pair + _pair_fields, exact=True)
REVIEW_USER_ITEM = scoped(_pair_lookup + _personal_pair + _pair_fields, exact=True)
REVIEW_PROMOTIONS = scoped(
    "MATCH (p:Proposal {status:'proposed'})-[:PROPOSES]->(n) "
    "WHERE p.createdAt IS NOT NULL AND n.space = 'agent:' + p.agentId AND n.mergedInto IS NULL "
    "RETURN properties(p) AS proposal ORDER BY p.createdAt DESC, p.id SKIP $skip LIMIT $limit", exact=True
)

# Migration inspects all partitions, including merged and rejected pairs.
REVIEW_MIGRATION = (
    "MATCH (a:Entity)-[r:SAME_AS]->(b:Entity) "
    "RETURN a.id AS aid, b.id AS bid, r.itemId AS itemId ORDER BY aid, bid SKIP $skip LIMIT $limit"
)
REVIEW_BACKFILL = scoped(
    "UNWIND $pairs AS row MATCH (a:Entity {id:row.aid})-[r:SAME_AS]->(b:Entity {id:row.bid}) "
    "WHERE r.itemId IS NULL SET r.itemId = row.itemId", exact=True
)

# Decisions already recorded between an entity and its candidates, either direction.
SAME_AS_BETWEEN = scoped(
    f"MATCH (a:Entity {{id: $entityId}})-[r:SAME_AS]-(b:Entity) WHERE b.id IN $candidateIds AND {_in_user('a')} "
    "RETURN b.id AS otherId, startNode(r).id = a.id AS outgoing, r.status AS status, r.method AS method, "
    "r.evidence AS evidence ORDER BY otherId, outgoing"
)

# A decision on a pair: the SAME_AS edge between them updated in its own direction, or,
# when there is none, created from $fromId to $toId. Run in this order in one batch.
# $sameAs holds NAMS's properties (status, confidence, method, evidence, mergedAt,
# reviewedAt, reviewedBy). A null value removes the property. Only CREATE receives
# itemId because an existing link may point in the opposite direction.
SAME_AS_UPDATE = scoped(
    f"MATCH (a:Entity {{id: $fromId}})-[r:SAME_AS]-(b:Entity {{id: $toId}}) WHERE {_in_user('a')} AND {_in_user('b')} "
    "SET r += $sameAs, r.createdAt = coalesce(r.createdAt, $now)"
)
SAME_AS_CREATE = scoped(
    f"MATCH (a:Entity {{id: $fromId}}), (b:Entity {{id: $toId}}) WHERE {_in_user('a')} AND {_in_user('b')} "
    "AND NOT EXISTS { MATCH (a)-[:SAME_AS]-(b) } "
    "MERGE (a)-[r:SAME_AS]->(b) SET r += $sameAs, r.createdAt = $now"
)

# NAMS materialises an Alias node per surface form on merge (norm and entityId). Since schema
# version 2 an alias also has its key, `id` (`keys.alias_id`, one row per norm), and the userId of
# its entity (ADR 0250). The merge is on the key, as for conversations, messages and tools: two
# writers creating one alias at once make one node, and an alias another writer stored for the
# same pair without an id is left as it is beside it, with no error.
RESOLVE_ALIASES_WRITE = scoped(
    f"MATCH (t:Entity {{id: $targetId}}) WHERE {_in_user('t')} "
    "UNWIND $rows AS row MERGE (a:Alias {id: row.id}) ON CREATE SET a.norm = row.norm, a.entityId = t.id "
    "SET a.userId = t.userId, a.space = t.space MERGE (a)-[:ALIAS_OF]->(t)"
)

# A merge gives the survivor the tombstone's description when it has none.
RESOLVE_TARGET_DESCRIPTION = scoped(
    f"MATCH (t:Entity {{id: $targetId}}) WHERE {_in_user('t')} AND t.description IS NULL "
    f"{identity.update('t', 'Entity', changed='$description IS NOT NULL AND t.rev <> $rev')}"
    "SET t.description = $description, t.embedding = coalesce($embedding, t.embedding), t.updatedAt = $now"
)

# A relation copied by a merge keeps the union of its source messages; RELATIONSHIPS_WRITE
# would replace them. Rows as for RELATIONSHIPS_WRITE, with `sourceMessages`.
MERGED_RELATION_SOURCES_WRITE = scoped(
    "UNWIND $relationships AS row "
    f"MATCH (s:Entity {{id: row.sourceId}})-[r]->(t:Entity {{id: row.targetId}}) WHERE {_in_user('s')} "
    "AND type(r) = row.type AND (r.predicate = row.predicate OR (row.predicate IS NULL AND r.predicate IS NULL)) "
    "AND row.sourceMessages IS NOT NULL "
    "SET r.sourceMessages = reduce(acc = coalesce(r.sourceMessages, []), x IN row.sourceMessages | "
    "CASE WHEN x IN acc THEN acc ELSE acc + x END)"
)

# The messages that mention these entities, latest first: the judge's excerpts.
RESOLVE_EXCERPTS = (
    "MATCH (m:Message)-[:MENTIONS]->(x:Entity) WHERE x.id IN $entityIds "
    "WITH DISTINCT m "
    f"RETURN {_MESSAGE_ROW} ORDER BY createdAt DESC, `index` DESC, id DESC LIMIT $limit"
)

# ADR 0154: RESOLVE_EXCERPTS over EXTRACTED_FROM, for a held pair's entry whose
# entity and tombstones no message MENTIONS.
RESOLVE_SOURCE_EXCERPTS = (
    "MATCH (x:Entity)-[:EXTRACTED_FROM]->(m:Message) WHERE x.id IN $entityIds "
    "WITH DISTINCT m "
    f"RETURN {_MESSAGE_ROW} ORDER BY createdAt DESC, `index` DESC, id DESC LIMIT $limit"
)

# ADR 0154, read only when a held pair is judged: for each entity, the number of
# distinct messages that MENTION it or one of its tombstones, or that it or one of its tombstones
# is EXTRACTED_FROM; the judge's evidence item records them, to re-ask a pending pair on new evidence.
ENTITY_SOURCE_COUNTS = scoped(
    f"UNWIND $entityIds AS id MATCH (e:Entity {{id: id}}) WHERE {_in_user('e')} "
    f"OPTIONAL MATCH (x:Entity) WHERE {_in_user('x')} AND x.mergedInto = e.id "
    "WITH e, collect(x.id) + [e.id] AS ids "
    "MATCH (n:Entity) WHERE n.id IN ids "
    "OPTIONAL MATCH (m1:Message)-[:MENTIONS]->(n) "
    "WITH e, n, collect(DISTINCT m1.id) AS named "
    "OPTIONAL MATCH (n)-[:EXTRACTED_FROM]->(m2:Message) "
    "WITH e, n, named, collect(DISTINCT m2.id) AS extracted "
    "WITH e, collect(named + extracted) AS lists "
    "WITH e, reduce(acc = [], ms IN lists | acc + ms) AS sourceIds "
    "RETURN e.id AS id, size(reduce(acc = [], i IN sourceIds | CASE WHEN i IN acc THEN acc ELSE acc + i END)) AS n "
    "ORDER BY id"
)

# Undoing a merge (write.resolve.unmerge), in one batch.
UNMERGE_TARGET_ALIASES = scoped(
    f"MATCH (t:Entity {{id: $targetId}}) WHERE {_in_user('t')} "
    + identity.update("t", "Entity", changed=identity.differs("t.aliases", "$aliases"))
    + "SET t.aliases = $aliases, t.updatedAt = $now"
)
DELETE_UNMERGED_ALIASES = scoped(
    f"MATCH (a:Alias)-[:ALIAS_OF]->(t:Entity {{id: $targetId}}) WHERE {_in_user('t')} AND a.norm IN $norms "
    "DETACH DELETE a"
)
# Rows as for RELATIONSHIPS_WRITE: the target's copies of the source's own relations.
DELETE_MERGED_RELATIONS = scoped(
    "UNWIND $relationships AS row "
    f"MATCH (s:Entity {{id: row.sourceId}})-[r]->(t:Entity {{id: row.targetId}}) WHERE {_in_user('s')} "
    "AND type(r) = row.type AND (r.predicate = row.predicate OR (row.predicate IS NULL AND r.predicate IS NULL)) "
    "AND r.method = 'merge' DELETE r"
)
ENTITY_UNMERGE = scoped(
    f"MATCH (s:Entity {{id: $sourceId}}) WHERE {_in_user('s')} AND s.mergedInto = $targetId "
    "SET s.mergedInto = null, s.mergedAt = null, s.updatedAt = $now"
)

# --- Context sections over what the write path stores -------------------------------------
#
# Read by `Memory.context` only when the section that needs them is switched on. Statements
# and entities are user-level: every read filters on the scope's user; message reads also on
# its conversation. A merged-away entity (a tombstone) is read through to the entity it was
# merged into (`mergedInto`, one hop: merges re-point tombstones).

# The statement row with the time fields `Fact` and `_STATEMENT_ROW` leave out.
_CONTEXT_STATEMENT_FIELDS = (*_STATEMENT_CONTENT, *_props("s", "eventDate", "effectiveDate", "denial", "messageIndex"))
_CONTEXT_STATEMENT_ROW = _returns(_CONTEXT_STATEMENT_FIELDS)

# Every statement kind, with no filter after the index; over-fetched and cut as every vector leg is
# (ADR 0271, `_by_score`).
_CONTEXT_STATEMENT_VECTOR_SEARCH = (
    "CYPHER 25 MATCH (s:Statement) "
    "SEARCH s IN (VECTOR INDEX idx_statement_embedding FOR $embedding WHERE {where} LIMIT $fetch) SCORE AS score "
    f"RETURN {_CONTEXT_STATEMENT_ROW}, score ORDER BY {_by_score('s', _CONTEXT_STATEMENT_FIELDS)} LIMIT $k"
)
CONTEXT_STATEMENT_VECTOR_SEARCH_USER = _CONTEXT_STATEMENT_VECTOR_SEARCH.format(where="s.userId = $userId")
CONTEXT_STATEMENT_VECTOR_SEARCH_SHARED = _CONTEXT_STATEMENT_VECTOR_SEARCH.format(where="s.userId IS NULL")
# The write path's form (`reconcile`'s candidates), one row per hit; `context()` sends the paged one.
CONTEXT_STATEMENT_FULLTEXT_SEARCH = scoped(
    "CYPHER 25 MATCH (s:Statement) "
    "SEARCH s IN (FULLTEXT INDEX idx_statement_fulltext FOR $text LIMIT $fetch) SCORE AS score "
    f"WHERE {_in_user('s')} RETURN {_CONTEXT_STATEMENT_ROW}, score ORDER BY {_by_score('s', _CONTEXT_STATEMENT_FIELDS)} LIMIT $k"
)
CONTEXT_STATEMENT_FULLTEXT_PAGED = scoped(_fulltext_paged(
    "s", "Statement", "idx_statement_fulltext", _in_user("s"), _CONTEXT_STATEMENT_FIELDS, _by_score("s")
))

# The always-on block: the user's standing instructions and preferences, newest first. A
# preference with no `kind` (NAMS's) is a preference; one with no `saidAt` is left out.
_STANDING_STATEMENTS = (
    "MATCH (s:Statement) WHERE {where} AND s:Preference AND coalesce(s.kind, 'preference') IN $kinds "
    f"AND s.saidAt IS NOT NULL RETURN {_CONTEXT_STATEMENT_ROW} ORDER BY saidAt DESC, id DESC LIMIT $limit"
)
STANDING_STATEMENTS_USER = _STANDING_STATEMENTS.format(where="s.userId = $userId")
STANDING_STATEMENTS_SHARED = _STANDING_STATEMENTS.format(where="s.userId IS NULL")

# The messages these statements were distilled from.
STATEMENT_SOURCE_MESSAGES = scoped(
    f"MATCH (s:Statement)-[:EXTRACTED_FROM]->(m:Message) WHERE s.id IN $ids AND {_in_user('s')} "
    "RETURN s.id AS statementId, m.id AS messageId, m.createdAt AS createdAt, m.index AS `index`"
)

# The live entities these messages name, and those these statements are about.
_LIVE_ENTITY = (
    f"OPTIONAL MATCH (t:Entity {{id: x.mergedInto}}) WHERE {_in_user('t')} "
    "WITH {source}, coalesce(t, x) AS e WHERE e.mergedInto IS NULL "
)
MESSAGE_ENTITIES = scoped(
    f"MATCH (m:Message)-[:MENTIONS]->(x:Entity) WHERE m.id IN $messageIds AND {_in_user('x')} "
    + _rewrite(_LIVE_ENTITY, "{source}", "m") + "RETURN DISTINCT m.id AS sourceId, e.id AS entityId"
)
STATEMENT_ENTITIES = scoped(
    f"MATCH (s:Statement)-[:ABOUT]->(x:Entity) WHERE s.id IN $ids AND {_in_user('x')} "
    + _rewrite(_LIVE_ENTITY, "{source}", "s") + "RETURN DISTINCT s.id AS sourceId, e.id AS entityId"
)

# The entities the Entities section shows.
CONTEXT_ENTITIES = scoped(
    f"MATCH (e:Entity) WHERE e.id IN $entityIds AND {_in_user('e')} AND e.mergedInto IS NULL "
    f"RETURN {_ENTITY_ROW}, e.normName AS normName, e.mentionCount AS mentionCount"
)

# Their relations to other live entities, both directions, over the entity relation types.
CONTEXT_ENTITY_RELATIONS = scoped(
    "MATCH (e:Entity)-[r]-(o:Entity) "
    f"WHERE e.id IN $entityIds AND {_in_user('e')} AND {_in_user('o')} AND o.mergedInto IS NULL AND o.id <> e.id "
    "AND type(r) IN $relationTypes "
    "RETURN e.id AS entityId, r.id AS id, type(r) AS type, r.predicate AS predicate, startNode(r).id = e.id AS outgoing, "
    "o.id AS otherId, o.name AS otherName, o.normName AS otherNormName, o.type AS otherType, r.lastSeenAt AS lastSeenAt"
)


def _about_entities(where: str, tail: str) -> str:
    """The `Statement`s or `Message`s linked to the entities `$entityIds` or their tombstones.
    The first MATCH seeks the user's entities (`where` is the scope's half, with no OR)."""
    return (
        f"MATCH (x:Entity) WHERE {where} AND (x.id IN $entityIds OR x.mergedInto IN $entityIds) " + tail
    )


# The statements about these entities (any kind; an extracted property is a fact about its
# entity, ADR 0081), each with the live entity it is about.
_ENTITY_STATEMENTS_TAIL = (
    f"MATCH (s:Statement)-[:ABOUT]->(x) WHERE {_in_user('s')} "
    f"RETURN DISTINCT coalesce(x.mergedInto, x.id) AS entityId, {_CONTEXT_STATEMENT_ROW}"
)
CONTEXT_ENTITY_STATEMENTS_USER = scoped(_about_entities("x.userId = $userId", _ENTITY_STATEMENTS_TAIL))
CONTEXT_ENTITY_STATEMENTS_SHARED = scoped(_about_entities("x.userId IS NULL", _ENTITY_STATEMENTS_TAIL))

# The entity-anchored leg: messages in the scope that name the anchors, and statements about
# them, ranked by how many distinct anchors they reach.
_ANCHORED_MESSAGES_TAIL = (
    f"MATCH (m:Message)-[:MENTIONS]->(x) WHERE {_in_user('m')} AND {_in_conversation('m')} "
    "WITH m, count(DISTINCT coalesce(x.mergedInto, x.id)) AS anchors "
    f"RETURN {_MESSAGE_ROW}, toFloat(anchors) AS score ORDER BY score DESC, createdAt DESC, id LIMIT $k"
)
ANCHORED_MESSAGES_USER = scoped(_about_entities("x.userId = $userId", _ANCHORED_MESSAGES_TAIL))
ANCHORED_MESSAGES_SHARED = scoped(_about_entities("x.userId IS NULL", _ANCHORED_MESSAGES_TAIL))
_ANCHORED_STATEMENTS_TAIL = (
    f"MATCH (s:Statement)-[:ABOUT]->(x) WHERE {_in_user('s')} "
    "WITH s, count(DISTINCT coalesce(x.mergedInto, x.id)) AS anchors "
    f"RETURN {_CONTEXT_STATEMENT_ROW}, toFloat(anchors) AS score ORDER BY score DESC, id LIMIT $k"
)
ANCHORED_STATEMENTS_USER = scoped(_about_entities("x.userId = $userId", _ANCHORED_STATEMENTS_TAIL))
ANCHORED_STATEMENTS_SHARED = scoped(_about_entities("x.userId IS NULL", _ANCHORED_STATEMENTS_TAIL))

# --- Write path: entity properties as facts ---------------------------------------------
#
# A property the extract stage
# found for an entity is a Statement:Fact with kind 'property' (ADR 0088), EXTRACTED_FROM
# its message and ABOUT the node its name keyed. Sent only while `extract.properties` or
# `resolve.properties` is on; with them off, the stages send the queries above.

_PROPERTY_FACT = "s.kind = 'property'"

# STATEMENTS_OF_MESSAGES and DISTILLED_STATEMENTS_PRUNE, leaving property facts out
# (the second writer of EXTRACTED_FROM from a Statement marks its statements).
STATEMENTS_OF_MESSAGES_EXCEPT_PROPERTIES = (
    "MATCH (m:Message) WHERE m.id IN $messageIds MATCH (s:Statement)-[:EXTRACTED_FROM]->(m) "
    f"WHERE NOT coalesce({_PROPERTY_FACT}, false) "
    "RETURN s.id AS id, m.id AS messageId, s.text AS text, s.subject AS subject, s.object AS object "
    "ORDER BY id, messageId"
)
DISTILLED_STATEMENTS_PRUNE_EXCEPT_PROPERTIES = _stage(
    "MATCH (m:Message) WHERE m.id IN $messageIds MATCH (s:Statement)-[:EXTRACTED_FROM]->(m) "
    f"WHERE <<derived_statement>>NOT s.id IN $keep AND NOT coalesce({_PROPERTY_FACT}, false) " + delete_with_revisions("s"), write=True
)

# The property facts derived from these messages, and a window's earlier ones it no longer keeps.
PROPERTY_FACTS_OF_MESSAGES = (
    "MATCH (m:Message) WHERE m.id IN $messageIds MATCH (s:Statement)-[:EXTRACTED_FROM]->(m) "
    f"WHERE {_PROPERTY_FACT} RETURN DISTINCT s.id AS id ORDER BY id"
)
PROPERTY_FACTS_PRUNE = _stage(
    "MATCH (m:Message) WHERE m.id IN $messageIds MATCH (s:Statement)-[:EXTRACTED_FROM]->(m) "
    f"WHERE <<derived_statement>>{_PROPERTY_FACT} AND NOT s.id IN $keep " + delete_with_revisions("s"), write=True
)


def _property_facts_of_entities(tombstones: str) -> str:
    """The property facts ABOUT each entity or one of its tombstones, latest first. Two steps
    with no OR, as the mention counts are."""
    return (
        f"UNWIND $entityIds AS id MATCH (e:Entity {{id: id}}) WHERE {_in_user('e')} "
        f"OPTIONAL MATCH (t:Entity) WHERE {tombstones} AND t.mergedInto = e.id "
        "WITH e, collect(t) AS tombstones "
        "UNWIND [e] + tombstones AS x "
        f"MATCH (s:Statement)-[:ABOUT]->(x) WHERE {_PROPERTY_FACT} "
        "RETURN e.id AS entityId, s.id AS factId, s.predicate AS predicate, s.object AS object, s.saidAt AS saidAt "
        "ORDER BY entityId, saidAt DESC, factId"
    )


PROPERTY_FACTS_OF_ENTITIES_USER = scoped(_property_facts_of_entities("t.userId = $userId"))
PROPERTY_FACTS_OF_ENTITIES_SHARED = scoped(_property_facts_of_entities("t.userId IS NULL"))


def _resolve_property_candidates(where: str) -> str:
    """Live entities of the user and type with a property fact of the same property and the
    same value, lower-cased and trimmed. $pairs rows: {predicate, value}."""
    return (
        "UNWIND $pairs AS pair "
        f"MATCH (s:Statement) WHERE {where} AND {_PROPERTY_FACT} AND s.predicate = pair.predicate "
        "AND toLower(trim(s.object)) = pair.value "
        "MATCH (s)-[:ABOUT]->(y:Entity) "
        "WITH DISTINCT coalesce(y.mergedInto, y.id) AS xid "
        f"MATCH (x:Entity {{id: xid}}) WHERE {_in_user('x')} AND {_CANDIDATE} "
        f"RETURN {_returns(_entity_content('x'))}, {_RESOLVE_FIELDS} ORDER BY id"
    )


RESOLVE_PROPERTY_CANDIDATES_USER = scoped(_resolve_property_candidates("s.userId = $userId"))
RESOLVE_PROPERTY_CANDIDATES_SHARED = scoped(_resolve_property_candidates("s.userId IS NULL"))

# More of a unit's work list: the live entities a property fact derived from a message of
# the range is ABOUT, in the order of those messages.
RESOLVE_PROPERTY_WORK = _stage(
    "MATCH (m:Message) "
    f"WHERE <<message_owner>>m.conversationId = $conversationId AND m.index IS NOT NULL AND {_AFTER_CURSOR} "
    "AND (m.index < $throughIndex OR (m.index = $throughIndex AND m.id <= $throughId)) "
    f"MATCH (s:Statement)-[:EXTRACTED_FROM]->(m) WHERE {_PROPERTY_FACT} "
    "MATCH (s)-[:ABOUT]->(y:Entity) "
    "WITH coalesce(y.mergedInto, y.id) AS xid, min(m.index) AS first "
    "MATCH (x:Entity {id: xid}) WHERE x.mergedInto IS NULL "
    f"RETURN {_returns(_entity_content('x'))}, {_RESOLVE_FIELDS}, first ORDER BY first, id"
)

# --- Write path: a unit stage with no upstream ------------------------------------------

# A conversation's last indexed message: where the range of a stage with no upstream ends.
LAST_MESSAGE = _stage(
    "MATCH (m:Message) WHERE <<message_owner>>m.conversationId = $conversationId AND m.index IS NOT NULL "
    "RETURN m.index AS `index`, m.id AS id ORDER BY `index` DESC, id DESC LIMIT 1"
)

# --- Write path: reconciliation ---------------------------------------------------------
#
# A decision is a
# SUPERSEDED_BY or CONTRADICTS link from the earlier statement to the later one, with
# `stage: 'reconcile'` and the audit properties of ADR 0091 (v1.RECONCILE_LINK_PROPERTIES).
# Sent only while `reconcile.enabled` is on (the read side: while its context or search
# value is on).

def _closed_successor(v: str) -> str:
    """True when `v` has a closed outgoing SUPERSEDED_BY: a later statement replaced it."""
    return f"EXISTS {{ MATCH ({v})-[x:SUPERSEDED_BY]->(:Statement) WHERE x.closed = true }}"

# A unit's new statements: those EXTRACTED_FROM a message of the range, in message order.
_RECONCILE_WORK = (
    "MATCH (m:Message) "
    f"WHERE <<message_owner>>m.conversationId = $conversationId AND m.index IS NOT NULL AND {_AFTER_CURSOR} "
    "AND (m.index < $throughIndex OR (m.index = $throughIndex AND m.id <= $throughId)) "
    "MATCH (s:Statement)-[:EXTRACTED_FROM]->(m) "
    f"RETURN {_CONTEXT_STATEMENT_ROW}, s.embedding AS embedding, m.id AS sourceId, "
    "m.conversationId AS sourceConversationId, m.index AS sourceIndex ORDER BY sourceIndex, sourceId, id"
)

RECONCILE_WORK = _rewrite(_RECONCILE_WORK, _STAGE_SLOT, "", at_least=1)

# The statements derived from these messages, as RECONCILE_WORK returns them (`run_stage`).
RECONCILE_WORK_OF_MESSAGES = scoped(
    "MATCH (m:Message) WHERE m.id IN $messageIds "
    f"MATCH (s:Statement)-[:EXTRACTED_FROM]->(m) WHERE {_in_user('s')} "
    f"RETURN {_CONTEXT_STATEMENT_ROW}, s.embedding AS embedding, m.id AS sourceId, "
    "m.conversationId AS sourceConversationId, m.index AS sourceIndex ORDER BY sourceIndex, sourceId, id"
)

# Statements by id with what reconciliation needs of a candidate: its source message (none for
# an explicit statement), its conversation's creation time, its origin (a decision `learn`
# wrote is not one of the user's statements, so it is never a candidate), and whether it is
# superseded.
RECONCILE_STATEMENTS = scoped(
    f"MATCH (s:Statement) WHERE s.id IN $ids AND {_in_user('s')} "
    "OPTIONAL MATCH (s)-[:EXTRACTED_FROM]->(m:Message) "
    "OPTIONAL MATCH (c:Conversation {id: m.conversationId}) "
    f"RETURN {_CONTEXT_STATEMENT_ROW}, m.id AS sourceId, m.conversationId AS sourceConversationId, "
    "m.index AS sourceIndex, c.createdAt AS conversationCreatedAt, s.origin AS origin, "
    f"{_closed_successor('s')} AS superseded ORDER BY id, sourceId"
)

# The slot lane: the user's facts (property facts left out) whose predicate, lower-cased and
# trimmed, is one of $predicates; the exact comparison is made in Python.
_RECONCILE_SLOT = (
    "MATCH (s:Statement) WHERE {where} AND s:Fact AND NOT coalesce(s.kind = 'property', false) "
    "AND toLower(trim(s.predicate)) IN $predicates "
    "RETURN s.id AS id, s.subject AS subject, s.predicate AS predicate, s.saidAt AS saidAt ORDER BY id"
)
RECONCILE_SLOT_CANDIDATES_USER = _RECONCILE_SLOT.format(where="s.userId = $userId")
RECONCILE_SLOT_CANDIDATES_SHARED = _RECONCILE_SLOT.format(where="s.userId IS NULL")

# The same-kind lane (`reconcile.kind_candidates`): the
# user's preferences and instructions, with what the lane's filters need of each (its source
# message and conversation, its origin) and the statements its closed SUPERSEDED_BY links point
# to. Sent only while the value is above 0; the choice is made in Python.
_RECONCILE_KIND = (
    "MATCH (s:Statement) WHERE {where} AND s:Preference "
    "OPTIONAL MATCH (s)-[:EXTRACTED_FROM]->(m:Message) "
    "OPTIONAL MATCH (c:Conversation {{id: m.conversationId}}) "
    "OPTIONAL MATCH (s)-[x:SUPERSEDED_BY]->(t:Statement) WHERE x.closed = true "
    "RETURN s.id AS id, labels(s) AS labels, s.kind AS kind, s.category AS category, s.saidAt AS saidAt, "
    "s.origin AS origin, m.id AS sourceId, m.conversationId AS sourceConversationId, m.index AS sourceIndex, "
    "c.createdAt AS conversationCreatedAt, collect(DISTINCT t.id) AS closedBy ORDER BY id, sourceId"
)
RECONCILE_KIND_CANDIDATES_USER = _RECONCILE_KIND.format(where="s.userId = $userId")
RECONCILE_KIND_CANDIDATES_SHARED = _RECONCILE_KIND.format(where="s.userId IS NULL")
# The same rows for $ids alone: the lane reads the user's statements once per flush and reads by
# id only a new statement that read did not see.
RECONCILE_KIND_CANDIDATES_OF_IDS_USER = _RECONCILE_KIND.format(where="s.userId = $userId AND s.id IN $ids")
RECONCILE_KIND_CANDIDATES_OF_IDS_SHARED = _RECONCILE_KIND.format(where="s.userId IS NULL AND s.id IN $ids")

# Decisions this stage recorded between pairs, either direction. $statementPairs rows: {a, b}.
RECONCILE_DECIDED_BETWEEN = scoped(
    "UNWIND $statementPairs AS pair "
    "MATCH (a:Statement {id: pair.a})-[r:SUPERSEDED_BY|CONTRADICTS]-(b:Statement {id: pair.b}) "
    f"WHERE r.stage = 'reconcile' AND {_in_user('a')} "
    "RETURN pair.a AS a, pair.b AS b, type(r) AS type, r.method AS method, r.prompt AS prompt ORDER BY a, b, type"
)

# Run in this order in one batch. $decisions rows: {earlierId, laterId, props}.
RECONCILE_PAIR_CLEAR = scoped(
    "UNWIND $decisions AS row "
    "MATCH (a:Statement {id: row.earlierId})-[r:SUPERSEDED_BY|CONTRADICTS]-(b:Statement {id: row.laterId}) "
    f"WHERE r.stage = 'reconcile' AND {_in_user('a')} DELETE r"
)
_RECONCILE_LINK_WRITE = (
    "UNWIND $decisions AS row "
    "MATCH (a:Statement {{id: row.earlierId}}), (b:Statement {{id: row.laterId}}) "
    f"WHERE {_in_user('a')} AND {_in_user('b')} "
    "MERGE (a)-[r:{type}]->(b) SET r += row.props"
)
SUPERSEDED_BY_WRITE = scoped(_RECONCILE_LINK_WRITE.format(type="SUPERSEDED_BY"))
CONTRADICTS_WRITE = scoped(_RECONCILE_LINK_WRITE.format(type="CONTRADICTS"))

# `validUntil`: the earliest saidAt among the statements a statement's closed SUPERSEDED_BY
# links point to, removed when it has none (ADR 0091).
RECONCILE_VALID_UNTIL = scoped(
    f"UNWIND $statementIds AS sid MATCH (s:Statement {{id: sid}}) WHERE {_in_user('s')} "
    "OPTIONAL MATCH (s)-[r:SUPERSEDED_BY]->(t:Statement) WHERE r.closed = true "
    "WITH s, min(t.saidAt) AS until SET s.validUntil = until"
)

# The same for every statement of one user that has a `validUntil` (after a prune or a forget
# removed what closed it), over the Statement(userId) index.
_RECONCILE_UNTIL_REPAIR = (
    "MATCH (s:Statement) WHERE {where} AND s.validUntil IS NOT NULL "
    "OPTIONAL MATCH (s)-[r:SUPERSEDED_BY]->(t:Statement) WHERE r.closed = true "
    "WITH s, min(t.saidAt) AS until SET s.validUntil = until"
)
RECONCILE_UNTIL_REPAIR_USER = _RECONCILE_UNTIL_REPAIR.format(where="s.userId = $userId")
RECONCILE_UNTIL_REPAIR_SHARED = _RECONCILE_UNTIL_REPAIR.format(where="s.userId IS NULL")

# --- Context and search over reconciliation's links ------------------------------------

# Statements by id, as the context sections show them.
CONTEXT_STATEMENTS_BY_ID = scoped(
    f"MATCH (s:Statement) WHERE s.id IN $ids AND {_in_user('s')} RETURN {_CONTEXT_STATEMENT_ROW}"
)

# For each of $ids that is superseded (a closed outgoing SUPERSEDED_BY): when it was replaced
# (the earliest saidAt of its direct closed successors), and each end of its chain of closed
# links, at most five hops, that has no closed successor of its own.
STATEMENT_SUPERSESSION = scoped(
    f"MATCH (o:Statement)-[d:SUPERSEDED_BY]->(n:Statement) WHERE o.id IN $ids AND d.closed = true AND {_in_user('o')} "
    "WITH o, min(n.saidAt) AS replacedOn "
    "MATCH (o)-[rels:SUPERSEDED_BY*1..5]->(s:Statement) "
    f"WHERE all(r IN rels WHERE r.closed = true) AND NOT {_closed_successor('s')} "
    f"RETURN DISTINCT o.id AS supersededId, replacedOn, {_CONTEXT_STATEMENT_ROW} ORDER BY supersededId, id"
)

# The CONTRADICTS links touching $ids, neither side superseded.
STATEMENT_CONTRADICTIONS = scoped(
    "MATCH (e:Statement)-[r:CONTRADICTS]->(l:Statement) "
    f"WHERE (e.id IN $ids OR l.id IN $ids) AND {_in_user('e')} AND {_in_user('l')} "
    f"AND NOT {_closed_successor('e')} AND NOT {_closed_successor('l')} "
    "RETURN DISTINCT e.id AS earlierId, l.id AS laterId ORDER BY earlierId, laterId"
)

# `search.exclude_superseded`: the fact and preference legs without superseded statements.
_CURRENT = f"AND NOT {_closed_successor('s')} "
_STATEMENT_VECTOR_SEARCH_CURRENT = (
    "CYPHER 25 MATCH (s:Statement) "
    "SEARCH s IN (VECTOR INDEX idx_statement_embedding FOR $embedding WHERE <where> LIMIT $fetch) SCORE AS score "
    f"WHERE {_STATEMENT_FILTER} {_CURRENT}RETURN {_STATEMENT_ROW}, score ORDER BY {_by_score('s', _STATEMENT_FIELDS)} LIMIT $k"
)
STATEMENT_VECTOR_SEARCH_CURRENT_USER = _rewrite(_STATEMENT_VECTOR_SEARCH_CURRENT, "<where>", "s.userId = $userId")
STATEMENT_VECTOR_SEARCH_CURRENT_SHARED = _rewrite(_STATEMENT_VECTOR_SEARCH_CURRENT, "<where>", "s.userId IS NULL")
CURRENT_STATEMENT_FULLTEXT_PAGED = scoped(_fulltext_paged(
    "s", "Statement", "idx_statement_fulltext", f"{_in_user('s')} AND {_STATEMENT_FILTER} {_CURRENT.strip()}",
    _STATEMENT_FIELDS, _by_score("s"),
))


class ReconcileGds:
    """`reconcile.candidates = "knn"`: GDS KNN over one user's statement embeddings, on
    Neo4j with Graph Data Science only, through the store's connection. Not in the portable
    subset; a class of its own beside `Gds`. Dropped with `Gds.DROP`."""

    COUNT_STATEMENT_EMBEDDINGS = (
        "MATCH (s:Statement {userId: $userId}) "
        "WHERE s.embedding IS NOT NULL AND NOT coalesce(s.kind = 'property', false) RETURN count(s) AS n"
    )
    PROJECT_STATEMENT_EMBEDDINGS = (
        "MATCH (s:Statement {userId: $userId}) "
        "WHERE s.embedding IS NOT NULL AND NOT coalesce(s.kind = 'property', false) "
        "RETURN gds.graph.project($name, s, null, {sourceNodeLabels: ['Statement'], targetNodeLabels: NULL, "
        "sourceNodeProperties: s {.embedding}, targetNodeProperties: NULL}) AS g"
    )
    KNN_STREAM = (
        "CALL gds.knn.stream($name, {nodeProperties: ['embedding'], topK: $topK, similarityCutoff: $cutoff, "
        "randomSeed: $seed, concurrency: 1, sampleRate: 1.0, deltaThreshold: 0.0}) "
        "YIELD node1, node2, similarity "
        "RETURN gds.util.asNode(node1).id AS a, gds.util.asNode(node2).id AS b, similarity ORDER BY a, b"
    )

# --- Write path: summaries --------------------------------------------------------------
#
# ADR 0093.
# Observations and conversation reflections in NAMS's shapes, hanging off their conversation;
# user-level reflections (`kind` "period" or "recurring") with a userId and no conversation,
# GROUNDED_IN what they were drawn from. Sent only while `summarize.enabled` is on (the read
# side: while `context.outline` is on).

# $observations rows: {id, props}. An id that belongs to another conversation matches no row.
_TOUCH_SUMMARY_INPUTS = "SET c.summaryInputs = coalesce(c.summaryInputs, 0) + 1 "
OBSERVATION_WRITE = _stage(
    "MATCH (c:Conversation {id: $conversationId}) "
    "UNWIND $observations AS row "
    "MERGE (o:Observation {id: row.id}) "
    "ON CREATE SET o.conversationId = c.id, o.space = c.space, o.createdAt = $now "
    "WITH c, o, row WHERE <<derived_observation>>o.conversationId = c.id "
    + _TOUCH_SUMMARY_INPUTS
    + "FOREACH (_ IN CASE WHEN o.content IS NULL OR o.content <> row.props.content THEN [1] ELSE [] END | "
    "SET o.summaryInputVersion = c.summaryInputs) "
    f"{identity.update('o', 'Observation', row=True)}"
    "SET o += row.props "
    "MERGE (c)-[:HAS_OBSERVATION]->(o)", write=True
)

OBSERVATIONS_DELETE = _stage(
    "MATCH (c:Conversation {id:$conversationId})-[:HAS_OBSERVATION]->(o:Observation) "
    "WHERE <<derived_observation>>o.id IN $observationIds "
    + _TOUCH_SUMMARY_INPUTS + "WITH o " + delete_with_revisions("o"), write=True
)
SUMMARY_INVALIDATE_LOCAL_RUNS = (
    "MATCH (c:Conversation) WHERE c.id IN $runs AND EXISTS { "
    "MATCH (c)-[:HAS_OBSERVATION|HAS_REFLECTION]->(x) WHERE x.syncState = 'derived' } "
    + _TOUCH_SUMMARY_INPUTS.rstrip()
)
_SUMMARY_CACHE_INPUTS = (
    "MATCH (c:Conversation)-[r:HAS_OBSERVATION|HAS_REFLECTION]->(x) "
    "WHERE c.syncState='local' AND x.syncState IN ['pulled','derived']"
)
SUMMARY_CACHE_HAS_INPUTS = _SUMMARY_CACHE_INPUTS + " RETURN 1 AS found LIMIT 1"
SUMMARY_INVALIDATE_CACHE = _SUMMARY_CACHE_INPUTS + " WITH c, r LIMIT $limit " + _TOUCH_SUMMARY_INPUTS + "DELETE r"
SUMMARY_TOUCH_OBSERVATION = scoped(
    "MATCH (c:Conversation)-[:HAS_OBSERVATION]->(:Observation {identifier:$identifier}) WITH DISTINCT c "
    + _TOUCH_SUMMARY_INPUTS.rstrip(), exact=True
)
SUMMARY_TOUCH_REFLECTION = scoped(
    "MATCH (c:Conversation)-[:HAS_REFLECTION]->(:Reflection {identifier:$identifier}) WITH DISTINCT c "
    + _TOUCH_SUMMARY_INPUTS.rstrip(), exact=True
)

_SUMMARY_FIELDS = (
    "x.id AS id, labels(x) AS labels, x.content AS content, x.startIndex AS startIndex, x.endIndex AS endIndex, "
    "x.startTime AS startTime, x.endTime AS endTime, x.sourceMsgIds AS sourceMsgIds, x.sourceObsIds AS sourceObsIds, "
    "x.inputKey AS inputKey, x.createdAt AS createdAt"
)

CONVERSATION_OBSERVATIONS = (
    "MATCH (c:Conversation {id: $conversationId})-[:HAS_OBSERVATION]->(x:Observation) "
    f"RETURN {_SUMMARY_FIELDS} ORDER BY startIndex, id"
)
OBSERVATIONS_FOR_BATCH = (
    "UNWIND $ids AS id MATCH (c:Conversation {id:$conversationId})-[:HAS_OBSERVATION]->(x:Observation {id:id}) "
    "RETURN x.id AS id, x.sourceMsgIds AS sourceMsgIds"
)
OBSERVATION_SWEEP_MARK = _stage(
    "MATCH (c:Conversation {id:$conversationId})-[:HAS_OBSERVATION]->(o:Observation) "
    "WHERE <<derived_observation>>o.id IN $ids SET o.summaryGeneration=$generation", write=True,
)
OBSERVATION_SWEEP_PAGE = _stage(
    "MATCH (:Conversation {id:$conversationId})-[:HAS_OBSERVATION]->(o:Observation) "
    "WHERE <<derived_observation>>o.startIndex IS NOT NULL AND NOT o.id IN $expected "
    "AND ($generation IS NULL OR coalesce(o.summaryGeneration,'') <> $generation) "
    "AND ($throughIndex IS NULL OR o.startIndex < $throughIndex OR (o.startIndex = $throughIndex AND "
    "($throughId IS NULL OR head(o.sourceMsgIds) IS NULL OR head(o.sourceMsgIds) <= $throughId))) "
    "AND ($after IS NULL OR o.id > $after) RETURN o.id AS id ORDER BY id LIMIT $limit"
)
REFLECTION_OBSERVATIONS_PAGE = (
    "MATCH (:Conversation {id:$conversationId})-[:HAS_OBSERVATION]->(o:Observation) "
    "WHERE o.content IS NOT NULL AND o.content <> '' "
    "WITH o, coalesce(o.startIndex, -1) AS position "
    "WHERE $afterIndex IS NULL OR position > $afterIndex OR (position = $afterIndex AND o.id > $afterId) "
    "OPTIONAL MATCH (r:Reflection {id:$previousReflection}) "
    "RETURN o.id AS id, position, o.content AS content, o.startTime AS startTime, o.endTime AS endTime, "
    "o.id IN coalesce(r.sourceObsIds,[]) AND coalesce(o.summaryInputVersion,0) <= coalesce(r.summaryInputVersion,0) "
    "AS covered, o.id = last(r.sourceObsIds) AND coalesce(o.summaryInputVersion,0) <= coalesce(r.summaryInputVersion,0) "
    "AS lastCovered "
    "ORDER BY position, id LIMIT $limit"
)
REFLECTION_INPUT_STATE = (
    "MATCH (:Conversation {id:$conversationId})-[:HAS_REFLECTION]->(r:Reflection) "
    "WHERE r.supersededById IS NULL RETURN r.id AS id, r.content AS content, r.inputKey AS inputKey "
    "ORDER BY r.createdAt DESC, id"
)
REFLECTION_SET_OBSERVATIONS = _stage(
    "MATCH (:Conversation {id:$conversationId})-[:HAS_OBSERVATION]->(o:Observation) "
    "WHERE o.content IS NOT NULL AND o.content <> '' "
    "WITH o ORDER BY coalesce(o.startIndex,-1), o.id "
    "WITH collect(o.id) AS ids "
    "MATCH (c:Conversation {id:$conversationId})-[:HAS_REFLECTION]->(r:Reflection {id:$reflectionId}) "
    "WHERE <<derived_reflection>>true SET r.sourceObsIds=ids, r.summaryInputVersion=c.summaryInputs", write=True,
)
REFLECTION_INPUT_VERSION = (
    "MATCH (c:Conversation {id:$conversationId}) RETURN coalesce(c.summaryInputs,0) AS version, c.sliceId AS slice"
)
_LOCK_SUMMARY_INPUTS = (
    "OPTIONAL MATCH (c:Conversation {id:$conversationId}) "
    "FOREACH (_ IN CASE WHEN c IS NULL THEN [] ELSE [1] END | SET c.summaryInputs=c.summaryInputs) "
)
_SAME_SUMMARY_INPUTS = (
    "c IS NOT NULL AND coalesce(c.summaryInputs,0)=$inputVersion "
    "AND (c.sliceId=$sliceId OR (c.sliceId IS NULL AND $sliceId IS NULL))"
)
REFLECTION_INPUT_GUARD = (
    _LOCK_SUMMARY_INPUTS + "WITH CASE WHEN " + _SAME_SUMMARY_INPUTS +
    " THEN 'committed' ELSE 'changed' END AS outcome RETURN outcome"
)
OBSERVATION_SOURCE_GUARD = (
    "OPTIONAL MATCH (c:Conversation {id:$conversationId}) "
    "FOREACH (_ IN CASE WHEN c IS NULL THEN [] ELSE [1] END | SET c.summaryInputs=c.summaryInputs) "
    "WITH c UNWIND $summaryMessages AS source OPTIONAL MATCH (c)-[:HAS_MESSAGE]->(m:Message {id:source.id}) "
    "WHERE (NOT $localSummary OR m.space=c.space) AND coalesce(m.role,'user')=source.role "
    "AND size(coalesce(m.content,''))=source.length "
    "AND substring(coalesce(m.content,''),0,size(source.prefix))=source.prefix "
    "AND (m.index=source.position OR (m.index IS NULL AND source.position IS NULL)) "
    "AND ((m.createdAt.epochSeconds=source.createdAt.epochSeconds "
    "AND m.createdAt.nanosecond=source.createdAt.nanosecond) OR (m.createdAt IS NULL AND source.createdAt IS NULL)) "
    "WITH count(DISTINCT CASE WHEN m IS NOT NULL THEN source.id END) AS verified "
    "WITH CASE WHEN verified = size($summaryMessages) AND verified > 0 "
    "THEN 'committed' ELSE 'changed' END AS outcome RETURN outcome"
)
USER_REFLECTION_SOURCE_GUARD = (
    "UNWIND $summaryVersions AS row OPTIONAL MATCH (c:Conversation {id:row.conversationId}) "
    "WITH row, c ORDER BY row.conversationId "
    "FOREACH (_ IN CASE WHEN c IS NULL THEN [] ELSE [1] END | SET c.summaryInputs=c.summaryInputs) "
    "WITH c, c IS NOT NULL AND coalesce(c.summaryInputs,0)=row.version "
    "AND (c.sliceId=row.sliceId OR (c.sliceId IS NULL AND row.sliceId IS NULL)) AS current "
    f"FOREACH (_ IN CASE WHEN current THEN [1] ELSE [] END | {_TOUCH_SUMMARY_INPUTS.rstrip()}) "
    "WITH count(CASE WHEN current THEN 1 END) AS verified "
    "WITH CASE WHEN verified = size($summaryVersions) THEN 'committed' ELSE 'changed' END AS outcome RETURN outcome"
)
REFLECTION_DROP_STALE = _stage(
    "MATCH (c:Conversation {id:$conversationId}) SET c.summaryInputs=c.summaryInputs WITH c "
    "MATCH (c)-[:HAS_REFLECTION]->(r:Reflection) "
    "WHERE <<derived_reflection>>r.supersededById IS NULL AND any(id IN r.sourceObsIds WHERE "
    "NOT EXISTS { MATCH (c)-[:HAS_OBSERVATION]->(o:Observation {id:id}) "
    "WHERE coalesce(o.summaryInputVersion,0) <= coalesce(r.summaryInputVersion,0) }) "
    + _TOUCH_SUMMARY_INPUTS + "WITH r " + delete_with_revisions("r"),
    write=True,
)
SUMMARY_CLOSE_REQUEST = "MATCH (c:Conversation {id:$id}) RETURN c.summarizeRequestedAt AS requested"
SUMMARY_COMPLETE_REQUEST = (
    "MATCH (c:Conversation {id:$id}) "
    "WHERE c.summarizeRequestedAt.epochSeconds=$request.epochSeconds "
    "AND c.summarizeRequestedAt.nanosecond=$request.nanosecond "
    "AND NOT EXISTS { MATCH (c)-[:HAS_MESSAGE]->(m:Message) "
    "WHERE m.index > $idx OR (m.index=$idx AND m.id>$last) } REMOVE c.summarizeRequestedAt"
)

# Any writer's live reflections of a conversation (NAMS's read: supersededById IS NULL).
CONVERSATION_LIVE_REFLECTIONS = (
    "MATCH (c:Conversation {id: $conversationId})-[:HAS_REFLECTION]->(x:Reflection) WHERE x.supersededById IS NULL "
    f"RETURN {_SUMMARY_FIELDS} ORDER BY createdAt DESC, id"
)

# NAMS's pattern: a new reflection, the previous live ones marked superseded and kept.
REFLECTION_WRITE = _stage(
    "MATCH (c:Conversation {id: $conversationId}) "
    "MERGE (r:Reflection {id: $reflectionId}) "
    "ON CREATE SET r.conversationId = c.id, r.space = c.space, r.createdAt = $now "
    "WITH c, r WHERE <<derived_reflection>>r.conversationId = c.id "
    + _TOUCH_SUMMARY_INPUTS
    + f"{identity.update('r', 'Reflection', changed='false')}"
    "SET r += $props, r.supersededById = null "
    "MERGE (c)-[:HAS_REFLECTION]->(r)", write=True
)
REFLECTIONS_SUPERSEDE = _stage(
    "MATCH (c:Conversation {id: $conversationId})-[:HAS_REFLECTION]->(x:Reflection) "
    "WHERE <<derived_superseded>>x.supersededById IS NULL AND x.id <> $reflectionId SET x.supersededById = $reflectionId", write=True
)

# Every live conversation-level summary of a user's conversations (or the shared ones), with
# its embedding: what the finishing step and the Outline read.
_SUMMARY_NODES = (
    "MATCH (c:Conversation) WHERE {where} "
    "MATCH (c)-[:HAS_OBSERVATION|HAS_REFLECTION]->(x) WHERE x.supersededById IS NULL "
    f"RETURN c.id AS conversationId, {_SUMMARY_FIELDS}, x.embedding AS embedding, "
    "coalesce(c.summaryInputs,0) AS summaryVersion, c.sliceId AS summarySlice ORDER BY conversationId, id"
)
SUMMARY_NODES_USER = _SUMMARY_NODES.format(where="c.userId = $userId")
SUMMARY_NODES_SHARED = _SUMMARY_NODES.format(where="c.userId IS NULL")

_USER_REFLECTION_FIELDS = (
    "r.userId AS userId, r.id AS id, r.kind AS kind, r.inputKey AS inputKey, r.content AS content, "
    "r.startTime AS startTime, r.endTime AS endTime, r.sourceIds AS sourceIds"
)

# Every user-level reflection in the store (a scan of the label, once per flush).
USER_REFLECTIONS = (
    "MATCH (r:Reflection) WHERE r.conversationId IS NULL AND r.userId IS NOT NULL "
    f"RETURN {_USER_REFLECTION_FIELDS} ORDER BY userId, id"
)
USER_REFLECTIONS_IN_SCOPE = scoped(
    f"MATCH (r:Reflection) WHERE r.conversationId IS NULL AND {_in_user('r')} "
    f"RETURN {_USER_REFLECTION_FIELDS} ORDER BY userId, id"
)

# A user's user-level reflections reachable from the summaries of the user's conversations.
OUTLINE_USER_SUMMARIES = (
    "MATCH (c:Conversation {userId: $userId})-[:HAS_OBSERVATION|HAS_REFLECTION]->(x) "
    "MATCH (x)<-[:GROUNDED_IN*1..2]-(r:Reflection) WHERE r.conversationId IS NULL AND r.userId = $userId "
    f"WITH DISTINCT r RETURN {_USER_REFLECTION_FIELDS}, r.embedding AS embedding ORDER BY id"
)

# A user-level reflection, rewritten in place. One that has a conversation matches no row.
USER_REFLECTION_WRITE = _stage(
    "MERGE (r:Reflection {id: $reflectionId}) ON CREATE SET r.createdAt = $now, r.space = coalesce('user:' + $props.userId, 'org:') "
    "WITH r WHERE <<derived_reflection>>r.conversationId IS NULL "
    f"{identity.update('r', 'Reflection')}SET r += $props", write=True
)
USER_REFLECTION_GROUNDING_CLEAR = _stage(
    "MATCH (r:Reflection {id: $reflectionId})-[g:GROUNDED_IN]->() WHERE <<derived_reflection>>r.conversationId IS NULL DELETE g", write=True
)
# A target is linked only when it is the same user's: a user-level reflection of $userId, or
# a summary of one of $userId's conversations; an id of another user's matches no row.
USER_REFLECTION_GROUNDED_IN_REFLECTIONS = _stage(
    "MATCH (r:Reflection {id: $reflectionId}) WHERE <<derived_reflection>>r.conversationId IS NULL AND r.userId = $userId "
    "MATCH (t:Reflection) WHERE t.id IN $sourceIds AND t.id <> r.id AND ((t.conversationId IS NULL AND t.userId = $userId) "
    "OR EXISTS { MATCH (c:Conversation)-[:HAS_REFLECTION]->(t) WHERE c.userId = $userId }) "
    "MERGE (r)-[g:GROUNDED_IN]->(t) ON CREATE SET g.id = " + grounding_id("r", "t"), write=True
)
USER_REFLECTION_GROUNDED_IN_OBSERVATIONS = _stage(
    "MATCH (r:Reflection {id: $reflectionId}) WHERE <<derived_reflection>>r.conversationId IS NULL AND r.userId = $userId "
    "MATCH (c:Conversation)-[:HAS_OBSERVATION]->(t:Observation) WHERE c.userId = $userId AND t.id IN $sourceIds "
    "MERGE (r)-[g:GROUNDED_IN]->(t) ON CREATE SET g.id = " + grounding_id("r", "t"), write=True
)
USER_REFLECTIONS_DELETE = _stage(
    "MATCH (r:Reflection) WHERE <<derived_reflection>>r.id IN $reflectionIds AND r.conversationId IS NULL " + delete_with_revisions("r"), write=True
)

# forget(), whatever `summarize.enabled` says (ADR 0100): before DELETE_SCOPE_CONVERSATIONS,
# the scope's conversations' observations and reflections, every version; for a whole user
# also the user-level reflections.
_SUMMARY_OWNER_SCOPE = (
    "EXISTS { MATCH (owner)<-[:HAS_OBSERVATION|HAS_REFLECTION]-(c:Conversation) "
    f"WHERE {_in_user('c')} AND {_in_conversation('c', 'id')} }}"
)
_DELETE_SCOPE_SUMMARIES = ForgetStep(
    _SCOPE_CONVERSATIONS + "MATCH (c)-[:HAS_OBSERVATION|HAS_REFLECTION]->(x) WITH DISTINCT x",
    "x", "DETACH DELETE x", scoped_match=True,
    owners=(RevisionOwner("Observation", _SUMMARY_OWNER_SCOPE), RevisionOwner("Reflection", _SUMMARY_OWNER_SCOPE)),
)
DELETE_SCOPE_SUMMARIES = _DELETE_SCOPE_SUMMARIES.statement
_DELETE_SCOPE_USER_REFLECTIONS = ForgetStep(
    "MATCH (r:Reflection) WHERE $conversationId IS NULL AND r.conversationId IS NULL AND r.userId = $userId",
    "r", "DETACH DELETE r",
    owners=(RevisionOwner("Reflection",
                          "$conversationId IS NULL AND owner.conversationId IS NULL AND owner.userId = $userId"),),
)
DELETE_SCOPE_USER_REFLECTIONS = _DELETE_SCOPE_USER_REFLECTIONS.statement

# --- Entity communities, their summaries, and graph retrieval ---------------------------
#
# `Community` nodes and `IN_COMMUNITY` edges (ADR 0094) are written only while
# `communities.enabled` or `communities.summaries` is on, and read only while a context value
# for community retrieval or typed-edge spreading is on. Every read and write filters on one user; a tombstone
# is read through to its live entity, one hop, as the context reads do.

# The size of each user's entity graph: live entities, MENTIONS and ABOUT edges into any of the
# user's entities, and typed relations between live entities.
COMMUNITY_USER_SIZES = (
    "MATCH (e:Entity) WHERE e.userId IS NOT NULL "
    "RETURN e.userId AS userId, sum(CASE WHEN e.mergedInto IS NULL THEN 1 ELSE 0 END) AS live, "
    "sum(COUNT { (e)<-[:MENTIONS]-(:Message) }) AS mentions, sum(COUNT { (e)<-[:ABOUT]-(:Statement) }) AS about, "
    "sum(CASE WHEN e.mergedInto IS NULL THEN COUNT { (e)-[r]->(o:Entity) WHERE type(r) IN $relationTypes "
    "AND o.mergedInto IS NULL } ELSE 0 END) AS relations ORDER BY userId"
)
COMMUNITY_USER_SIZES_IN_SCOPE = scoped(
    f"MATCH (e:Entity) WHERE {_in_user('e')} "
    "RETURN e.userId AS userId, sum(CASE WHEN e.mergedInto IS NULL THEN 1 ELSE 0 END) AS live, "
    "sum(COUNT { (e)<-[:MENTIONS]-(:Message) }) AS mentions, sum(COUNT { (e)<-[:ABOUT]-(:Statement) }) AS about, "
    "sum(CASE WHEN e.mergedInto IS NULL THEN COUNT { (e)-[r]->(o:Entity) WHERE type(r) IN $relationTypes "
    "AND o.mergedInto IS NULL } ELSE 0 END) AS relations ORDER BY userId"
)
# The run state every community of a user carries (ADR 0094).
COMMUNITY_RUNS = (
    "MATCH (c:Community) RETURN c.userId AS userId, c.id AS id, c.runSize AS runSize, c.runConfig AS runConfig, "
    "c.runHash AS runHash ORDER BY userId, id"
)
COMMUNITY_RUNS_IN_SCOPE = scoped(
    f"MATCH (c:Community) WHERE {_in_user('c')} "
    "RETURN c.userId AS userId, c.id AS id, c.runSize AS runSize, c.runConfig AS runConfig, "
    "c.runHash AS runHash ORDER BY userId, id"
)
# One user's graph: entities (tombstones included, for the mapping), mention and about links, relations.
COMMUNITY_GRAPH_ENTITIES = (
    "MATCH (e:Entity) WHERE e.userId = $userId "
    "RETURN e.id AS id, e.mergedInto AS mergedInto, e.normName AS normName, e.type AS type ORDER BY id"
)
COMMUNITY_MENTION_LINKS = (
    "MATCH (m:Message)-[:MENTIONS]->(x:Entity) WHERE x.userId = $userId AND m.userId = $userId "
    "RETURN m.id AS sourceId, x.id AS entityId ORDER BY sourceId, entityId"
)
COMMUNITY_ABOUT_LINKS = (
    "MATCH (s:Statement)-[:ABOUT]->(x:Entity) WHERE x.userId = $userId AND s.userId = $userId "
    "RETURN s.id AS sourceId, x.id AS entityId ORDER BY sourceId, entityId"
)
COMMUNITY_RELATIONS = (
    "MATCH (a:Entity)-[r]->(b:Entity) WHERE a.userId = $userId AND b.userId = $userId "
    "AND a.mergedInto IS NULL AND b.mergedInto IS NULL AND type(r) IN $relationTypes "
    "RETURN a.id AS source, b.id AS target, type(r) AS type, r.predicate AS predicate, r.lastSeenAt AS lastSeenAt, "
    "a.normName AS sourceNormName, a.type AS sourceType, b.normName AS targetNormName, b.type AS targetType "
    "ORDER BY source, target, type"
)
# One user's new partition, in one batch: the communities no longer found go, with their edges;
# each community is merged by its id (which names its members) and linked from its live members.
COMMUNITIES_PRUNE = "MATCH (c:Community) WHERE c.userId = $userId AND NOT c.id IN $keep " + delete_with_revisions("c")
COMMUNITIES_WRITE = (
    "UNWIND $communities AS row "
    "MERGE (c:Community {id: row.id}) ON CREATE SET c.userId = $userId, c.space = coalesce('user:' + $userId, 'org:'), c.createdAt = $now "
    "WITH c, row WHERE c.userId = $userId "
    f"{identity.update('c', 'Community', row=True, changed='false')}"
    "SET c.size = row.size, c.algorithm = $algorithm, c.runSize = $runSize, c.runConfig = $runConfig, "
    "c.runHash = $runHash, c.updatedAt = $now "
    "WITH c, row UNWIND row.members AS memberId "
    "MATCH (e:Entity {id: memberId}) WHERE e.userId = $userId AND e.mergedInto IS NULL "
    "MERGE (e)-[:IN_COMMUNITY]->(c)"
)
# A run whose edge list is unchanged: only the size it was computed at moves.
COMMUNITY_RUN_TOUCH = "MATCH (c:Community) WHERE c.userId = $userId SET c.runSize = $runSize, c.updatedAt = $now"
DELETE_USER_COMMUNITIES = "MATCH (c:Community) WHERE c.userId = $userId " + delete_with_revisions("c")
# forget(): a whole user's communities; a conversation's forgetting drops the user's summaries.
_DELETE_SCOPE_COMMUNITIES = ForgetStep(
    f"MATCH (c:Community) WHERE $conversationId IS NULL AND {_in_user('c')}",
    "c", "DETACH DELETE c", scoped_match=True,
    owners=(RevisionOwner("Community", f"$conversationId IS NULL AND {_in_user('owner')}"),),
)
DELETE_SCOPE_COMMUNITIES = _DELETE_SCOPE_COMMUNITIES.statement
_HAS_SUMMARY = "c.name IS NOT NULL OR c.summary IS NOT NULL"
# The conversation may have no Conversation node. Its existence check authorizes
# the user's whole partition, including summaries without a link to the run.
# Seek pre-space personal communities by owner, keeping the shared space seek
# and never overriding an explicit space with a legacy userId.
CLEAR_SCOPE_COMMUNITY_TARGETS = scoped(
    "CALL () { MATCH (c:Community {space:coalesce('user:' + $userId, 'org:')}) RETURN c "
    "UNION ALL MATCH (c:Community {userId:$userId}) WHERE c.space IS NULL RETURN c } "
    f"WITH c WHERE $conversationId IS NOT NULL AND $conversationFound AND {_in_user('c')} "
    "OPTIONAL MATCH (c)-[:EARLIER_REVISION]->(prior:MemoryRevision) "
    "RETURN c.id AS id, c.identifier AS identifier, coalesce(c.space, 'user:' + c.userId) AS space, "
    f"CASE WHEN {_HAS_SUMMARY} THEN c.rev END AS revision, collect(prior.rev) AS history"
)
CLEAR_SCOPE_COMMUNITY_SUMMARIES = scoped(
    "UNWIND $rows AS row MATCH (c:Community {id:row.id}) "
    f"WHERE $conversationId IS NOT NULL AND $conversationFound AND {_in_user('c')} "
    + identity.update("c", "Community", row=True, changed=_HAS_SUMMARY, at="row.at")
    + "OPTIONAL MATCH (c)-[:EARLIER_REVISION]->(prior:MemoryRevision) DETACH DELETE prior "
    "REMOVE c.conflictId, c.name, c.summary, c.summaryInputHash, c.summaryPrompt, c.summaryModel, c.summarizedAt, "
    "c.summaryFailures, c.summaryError"
)

# Community summaries.
# Of $ids, the statements a closed SUPERSEDED_BY replaced: left out of a summary's input.
CLOSED_STATEMENTS = scoped(
    f"MATCH (s:Statement) WHERE s.id IN $ids AND {_in_user('s')} AND {_closed_successor('s')} RETURN s.id AS id ORDER BY id"
)
_COMMUNITY_SUMMARY_FIELDS = (
    "c.userId AS userId, c.id AS id, c.size AS size, c.summaryInputHash AS summaryInputHash, "
    "c.summaryFailures AS summaryFailures"
)
COMMUNITY_SUMMARY_CANDIDATES = (
    f"MATCH (c:Community) WHERE c.userId = $userId AND c.size >= $minSize RETURN {_COMMUNITY_SUMMARY_FIELDS} ORDER BY id"
)
COMMUNITY_SUMMARY_TARGETS = (
    "MATCH (c:Community) WHERE c.userId IS NOT NULL AND c.size >= $minSize AND c.summaryInputHash IS NULL "
    f"RETURN {_COMMUNITY_SUMMARY_FIELDS} ORDER BY userId, id"
)
COMMUNITY_SUMMARY_TARGETS_IN_SCOPE = scoped(
    f"MATCH (c:Community) WHERE {_in_user('c')} AND c.userId IS NOT NULL "
    "AND c.size >= $minSize AND c.summaryInputHash IS NULL "
    f"RETURN {_COMMUNITY_SUMMARY_FIELDS} ORDER BY userId, id"
)
COMMUNITY_MEMBERS = (
    "MATCH (e:Entity)-[:IN_COMMUNITY]->(c:Community) "
    "WHERE e.userId = $userId AND e.mergedInto IS NULL AND c.id IN $communityIds AND c.userId = $userId "
    "RETURN c.id AS communityId, e.id AS id, e.name AS name, e.type AS type, e.aliases AS aliases, "
    "e.description AS description, e.mentionCount AS mentionCount, e.normName AS normName ORDER BY communityId, id"
)
_COMMUNITY_OF_USER = "MATCH (c:Community {id: $communityId}) WHERE c.userId = $userId "
COMMUNITY_SUMMARY_WRITE = (
    _COMMUNITY_OF_USER
    + identity.update("c", "Community", changed=identity.differs("c.name", "$title") + " OR "
                      + identity.differs("c.summary", "$summary"))
    + "SET c.name = $title, c.summary = $summary, c.summaryInputHash = $inputHash, "
    "c.summaryPrompt = $prompt, c.summaryModel = $model, c.summarizedAt = $now REMOVE c.summaryFailures, c.summaryError"
)
COMMUNITY_SUMMARY_FAILURE = (
    _COMMUNITY_OF_USER + "SET c.summaryFailures = coalesce(c.summaryFailures, 0) + 1, c.summaryError = $error"
)
# Given up on for this input: the hash is set, so the same input is not tried again; no summary.
COMMUNITY_SUMMARY_GIVE_UP = (
    _COMMUNITY_OF_USER
    + identity.update("c", "Community", changed=_HAS_SUMMARY, at="c.updatedAt")
    + "SET c.summaryInputHash = $inputHash, c.summaryError = $error "
    "REMOVE c.name, c.summary, c.summaryFailures"
)

# Community retrieval: the communities of live entities, their other members, summaries.
ENTITY_COMMUNITIES = (
    "MATCH (e:Entity)-[:IN_COMMUNITY]->(c:Community) "
    "WHERE e.id IN $entityIds AND e.userId = $userId AND e.mergedInto IS NULL AND c.userId = $userId "
    "RETURN e.id AS entityId, c.id AS communityId ORDER BY entityId, communityId"
)
COMMUNITY_OTHER_MEMBERS = (
    "MATCH (c:Community)<-[:IN_COMMUNITY]-(o:Entity) "
    "WHERE c.id IN $communityIds AND c.userId = $userId AND o.userId = $userId AND o.mergedInto IS NULL "
    "AND NOT o.id IN $seedIds "
    "RETURN c.id AS communityId, o.id AS id, o.mentionCount AS mentionCount, o.name AS name, o.type AS type, "
    "o.normName AS normName ORDER BY communityId, id"
)
_COMMUNITY_SUMMARY_ROW = "c.id AS id, c.name AS name, c.summary AS summary, c.size AS size"
COMMUNITY_SUMMARIES_READ = (
    "MATCH (c:Community) WHERE c.id IN $communityIds AND c.userId = $userId AND c.summary IS NOT NULL "
    f"RETURN {_COMMUNITY_SUMMARY_ROW} ORDER BY id"
)
COMMUNITY_LARGEST = (
    "MATCH (c:Community) WHERE c.userId = $userId AND c.summary IS NOT NULL "
    f"RETURN {_COMMUNITY_SUMMARY_ROW} ORDER BY size DESC, id LIMIT $limit"
)

# Typed-edge spreading: the seeds' related entities, link counts and links, through tombstones.
SPREAD_NEIGHBOURS = scoped(
    "MATCH (s:Entity)-[r]-(o:Entity) "
    f"WHERE s.id IN $seedIds AND {_in_user('s')} AND {_in_user('o')} AND o.mergedInto IS NULL "
    "AND type(r) IN $relationTypes AND NOT o.id IN $seedIds "
    "RETURN DISTINCT s.id AS seedId, o.id AS entityId, o.name AS name, o.type AS type ORDER BY seedId, entityId"
)
_LINK_COUNTS_TAIL = (
    "WITH coalesce(x.mergedInto, x.id) AS entityId, COUNT { (x)<-[:MENTIONS]-(:Message) } AS m, "
    "COUNT { (x)<-[:ABOUT]-(:Statement) } AS s "
    "RETURN entityId, sum(m) AS messages, sum(s) AS statements ORDER BY entityId"
)
ENTITY_LINK_COUNTS_USER = _about_entities("x.userId = $userId", _LINK_COUNTS_TAIL)
ENTITY_LINK_COUNTS_SHARED = _about_entities("x.userId IS NULL", _LINK_COUNTS_TAIL)
_SPREAD_MESSAGE_LINKS_TAIL = (
    f"MATCH (m:Message)-[:MENTIONS]->(x) WHERE {_in_user('m')} AND {_in_conversation('m')} "
    "RETURN DISTINCT m.id AS id, m.createdAt AS createdAt, coalesce(x.mergedInto, x.id) AS entityId ORDER BY id, entityId"
)
SPREAD_MESSAGE_LINKS_USER = scoped(_about_entities("x.userId = $userId", _SPREAD_MESSAGE_LINKS_TAIL))
SPREAD_MESSAGE_LINKS_SHARED = scoped(_about_entities("x.userId IS NULL", _SPREAD_MESSAGE_LINKS_TAIL))
_SPREAD_STATEMENT_LINKS_TAIL = (
    f"MATCH (s:Statement)-[:ABOUT]->(x) WHERE {_in_user('s')} "
    "RETURN DISTINCT s.id AS id, s.saidAt AS createdAt, coalesce(x.mergedInto, x.id) AS entityId ORDER BY id, entityId"
)
SPREAD_STATEMENT_LINKS_USER = scoped(_about_entities("x.userId = $userId", _SPREAD_STATEMENT_LINKS_TAIL))
SPREAD_STATEMENT_LINKS_SHARED = scoped(_about_entities("x.userId IS NULL", _SPREAD_STATEMENT_LINKS_TAIL))

# A graph leg's rows, in the shape the fusion expects, for ids the leg ranked itself.
LEG_MESSAGES_BY_ID = scoped(
    f"MATCH (m:Message) WHERE m.id IN $ids AND {_in_user('m')} AND {_in_conversation('m')} RETURN {_MESSAGE_ROW}"
)
LEG_STATEMENTS_BY_ID = scoped(
    f"MATCH (s:Statement) WHERE s.id IN $ids AND {_in_user('s')} RETURN {_CONTEXT_STATEMENT_ROW}"
)


def _not_user_entity(v: str) -> str:
    """Not the user's own entity (extraction's `user`, a person: `_render.is_user`)."""
    return f"NOT ({v}:Entity AND {v}.normName = 'user' AND coalesce(toLower({v}.type), '') = 'person')"


class GdsGraph:
    """Neo4j only, through the store's connection (DESIGN.md 5.2), like `Gds`; not part of the
    portable subset. The communities' projection is an edge list of plain integers built in
    Python; the PageRank leg projects one user's Statement, Entity and Message graph without
    the user's own entity."""

    PROJECT_EDGES = (
        "CYPHER 25 UNWIND $edges AS e "
        "RETURN gds.graph.project($name, e[0], e[1], {relationshipProperties: {weight: e[2]}}, "
        "{undirectedRelationshipTypes: ['*']}) AS g"
    )
    LEIDEN_STREAM = (
        "CALL gds.leiden.stream($name, {relationshipWeightProperty: 'weight', randomSeed: $seed, concurrency: 1, "
        "gamma: $gamma, theta: $theta, maxLevels: $maxLevels, tolerance: 0.0001}) "
        "YIELD nodeId, communityId RETURN nodeId, communityId"
    )
    LABEL_PROPAGATION_STREAM = (
        "CALL gds.labelPropagation.stream($name, {relationshipWeightProperty: 'weight', concurrency: 1, "
        "maxIterations: $maxIterations}) YIELD nodeId, communityId RETURN nodeId, communityId"
    )
    PROJECT_USER_GRAPH = (
        "CYPHER 25 "
        "CALL () { MATCH (s:Statement|Entity|Message {userId: $userId}) "
        f"WHERE {_not_user_entity('s')} RETURN s }} "
        "OPTIONAL MATCH (s)-[r]->(t) WHERE t:Statement|Entity|Message AND t.userId = $userId "
        f"AND {_not_user_entity('t')} AND NOT type(r) IN ['STRUCT_SIMILAR', 'SUGGESTED_RELATION'] "
        "RETURN gds.graph.project($name, s, t, "
        "{sourceNodeLabels: labels(s), targetNodeLabels: labels(t), relationshipType: type(r)}, "
        "{undirectedRelationshipTypes: ['*']}) AS g"
    )
    PAGERANK_STREAM = (
        "MATCH (e:Entity) WHERE e.id IN $seedIds AND e.userId = $userId AND e.mergedInto IS NULL "
        "WITH collect(e) AS seeds "
        "CALL gds.pageRank.stream($name, {sourceNodes: seeds, dampingFactor: $damping, maxIterations: $iterations, "
        "tolerance: 0.0000001, concurrency: 1}) "
        "YIELD nodeId, score "
        "WITH gds.util.asNode(nodeId) AS n, score "
        "WHERE score > 0 AND (n:Message OR n:Statement) AND n.userId = $userId "
        "RETURN n.id AS id, CASE WHEN n:Message THEN 'message' ELSE 'statement' END AS kind, "
        "n.conversationId AS conversationId, score ORDER BY score DESC, id LIMIT $limit"
    )
    GRAPH_LIST = "CALL gds.graph.list() YIELD graphName, nodeCount, relationshipCount RETURN graphName, nodeCount, relationshipCount"
    # The graph analyses. Projections named `nam-*` older than $age seconds, which a killed
    # process can leave.
    STALE_PROJECTIONS = (
        "CALL gds.graph.list() YIELD graphName, creationTime "
        "WITH graphName, creationTime WHERE graphName STARTS WITH 'nam-' "
        "AND creationTime < datetime() - duration({seconds: $age}) RETURN graphName ORDER BY graphName"
    )
    # One user's stored graph for analysis: Statement, Entity and Message nodes without the user's
    # own entity, relationships of the types $types only (no SAME_AS, no output of the analyses,
    # no learn links), and each tombstone joined to its survivor by a MERGED_INTO pseudo-relationship
    # built from `mergedInto`, which exists only in the projection.
    PROJECT_USER_ANALYSIS = (
        "CYPHER 25 "
        "CALL () { "
        f"MATCH (s:Statement|Entity|Message {{userId: $userId}}) WHERE {_not_user_entity('s')} "
        "OPTIONAL MATCH (s)-[r]->(t) WHERE t:Statement|Entity|Message AND t.userId = $userId "
        f"AND {_not_user_entity('t')} AND type(r) IN $types "
        "RETURN s, t, type(r) AS type "
        "UNION ALL "
        f"MATCH (s:Entity {{userId: $userId}}) WHERE s.mergedInto IS NOT NULL AND {_not_user_entity('s')} "
        f"MATCH (t:Entity {{id: s.mergedInto}}) WHERE t.userId = $userId AND {_not_user_entity('t')} "
        "RETURN s, t, 'MERGED_INTO' AS type } "
        "RETURN gds.graph.project($name, s, t, "
        "{sourceNodeLabels: labels(s), targetNodeLabels: labels(t), relationshipType: type}, "
        "{undirectedRelationshipTypes: ['*']}) AS g"
    )
    _SALIENCE_TAIL = (
        "YIELD nodeId, score WITH gds.util.asNode(nodeId) AS n, score WHERE n.userId = $userId "
        "RETURN n.id AS id, CASE WHEN n:Message THEN 'message' WHEN n:Statement THEN 'statement' ELSE 'entity' END AS kind, "
        "n.mergedInto AS mergedInto, score ORDER BY id"
    )
    SALIENCE_PAGERANK = (
        "CALL gds.pageRank.stream($name, {dampingFactor: $damping, maxIterations: $iterations, "
        "tolerance: 0.0000001, concurrency: 1}) " + _SALIENCE_TAIL
    )
    # Structural node embeddings: the analysis projection
    # with each node's text embedding as a feature (zeros where a node has none), one algorithm in
    # mutate mode, KNN over its vectors, and the vectors streamed out.
    PROJECT_USER_ANALYSIS_FEATURES = (
        "CYPHER 25 "
        "CALL () { "
        f"MATCH (s:Statement|Entity|Message {{userId: $userId}}) WHERE {_not_user_entity('s')} "
        "OPTIONAL MATCH (s)-[r]->(t) WHERE t:Statement|Entity|Message AND t.userId = $userId "
        f"AND {_not_user_entity('t')} AND type(r) IN $types "
        "RETURN s, t, type(r) AS type "
        "UNION ALL "
        f"MATCH (s:Entity {{userId: $userId}}) WHERE s.mergedInto IS NOT NULL AND {_not_user_entity('s')} "
        f"MATCH (t:Entity {{id: s.mergedInto}}) WHERE t.userId = $userId AND {_not_user_entity('t')} "
        "RETURN s, t, 'MERGED_INTO' AS type } "
        "RETURN gds.graph.project($name, s, t, "
        "{sourceNodeLabels: labels(s), targetNodeLabels: labels(t), relationshipType: type, "
        "sourceNodeProperties: {embedding: coalesce(s.embedding, $zeros)}, "
        "targetNodeProperties: CASE WHEN t IS NULL THEN null ELSE {embedding: coalesce(t.embedding, $zeros)} END}, "
        "{undirectedRelationshipTypes: ['*']}) AS g"
    )
    STRUCT_FASTRP = (
        "CALL gds.fastRP.mutate($name, {embeddingDimension: $dimension, iterationWeights: $iterationWeights, "
        "featureProperties: $features, propertyRatio: $propertyRatio, normalizationStrength: $normalizationStrength, "
        "randomSeed: $seed, concurrency: 1, mutateProperty: 'struct'}) YIELD nodePropertiesWritten "
        "RETURN nodePropertiesWritten"
    )
    STRUCT_NODE2VEC = (
        "CALL gds.node2vec.mutate($name, {embeddingDimension: $dimension, walkLength: $walkLength, "
        "walksPerNode: $walksPerNode, windowSize: $windowSize, iterations: $iterations, randomSeed: $seed, "
        "concurrency: 1, mutateProperty: 'struct'}) YIELD nodePropertiesWritten RETURN nodePropertiesWritten"
    )
    STRUCT_HASHGNN = (
        "CALL gds.hashgnn.mutate($name, {iterations: $iterations, embeddingDensity: $density, outputDimension: $dimension, "
        "featureProperties: ['embedding'], binarizeFeatures: {dimension: $binarize, threshold: 0.0}, "
        "heterogeneous: true, randomSeed: $seed, concurrency: 1, mutateProperty: 'struct'}) "
        "YIELD nodePropertiesWritten RETURN nodePropertiesWritten"
    )
    STRUCT_HASHGNN_GENERATED = (
        "CALL gds.hashgnn.mutate($name, {iterations: $iterations, embeddingDensity: $density, outputDimension: $dimension, "
        "generateFeatures: {dimension: $binarize, densityLevel: 2}, "
        "heterogeneous: true, randomSeed: $seed, concurrency: 1, mutateProperty: 'struct'}) "
        "YIELD nodePropertiesWritten RETURN nodePropertiesWritten"
    )
    STRUCT_KNN = (
        "CALL gds.knn.stream($name, {nodeProperties: {struct: 'COSINE'}, topK: $k, similarityCutoff: $cutoff, "
        "randomSeed: $seed, concurrency: 1, sampleRate: 1.0, deltaThreshold: 0.0}) "
        "YIELD node1, node2, similarity "
        "WITH gds.util.asNode(node1) AS a, gds.util.asNode(node2) AS b, similarity "
        "WHERE a.userId = $userId AND b.userId = $userId AND a.mergedInto IS NULL AND b.mergedInto IS NULL "
        "RETURN a.id AS a, labels(a) AS aLabels, b.id AS b, labels(b) AS bLabels, similarity ORDER BY a, similarity DESC, b"
    )
    STRUCT_VECTORS = (
        "CALL gds.graph.nodeProperty.stream($name, 'struct') YIELD nodeId, propertyValue "
        "WITH gds.util.asNode(nodeId) AS n, propertyValue WHERE n.userId = $userId AND n.mergedInto IS NULL "
        "RETURN n.id AS id, labels(n) AS labels, propertyValue AS v ORDER BY id"
    )
    # Path embeddings: weighted walks from every node of the communities' integer edge list,
    # seeded, one thread.
    PATH_WALKS = (
        "CALL gds.randomWalk.stream($name, {walkLength: $walkLength, walksPerNode: $walksPerNode, randomSeed: $seed, "
        "concurrency: 1, relationshipWeightProperty: 'weight', returnFactor: 1.0, inOutFactor: 1.0}) "
        "YIELD nodeIds RETURN nodeIds"
    )
    SALIENCE_ARTICLERANK = (
        "CALL gds.articleRank.stream($name, {dampingFactor: $damping, maxIterations: $iterations, "
        "tolerance: 0.0000001, concurrency: 1}) " + _SALIENCE_TAIL
    )
    # Entity resolution's GDS parts, link prediction, betweenness, node similarity and learn's trace
    # neighbours. Node rows `{s, t: null, p}` first, then edge rows `{s, t, w}` (an edge row before
    # a node's own row loses the node's property).
    PROJECT_EDGES_WITH_NODES = (
        "CYPHER 25 UNWIND $rows AS r "
        "RETURN gds.graph.project($name, r.s, r.t, "
        "{sourceNodeProperties: CASE WHEN r.t IS NULL THEN r.p ELSE null END, targetNodeProperties: null, "
        "relationshipProperties: CASE WHEN r.t IS NULL THEN null ELSE {weight: r.w} END}, "
        "{undirectedRelationshipTypes: ['*']}) AS g"
    )
    # Node similarity: entities (label E) to their contexts (label C), directed, from integers.
    PROJECT_BIPARTITE = (
        "CYPHER 25 UNWIND $edges AS e "
        "RETURN gds.graph.project($name, e[0], e[1], {sourceNodeLabels: 'E', targetNodeLabels: 'C'}) AS g"
    )
    NODE_SIMILARITY_STREAM = (
        "CALL gds.nodeSimilarity.stream($name, {topK: $topK, similarityCutoff: $cutoff, degreeCutoff: $degreeCutoff, "
        "concurrency: 1}) YIELD node1, node2, similarity RETURN node1, node2, similarity ORDER BY node1, node2"
    )
    # Structure-aware entity embeddings: FastRP over the user's analysis graph, streamed for the user's live entities.
    ENTITY_STRUCTURE_FASTRP = (
        "CALL gds.fastRP.stream($name, {embeddingDimension: $dimension, iterationWeights: [0.0, 1.0, 1.0], "
        "featureProperties: $features, propertyRatio: $propertyRatio, randomSeed: $seed, concurrency: 1}) "
        "YIELD nodeId, embedding WITH gds.util.asNode(nodeId) AS n, embedding "
        "WHERE n:Entity AND n.userId = $userId AND n.mergedInto IS NULL RETURN n.id AS id, embedding ORDER BY id"
    )
    # Entity clusters: the components of the review and merge links.
    WCC_STREAM = "CALL gds.wcc.stream($name, {concurrency: 1}) YIELD nodeId, componentId RETURN nodeId, componentId ORDER BY nodeId"
    # Link prediction: structural vectors of the entity edge list, then each entity's most alike.
    LINK_FASTRP = (
        "CALL gds.fastRP.mutate($name, {embeddingDimension: $dimension, iterationWeights: [0.0, 1.0, 1.0], "
        "randomSeed: $seed, concurrency: 1, relationshipWeightProperty: 'weight', mutateProperty: 'lp'}) "
        "YIELD nodePropertiesWritten RETURN nodePropertiesWritten"
    )
    LINK_KNN = (
        "CALL gds.knn.stream($name, {nodeProperties: {lp: 'COSINE'}, topK: $topK, similarityCutoff: $cutoff, "
        "randomSeed: $seed, concurrency: 1, sampleRate: 1.0, deltaThreshold: 0.0}) "
        "YIELD node1, node2, similarity RETURN node1, node2, similarity ORDER BY node1, node2"
    )
    # Betweenness: unweighted (GDS reads a weight as a distance), exact or sampled.
    BETWEENNESS_STREAM = (
        "CALL gds.betweenness.stream($name, {concurrency: 1}) YIELD nodeId, score RETURN nodeId, score ORDER BY nodeId"
    )
    BETWEENNESS_SAMPLED_STREAM = (
        "CALL gds.betweenness.stream($name, {samplingSize: $samplingSize, samplingSeed: $samplingSeed, concurrency: 1}) "
        "YIELD nodeId, score RETURN nodeId, score ORDER BY nodeId"
    )
    # Trace neighbours: each trace's nearest by task embedding.
    TASK_KNN = (
        "CALL gds.knn.stream($name, {nodeProperties: {task: 'COSINE'}, topK: $topK, similarityCutoff: $cutoff, "
        "randomSeed: $seed, concurrency: 1, sampleRate: 1.0, deltaThreshold: 0.0}) "
        "YIELD node1, node2, similarity RETURN node1, node2, similarity ORDER BY node1, node2"
    )

# --- The graph analyses' shared records, salience and connecting paths -----------------
#
# Per-user analysis records on PipelineMeta (`analysis:<step>:<userId>`, workspaceId '', ADR 0105):
# the run state of each after-pass step, and, by its MERGE on the (id, workspaceId) constraint,
# the per-user write lock of every step's batch (the communities' included).

_ANALYSIS = f"p.workspaceId = '' AND p.id STARTS WITH '{v1.ANALYSIS_ID_PREFIX}'"
ANALYSIS_LOCK = (
    "MERGE (p:PipelineMeta {id: $recordId, workspaceId: ''}) SET p.step = $step, p.userId = $userId, p.lockedAt = $now"
)
ANALYSIS_RECORD_WRITE = (
    "MATCH (p:PipelineMeta {id: $recordId, workspaceId: ''}) "
    "SET p.runConfig = $runConfig, p.runSize = $runSize, p.runHash = $runHash, p.updatedAt = $now"
)
ANALYSIS_RECORDS = (
    f"MATCH (p:PipelineMeta) WHERE {_ANALYSIS} AND p.step = $step "
    "RETURN p.userId AS userId, p.runConfig AS runConfig, p.runSize AS runSize, p.runHash AS runHash ORDER BY userId"
)
# One selected user's record, by the same deterministic id analyse.record_id writes.
ANALYSIS_RECORD = (
    f"MATCH (p:PipelineMeta {{id: $recordId, workspaceId: ''}}) WHERE {_ANALYSIS} AND p.step = $step "
    "RETURN p.userId AS userId, p.runConfig AS runConfig, p.runSize AS runSize, p.runHash AS runHash"
)
# The size S of each user's graph beyond COMMUNITY_USER_SIZES.
ANALYSIS_MESSAGE_COUNTS = (
    "MATCH (m:Message) WHERE m.userId IS NOT NULL RETURN m.userId AS userId, count(m) AS messages ORDER BY userId"
)
ANALYSIS_MESSAGE_COUNTS_IN_SCOPE = scoped(
    f"MATCH (m:Message) WHERE {_in_user('m')} RETURN m.userId AS userId, count(m) AS messages ORDER BY userId"
)
ANALYSIS_STATEMENT_COUNTS = (
    "MATCH (s:Statement) WHERE s.userId IS NOT NULL "
    "RETURN s.userId AS userId, count(s) AS statements, sum(COUNT { (s)-[:RESTATES]-() }) AS restates ORDER BY userId"
)
ANALYSIS_STATEMENT_COUNTS_IN_SCOPE = scoped(
    f"MATCH (s:Statement) WHERE {_in_user('s')} "
    "RETURN s.userId AS userId, count(s) AS statements, sum(COUNT { (s)-[:RESTATES]-() }) AS restates ORDER BY userId"
)
ANALYSIS_SAME_AS_COUNTS = (
    "MATCH (a:Entity)-[r:SAME_AS]->(:Entity) WHERE a.userId IS NOT NULL "
    "RETURN a.userId AS userId, count(r) AS sameAs ORDER BY userId"
)
ANALYSIS_SAME_AS_COUNTS_IN_SCOPE = scoped(
    f"MATCH (a:Entity)-[r:SAME_AS]->(:Entity) WHERE {_in_user('a')} "
    "RETURN a.userId AS userId, count(r) AS sameAs ORDER BY userId"
)
# forget(): the scope user's analysis records, for a user and for one of its conversations (whose
# forgetting makes the next flush compute every step of the user again). Sent whatever the
# switches say (ADR 0100); the tuple joins forget's fixed lists (`forget_statements`).
_DELETE_SCOPE_ANALYSIS_RECORDS = ForgetStep(
    f"MATCH (p:PipelineMeta) WHERE {_FORGET_FOUND} AND {_ANALYSIS} AND p.userId = $userId",
    "p", "DELETE p",
)
DELETE_SCOPE_ANALYSIS_RECORDS = _DELETE_SCOPE_ANALYSIS_RECORDS.statement

# Salience: the degree method's per-node counts and the writes.
SALIENCE_STATEMENT_LINKS = (
    "MATCH (s:Statement) WHERE s.userId = $userId "
    "RETURN s.id AS id, COUNT { (s)-[:RESTATES]-() } AS restates, COUNT { (s)-[:ABOUT]->(:Entity) } AS about, "
    "COUNT { (s)-[:EXTRACTED_FROM]->(:Message) } AS sources ORDER BY id"
)
SALIENCE_MESSAGE_STATEMENTS = (
    "MATCH (m:Message) WHERE m.userId = $userId "
    "RETURN m.id AS id, COUNT { (:Statement)-[:EXTRACTED_FROM]->(m) } AS statements ORDER BY id"
)


def _salience_write(label: str) -> str:
    return f"UNWIND $rows AS row MATCH (n:{label} {{id: row.id}}) WHERE n.userId = $userId SET n.salience = row.salience"


def _salience_clear(label: str) -> str:
    return (f"MATCH (n:{label}) WHERE n.userId = $userId AND n.salience IS NOT NULL AND NOT n.id IN $ids "
            "REMOVE n.salience")


SALIENCE_WRITE_MESSAGE = _salience_write("Message")
SALIENCE_WRITE_STATEMENT = _salience_write("Statement")
SALIENCE_WRITE_ENTITY = _salience_write("Entity")
SALIENCE_CLEAR_MESSAGE = _salience_clear("Message")
SALIENCE_CLEAR_STATEMENT = _salience_clear("Statement")
SALIENCE_CLEAR_ENTITY = _salience_clear("Entity")
# forget(): the scope user's salience scores, which forgetting a conversation would otherwise leave on
# the statements and entities that stay, computed with it, until the next flush.
_FORGET_USER_SALIENCE = ForgetStep(
    f"MATCH (n) WHERE {_FORGET_FOUND} AND (n:Message OR n:Statement OR n:Entity) AND n.userId = $userId "
    "AND n.salience IS NOT NULL",
    "n", "REMOVE n.salience",
)
FORGET_USER_SALIENCE = _FORGET_USER_SALIENCE.statement
# The feature leg's read, for the candidates the other legs found.
SALIENCE_OF_MESSAGES = scoped(
    f"MATCH (m:Message) WHERE m.id IN $ids AND {_in_user('m')} AND m.salience IS NOT NULL "
    "RETURN m.id AS id, m.salience AS value ORDER BY id"
)
SALIENCE_OF_STATEMENTS = scoped(
    f"MATCH (s:Statement) WHERE s.id IN $ids AND {_in_user('s')} AND s.salience IS NOT NULL "
    "RETURN s.id AS id, s.salience AS value ORDER BY id"
)

# Connecting paths: every shortest typed path of at most %d relations between
# each pair of the entities a query names, through live entities of the user other than the user's
# own. ALL SHORTEST, so the set is the same on both engines; the pool is ordered before its limit.
_CONNECTING_PATHS = (
    "CYPHER 25 UNWIND $pairs AS pair "
    "MATCH (a:Entity {id: pair[0]}) WHERE a.userId = $userId "
    "MATCH (b:Entity {id: pair[1]}) WHERE b.userId = $userId "
    "CALL (a, b) { "
    "MATCH p = ALL SHORTEST (a)(()-[r]-(n) WHERE type(r) IN $relationTypes AND n.userId = $userId "
    "AND n.mergedInto IS NULL AND NOT (n.normName = 'user' AND toLower(n.type) = 'person')){1,%d}(b) "
    "RETURN p ORDER BY [x IN nodes(p) | x.id] LIMIT $pool } "
    "RETURN pair[0] AS fromId, pair[1] AS toId, "
    "[x IN nodes(p) | {id: x.id, name: x.name, type: x.type}] AS nodes, "
    "[r IN relationships(p) | {id: r.id, type: type(r), predicate: r.predicate, from: startNode(r).id}] AS rels"
)


def connecting_paths(max_hops: int) -> str:
    if not isinstance(max_hops, int) or isinstance(max_hops, bool) or not 1 <= max_hops <= 4:
        raise ValueError(f"max_hops must be an integer from 1 to 4, got {max_hops!r}")
    return _CONNECTING_PATHS % max_hops

# --- Reasoning memory as context --------------------------------------------------------
#
# Read by `Memory.context` only while
# `context.traces` is on, by `Memory.recall_traces` (ADR 0143), and by `learn`. Traces are user-level: a scope with a
# conversation still reads the user's traces from every conversation. The "completed"
# filter runs after the index, so the leg over-fetches ($fetch).

_CONTEXT_TRACE_FIELDS: Fields = (*_props("rt", "id", "task", "outcome", "success", "completedAt"),)
_CONTEXT_TRACES = (
    "CYPHER 25 MATCH (rt:ReasoningTrace) "
    "SEARCH rt IN (VECTOR INDEX idx_reasoningtrace_task_embedding FOR $embedding WHERE {where} LIMIT $fetch) "
    "SCORE AS score WHERE rt.completedAt IS NOT NULL "
    f"RETURN {_returns(_CONTEXT_TRACE_FIELDS)}, score ORDER BY score DESC, id LIMIT $k"
)
CONTEXT_TRACES_USER = _CONTEXT_TRACES.format(where="rt.userId = $userId")
CONTEXT_TRACES_SHARED = _CONTEXT_TRACES.format(where="rt.userId IS NULL")

# A verdict is returned only while the trace is as it was judged (the text of its `updatedAt`, else
# `completedAt`, is `judgedTraceUpdatedAt`): a trace changed since has none, whatever its failures.
_JUDGED_CURRENT = "rt.judgedTraceUpdatedAt = toString(coalesce(rt.updatedAt, rt.completedAt))"
_CONTEXT_TRACE_JUDGED_FIELDS: Fields = (
    *_CONTEXT_TRACE_FIELDS,
    ("judgedVerdict", f"CASE WHEN {_JUDGED_CURRENT} THEN rt.judgedVerdict ELSE null END"),
    ("judgedScore", f"CASE WHEN {_JUDGED_CURRENT} THEN rt.judgedScore ELSE null END"),
    ("judgedReason", f"CASE WHEN {_JUDGED_CURRENT} THEN rt.judgedReason ELSE null END"),
)
CONTEXT_TRACES_FULLTEXT_PAGED = scoped(_fulltext_paged(
    "rt", "ReasoningTrace", "idx_reasoningtrace_task_fulltext",
    f"{_in_user('rt')} AND rt.completedAt IS NOT NULL", _CONTEXT_TRACE_FIELDS, _by_score("rt"),
))
CONTEXT_TRACES_FULLTEXT_JUDGED_PAGED = scoped(_fulltext_paged(
    "rt", "ReasoningTrace", "idx_reasoningtrace_task_fulltext",
    f"{_in_user('rt')} AND rt.completedAt IS NOT NULL", _CONTEXT_TRACE_JUDGED_FIELDS, _by_score("rt"),
))

# Each of these traces' steps with their tool calls, in TRACE_STEPS's pattern.
TRACES_STEPS = _stage(
    f"MATCH (rt:ReasoningTrace)-[:HAS_STEP]->(s:AgentStep) WHERE <<trace_owner>><<step_in_trace>>rt.id IN $ids AND {_in_user('rt')} "
    "OPTIONAL MATCH (s)-[:USED_TOOL]->(tc:ToolCall) <<tool_in_step>>"
    "WITH rt, s, tc ORDER BY tc.createdAt, tc.id "
    "WITH rt, s, collect(CASE WHEN tc IS NULL THEN null ELSE {id: tc.id, stepId: tc.stepId, toolName: tc.toolName, "
    "input: tc.input, output: tc.output, status: tc.status, durationMs: tc.durationMs, error: tc.error, "
    "createdAt: tc.createdAt, payloadFormat: tc.payloadFormat} END) AS calls "
    f"RETURN rt.id AS traceKey, {_STEP_ROW}, [x IN calls WHERE x IS NOT NULL] AS toolCalls "
    "ORDER BY traceKey, stepNumber, createdAt", bound=True
)

# The same vector read with the verdict the outcome stage judged (ADR 0144), sent in its place only
# while `outcome.enabled` is on, so that with it off the statement is the one above, unchanged.
_CONTEXT_TRACES_JUDGED = _rewrite(
    _CONTEXT_TRACES,
    "rt.completedAt AS completedAt, score",
    f"rt.completedAt AS completedAt, CASE WHEN {_JUDGED_CURRENT} THEN rt.judgedVerdict ELSE null END AS judgedVerdict, "
    f"CASE WHEN {_JUDGED_CURRENT} THEN rt.judgedScore ELSE null END AS judgedScore, "
    f"CASE WHEN {_JUDGED_CURRENT} THEN rt.judgedReason ELSE null END AS judgedReason, score",
)
CONTEXT_TRACES_JUDGED_USER = _CONTEXT_TRACES_JUDGED.format(where="rt.userId = $userId")
CONTEXT_TRACES_JUDGED_SHARED = _CONTEXT_TRACES_JUDGED.format(where="rt.userId IS NULL")

# --- The outcome stage (ADR 0144) -------------------------------------------------------
#
# Sent only by `flush()` while `outcome.enabled` is on. Like every stage it works over the whole
# store, every user. It writes only its own `judged*` properties (`schema.v1.OUTCOME_PROPERTIES`),
# never `success`, `outcome` or `updatedAt`.

# Requested run judgements are independent of the legacy trace and conversation scorers.
_RUN_DUE = (
    "MATCH (c:Conversation) WHERE <<run_owner>>c.judgeRequestedAt IS NOT NULL AND c.judgeError IS NULL "
    "AND NOT EXISTS { MATCH (c)-[:HAS_VERDICT]->(v:Verdict {source: 'judge'}) "
    "WHERE v.createdAt >= c.judgeRequestedAt } "
)
_RUN_DETAILS = (
    "OPTIONAL MATCH (a:Agent {id:c.agentId})-[:HAS_CRITERIA]->(r:CriteriaRevision) "
    "WHERE r.revision = a.criteriaRevision "
    "RETURN c.id AS id, c.userId AS userId, c.task AS task, c.outcome AS outcome, c.success AS success, "
    "c.judgeRequestedAt AS request, toString(c.judgeRequestedAt) AS requestKey, c.judgeFailures AS failures, r.id AS revision, r.criteria AS criteria "
    "ORDER BY userId, id"
)
OUTCOME_RUNS = _stage(_RUN_DUE + _RUN_DETAILS)
OUTCOME_RUNS_IN_SCOPE = _stage(_RUN_DUE + f"AND {_in_user('c')} AND {_in_conversation('c', 'id')} " + _RUN_DETAILS, bound=True)


# Completed traces with no recorded success that need a judgement: never judged, judged under
# another prompt, or changed since (their `updatedAt`, else `completedAt`, is not the one judged).
# The version is compared as the engine's own text of the time: a datetime read back by the driver
# and written again need not compare equal on Neo4j (it did not, in the suite), its text does.
OUTCOME_TRACES = _stage(
    "MATCH (rt:ReasoningTrace) WHERE <<trace_owner>>rt.completedAt IS NOT NULL AND rt.success IS NULL "
    "AND (rt.judgedPrompt IS NULL OR rt.judgedPrompt <> $prompt OR rt.judgedTraceUpdatedAt IS NULL "
    "OR rt.judgedTraceUpdatedAt <> toString(coalesce(rt.updatedAt, rt.completedAt))) "
    "RETURN rt.id AS id, rt.userId AS userId, rt.conversationId AS conversationId, rt.task AS task, "
    "rt.outcome AS outcome, toString(coalesce(rt.updatedAt, rt.completedAt)) AS version, "
    "rt.judgedFailures AS judgedFailures ORDER BY id"
)
OUTCOME_TRACES_IN_SCOPE = _stage(
    f"MATCH (rt:ReasoningTrace) WHERE <<trace_owner>>{_in_user('rt')} AND {_in_conversation('rt')} "
    "AND rt.completedAt IS NOT NULL AND rt.success IS NULL "
    "AND (rt.judgedPrompt IS NULL OR rt.judgedPrompt <> $prompt OR rt.judgedTraceUpdatedAt IS NULL "
    "OR rt.judgedTraceUpdatedAt <> toString(coalesce(rt.updatedAt, rt.completedAt))) "
    "RETURN rt.id AS id, rt.userId AS userId, rt.conversationId AS conversationId, rt.task AS task, "
    "rt.outcome AS outcome, toString(coalesce(rt.updatedAt, rt.completedAt)) AS version, "
    "rt.judgedFailures AS judgedFailures ORDER BY id", bound=True
)

# Each of these traces' steps with their tool calls, as TRACES_STEPS reads them, for any user.
OUTCOME_TRACE_STEPS = _stage(
    "MATCH (rt:ReasoningTrace)-[:HAS_STEP]->(s:AgentStep) WHERE <<trace_owner>><<step_in_trace>>rt.id IN $ids "
    "OPTIONAL MATCH (s)-[:USED_TOOL]->(tc:ToolCall) <<tool_in_step>>"
    "WITH rt, s, tc ORDER BY tc.createdAt, tc.id "
    "WITH rt, s, collect(CASE WHEN tc IS NULL THEN null ELSE {id: tc.id, stepId: tc.stepId, toolName: tc.toolName, "
    "input: tc.input, output: tc.output, status: tc.status, durationMs: tc.durationMs, error: tc.error, "
    "createdAt: tc.createdAt, payloadFormat: tc.payloadFormat} END) AS calls "
    f"RETURN rt.id AS traceKey, {_STEP_ROW}, [x IN calls WHERE x IS NOT NULL] AS toolCalls "
    "ORDER BY traceKey, stepNumber, createdAt"
)

# Every key of $judged is one of the stage's own properties; a null value removes it.
OUTCOME_TRACE_WRITE = "MATCH (rt:ReasoningTrace {id: $traceId}) SET rt += $judged"

# Every conversation holding messages of the shown roles ($roles, `outcome.roles`), with their number.
OUTCOME_CONVERSATION_COUNTS = _stage(
    "MATCH (m:Message) WHERE <<message_owner>>m.index IS NOT NULL AND m.role IN $roles "
    "WITH m.conversationId AS conversationId, count(m) AS shown "
    "MATCH (c:Conversation {id: conversationId}) <<run_filter>>"
    "RETURN c.id AS id, c.userId AS userId, shown ORDER BY id"
)
# Start from the selected Conversation so its userId or id index bounds the message read.
OUTCOME_CONVERSATION_COUNTS_IN_SCOPE = _stage(
    f"MATCH (c:Conversation) WHERE <<run_owner>>{_in_user('c')} AND {_in_conversation('c', 'id')} "
    "MATCH (m:Message) WHERE <<message_in_run>>m.conversationId = c.id AND m.index IS NOT NULL AND m.role IN $roles "
    "RETURN c.id AS id, c.userId AS userId, count(m) AS shown ORDER BY id", bound=True
)

# The conversations the stage has judged, tried or given up on, with what each judgement saw.
OUTCOME_CONVERSATIONS = _stage(
    "MATCH (c:Conversation) WHERE c.judgedPrompt IS NOT NULL OR c.judgedFailures IS NOT NULL "
    "OR c.judgedVerdict IS NOT NULL <<with_run_filter>>"
    "RETURN c.id AS id, c.userId AS userId, c.judgedPrompt AS judgedPrompt, c.judgedMessageCount AS judgedMessageCount, "
    "c.judgedLastMessageId AS judgedLastMessageId, c.judgedFailures AS judgedFailures ORDER BY id"
)
OUTCOME_CONVERSATIONS_IN_SCOPE = _stage(
    f"MATCH (c:Conversation) WHERE <<run_owner>>{_in_user('c')} AND {_in_conversation('c', 'id')} "
    "AND (c.judgedPrompt IS NOT NULL OR c.judgedFailures IS NOT NULL OR c.judgedVerdict IS NOT NULL) "
    "RETURN c.id AS id, c.userId AS userId, c.judgedPrompt AS judgedPrompt, c.judgedMessageCount AS judgedMessageCount, "
    "c.judgedLastMessageId AS judgedLastMessageId, c.judgedFailures AS judgedFailures ORDER BY id", bound=True
)

# For each conversation whose last judged message still exists, the messages of the shown roles up
# to it: equal to `judgedMessageCount` while the judged part is as it was judged (nothing removed,
# replaced or added behind it). A conversation whose last judged message is gone has no row.
OUTCOME_CONVERSATIONS_THROUGH = _stage(
    "MATCH (c:Conversation) WHERE <<run_owner>>c.judgedLastMessageId IS NOT NULL "
    "MATCH (last:Message {id: c.judgedLastMessageId}) WHERE last.conversationId = c.id <<last_in_run>>AND last.index IS NOT NULL "
    "MATCH (m:Message) WHERE <<message_in_run>>m.conversationId = c.id AND m.index IS NOT NULL AND m.role IN $roles "
    "AND (m.index < last.index OR (m.index = last.index AND m.id <= last.id)) "
    "RETURN c.id AS id, count(m) AS through ORDER BY id"
)
OUTCOME_CONVERSATIONS_THROUGH_IN_SCOPE = _stage(
    f"MATCH (c:Conversation) WHERE <<run_owner>>{_in_user('c')} AND {_in_conversation('c', 'id')} "
    "AND c.judgedLastMessageId IS NOT NULL "
    "MATCH (last:Message {id: c.judgedLastMessageId}) WHERE last.conversationId = c.id <<last_in_run>>AND last.index IS NOT NULL "
    "MATCH (m:Message) WHERE <<message_in_run>>m.conversationId = c.id AND m.index IS NOT NULL AND m.role IN $roles "
    "AND (m.index < last.index OR (m.index = last.index AND m.id <= last.id)) "
    "RETURN c.id AS id, count(m) AS through ORDER BY id", bound=True
)

# The verdicts of these conversations (ADR 0147), for the readable field of `Conversation` and the
# timeline mark: each with `current`, true while the judged part of the conversation is as it was
# judged (OUTCOME_CONVERSATIONS_THROUGH's rule). Sent only while a reader of them is on.
CONVERSATION_JUDGEMENTS = _stage(
    "MATCH (c:Conversation) WHERE <<run_owner>>c.id IN $ids AND c.judgedVerdict IS NOT NULL "
    "OPTIONAL MATCH (last:Message {id: c.judgedLastMessageId}) WHERE last.conversationId = c.id <<last_in_run>>AND last.index IS NOT NULL "
    "OPTIONAL MATCH (m:Message) WHERE <<message_in_run>>last IS NOT NULL AND m.conversationId = c.id AND m.index IS NOT NULL "
    "AND m.role IN $roles AND (m.index < last.index OR (m.index = last.index AND m.id <= last.id)) "
    "WITH c, last, count(m) AS through "
    "RETURN c.id AS id, c.judgedVerdict AS verdict, c.judgedScore AS score, c.judgedReason AS reason, "
    "c.judgedAt AS judgedAt, c.judgedModel AS model, c.judgedPrompt AS prompt, c.judgedMessageCount AS messageCount, "
    "(last IS NOT NULL AND through = c.judgedMessageCount) AS current ORDER BY id"
)

OUTCOME_CONVERSATION_WRITE = "MATCH (c:Conversation {id: $conversationId}) SET c += $judged"

# --- Procedural memory: learn -------------------------------------------------------------
#
# Skills, decisions and their grounding. Sent only by `learn()` while `learn.enabled` is on, and by
# `recall_procedures`. Skills `learn` writes carry `origin: 'learn'` and the scope's userId
# (none for the shared scope); no query here touches a skill without that origin, except
# recall, which also reads NAMS's skills of the scope.

_LEARN_ORIGIN = f"'{v1.LEARN_ORIGIN}'"
_LEARN_TRACES = (
    "MATCH (rt:ReasoningTrace) WHERE {where} AND rt.completedAt IS NOT NULL "
    "RETURN rt.id AS id, rt.conversationId AS conversationId, rt.task AS task, rt.taskEmbedding AS taskEmbedding, "
    "rt.success AS success, rt.outcome AS outcome, rt.startedAt AS startedAt, rt.completedAt AS completedAt, "
    "{steps} AS steps ORDER BY startedAt, conversationId, id"
)
LEARN_TRACES_USER = _stage(_LEARN_TRACES.format(where="<<trace_owner>>rt.userId = $userId", steps="<<steps>>"))
LEARN_TRACES_SHARED = _LEARN_TRACES.format(where="rt.userId IS NULL", steps=_STEPS)
# The same read with the current judged verdict and reason of each trace whose success the caller
# left unset (ADR 0153), sent in its place only while `learn.judged_outcomes` is on, so
# that with it off the statement is the one above, unchanged. A recorded success always wins: such a
# trace has no verdict here, whatever was judged before it was recorded. The one statement every
# judged decision of one learn() is computed from.
_LEARN_JUDGED = f"rt.success IS NULL AND {_JUDGED_CURRENT}"
_LEARN_TRACES_JUDGED = _rewrite(
    _LEARN_TRACES,
    "rt.completedAt AS completedAt, ",
    f"rt.completedAt AS completedAt, CASE WHEN {_LEARN_JUDGED} THEN rt.judgedVerdict ELSE null END AS judgedVerdict, "
    f"CASE WHEN {_LEARN_JUDGED} THEN rt.judgedReason ELSE null END AS judgedReason, ",
)
LEARN_TRACES_JUDGED_USER = _stage(_LEARN_TRACES_JUDGED.format(where="<<trace_owner>>rt.userId = $userId", steps="<<steps>>"))
LEARN_TRACES_JUDGED_SHARED = _LEARN_TRACES_JUDGED.format(where="rt.userId IS NULL", steps=_STEPS)

# Trusted text (ADR 0103): the system messages of the conversations of the traces learn read,
# sent only while `learn.rules` is on.
_LEARN_TRUSTED_TEXTS = (
    "MATCH (m:Message) WHERE {where} AND m.conversationId IN $conversationIds AND m.role = 'system' "
    "RETURN m.id AS id, m.conversationId AS conversationId, m.content AS content, m.createdAt AS createdAt, "
    "m.index AS `index` ORDER BY conversationId, `index`, createdAt, id"
)
LEARN_TRUSTED_TEXTS_USER = _stage(_LEARN_TRUSTED_TEXTS.format(where="<<message_owner>>m.userId = $userId"))
LEARN_TRUSTED_TEXTS_SHARED = _LEARN_TRUSTED_TEXTS.format(where="m.userId IS NULL")

# The scope's learned skills, oldest first, with their current version and its surviving members.
LEARN_SKILLS = scoped(
    f"MATCH (sk:Skill) WHERE sk.origin = {_LEARN_ORIGIN} AND {_in_user('sk')} "
    "OPTIONAL MATCH (sv:SkillVersion {id: sk.publishedVersionId}) "
    "OPTIONAL MATCH (sv)-[:DISTILLED_FROM]->(rt:ReasoningTrace) "
    "WITH sk, sv, collect(rt.id) AS members "
    "RETURN sk.id AS id, sk.status AS status, sk.name AS name, sk.createdAt AS createdAt, "
    "sk.leaderTraceId AS leaderTraceId, sk.retiredReason AS retiredReason, sv.id AS versionId, "
    "sv.settingsDigest AS settingsDigest, sv.distilledAt AS distilledAt, sv.memberCount AS memberCount, "
    "sv.laterSuccesses AS laterSuccesses, sv.laterFailures AS laterFailures, "
    "COUNT { (sk)-[:HAS_VERSION]->(:SkillVersion) } AS versions, members ORDER BY createdAt, id"
)

SKILL_WRITE = scoped(
    "UNWIND $skills AS row MERGE (sk:Skill {id: row.id}) "
    f"ON CREATE SET sk.origin = {_LEARN_ORIGIN}, sk.userId = $userId, sk.space = coalesce('user:' + $userId, 'org:'), sk.workspaceId = $workspaceId, "
    "sk.createdAt = $now, sk.leaderTraceId = row.leaderTraceId "
    f"WITH sk, row WHERE sk.origin = {_LEARN_ORIGIN} AND {_in_user('sk')} "
    + identity.update("sk", "Skill", row=True, changed=identity.differs("sk.latestVersionId", "row.props.latestVersionId"))
    + "SET sk += row.props, sk.updatedAt = $now"
)
SKILL_VERSION_WRITE = scoped(
    f"MATCH (sk:Skill {{id: $skillId}}) WHERE sk.origin = {_LEARN_ORIGIN} AND {_in_user('sk')} "
    "MERGE (sv:SkillVersion {id: $versionId}) ON CREATE SET sv.skillId = sk.id, sv.space = sk.space "
    "WITH sk, sv WHERE sv.skillId = sk.id SET sv += $version, sv.rev = sk.rev, sv.parentRevs = sk.parentRevs, "
    "sv.revAt = sk.revAt, sv.stage = sk.stage, sv.prompt = sk.prompt, sv.model = sk.model "
    "MERGE (sk)-[:HAS_VERSION]->(sv)"
)
# Before a version of a learned skill is written: what an earlier write of the same version
# id left (its id comes from the digest and the members, so a cache miss with another reply
# writes it again). Steps and components go with their GROUNDED_IN links, and so do its rules.
def _clear_version_parts(relationship: str, label: str) -> str:
    return (
        f"MATCH (sk:Skill {{id: $skillId}})-[:HAS_VERSION]->(sv:SkillVersion {{id: $versionId}})-[:{relationship}]->(p:{label}) "
        f"WHERE sk.origin = {_LEARN_ORIGIN} AND {_in_user('sk')} WITH DISTINCT p DETACH DELETE p"
    )


SKILL_VERSION_STEPS_CLEAR = scoped(_clear_version_parts("HAS_STEP", "SkillStep"))
SKILL_VERSION_COMPONENTS_CLEAR = scoped(_clear_version_parts("HAS_COMPONENT", "SkillComponent"))
SKILL_VERSION_RULES_CLEAR = scoped(
    "MATCH (sk:Skill {id: $skillId})-[:HAS_VERSION]->(sv:SkillVersion {id: $versionId})-[r:GOVERNED_BY]->(:Statement) "
    f"WHERE sk.origin = {_LEARN_ORIGIN} AND {_in_user('sk')} DELETE r"
)
SKILL_SUPERSEDES_WRITE = (
    "MATCH (sv:SkillVersion {id: $versionId}), (p:SkillVersion {id: $previousId}) "
    "WHERE sv.skillId = p.skillId AND sv.id <> p.id MERGE (sv)-[:SUPERSEDES]->(p)"
)
SKILL_STEPS_WRITE = (
    "UNWIND $steps AS row MATCH (sv:SkillVersion {id: $versionId}) "
    "MERGE (st:SkillStep {id: row.id}) ON CREATE SET st.skillVersionId = sv.id, st.space = sv.space "
    "SET st += row.props MERGE (sv)-[:HAS_STEP]->(st)"
)
SKILL_COMPONENTS_WRITE = (
    "UNWIND $components AS row MATCH (sv:SkillVersion {id: $versionId}) "
    "MERGE (sc:SkillComponent {id: row.id}) ON CREATE SET sc.skillVersionId = sv.id, sc.space = sv.space "
    "SET sc += row.props MERGE (sv)-[:HAS_COMPONENT]->(sc)"
)
SKILL_MEMBERS_WRITE = scoped(
    "UNWIND $traceIds AS traceId MATCH (sv:SkillVersion {id: $versionId}), (rt:ReasoningTrace {id: traceId}) "
    f"WHERE {_in_user('rt')} MERGE (sv)-[:DISTILLED_FROM]->(rt)"
)
SKILLS_ARCHIVE = scoped(
    f"UNWIND $skills AS row MATCH (sk:Skill {{id: row.id}}) WHERE sk.origin = {_LEARN_ORIGIN} AND {_in_user('sk')} "
    "SET sk.status = 'archived', sk.retiredAt = $now, sk.retiredReason = row.reason, sk.updatedAt = $now"
)

# A verbatim policy rule: a Statement with the Rule label, user-level (no conversationId).
# The MERGE is on the constrained label; an id of another user or kind matches no row after it.
RULES_WRITE = scoped(
    "UNWIND $rules AS row MERGE (s:Statement {id: row.id}) "
    f"ON CREATE SET s:{v1.RULE_LABEL}, s.userId = $userId, s.space = coalesce('user:' + $userId, 'org:'), s.text = row.text, s.category = row.category, "
    "s.saidAt = row.saidAt, s.createdAt = $now "
    f"WITH s, row WHERE s:{v1.RULE_LABEL} AND {_in_user('s')} "
    f"{identity.update('s', 'Rule', row=True, changed='false')}"
    "SET s.embedding = row.embedding, s.updatedAt = $now"
)
SKILL_RULES_WRITE = (
    "UNWIND $ruleIds AS ruleId MATCH (sv:SkillVersion {id: $versionId}), (s:Statement {id: ruleId}) "
    f"WHERE s:{v1.RULE_LABEL} MERGE (sv)-[:GOVERNED_BY]->(s)"
)


def _grounding_write(source: str, target: str) -> str:
    """(source)-[:GROUNDED_IN]->(target) for $links rows {sourceId, targetId, props}; one
    statement per pair of labels, so no label is interpolated from data."""
    return (
        f"UNWIND $links AS row MATCH (a:{source} {{id: row.sourceId}}), (x:{target} {{id: row.targetId}}) "
        f"WITH row, a, x, {grounding_id('a', 'x', 'row.props.role')} AS linkId "
        "MERGE (a)-[r:GROUNDED_IN {id:linkId}]->(x) SET r += row.props"
    )


# A decision to what it rested on; a rule to the system message it was copied from (ADR 0103).
STATEMENT_GROUNDING_TO_AGENTSTEP = _grounding_write("Statement", "AgentStep")
STATEMENT_GROUNDING_TO_TOOLCALL = _grounding_write("Statement", "ToolCall")
STATEMENT_GROUNDING_TO_MESSAGE = _grounding_write("Statement", "Message")
# A skill's steps and components to the steps and calls that show them.
SKILL_STEP_GROUNDING_TO_AGENTSTEP = _grounding_write("SkillStep", "AgentStep")
SKILL_STEP_GROUNDING_TO_TOOLCALL = _grounding_write("SkillStep", "ToolCall")
SKILL_COMPONENT_GROUNDING_TO_AGENTSTEP = _grounding_write("SkillComponent", "AgentStep")
SKILL_COMPONENT_GROUNDING_TO_TOOLCALL = _grounding_write("SkillComponent", "ToolCall")
# By the target's label.
RULE_GROUNDING_WRITE = {"Message": STATEMENT_GROUNDING_TO_MESSAGE}
DECISION_GROUNDING_WRITE = {"AgentStep": STATEMENT_GROUNDING_TO_AGENTSTEP, "ToolCall": STATEMENT_GROUNDING_TO_TOOLCALL}
SKILL_STEP_GROUNDING_WRITE = {"AgentStep": SKILL_STEP_GROUNDING_TO_AGENTSTEP, "ToolCall": SKILL_STEP_GROUNDING_TO_TOOLCALL}
SKILL_COMPONENT_GROUNDING_WRITE = {"AgentStep": SKILL_COMPONENT_GROUNDING_TO_AGENTSTEP,
                                   "ToolCall": SKILL_COMPONENT_GROUNDING_TO_TOOLCALL}

# The decisions `learn` wrote from these traces, and the prune of those a new reply drops.
LEARNED_DECISIONS_OF_TRACES = scoped(
    f"MATCH (s:Statement) WHERE s:Decision AND s.origin = {_LEARN_ORIGIN} AND s.traceId IN $traceIds "
    f"AND {_in_user('s')} RETURN s.id AS id ORDER BY id"
)
LEARNED_DECISIONS_PRUNE = scoped(
    f"MATCH (s:Statement) WHERE s:Decision AND s.origin = {_LEARN_ORIGIN} AND s.traceId IN $traceIds "
    f"AND {_in_user('s')} AND NOT s.id IN $keep " + delete_with_revisions("s")
)
# Before a re-distilled family's decisions are written again. A decision id is reused when
# the new reply puts another decision at the same ordinal, so what the old one rested on,
# its rules, entities and precedent go, and it is checked for a precedent again; and every
# decision that took one of these as its 'similar' precedent loses that link and is checked
# again too (its precedent's text may have changed, or be pruned).
LEARNED_DECISIONS_UNLINK_PRECEDENTS = scoped(
    f"MATCH (s:Statement) WHERE s:Decision AND s.origin = {_LEARN_ORIGIN} AND s.traceId IN $traceIds "
    f"AND {_in_user('s')} MATCH (d:Statement)-[r:HAS_PRECEDENT]->(s) WHERE r.method = 'similar' "
    "SET d.precedentCheckedAt = null DELETE r"
)
LEARNED_DECISIONS_UNLINK = scoped(
    f"MATCH (s:Statement)-[r]->() WHERE s.id IN $ids AND s:Decision AND s.origin = {_LEARN_ORIGIN} "
    f"AND {_in_user('s')} AND type(r) IN ['GROUNDED_IN', 'GOVERNED_BY', 'ABOUT', 'CHOSE', 'REJECTED', 'HAS_PRECEDENT'] "
    "AND (type(r) <> 'HAS_PRECEDENT' OR r.method = 'similar') DELETE r"
)
LEARNED_DECISIONS_RECHECK = scoped(
    f"MATCH (s:Statement) WHERE s.id IN $ids AND s:Decision AND s.origin = {_LEARN_ORIGIN} AND {_in_user('s')} "
    "SET s.precedentCheckedAt = null"
)
DECISION_RULES_WRITE = (
    "UNWIND $links AS row MATCH (d:Statement {id: row.decisionId}), (r:Statement {id: row.ruleId}) "
    f"WHERE d:Decision AND r:{v1.RULE_LABEL} MERGE (d)-[:GOVERNED_BY]->(r)"
)
CHOSE_WRITE = (
    "UNWIND $links AS row MATCH (s:Statement {id: row.statementId}), (e:Entity {id: row.entityId}) "
    "MERGE (s)-[:CHOSE]->(e)"
)
REJECTED_WRITE = (
    "UNWIND $links AS row MATCH (s:Statement {id: row.statementId}), (e:Entity {id: row.entityId}) "
    "MERGE (s)-[:REJECTED]->(e)"
)
# The precedent pass: the scope's decisions not checked yet, oldest first.
_DECISIONS_UNCHECKED = (
    "MATCH (d:Statement) WHERE {where} AND d:Decision AND d.precedentCheckedAt IS NULL "
    "RETURN d.id AS id, d.embedding AS embedding, d.saidAt AS saidAt, d.traceId AS traceId ORDER BY saidAt, id"
)
DECISIONS_UNCHECKED_USER = _DECISIONS_UNCHECKED.format(where="d.userId = $userId")
DECISIONS_UNCHECKED_SHARED = _DECISIONS_UNCHECKED.format(where="d.userId IS NULL")
# Candidate precedents of one decision; the caller keeps earlier ones of another trace. A
# decision reconciliation closed (a later one replaced it) is no precedent.
_DECISION_PRECEDENT_SEARCH = (
    "CYPHER 25 MATCH (s:Statement) "
    "SEARCH s IN (VECTOR INDEX idx_statement_embedding FOR $embedding WHERE {where} LIMIT $fetch) SCORE AS score "
    "WHERE s:Decision AND s.id <> $id "
    "AND NOT EXISTS {{ MATCH (s)-[x:SUPERSEDED_BY]->(:Statement) WHERE x.closed = true }} "
    "RETURN s.id AS id, s.saidAt AS saidAt, s.traceId AS traceId, score "
    "ORDER BY score DESC, id LIMIT $k"
)
DECISION_PRECEDENT_SEARCH_USER = _DECISION_PRECEDENT_SEARCH.format(where="s.userId = $userId")
DECISION_PRECEDENT_SEARCH_SHARED = _DECISION_PRECEDENT_SEARCH.format(where="s.userId IS NULL")
PRECEDENTS_WRITE = scoped(
    f"UNWIND $rows AS row MATCH (d:Statement {{id: row.id}}) WHERE d:Decision AND {_in_user('d')} "
    "SET d.precedentCheckedAt = $now "
    "WITH d, row WHERE row.precedentId IS NOT NULL "
    f"MATCH (p:Statement {{id: row.precedentId}}) WHERE p:Decision AND {_in_user('p')} "
    "MERGE (d)-[r:HAS_PRECEDENT]->(p) SET r.score = row.score, r.method = 'similar'"
)

# Later-run counts on a skill's current version, and the scope's calls of these tools.
SKILL_VERSION_COUNTS_WRITE = (
    "UNWIND $rows AS row MATCH (sv:SkillVersion {id: row.versionId}) "
    "SET sv.laterSuccesses = row.laterSuccesses, sv.laterFailures = row.laterFailures, sv.checkedAt = $now"
)
TOOLS_KNOWN = "UNWIND $tools AS name OPTIONAL MATCH (t:Tool {toolName: name}) RETURN name, t IS NOT NULL AS known ORDER BY name"
_GROUNDING_TOOL_CALLS = (
    "MATCH (rt:ReasoningTrace)-[:HAS_STEP]->(:AgentStep)-[:USED_TOOL]->(tc:ToolCall) "
    "WHERE {where} AND tc.toolName IN $tools "
    "RETURN tc.id AS id, tc.toolName AS toolName, tc.createdAt AS createdAt, tc.status AS status ORDER BY id"
)
GROUNDING_TOOL_CALLS_USER = _GROUNDING_TOOL_CALLS.format(where="rt.userId = $userId")
GROUNDING_TOOL_CALLS_SHARED = _GROUNDING_TOOL_CALLS.format(where="rt.userId IS NULL")

# forget() (ADR 0100): the scope's learned skills, whatever `learn.enabled` says. All of the
# scope user's, or, with a conversation in the scope, those with a version distilled from a
# trace of it. NAMS's skills (no origin) are never matched.
_FORGET_SKILL = (
    f"sk.origin = {_LEARN_ORIGIN} AND {_in_user('sk')} AND ($conversationId IS NULL OR EXISTS {{ "
    "MATCH (sk)-[:HAS_VERSION]->(:SkillVersion)-[:DISTILLED_FROM]->(rt:ReasoningTrace) "
    f"WHERE rt.conversationId = $conversationId AND {_in_user('rt')} }})"
)


def _delete_skill_parts(relationship: str, label: str) -> str:
    return (
        f"MATCH (sk:Skill)-[:HAS_VERSION]->(:SkillVersion)-[:{relationship}]->(p:{label}) WHERE {_FORGET_SKILL} "
        "WITH DISTINCT p"
    )


_DELETE_SCOPE_SKILL_STEPS = ForgetStep(
    _delete_skill_parts("HAS_STEP", "SkillStep"),
    "p", "DETACH DELETE p", scoped_match=True,
)
DELETE_SCOPE_SKILL_STEPS = _DELETE_SCOPE_SKILL_STEPS.statement
_DELETE_SCOPE_SKILL_COMPONENTS = ForgetStep(
    _delete_skill_parts("HAS_COMPONENT", "SkillComponent"),
    "p", "DETACH DELETE p", scoped_match=True,
)
DELETE_SCOPE_SKILL_COMPONENTS = _DELETE_SCOPE_SKILL_COMPONENTS.statement
# The skill and its versions in one statement: a later statement could no longer find the
# skill through versions that are gone.
_DELETE_SCOPE_SKILLS = ForgetStep(
    f"MATCH (sk:Skill) WHERE {_FORGET_SKILL} "
    "OPTIONAL MATCH (sk)-[:HAS_VERSION]->(sv:SkillVersion) "
    "WITH collect(DISTINCT sk) + collect(DISTINCT sv) AS doomed UNWIND doomed AS n",
    "n", "DETACH DELETE n", scoped_match=True,
    owners=(RevisionOwner("Skill", _rewrite(_rewrite(_FORGET_SKILL, "sk.", "owner.", count=3), "(sk)", "(owner)"), versions=True),
            RevisionOwner("SkillVersion", f"EXISTS {{ MATCH (sk:Skill)-[:HAS_VERSION]->(owner) WHERE {_FORGET_SKILL} }}")),
)
DELETE_SCOPE_SKILLS = _DELETE_SCOPE_SKILLS.statement

# Before the conversation's messages go: their ids leave every relation's sourceMessages
# (the relation stays, with an empty list when every source was forgotten).
FORGET_RELATION_SOURCES = scoped(
    f"MATCH (m:Message) WHERE $conversationId IS NOT NULL AND {_in_user('m')} AND m.conversationId = $conversationId "
    "WITH collect(m.id) AS gone WHERE size(gone) > 0 "
    f"MATCH (s:Entity)-[r]->(:Entity) WHERE {_in_user('s')} AND r.sourceMessages IS NOT NULL "
    "AND any(x IN r.sourceMessages WHERE x IN gone) "
    "SET r.sourceMessages = [x IN r.sourceMessages WHERE NOT x IN gone]"
)


def _forget_mention_counts(tombstones: str) -> str:
    """Before the conversation's messages go: each live entity they mention, directly or
    through a tombstone, gets the count MENTION_COUNTS_WRITE would give it once they are
    gone (the distinct messages of other conversations that mention it or a tombstone)."""
    return (
        f"MATCH (m:Message)-[:MENTIONS]->(x:Entity) WHERE $conversationId IS NOT NULL AND {_in_user('m')} "
        "AND m.conversationId = $conversationId "
        "WITH DISTINCT coalesce(x.mergedInto, x.id) AS entityId "
        f"MATCH (e:Entity {{id: entityId}}) WHERE {_in_user('e')} "
        "OPTIONAL MATCH (m1:Message)-[:MENTIONS]->(e) WHERE coalesce(m1.conversationId, '') <> $conversationId "
        "WITH e, collect(DISTINCT m1.id) AS own "
        f"OPTIONAL MATCH (t:Entity) WHERE {tombstones} AND t.mergedInto = e.id "
        "OPTIONAL MATCH (m2:Message)-[:MENTIONS]->(t) WHERE coalesce(m2.conversationId, '') <> $conversationId "
        "WITH e, own, collect(DISTINCT m2.id) AS viaTombstones "
        "SET e.mentionCount = size(reduce(acc = own, i IN viaTombstones | CASE WHEN i IN acc THEN acc ELSE acc + i END))"
    )


FORGET_MENTION_COUNTS_USER = scoped(_forget_mention_counts("t.userId = $userId"))
FORGET_MENTION_COUNTS_SHARED = scoped(_forget_mention_counts("t.userId IS NULL"))

# A retained statement may contain the erased source in its history even
# though another source still supports the searchable head.
_CUT_HISTORY = (
    "WITH DISTINCT s OPTIONAL MATCH (s)-[:EARLIER_REVISION]->(prior:MemoryRevision) "
    "DETACH DELETE prior REMOVE s.conflictId WITH DISTINCT s "
)

# Transactional deletes and their owner reads share the selection. Never
# recover a read by removing the write clauses from a finished statement.
TRANSACTION_TARGETS: dict[str, tuple[str, str]] = {}


def _delete_statements(sources: str, condition: str) -> str:
    # Every affected statement loses its history, even if its head survives.
    statement = scoped(sources + _CUT_HISTORY + condition + "DETACH DELETE s")
    TRANSACTION_TARGETS[statement] = (sources + "WITH DISTINCT s " + condition, "s")
    return statement


def _delete_drawn(match: str, target: str) -> str:
    statement = match + delete_with_revisions(target)
    TRANSACTION_TARGETS[statement] = (match, target)
    return statement


# Start from indexed source keys. A whole-memory deletion takes precedence
# over any revision reached through the same or another provenance link.
_CUT_TARGETS = (
    "WITH DISTINCT s MATCH (s)-[:EARLIER_REVISION]->(prior:MemoryRevision) "
    "RETURN s.identifier AS identifier, s.space AS space, prior.rev AS revision"
)
_STATEMENT_SOURCES = ("Message", "AgentStep", "ToolCall", "ReasoningTrace", "Statement")
FORGET_CONVERSATION_HISTORY = scoped(" UNION ALL ".join(
    f"MATCH (x:{label} {{conversationId:$conversationId}})<-[:GROUNDED_IN|EXTRACTED_FROM]-(s:Statement) "
    f"WHERE {_in_user('s')} " + _CUT_TARGETS for label in _STATEMENT_SOURCES
))
DELETE_MESSAGE_HISTORY = scoped(
    "MATCH (m:Message {id:$messageId})<-[:GROUNDED_IN|EXTRACTED_FROM]-(s:Statement) "
    f"WHERE {_in_user('s')} AND {_in_user('m')} " + _CUT_TARGETS
)

# Before the conversation's messages, steps and calls go (all carry its conversationId): a
# verbatim rule grounded in one of them and in nothing outside the conversation was copied
# only from what is forgotten. All statements losing a source lose earlier revisions too.
FORGET_CONVERSATION_RULES = _delete_statements(
    f"MATCH (s:Statement)-[:GROUNDED_IN|EXTRACTED_FROM]->(x) WHERE $conversationId IS NOT NULL AND {_in_user('s')} "
    "AND x.conversationId = $conversationId ",
    f"WHERE s:{v1.RULE_LABEL} AND NOT EXISTS {{ MATCH (s)-[:GROUNDED_IN]->(y) "
    "WHERE y.conversationId IS NULL OR y.conversationId <> $conversationId } ",
)

# Before the conversation's summaries go: the user-level reflections drawn from them, a
# period directly, a recurring reflection through a period (ADR 0101).
FORGET_DRAWN_USER_REFLECTIONS = scoped(_delete_drawn(
    f"MATCH (c:Conversation) WHERE $conversationId IS NOT NULL AND {_in_user('c')} AND c.id = $conversationId "
    "MATCH (c)-[:HAS_OBSERVATION|HAS_REFLECTION]->(x)<-[:GROUNDED_IN*1..2]-(r:Reflection) "
    "WHERE r.conversationId IS NULL AND r.userId IS NOT NULL AND r.userId = c.userId "
    "AND (r.space IS NULL OR NOT r.space STARTS WITH 'agent:') "
    "WITH DISTINCT r ", "r",
))


# Resolve the session identity and all exact grants in one seek per distinct id.
RETIRED_AGENTS = (
    "UNWIND $agentIds AS id MATCH (a:Agent {id: id}) WITH a WHERE a.status = 'deleted' RETURN a.id AS id"
)


# Flush commits a window with its cursor. Compare progress under the same user
# lock, before deleting any dependencies. A claim alone is not progress.
_ERASE_PROGRESS = (
    "UNWIND $cursorIds AS id MATCH (p:PipelineMeta {id:id, workspaceId:''}) "
    f"WHERE {_in_user('p')} AND p.conversationId=$conversationId "
    "AND (p.throughIndex IS NOT NULL OR p.unitState IS NOT NULL) "
    "WITH p ORDER BY p.id "
    "WITH {id:p.id, position:coalesce(p.throughIndex,-1), last:coalesce(p.throughId,''), "
    "total:coalesce(p.throughCount,0), state:coalesce(p.unitState,'')} AS checkpoint "
)
ERASE_PROGRESS = scoped(_ERASE_PROGRESS + "RETURN checkpoint")
_CHECK_PROGRESS = _ERASE_PROGRESS + "WITH collect(checkpoint) AS progress "
ERASE_PROGRESS_GUARD = scoped(
    _CHECK_PROGRESS + "WITH CASE WHEN progress=$stageProgress THEN 'committed' ELSE 'changed' END AS outcome RETURN outcome"
)
DELETE_MESSAGE_GUARD = scoped(
    _CHECK_PROGRESS + _LOCK_SUMMARY_INPUTS +
    "WITH CASE WHEN progress=$stageProgress AND (" + _SAME_SUMMARY_INPUTS + ") "
    "THEN 'committed' ELSE 'changed' END AS outcome RETURN outcome"
)
ERASE_STATEMENT_HEAD_GUARD = scoped(
    "MATCH (s:Statement {identifier:$identifier}) SET s.rev=s.rev WITH s WHERE s.rev=$rev AND s.space=$space "
    "WITH CASE WHEN count(s)=1 THEN 'committed' ELSE 'changed' END AS outcome RETURN outcome", exact=True,
)


# A whole-user forget is hidden by one small PipelineMeta job before its statements run. The
# existing (id, workspaceId) uniqueness constraint serves both the lookup and the job write.
FORGET_ADMISSION = (
    "MATCH (j:PipelineMeta {id: $jobId, workspaceId: ''}) "
    "RETURN j.nextStatement AS nextStatement, j.erasedAt AS erasedAt"
)
FORGET_WRITE_ADMISSION = FORGET_ADMISSION + ", coalesce(j.eraseGeneration,0) AS generation"
FORGET_JOB = (
    "MATCH (j:PipelineMeta {id: $jobId, workspaceId: ''}) WHERE j.nextStatement IS NOT NULL RETURN j.nextStatement AS nextStatement"
)
# Serialize publication with the moment a bounded erase becomes visible,
# including across Memory instances. An older store may have no origin row.
_FORGET_LOCK = (
    "OPTIONAL MATCH (origin:PipelineMeta {id:'store', workspaceId:''}) "
    "FOREACH (_ IN CASE WHEN origin IS NULL THEN [] ELSE [1] END | SET origin.id=origin.id) "
    "WITH origin "
)
FORGET_PUBLICATION_GUARD = _FORGET_LOCK + (
    f"OPTIONAL MATCH (p:PipelineMeta {{id:'{_PUBLICATION_PREFIX}'+$jobId, workspaceId:''}}) "
    "WITH CASE WHEN p IS NULL THEN 'committed' ELSE 'publishing' END AS outcome RETURN outcome"
)
FORGET_JOB_START = _FORGET_LOCK + (
    "MERGE (j:PipelineMeta {id: $jobId, workspaceId: ''}) "
    "SET j.eraseGeneration=coalesce(j.eraseGeneration,0) + CASE WHEN j.nextStatement IS NULL THEN 1 ELSE 0 END, "
    "j.nextStatement = coalesce(j.nextStatement, 0)"
)
FORGET_JOB_START_REQUEST = _FORGET_LOCK + (
    "MERGE (j:PipelineMeta {id:$jobId, workspaceId:''}) SET j.id=j.id WITH j "
    "WHERE coalesce(j.eraseGeneration,0) + CASE WHEN j.nextStatement IS NULL THEN 1 ELSE 0 END = $jobGeneration "
    "SET j.eraseGeneration=$jobGeneration, j.nextStatement=coalesce(j.nextStatement,0) "
    "FOREACH (_ IN CASE WHEN j.eraseRequestedAt IS NULL THEN [1] ELSE [] END | "
    "SET j.eraseRequestedAt=$at, j.eraseRequestedReason=$reason, "
    "j.eraseRequestedBy=$by, j.eraseRequestedByKind=$byKind)"
)
FORGET_JOB_REQUEST = (
    "MATCH (j:PipelineMeta {id:$jobId, workspaceId:''}) WHERE j.nextStatement IS NOT NULL "
    "AND coalesce(j.eraseGeneration,0)=$jobGeneration "
    "RETURN j.eraseRequestedAt AS at, j.eraseRequestedReason AS reason, "
    "j.eraseRequestedBy AS by, j.eraseRequestedByKind AS by_kind"
)
FORGET_JOB_ADVANCE = (
    "MATCH (j:PipelineMeta {id: $jobId, workspaceId: ''}) WHERE j.nextStatement IS NOT NULL "
    "SET j.erasePage = coalesce(j.erasePage, 0) + 1, "
    "j.nextStatement = CASE WHEN $nextStatement > j.nextStatement THEN $nextStatement ELSE j.nextStatement END"
)
FORGET_JOB_PAGE = (
    "MATCH (j:PipelineMeta {id:$jobId, workspaceId:''}) WHERE j.nextStatement IS NOT NULL "
    "AND coalesce(j.eraseGeneration,0)=$jobGeneration RETURN coalesce(j.erasePage,0) AS page"
)
FORGET_JOB_PAGE_GUARD = (
    "OPTIONAL MATCH (j:PipelineMeta {id:$jobId, workspaceId:''}) "
    "WITH CASE WHEN j IS NOT NULL AND coalesce(j.erasePage,0)=$erasePage "
    "THEN 'committed' ELSE 'changed' END AS outcome RETURN outcome"
)
FORGET_IMPORT_EVIDENCE = (
    "MERGE (j:PipelineMeta {id:$jobId, workspaceId:''}) SET j.id=j.id WITH j "
    "WHERE j.erasedAt IS NULL OR j.erasedAt < $at SET j.erasedAt=$at, j.erasureReason=$reason"
)
_FINISH_ERASURE = (
    "SET j.erasedAt=CASE WHEN j.erasedAt > at THEN j.erasedAt ELSE at END, "
    "j.erasureReason=reason, j.erasedBy=actor, j.erasedByKind=actorKind "
    "REMOVE j.nextStatement, j.erasePage, j.eraseRequestedAt, j.eraseRequestedReason, j.eraseRequestedBy, j.eraseRequestedByKind"
)
FORGET_JOB_DELETE = (
    "MERGE (j:PipelineMeta {id:$jobId, workspaceId:''}) "
    "WITH j, $at AS at, $reason AS reason, $by AS actor, $byKind AS actorKind " + _FINISH_ERASURE
)
WIPE_FINISH_ERASURES = (
    f"MATCH (j:PipelineMeta) WHERE j.workspaceId='' AND j.id STARTS WITH '{_ERASURE_PREFIX}' "
    "AND j.nextStatement IS NOT NULL "
    "WITH j, $now AS at, coalesce(j.eraseRequestedReason,'user_request') AS reason, "
    "j.eraseRequestedBy AS actor, j.eraseRequestedByKind AS actorKind " + _FINISH_ERASURE
)
FORGET_JOBS = (
    f"MATCH (j:PipelineMeta) WHERE j.workspaceId = '' AND j.id STARTS WITH '{_ERASURE_PREFIX}' AND j.nextStatement IS NOT NULL RETURN j.id AS id"
)


FORGET_JOBS_PAGE = (
    f"MATCH (j:PipelineMeta) WHERE j.workspaceId = '' AND j.id STARTS WITH '{_ERASURE_PREFIX}' AND j.nextStatement IS NOT NULL "
    "AND ($after IS NULL OR j.id > $after) RETURN j.id AS id, coalesce(j.eraseGeneration,0) AS generation "
    "ORDER BY id LIMIT $limit"
)
FORGET_JOB_GUARD = (
    "OPTIONAL MATCH (j:PipelineMeta {id:$jobId, workspaceId:''}) "
    "FOREACH (_ IN CASE WHEN j IS NULL THEN [] ELSE [1] END | SET j.id=j.id) "
    "WITH CASE WHEN j.nextStatement IS NOT NULL AND coalesce(j.eraseGeneration,0)=$jobGeneration "
    "THEN 'committed' ELSE 'superseded' END AS outcome RETURN outcome"
)


def user_forget_steps() -> tuple[ForgetStep, ...]:
    """Durable order: pending jobs store an index into this sequence."""
    return (
        _DELETE_SCOPE_SKILL_STEPS, _DELETE_SCOPE_SKILL_COMPONENTS, _DELETE_SCOPE_SKILLS,
        _DELETE_SCOPE_TOOL_CALLS, _DELETE_SCOPE_STEPS, _DELETE_SCOPE_TRACES, _DELETE_SCOPE_MESSAGES,
        _DELETE_SCOPE_STATEMENTS, _DELETE_SCOPE_ALIASES, _DELETE_USER_ALIASES, _DELETE_SCOPE_ENTITIES,
        _DELETE_SCOPE_SUMMARIES, _DELETE_SCOPE_USER_REFLECTIONS, _DELETE_SCOPE_CONVERSATIONS,
        _DELETE_SCOPE_CURSORS, _DELETE_SCOPE_COMMUNITIES, *_ANALYSIS_FORGET_STEPS,
    )


def forget_statements(scope: Scope) -> tuple[str, ...]:
    """What `Memory.forget(scope)` sends, in order: one fixed list per shape of scope, whatever
    the configuration (ADR 0100). A conversation's list runs in one transaction; a whole user's
    uses the bounded forms of the same operations. A feature that writes something
    these lists would leave adds its statement here in the same change. Every
    statement is sent with the scope's parameters and `conversationFound`
    (FORGET_CONVERSATION_FOUND); a statement that resets something of the whole user when a
    conversation is forgotten checks it (`_FORGET_FOUND`), and one added later should too."""
    skills = (DELETE_SCOPE_SKILL_STEPS, DELETE_SCOPE_SKILL_COMPONENTS, DELETE_SCOPE_SKILLS)
    # The graph analyses' results for the scope's user (analysis records, salience, structural
    # vectors and edges, paths; ADR 0105) come last in both lists: with a conversation the user's
    # whole set goes, so the next flush computes it without the conversation. ANALYSIS_FORGET is
    # read at call time because each analysis's section further down this module extends it.
    if scope.conversation_id is None:
        return tuple(step.statement for step in user_forget_steps())
    return (*skills, FORGET_RELATION_SOURCES,
            for_user(scope, user=FORGET_MENTION_COUNTS_USER, shared=FORGET_MENTION_COUNTS_SHARED),
            FORGET_CONVERSATION_RULES, DELETE_SCOPE_TOOL_CALLS, DELETE_SCOPE_STEPS, DELETE_SCOPE_TRACES,
            DELETE_SCOPE_MESSAGES, DELETE_SCOPE_STATEMENTS, DELETE_SCOPE_ALIASES, DELETE_USER_ALIASES, DELETE_SCOPE_ENTITIES,
            FORGET_DRAWN_USER_REFLECTIONS, DELETE_SCOPE_SUMMARIES, DELETE_SCOPE_CONVERSATIONS,
            for_user(scope, user=RECONCILE_UNTIL_REPAIR_USER, shared=RECONCILE_UNTIL_REPAIR_SHARED),
            FORGET_RETENTION_COVERS,  # retention (defined with the retention statements below)
            DELETE_SCOPE_CURSORS, CLEAR_SCOPE_COMMUNITY_SUMMARIES, *ANALYSIS_FORGET)


# --- Procedural memory: recall_procedures --------------------------------------------------
#
# Both skill legs filter by user and publication status after the index and over-fetch ($fetch).

_SKILL_FIELDS = (*_props("sk", "id", "name", "description"), ("versionId", "sk.publishedVersionId"),
                 *_props("sk", "userId"))
# The vector leg in the paged shape too (ADR 0258): with the index's page size it is crowded by the
# one rule the fulltext legs follow (`search.page_crowded`), and reads deeper by itself.
RECALL_SKILL_VECTOR_PAGED = scoped(_paged(
    "sk", "Skill", "VECTOR INDEX idx_skill_embedding FOR $embedding",
    f"{_in_user('sk')} AND sk.status = 'published'", _SKILL_FIELDS, order="score DESC, sk.id",
))
RECALL_SKILL_FULLTEXT_PAGED = scoped(_fulltext_paged(
    "sk", "Skill", "idx_skill_fulltext", f"{_in_user('sk')} AND sk.status = 'published'",
    _SKILL_FIELDS, order="score DESC, sk.id",
))

# Each fulltext statement and the fulltext index it queries: a keyword query is cut to what its
# index accepts (`checks.term_limits`), on the read path (`search.fulltext_leg`) and in the
# write stages' lookups. Every statement that queries a fulltext index is here
# (tests/test_query_conformance.py checks it, and that each statement names its index).
FULLTEXT_INDEX_OF: dict[str, str] = {
    REVIEW_WORKSPACE_ITEM: "idx_sameas_itemid_ft",
    REVIEW_USER_ITEM: "idx_sameas_itemid_ft",
    MESSAGE_FULLTEXT_PAGED: "idx_message_fulltext",
    STATEMENT_FULLTEXT_PAGED: "idx_statement_fulltext",
    CURRENT_STATEMENT_FULLTEXT_PAGED: "idx_statement_fulltext",
    CONTEXT_STATEMENT_FULLTEXT_PAGED: "idx_statement_fulltext",
    ENTITY_FULLTEXT_PAGED: "idx_entity_fulltext",
    TRACE_FULLTEXT_PAGED: "idx_reasoningtrace_task_fulltext",
    CONTEXT_TRACES_FULLTEXT_PAGED: "idx_reasoningtrace_task_fulltext",
    CONTEXT_TRACES_FULLTEXT_JUDGED_PAGED: "idx_reasoningtrace_task_fulltext",
    RECALL_SKILL_FULLTEXT_PAGED: "idx_skill_fulltext",
    DECISION_FULLTEXT_PAGED: "idx_statement_fulltext",
    # The write stages' lookups, one row per hit: resolve's candidates, learn's decision entities,
    # reconcile's fulltext lane.
    RESOLVE_FULLTEXT_CANDIDATES: "idx_entity_fulltext",
    ENTITY_FULLTEXT_SEARCH: "idx_entity_fulltext",
    CONTEXT_STATEMENT_FULLTEXT_SEARCH: "idx_statement_fulltext",
}
# The steps of these versions, each with the traces its GROUNDED_IN targets belong to.
RECALL_SKILL_STEPS = (
    "MATCH (sv:SkillVersion)-[:HAS_STEP]->(st:SkillStep) WHERE sv.id IN $versionIds "
    "OPTIONAL MATCH (st)-[:GROUNDED_IN]->(a:AgentStep) "
    "WITH sv, st, collect(a.traceId) AS fromSteps "
    "OPTIONAL MATCH (st)-[:GROUNDED_IN]->(:ToolCall)<-[:USED_TOOL]-(b:AgentStep) "
    "WITH sv, st, fromSteps, collect(b.traceId) AS fromCalls "
    "RETURN sv.id AS versionId, st.id AS id, st.position AS position, st.name AS name, "
    "st.description AS description, st.tool AS tool, fromSteps + fromCalls AS groundedTraces "
    "ORDER BY versionId, position, id"
)
RECALL_SKILL_COMPONENTS = (
    "MATCH (sv:SkillVersion)-[:HAS_COMPONENT]->(sc:SkillComponent) WHERE sv.id IN $versionIds "
    "RETURN sv.id AS versionId, sc.id AS id, sc.claimId AS claimId, sc.kind AS kind, sc.content AS content "
    "ORDER BY versionId, claimId, id"
)
RECALL_SKILL_MEMBERS = (
    "MATCH (sv:SkillVersion)-[:DISTILLED_FROM]->(rt:ReasoningTrace) WHERE sv.id IN $versionIds "
    "RETURN sv.id AS versionId, rt.id AS traceId, rt.success AS success, rt.startedAt AS startedAt, "
    "sv.laterSuccesses AS laterSuccesses, sv.laterFailures AS laterFailures "
    "ORDER BY versionId, startedAt, traceId"
)
# What these statements (rules, decisions) point at: their sources, rules and precedents.
RECALL_STATEMENT_LINKS = scoped(
    f"MATCH (s:Statement)-[r]->(x) WHERE s.id IN $ids AND {_in_user('s')} AND type(r) IN $types "
    "RETURN s.id AS statementId, type(r) AS type, x.id AS targetId, x.text AS targetText, r.method AS method, "
    "r.score AS score, x.createdAt AS createdAt ORDER BY statementId, type, targetId"
)
RECALL_DECISIONS = scoped(
    f"MATCH (s:Statement) WHERE s.id IN $ids AND s:Decision AND {_in_user('s')} "
    "RETURN s.id AS id, s.text AS text, s.chosen AS chosen, s.alternatives AS alternatives, s.reason AS reason, "
    "s.outcome AS outcome ORDER BY id"
)


# --- ADR 0098: decisions recorded by a caller -------------------------------------------
#
# Every user-level read filters on the
# scope's user; DECISION_EXISTING alone does not, because it must tell a free id from one
# another user holds, and it returns only labels, owner and the write-stage markers.

DECISION_EXISTING = (
    "MATCH (s:Statement {id: $id}) OPTIONAL MATCH (s)-[e:EXTRACTED_FROM]->(:Message) "
    "WITH s, count(e) AS distilled "
    "RETURN labels(s) AS labels, s.userId AS userId, s.space AS space, s.boundUserId AS boundUserId, s.origin AS origin, distilled"
)
OWNED_MESSAGES = scoped(f"MATCH (m:Message) WHERE m.id IN $ids AND {_in_user('m')} RETURN m.id AS id")
OWNED_STATEMENTS = scoped(
    f"MATCH (s:Statement) WHERE s.id IN $ids AND {_in_user('s')} RETURN s.id AS id, labels(s) AS labels"
)
OWNED_AGENT_STEPS = scoped(
    f"MATCH (rt:ReasoningTrace)-[:HAS_STEP]->(s:AgentStep) WHERE s.id IN $ids AND {_in_user('rt')} "
    "RETURN DISTINCT s.id AS id"
)
OWNED_TOOL_CALLS = scoped(
    "MATCH (rt:ReasoningTrace)-[:HAS_STEP]->(:AgentStep)-[:USED_TOOL]->(tc:ToolCall) "
    f"WHERE tc.id IN $ids AND {_in_user('rt')} RETURN DISTINCT tc.id AS id"
)
OWNED_ENTITIES = scoped(
    f"MATCH (e:Entity) WHERE e.id IN $ids AND {_in_user('e')} RETURN e.id AS id, e.mergedInto AS mergedInto"
)
# Guarded so that only a Decision of the scope's user that no write stage wrote is touched.
_RECORDABLE = "d:Decision AND {user} AND d.origin IS NULL AND NOT EXISTS {{ MATCH (d)-[:EXTRACTED_FROM]->(:Message) }}"
_RECORDABLE_D = _RECORDABLE.format(user=_in_user("d"))
DECISION_RECORD = scoped(
    "MERGE (d:Statement {id: $id}) ON CREATE SET d:Decision, d.userId = $userId, d.space = coalesce($props.space, 'user:' + $userId, 'org:'), d.saidAt = $now "
    f"WITH d WHERE {_RECORDABLE_D} {identity.update('d', 'Decision')}SET d += $props"
)
# set_decision_outcome: the outcome alone, of a decision the scope recorded. (`WITH d` before the
# guard: with the guard on the MATCH, Relate plans a label scan.)
DECISION_OUTCOME_SET = scoped(
    f"MATCH (d:Statement {{id: $id}}) WITH d WHERE {_RECORDABLE_D} "
    + identity.update("d", "Decision", changed=identity.differs("d.outcome", "$outcome"))
    + "SET d.outcome = $outcome, d.updatedAt = $now"
)
DECISION_UNLINK_OWN = scoped(
    f"MATCH (d:Statement {{id: $id}})-[r]->() WHERE {_RECORDABLE_D} "
    "AND type(r) IN ['GROUNDED_IN', 'ABOUT', 'GOVERNED_BY', 'HAS_PRECEDENT'] DELETE r"
)
# The 'similar' precedents learn linked to this decision: its text may have changed, so
# the decisions they came from are checked again. Explicit links into it stay.
DECISION_UNLINK_FOLLOWERS = scoped(
    f"MATCH (x:Statement)-[r:HAS_PRECEDENT]->(d:Statement {{id: $id}}) WHERE {_RECORDABLE_D} "
    "AND r.method = 'similar' SET x.precedentCheckedAt = null DELETE r"
)
STATEMENT_GROUNDING_TO_MESSAGE = _grounding_write("Statement", "Message")
STATEMENT_GROUNDING_TO_STATEMENT = _grounding_write("Statement", "Statement")
# A recorded decision's based_on, by the target's label.
RECORDED_DECISION_GROUNDING_WRITE = {
    "Message": STATEMENT_GROUNDING_TO_MESSAGE,
    "Statement": STATEMENT_GROUNDING_TO_STATEMENT,
    "AgentStep": STATEMENT_GROUNDING_TO_AGENTSTEP,
    "ToolCall": STATEMENT_GROUNDING_TO_TOOLCALL,
}
DECISION_EXPLICIT_PRECEDENT_WRITE = scoped(
    "MATCH (d:Statement {id: $id}), (p:Statement {id: $precedentId}) "
    f"WHERE d:Decision AND p:Decision AND {_in_user('d')} AND {_in_user('p')} "
    "MERGE (d)-[r:HAS_PRECEDENT]->(p) SET r.method = 'explicit', r.score = null"
)
_DECISION_ROW = (
    "RETURN s.id AS id, s.text AS text, s.chosen AS chosen, s.alternatives AS alternatives, s.saidAt AS saidAt, "
    "s.reason AS reason, s.outcome AS outcome, s.status AS status, s.conversationId AS conversationId, "
    "s.userId AS userId, s.traceId AS traceId, s.origin AS origin, s.identifier AS identifier, s.rev AS rev ORDER BY id"
)
DECISIONS_BY_ID = scoped(
    f"MATCH (s:Statement) WHERE s.id IN $ids AND s:Decision AND {_in_user('s')} " + _DECISION_ROW
)
# Their precedents and rules, as flat rows joined in Python (Decision.from_row).
DECISION_LINKS = scoped(
    f"MATCH (s:Statement)-[r]->(x:Statement) WHERE s.id IN $ids AND s:Decision AND {_in_user('s')} "
    "AND type(r) IN ['HAS_PRECEDENT', 'GOVERNED_BY'] "
    "RETURN s.id AS decisionId, type(r) AS type, x.id AS targetId, r.method AS method, r.score AS score "
    "ORDER BY decisionId, type, targetId"
)


# --- Entity anchors, standing-statement pages, skill version ids, structural and path embeddings
#
# `context.anchor_names`: the live entities a run of the query's words names exactly,
# through the range indexes on Entity.normName and Alias.norm (schema version 1, no change).
ANCHOR_NORM_ENTITIES = scoped(
    f"MATCH (x:Entity) WHERE x.normName IN $norms AND {_in_user('x')} "
    + _rewrite(_LIVE_ENTITY, "{source}", "x.normName AS norm")
    + "RETURN DISTINCT norm, e.id AS id, e.name AS name, e.type AS type"
)
ANCHOR_ALIAS_ENTITIES = scoped(
    f"MATCH (a:Alias)-[:ALIAS_OF]->(x:Entity) WHERE a.norm IN $norms AND {_in_user('x')} "
    + _rewrite(_LIVE_ENTITY, "{source}", "a.norm AS norm")
    + "RETURN DISTINCT norm, e.id AS id, e.name AS name, e.type AS type"
)
# `context.instructions_complete`: the always-on block's further pages, one kind at a
# time past a (saidAt, id) cursor, and then the kind's standing statements with no saidAt.
_STANDING_KIND_PAGE = (
    "MATCH (s:Statement) WHERE {where} AND s:Preference AND coalesce(s.kind, 'preference') = $kind "
    "AND s.saidAt IS NOT NULL AND (s.saidAt < $afterSaidAt OR (s.saidAt = $afterSaidAt AND s.id < $afterId)) "
    f"RETURN {_CONTEXT_STATEMENT_ROW} ORDER BY saidAt DESC, id DESC LIMIT $limit"
)
STANDING_KIND_PAGE_USER = _STANDING_KIND_PAGE.format(where="s.userId = $userId")
STANDING_KIND_PAGE_SHARED = _STANDING_KIND_PAGE.format(where="s.userId IS NULL")
_STANDING_UNDATED_PAGE = (
    "MATCH (s:Statement) WHERE {where} AND s:Preference AND coalesce(s.kind, 'preference') = $kind "
    "AND s.saidAt IS NULL AND ($afterId IS NULL OR s.id < $afterId) "
    f"RETURN {_CONTEXT_STATEMENT_ROW} ORDER BY id DESC LIMIT $limit"
)
STANDING_UNDATED_PAGE_USER = _STANDING_UNDATED_PAGE.format(where="s.userId = $userId")
STANDING_UNDATED_PAGE_SHARED = _STANDING_UNDATED_PAGE.format(where="s.userId IS NULL")
# `learn.linear_history`: the version ids a learned skill already has.
SKILL_VERSION_IDS = scoped(
    "MATCH (sk:Skill)-[:HAS_VERSION]->(sv:SkillVersion) WHERE sk.id IN $skillIds "
    f"AND sk.origin = {_LEARN_ORIGIN} AND {_in_user('sk')} RETURN sk.id AS skillId, sv.id AS versionId "
    "ORDER BY skillId, versionId"
)
# Structural node embeddings:
# `structEmbedding` on the user's messages, statements and live entities and `STRUCT_SIMILAR` edges to
# their nearest, written in one batch per user; read by the `structural` leg and feature. One constant
# per label (and label pair), so that every lookup names its label.
_STRUCT_LABELS = ("Message", "Statement", "Entity")
STRUCT_NODE_COUNT: dict[str, str] = {}
STRUCT_EDGES_DELETE: dict[str, str] = {}
STRUCT_VECTORS_WRITE: dict[str, str] = {}
STRUCT_VECTORS_CLEAR: dict[str, str] = {}
STRUCT_VECTORS_OF: dict[str, str] = {}
STRUCT_EDGES_WRITE: dict[tuple[str, str], str] = {}
STRUCT_NEIGHBOURS: dict[tuple[str, str], str] = {}
for _label in _STRUCT_LABELS:
    _upper = _label.upper()
    STRUCT_NODE_COUNT[_label] = globals()[f"STRUCT_NODE_COUNT_{_upper}"] = (
        f"MATCH (n:{_label}) WHERE n.userId = $userId RETURN count(n) AS n")
    STRUCT_EDGES_DELETE[_label] = globals()[f"STRUCT_EDGES_DELETE_{_upper}"] = (
        f"MATCH (a:{_label})-[r:STRUCT_SIMILAR]->() WHERE a.userId = $userId DELETE r")
    STRUCT_VECTORS_WRITE[_label] = globals()[f"STRUCT_VECTORS_WRITE_{_upper}"] = (
        f"UNWIND $rows AS row MATCH (n:{_label} {{id: row.id}}) WHERE n.userId = $userId SET n.structEmbedding = row.v")
    STRUCT_VECTORS_CLEAR[_label] = globals()[f"STRUCT_VECTORS_CLEAR_{_upper}"] = (
        f"MATCH (n:{_label}) WHERE n.userId = $userId AND n.structEmbedding IS NOT NULL AND NOT n.id IN $ids "
        "REMOVE n.structEmbedding")
    STRUCT_VECTORS_OF[_label] = globals()[f"STRUCT_VECTORS_OF_{_upper}"] = (
        f"MATCH (n:{_label}) WHERE n.id IN $ids AND n.userId = $userId AND n.structEmbedding IS NOT NULL "
        "RETURN n.id AS id, n.structEmbedding AS v ORDER BY id")
    for _other in _STRUCT_LABELS:
        STRUCT_EDGES_WRITE[(_label, _other)] = globals()[f"STRUCT_EDGES_WRITE_{_upper}_{_other.upper()}"] = (
            f"UNWIND $rows AS row MATCH (a:{_label} {{id: row.a}}) WHERE a.userId = $userId "
            f"MATCH (b:{_other} {{id: row.b}}) WHERE b.userId = $userId "
            "MERGE (a)-[r:STRUCT_SIMILAR]->(b) SET r.score = row.score, r.runHash = $runHash")
    STRUCT_NEIGHBOURS[(_label, "message")] = globals()[f"STRUCT_NEIGHBOURS_FROM_{_upper}_TO_MESSAGE"] = scoped(
        f"MATCH (s:{_label})-[r:STRUCT_SIMILAR]->(t:Message) WHERE s.id IN $seedIds AND s.userId = $userId "
        f"AND {_in_user('t')} AND {_in_conversation('t')} RETURN s.id AS seedId, t.id AS id, r.score AS score "
        "ORDER BY seedId, id")
    STRUCT_NEIGHBOURS[(_label, "statement")] = globals()[f"STRUCT_NEIGHBOURS_FROM_{_upper}_TO_STATEMENT"] = scoped(
        f"MATCH (s:{_label})-[r:STRUCT_SIMILAR]->(t:Statement) WHERE s.id IN $seedIds AND s.userId = $userId "
        f"AND {_in_user('t')} RETURN s.id AS seedId, t.id AS id, r.score AS score ORDER BY seedId, id")
del _label, _upper, _other
# forget(Scope(u, c)): the user's text-derived structural results go with the analysis records, so the
# next flush computes them without the forgotten conversation.
_FORGET_USER_STRUCT_EDGES = ForgetStep(
    f"MATCH (a)-[r:STRUCT_SIMILAR]->() WHERE {_FORGET_FOUND} AND (a:Message OR a:Statement OR a:Entity) "
    "AND a.userId = $userId",
    "r", "DELETE r",
)
FORGET_USER_STRUCT_EDGES = _FORGET_USER_STRUCT_EDGES.statement
_FORGET_USER_STRUCT_VECTORS = ForgetStep(
    f"MATCH (n) WHERE {_FORGET_FOUND} AND (n:Message OR n:Statement OR n:Entity) AND n.userId = $userId "
    "AND n.structEmbedding IS NOT NULL",
    "n", "REMOVE n.structEmbedding",
)
FORGET_USER_STRUCT_VECTORS = _FORGET_USER_STRUCT_VECTORS.statement

# Path embeddings.
PATH_ENTITY_NAMES = (
    "MATCH (e:Entity) WHERE e.userId = $userId AND e.id IN $ids RETURN e.id AS id, e.name AS name, e.type AS type ORDER BY id"
)
PATHS_STORED = (
    "MATCH (p:EntityPath) WHERE p.userId = $userId RETURN p.id AS id, p.textHash AS textHash, p.embedding AS embedding "
    "ORDER BY id"
)
PATHS_PRUNE = "MATCH (p:EntityPath) WHERE p.userId = $userId AND NOT p.id IN $keep DETACH DELETE p"
PATHS_WRITE = (
    "UNWIND $paths AS row "
    "MERGE (p:EntityPath {id: row.id}) ON CREATE SET p.userId = $userId, p.space = coalesce('user:' + $userId, 'org:'), p.createdAt = $now "
    "WITH p, row WHERE p.userId = $userId "
    "SET p.method = row.method, p.text = row.text, p.textHash = row.textHash, p.embedding = row.embedding, "
    "p.length = row.length, p.entityIds = row.entityIds, p.weight = row.weight, p.runHash = $runHash, p.updatedAt = $now "
    "WITH p, row UNWIND range(0, size(row.entityIds) - 1) AS i "
    "MATCH (e:Entity {id: row.entityIds[i]}) WHERE e.userId = $userId "
    "MERGE (p)-[link:THROUGH {position: i}]->(e) ON CREATE SET link.id = " + through_id("p", "i")
)
PATHS_THROUGH_ANCHORS = (
    "MATCH (p:EntityPath)-[:THROUGH]->(e:Entity) WHERE p.userId = $userId AND e.userId = $userId "
    "AND (e.id IN $anchorIds OR e.mergedInto IN $anchorIds) "
    "WITH p, count(DISTINCT coalesce(e.mergedInto, e.id)) AS anchors WHERE anchors >= $minAnchors "
    "RETURN p.id AS id, p.entityIds AS entityIds, p.embedding AS embedding, anchors ORDER BY id"
)
PATH_STEP_MESSAGES = scoped(
    "UNWIND $steps AS step "
    "MATCH (m:Message)-[:MENTIONS]->(x:Entity) WHERE (x.id = step[0] OR x.mergedInto = step[0]) "
    f"AND {_in_user('m')} AND {_in_conversation('m')} "
    "MATCH (m)-[:MENTIONS]->(y:Entity) WHERE (y.id = step[1] OR y.mergedInto = step[1]) "
    "RETURN DISTINCT step[0] AS a, step[1] AS b, m.id AS id, m.createdAt AS createdAt ORDER BY a, b, id"
)
PATH_STEP_STATEMENTS = scoped(
    "UNWIND $steps AS step "
    "MATCH (s:Statement)-[:ABOUT]->(x:Entity) WHERE (x.id = step[0] OR x.mergedInto = step[0]) AND " + _in_user("s") + " "
    "MATCH (s)-[:ABOUT]->(y:Entity) WHERE (y.id = step[1] OR y.mergedInto = step[1]) "
    "RETURN DISTINCT step[0] AS a, step[1] AS b, s.id AS id, s.saidAt AS createdAt ORDER BY a, b, id"
)
# forget(): the scope user's paths, for the user and for one of its conversations.
_DELETE_SCOPE_PATHS = ForgetStep(
    f"MATCH (p:EntityPath) WHERE {_FORGET_FOUND} AND p.userId = $userId",
    "p", "DETACH DELETE p",
)
DELETE_SCOPE_PATHS = _DELETE_SCOPE_PATHS.statement

# --- Retention ----------------------------------------------------------------------------------
#
# Not forget: these statements demote and archive a user's messages, distilled statements and
# observations, and bring them back; nothing is deleted. Every read and write of the step filters
# on one user (an observation through its conversation); the shapes are ADR 0113's.

_RETENTION_STATE = (
    "{v}.retention AS state, {v}.retentionReason AS reason, {v}.retentionPolicy AS policy, "
    "{v}.retentionSince AS since, {v}.retentionDecidedAt AS decidedAt, {v}.retentionTouchedAt AS touchedAt, "
    "{v}.retentionRetrievedAt AS retrievedAt, {v}.retentionRetrievals AS retrievals"
)
# The reference of each user: the latest createdAt of its messages.
RETENTION_REFERENCES = (
    "MATCH (m:Message) WHERE m.userId IS NOT NULL "
    "RETURN m.userId AS userId, max(m.createdAt) AS reference, count(m) AS messages ORDER BY userId"
)
RETENTION_REFERENCES_IN_SCOPE = scoped(
    f"MATCH (m:Message) WHERE {_in_user('m')} "
    "RETURN m.userId AS userId, max(m.createdAt) AS reference, count(m) AS messages ORDER BY userId"
)
RETENTION_MESSAGES = (
    "MATCH (m:Message) WHERE m.userId = $userId "
    "RETURN m.id AS id, m.conversationId AS conversationId, m.role AS role, m.createdAt AS createdAt, "
    f"m.salience AS salience, {_RETENTION_STATE.format(v='m')} ORDER BY id"
)
RETENTION_STATEMENTS = (
    "MATCH (s:Statement) WHERE s.userId = $userId "
    "RETURN s.id AS id, labels(s) AS labels, s.kind AS kind, s.text AS text, s.preference AS preference, "
    "s.subject AS subject, s.predicate AS predicate, s.object AS object, s.denial AS denial, s.saidAt AS saidAt, "
    f"s.origin AS origin, s.salience AS salience, {_RETENTION_STATE.format(v='s')} ORDER BY id"
)
RETENTION_STATEMENT_SOURCES = (
    "MATCH (s:Statement)-[:EXTRACTED_FROM]->(m:Message) WHERE s.userId = $userId AND m.userId = $userId "
    "RETURN s.id AS statementId, m.id AS messageId ORDER BY statementId, messageId"
)
RETENTION_SUPERSESSIONS = (
    "MATCH (s:Statement)-[r:SUPERSEDED_BY]->(t:Statement) WHERE s.userId = $userId AND t.userId = $userId "
    "AND r.closed = true RETURN s.id AS earlierId, t.id AS laterId, t.saidAt AS laterSaidAt ORDER BY earlierId, laterId"
)
RETENTION_RESTATES = (
    "MATCH (s:Statement)-[:RESTATES]-(t:Statement) WHERE s.userId = $userId AND t.userId = $userId "
    "RETURN s.id AS id, t.id AS otherId, t.saidAt AS saidAt ORDER BY id, otherId"
)
RETENTION_OBSERVATIONS = (
    "MATCH (c:Conversation)-[:HAS_OBSERVATION]->(o:Observation) WHERE c.userId = $userId AND o.supersededById IS NULL "
    f"RETURN o.id AS id, c.id AS conversationId, o.endTime AS endTime, {_RETENTION_STATE.format(v='o')} ORDER BY id"
)
RETENTION_REFLECTIONS = (
    "MATCH (c:Conversation)-[:HAS_REFLECTION]->(r:Reflection) WHERE c.userId = $userId AND r.supersededById IS NULL "
    "RETURN r.id AS id, c.id AS conversationId, r.sourceObsIds AS sourceObsIds ORDER BY conversationId, id"
)
RETENTION_RECORD_READ = (
    "MATCH (p:PipelineMeta {id: $recordId, workspaceId: ''}) "
    "RETURN p.runConfig AS runConfig, p.runHash AS runHash, p.retentionReads AS reads"
)
RETENTION_RECORD_EXTRA = (
    "MATCH (p:PipelineMeta {id: $recordId, workspaceId: ''}) "
    "SET p.retentionReference = $reference, p.retentionReads = coalesce(p.retentionReads, 0) + $reads"
)
RETENTION_RECORD_INVALIDATE = "MATCH (p:PipelineMeta {id: $recordId, workspaceId: ''}) SET p.runHash = null"

RETENTION_LABELS = ("Message", "Statement", "Observation")


def _retention_rows(label: str) -> str:
    """Each row's node of `label`, the scope user's only."""
    if label == "Observation":
        return "UNWIND $rows AS row MATCH (c:Conversation {userId: $userId})-[:HAS_OBSERVATION]->(n:Observation {id: row.id}) "
    return f"UNWIND $rows AS row MATCH (n:{label} {{id: row.id}}) WHERE n.userId = $userId "


_RETENTION_REMOVE = "REMOVE n.retention, n.retentionReason, n.retentionPolicy, n.retentionSince, n.retentionDecidedAt"
RETENTION_SET = {label: _retention_rows(label) + (
    "SET n.retention = row.state, n.retentionReason = row.reason, n.retentionPolicy = row.policy, "
    "n.retentionSince = row.since, n.retentionTouchedAt = row.touchedAt, n.retentionDecidedAt = $now")
    for label in RETENTION_LABELS}
RETENTION_CLEAR = {label: _retention_rows(label) + _RETENTION_REMOVE + " SET n.retentionTouchedAt = row.touchedAt"
                   for label in RETENTION_LABELS}
RETENTION_TOUCH = {label: _retention_rows(label) + "SET n.retentionTouchedAt = row.touchedAt" for label in RETENTION_LABELS}
RETENTION_RETRIEVALS = {label: _retention_rows(label) + (
    "SET n.retentionRetrievedAt = CASE WHEN n.retentionRetrievedAt IS NULL OR n.retentionRetrievedAt < row.at "
    "THEN row.at ELSE n.retentionRetrievedAt END, "
    "n.retentionRetrievals = coalesce(n.retentionRetrievals, 0) + row.count")
    for label in RETENTION_LABELS}


def _retention_scope(label: str) -> str:
    """The scope user's nodes of `label`; with a conversation in the scope, only that conversation's."""
    if label == "Observation":
        return (f"MATCH (c:Conversation)-[:HAS_OBSERVATION]->(n:Observation) WHERE c.userId = $userId "
                f"AND {_in_conversation('c', 'id')} ")
    return f"MATCH (n:{label}) WHERE n.userId = $userId AND {_in_conversation('n')} "


# The audit and the undo, public as `memory.retention` (ADR 0114).
RETENTION_LIST = {label: scoped(_retention_scope(label) + (
    "AND n.retention IN $states "
    f"RETURN n.id AS id, {'c.id' if label == 'Observation' else 'n.conversationId'} AS conversationId, "
    f"{_RETENTION_STATE.format(v='n')} ORDER BY since DESC, id LIMIT $limit")) for label in RETENTION_LABELS}
RETENTION_OWNED = {label: scoped(_retention_scope(label) + "AND n.id IN $ids RETURN n.id AS id, n.retention AS state "
                                 "ORDER BY id") for label in RETENTION_LABELS}
RETENTION_HELD = {label: scoped(_retention_scope(label) + "AND n.retention IN ['demoted', 'archived'] RETURN n.id AS id "
                                "ORDER BY id") for label in RETENTION_LABELS}
RETENTION_KEEP = {label: _retention_rows(label) + (
    "SET n.retention = 'kept', n.retentionReason = 'kept:caller', n.retentionPolicy = 'caller', "
    "n.retentionSince = $since, n.retentionDecidedAt = $now") for label in RETENTION_LABELS}
RETENTION_RELEASE = {label: _retention_rows(label) + "WITH n WHERE n.retention = 'kept' " + _RETENTION_REMOVE
                     for label in RETENTION_LABELS}
RETENTION_UNSET = {label: _retention_rows(label) + "WITH n WHERE n.retention IN ['demoted', 'archived'] " + _RETENTION_REMOVE
                   for label in RETENTION_LABELS}

# The read side: the states and touch times of the candidates of one context() call.
RETENTION_OF_MESSAGES = scoped(
    f"MATCH (m:Message) WHERE m.id IN $ids AND {_in_user('m')} "
    "RETURN m.id AS id, m.retention AS state, coalesce(m.retentionTouchedAt, m.createdAt) AS at ORDER BY id"
)
RETENTION_OF_STATEMENTS = scoped(
    f"MATCH (s:Statement) WHERE s.id IN $ids AND {_in_user('s')} "
    "RETURN s.id AS id, s.retention AS state, coalesce(s.retentionTouchedAt, s.saidAt) AS at ORDER BY id"
)
RETENTION_OF_OBSERVATIONS = scoped(
    f"MATCH (c:Conversation)-[:HAS_OBSERVATION]->(o:Observation) WHERE o.id IN $ids AND {_in_user('c')} "
    "RETURN o.id AS id, o.retention AS state, coalesce(o.retentionTouchedAt, o.endTime) AS at ORDER BY id"
)
RECENCY_REFERENCE_USER = "MATCH (m:Message) WHERE m.userId = $userId RETURN max(m.createdAt) AS reference"
RECENCY_REFERENCE_SHARED = "MATCH (m:Message) WHERE m.userId IS NULL RETURN max(m.createdAt) AS reference"

# forget(Scope(u, c)) (ADR 0100): every state a cover decided for the user's
# messages and statements, which the forgotten conversation may have held, goes; the next flush
# with the step on computes them again. Matches nothing on a store that never used retention, and
# nothing when the store holds nothing of the conversation (`_FORGET_FOUND`).
FORGET_RETENTION_COVERS = (
    f"MATCH (n) WHERE {_FORGET_FOUND} AND (n:Message OR n:Statement) AND n.userId = $userId "
    "AND n.retention IN ['demoted', 'archived'] "
    "AND n.retentionReason IN ['covered:superseded', 'age:superseded', 'covered:statements'] "
    + _RETENTION_REMOVE
)
# --- Entity resolution's GDS parts, link prediction, betweenness and node similarity --------
# What the after-pass steps read and write, in portable Cypher.

# Every SAME_AS between two of a user's entities, any status: resolve_structure's pending pairs,
# the clusters' links and link prediction's exclusions, each filtered in Python from this one read.
USER_SAME_AS_LINKS = (
    "MATCH (a:Entity)-[r:SAME_AS]->(b:Entity) WHERE a.userId = $userId AND b.userId = $userId "
    "RETURN a.id AS a, b.id AS b, r.status AS status, r.evidence AS evidence ORDER BY a, b"
)
# `neighbourhoodEmbedding` on the user's live entities, the unscored cleared; read by the pair score.
NEIGHBOURHOOD_WRITE = (
    "UNWIND $rows AS row MATCH (e:Entity {id: row.id}) WHERE e.userId = $userId AND e.mergedInto IS NULL "
    "SET e.neighbourhoodEmbedding = row.v"
)
NEIGHBOURHOOD_CLEAR = (
    "MATCH (e:Entity) WHERE e.userId = $userId AND e.neighbourhoodEmbedding IS NOT NULL AND NOT e.id IN $ids "
    "REMOVE e.neighbourhoodEmbedding"
)
NEIGHBOURHOOD_OF = scoped(
    f"MATCH (e:Entity) WHERE e.id IN $ids AND {_in_user('e')} AND e.neighbourhoodEmbedding IS NOT NULL "
    "RETURN e.id AS id, e.neighbourhoodEmbedding AS v ORDER BY id"
)
# 21a (A.4): one user's suggestions, replaced whole under the lock; never a typed relation.
SUGGESTIONS_DELETE = "MATCH (a:Entity)-[r:SUGGESTED_RELATION]->() WHERE a.userId = $userId DELETE r"
SUGGESTIONS_WRITE = (
    "UNWIND $rows AS row MATCH (a:Entity {id: row.a}) WHERE a.userId = $userId AND a.mergedInto IS NULL "
    "MATCH (b:Entity {id: row.b}) WHERE b.userId = $userId AND b.mergedInto IS NULL "
    "MERGE (a)-[r:SUGGESTED_RELATION]->(b) SET r.id = row.id, r.score = row.score, r.method = 'fastrp-knn', "
    "r.commonNeighbours = row.common, r.runHash = $runHash, r.createdAt = $now"
)
USER_SUGGESTIONS = (
    "MATCH (a:Entity)-[r:SUGGESTED_RELATION]->(b:Entity) WHERE a.userId = $userId "
    "RETURN a.id AS a, b.id AS b, r.score AS score, r.commonNeighbours AS common ORDER BY a, b"
)
# 21b (B.3, B.4): which conversations mention each entity (tombstones mapped in Python), and the scores.
BRIDGE_ENTITY_CONVERSATIONS = (
    "MATCH (m:Message)-[:MENTIONS]->(x:Entity) WHERE m.userId = $userId AND x.userId = $userId "
    "RETURN DISTINCT x.id AS entityId, m.conversationId AS conversationId ORDER BY entityId, conversationId"
)
BETWEENNESS_WRITE = (
    "UNWIND $rows AS row MATCH (e:Entity {id: row.id}) WHERE e.userId = $userId AND e.mergedInto IS NULL "
    "SET e.betweenness = row.value"
)
BETWEENNESS_CLEAR = (
    "MATCH (e:Entity) WHERE e.userId = $userId AND e.betweenness IS NOT NULL AND NOT e.id IN $ids REMOVE e.betweenness"
)
# The feature leg's reads (B.5): a message's or statement's largest betweenness among the
# entities it names, through tombstones; the user's own entity has none.
BRIDGE_OF_MESSAGES = scoped(
    f"MATCH (m:Message)-[:MENTIONS]->(x:Entity) WHERE m.id IN $ids AND {_in_user('m')} "
    "OPTIONAL MATCH (t:Entity {id: x.mergedInto}) "
    "WITH m, coalesce(t.betweenness, x.betweenness) AS b WHERE b IS NOT NULL "
    "RETURN m.id AS id, max(b) AS value ORDER BY id"
)
BRIDGE_OF_STATEMENTS = scoped(
    f"MATCH (s:Statement)-[:ABOUT]->(x:Entity) WHERE s.id IN $ids AND {_in_user('s')} "
    "OPTIONAL MATCH (t:Entity {id: x.mergedInto}) "
    "WITH s, coalesce(t.betweenness, x.betweenness) AS b WHERE b IS NOT NULL "
    "RETURN s.id AS id, max(b) AS value ORDER BY id"
)
# forget() (ADR 0100): the user's suggestions, neighbourhood embeddings and betweenness, for a user
# and for one of its conversations (whose forgetting makes the next flush compute them again).
# Each checks `_FORGET_FOUND`: a conversation the store holds nothing of resets none.
_FORGET_USER_SUGGESTIONS = ForgetStep(
    f"MATCH (a:Entity)-[r:SUGGESTED_RELATION]->() WHERE {_FORGET_FOUND} AND a.userId = $userId",
    "r", "DELETE r",
)
FORGET_USER_SUGGESTIONS = _FORGET_USER_SUGGESTIONS.statement
_FORGET_USER_NEIGHBOURHOOD = ForgetStep(
    f"MATCH (e:Entity) WHERE {_FORGET_FOUND} AND e.userId = $userId AND e.neighbourhoodEmbedding IS NOT NULL",
    "e", "REMOVE e.neighbourhoodEmbedding",
)
FORGET_USER_NEIGHBOURHOOD = _FORGET_USER_NEIGHBOURHOOD.statement
_FORGET_USER_BETWEENNESS = ForgetStep(
    f"MATCH (e:Entity) WHERE {_FORGET_FOUND} AND e.userId = $userId AND e.betweenness IS NOT NULL",
    "e", "REMOVE e.betweenness",
)
FORGET_USER_BETWEENNESS = _FORGET_USER_BETWEENNESS.statement

_ANALYSIS_FORGET_STEPS = (
    _DELETE_SCOPE_ANALYSIS_RECORDS, _FORGET_USER_SALIENCE,
    _FORGET_USER_STRUCT_EDGES, _FORGET_USER_STRUCT_VECTORS, _DELETE_SCOPE_PATHS,
    _FORGET_USER_SUGGESTIONS, _FORGET_USER_NEIGHBOURHOOD, _FORGET_USER_BETWEENNESS,
)
ANALYSIS_FORGET = tuple(step.statement for step in _ANALYSIS_FORGET_STEPS)


# --- Integration: the neo4j-graphrag entity resolver ------------------------------------

# The scope user's live entities, for MemoryEntityResolver.run() with no ids. Read by nothing else.
RESOLVE_USER_ENTITIES = scoped(
    f"MATCH (x:Entity) WHERE {_in_user('x')} AND x.mergedInto IS NULL "
    f"RETURN {_returns(_entity_content('x'))}, {_RESOLVE_FIELDS} ORDER BY createdAt, id"
)


# --- short_term.delete_message (ADR 0123) ------------------------------------------------
#
# Deleting one message removes what was derived
# only from it and corrects what rested on it, as forget() does for a conversation (ADR 0100): one
# fixed list of statements whatever the switches say (`delete_message_statements`), in one
# transaction, each sent with the scope's user, the message's own conversation id ($conversationId),
# its id ($messageId) and index ($messageIndex), the summaries worked out from the reads below, and
# `conversationFound` true. Entities stay (ADR 0078 rejected).

# The scope's message, and the observations of its conversation that list it and no other message.
DELETE_MESSAGE_FIND = scoped(
    f"MATCH (m:Message {{id: $messageId}}) WHERE {_in_user('m')} AND {_in_conversation('m')} "
    "OPTIONAL MATCH (c:Conversation {id: m.conversationId}) "
    "OPTIONAL MATCH (c)-[:HAS_OBSERVATION]->(o:Observation) "
    "WHERE $messageId IN coalesce(o.sourceMsgIds, []) "
    "WITH m, c, collect(CASE WHEN size([x IN coalesce(o.sourceMsgIds, []) WHERE x <> $messageId]) = 0 "
    "THEN o.id ELSE null END) AS drawn, count(o) AS summarySources "
    "RETURN m.id AS id, m.conversationId AS conversationId, m.index AS index, drawn, c.sliceId AS slice, "
    "summarySources, "
    "CASE WHEN c IS NOT NULL THEN coalesce(c.summaryInputs, 0) END AS inputVersion"
)
# Read only when such an observation exists. Return conversation reflections drawn solely from
# those observations, then user-level reflections grounded in the affected summaries.
DELETE_MESSAGE_REFLECTIONS = scoped(
    f"MATCH (c:Conversation {{id: $conversationId}})-[:HAS_REFLECTION]->(r:Reflection) WHERE {_in_user('c')} "
    "WITH r, [x IN coalesce(r.sourceObsIds, []) WHERE x <> ''] AS sources "
    "WHERE size(sources) > 0 AND all(x IN sources WHERE x IN $drawnObservations) "
    "RETURN r.id AS id ORDER BY id"
)
DELETE_MESSAGE_USER_REFLECTIONS = scoped(
    f"MATCH (c:Conversation {{id: $conversationId}})-[:HAS_OBSERVATION|HAS_REFLECTION]->(x) WHERE {_in_user('c')} "
    "AND x.id IN $ids "
    "MATCH (x)<-[:GROUNDED_IN*1..2]-(r:Reflection) WHERE r.conversationId IS NULL AND r.userId IS NOT NULL "
    "AND r.userId = c.userId "
    "WITH DISTINCT r OPTIONAL MATCH (r)-[:GROUNDED_IN]->(t) "
    "RETURN r.id AS id, collect(t.id) AS targets ORDER BY id"
)

# 1. The message's id leaves every relation's sourceMessages (the relation stays).
DELETE_MESSAGE_RELATION_SOURCES = scoped(
    f"MATCH (s:Entity)-[r]->(:Entity) WHERE {_in_user('s')} AND r.sourceMessages IS NOT NULL "
    "AND $messageId IN r.sourceMessages SET r.sourceMessages = [x IN r.sourceMessages WHERE x <> $messageId]"
)


def _delete_message_mention_counts(tombstones: str) -> str:
    """2. Before the message goes: each live entity it mentions, directly or through a tombstone,
    gets the count MENTION_COUNTS_WRITE would give it without the message."""
    return (
        f"MATCH (m:Message {{id: $messageId}})-[:MENTIONS]->(x:Entity) WHERE {_in_user('m')} "
        "WITH DISTINCT coalesce(x.mergedInto, x.id) AS entityId "
        f"MATCH (e:Entity {{id: entityId}}) WHERE {_in_user('e')} "
        "OPTIONAL MATCH (m1:Message)-[:MENTIONS]->(e) WHERE m1.id <> $messageId "
        "WITH e, collect(DISTINCT m1.id) AS own "
        f"OPTIONAL MATCH (t:Entity) WHERE {tombstones} AND t.mergedInto = e.id "
        "OPTIONAL MATCH (m2:Message)-[:MENTIONS]->(t) WHERE m2.id <> $messageId "
        "WITH e, own, collect(DISTINCT m2.id) AS viaTombstones "
        "SET e.mentionCount = size(reduce(acc = own, i IN viaTombstones | CASE WHEN i IN acc THEN acc ELSE acc + i END))"
    )


DELETE_MESSAGE_MENTION_COUNTS_USER = scoped(_delete_message_mention_counts("t.userId = $userId"))
DELETE_MESSAGE_MENTION_COUNTS_SHARED = scoped(_delete_message_mention_counts("t.userId IS NULL"))

# 3. A verbatim rule grounded in the message and in nothing else (ADR 0103).
DELETE_MESSAGE_RULES = _delete_statements(
    f"MATCH (s:Statement)-[:GROUNDED_IN]->(m:Message {{id: $messageId}}) WHERE {_in_user('s')} AND {_in_user('m')} ",
    f"WHERE s:{v1.RULE_LABEL} AND NOT EXISTS {{ MATCH (s)-[:GROUNDED_IN]->(y) "
    "WHERE y.id IS NULL OR y.id <> $messageId } ",
)
# 4. A statement a write stage drew from the message and from no other (distilled statements and
# property facts; a statement stored explicitly, recorded or learned has no EXTRACTED_FROM edge).
DELETE_MESSAGE_STATEMENTS = _delete_statements(
    f"MATCH (s:Statement)-[:EXTRACTED_FROM]->(m:Message {{id: $messageId}}) WHERE {_in_user('s')} AND {_in_user('m')} ",
    "WHERE NOT EXISTS { MATCH (s)-[:EXTRACTED_FROM]->(y:Message) WHERE y.id <> $messageId } ",
)
# 5. The summaries drawn only from the message, by the lists worked out from the reads above.
DELETE_MESSAGE_TOUCH_SUMMARY_INPUTS = scoped(
    f"MATCH (c:Conversation {{id: $conversationId}}) WHERE {_in_user('c')} "
    + _TOUCH_SUMMARY_INPUTS.rstrip()
)
DELETE_MESSAGE_USER_REFLECTIONS_DRAWN = _delete_drawn(
    "MATCH (r:Reflection) WHERE r.id IN $drawnUserReflections AND r.conversationId IS NULL AND r.userId = $userId ", "r",
)
DELETE_MESSAGE_CONVERSATION_REFLECTIONS_DRAWN = scoped(_delete_drawn(
    f"MATCH (c:Conversation {{id: $conversationId}})-[:HAS_REFLECTION]->(r:Reflection) WHERE {_in_user('c')} "
    "AND r.id IN $drawnReflections ", "r",
))
DELETE_MESSAGE_OBSERVATIONS_DRAWN = scoped(_delete_drawn(
    f"MATCH (c:Conversation {{id: $conversationId}})-[:HAS_OBSERVATION]->(o:Observation) WHERE {_in_user('c')} "
    "AND o.id IN $drawnObservations ", "o",
))
# 6. The ids leave the source lists of the summaries that stay.
DELETE_MESSAGE_SUMMARY_SOURCES = scoped(
    f"MATCH (c:Conversation {{id: $conversationId}})-[:HAS_OBSERVATION]->(o:Observation) WHERE {_in_user('c')} "
    "AND $messageId IN coalesce(o.sourceMsgIds, []) SET o.sourceMsgIds = [x IN o.sourceMsgIds WHERE x <> $messageId]"
)
DELETE_MESSAGE_REFLECTION_SOURCES = scoped(
    f"MATCH (c:Conversation {{id: $conversationId}})-[:HAS_REFLECTION]->(r:Reflection) WHERE {_in_user('c')} "
    "AND any(x IN coalesce(r.sourceObsIds, []) WHERE x IN $drawnObservations) "
    "SET r.sourceObsIds = [x IN r.sourceObsIds WHERE NOT x IN $drawnObservations]"
)
DELETE_MESSAGE_USER_REFLECTION_SOURCES = (
    "MATCH (r:Reflection) WHERE r.conversationId IS NULL AND r.userId = $userId "
    "AND any(x IN coalesce(r.sourceIds, []) WHERE x IN $drawnSummaries) "
    "SET r.sourceIds = [x IN r.sourceIds WHERE NOT x IN $drawnSummaries]"
)
# 9. A statement of the user demoted or archived as superseded whose closing link went with a
# deleted statement is given back.
# The shared scope is never subject, so it matches nothing there.
DELETE_MESSAGE_RETENTION_REPAIR = (
    "MATCH (s:Statement) WHERE s.userId = $userId AND s.retention IN ['demoted', 'archived'] "
    "AND s.retentionReason IN ['covered:superseded', 'age:superseded'] "
    "AND NOT EXISTS { MATCH (s)-[r:SUPERSEDED_BY]->(:Statement) WHERE r.closed = true } "
    "REMOVE s.retention, s.retentionReason, s.retentionPolicy, s.retentionSince, s.retentionDecidedAt"
)
# 10. Every stage cursor of the conversation at or past the message counted it: one fewer, so its
# throughCount again equals MESSAGES_THROUGH_COUNT and a message arriving behind it is noticed.
# A message with no index is counted by no cursor ($messageIndex null matches none).
# Revoke outstanding claims even before the first checkpoint. Their model
# inputs can include the deleted message as a target or as context.
DELETE_MESSAGE_CURSORS = scoped(
    f"MATCH (p:PipelineMeta) WHERE {_CURSOR} AND p.stage IS NOT NULL AND p.conversationId = $conversationId "
    f"AND {_in_user('p')} "
    "FOREACH (_ IN CASE WHEN p.throughIndex IS NOT NULL AND coalesce(p.throughCount, 0) > 0 "
    "AND (p.throughIndex > $messageIndex OR (p.throughIndex = $messageIndex AND p.throughId >= $messageId)) "
    "THEN [1] ELSE [] END | SET p.throughCount = p.throughCount - 1) "
    "WITH p WHERE p.leaseHolder IS NOT NULL " + _RELEASE_CLAIM
)


def delete_message_statements(scope: Scope) -> tuple[str, ...]:
    """What `short_term.delete_message` sends, in order, in one transaction, once its read has
    found the scope's message. The same list whatever the
    configuration; only the user-level variants are chosen by the scope."""
    return (DELETE_MESSAGE_RELATION_SOURCES,
            for_user(scope, user=DELETE_MESSAGE_MENTION_COUNTS_USER, shared=DELETE_MESSAGE_MENTION_COUNTS_SHARED),
            DELETE_MESSAGE_RULES, DELETE_MESSAGE_STATEMENTS,
            DELETE_MESSAGE_USER_REFLECTIONS_DRAWN, DELETE_MESSAGE_CONVERSATION_REFLECTIONS_DRAWN,
            DELETE_MESSAGE_OBSERVATIONS_DRAWN,
            DELETE_MESSAGE_SUMMARY_SOURCES, DELETE_MESSAGE_REFLECTION_SOURCES, DELETE_MESSAGE_USER_REFLECTION_SOURCES,
            MESSAGE_DELETE,
            for_user(scope, user=RECONCILE_UNTIL_REPAIR_USER, shared=RECONCILE_UNTIL_REPAIR_SHARED),
            DELETE_MESSAGE_RETENTION_REPAIR, DELETE_MESSAGE_CURSORS, DELETE_SCOPE_ANALYSIS_RECORDS)


# Appended after curation's per-kind privacy and revision guards.
_PROPOSAL_WRITE_TAIL = (
    "MERGE (p:Proposal {id:$id}) WITH p, item WHERE p.status IS NULL OR p.status='proposed' "
    "SET p += $fields MERGE (p)-[:PROPOSES]->(item) "
    "WITH p OPTIONAL MATCH (p)-[r:TARGETS]->() DELETE r"
)
# A prefix predicate scans the label on Relate. The half-open range
# selects exactly the team: prefix on both space indexes.
CURATION_BY_AGENT = {
    (label, level): scoped(
        f"MATCH (n:{label}) WHERE {space} AND n.curated=true AND n.mergedInto IS NULL "
        f"MATCH (n)<-[:PROMOTED_FROM*0..1]-(m:{label}) WHERE coalesce(m.agentId,m.promotedFrom)=$agentId "
        "RETURN n.id AS id, coalesce(m.createdAt,m.saidAt) AS created", exact=True)
    for label in ("Statement", "Observation", "Reflection")
    for level, space in (("workspace", "n.space='org:'"), ("team", "n.space >= 'team:' AND n.space < 'team;'"))
}
# Explicit merges keep aliases on the entity even without an Alias node.
CURATION_ENTITIES = scoped(
    "MATCH (e:Entity {space:$space}) WHERE e.mergedInto IS NULL "
    "AND (e.normName IN $norms OR e.normName IS NULL OR size(e.aliases)>0) "
    "RETURN e.id AS entity, e.name AS name, e.normName AS norm, e.aliases AS aliases", exact=True
)
PROPOSAL_TARGET = (
    "MATCH (p:Proposal {id:$id, status:'proposed'}), (t:Statement {id:$target}) "
    "WHERE p.targetId = t.id MERGE (p)-[:TARGETS]->(t)"
)

QUOTA_COUNT = "MATCH (q:PipelineMeta {id:$id, workspaceId:''}) RETURN coalesce(q.used, 0) AS used"
# The SET locks the counter until the batch commits or its overflow guard rolls it back.
_QUOTA_INCREMENT = (
    "MERGE (q:PipelineMeta {id:$id, workspaceId:''}) SET q.used = coalesce(q.used, 0) + $amount "
)
QUOTA_CHARGE = _QUOTA_INCREMENT + (
    "FOREACH (_ IN CASE WHEN q.used > $limit THEN [1] ELSE [] END | "
    "CREATE (:PipelineMeta {id:$id, workspaceId:''}))"
)

# The place of one domain fact in its own agent's evidence. A second
# conversation by the same user is still only one user. No clock decides.
CORROBORATE_STATEMENTS = _stage(
    "UNWIND $ids AS id MATCH (s:Statement {id:id}) WHERE <<derived_statement>>s.agentId IS NOT NULL "
    "MATCH (p:Statement {space:s.space}) WHERE <<derived_peer>>p.id <> s.id AND "
    "((s:Fact AND p:Fact AND toLower(p.subject) = toLower(s.subject) AND toLower(p.predicate) = toLower(s.predicate) "
    "AND toLower(p.object) = toLower(s.object) AND coalesce(p.denial,false) = coalesce(s.denial,false) "
    "AND coalesce(p.eventDate,'') = coalesce(s.eventDate,'')) OR "
    "(s:Decision AND p:Decision AND toLower(p.text) = toLower(s.text) AND p.chosen = s.chosen)) "
    "MATCH (s)-[:EXTRACTED_FROM]->(m:Message), (p)-[:EXTRACTED_FROM]->(n:Message) WHERE m.userId <> n.userId "
    "MERGE (s)-[:RESTATES]->(p) REMOVE s.boundUserId, p.boundUserId", write=True
)

# Revisit only the affected statements and their peers after the move. Count
# evidence still in the old agent, including direct writes without a message.
ASSIGN_REBIND = scoped(
    "UNWIND $ids AS id MATCH (:Statement {id:id})-[:RESTATES*0..1]-(s:Statement) WHERE s.space=$space "
    "WITH DISTINCT s MATCH (s)-[:RESTATES*0..1]-(p:Statement) WHERE p.space=s.space "
    "OPTIONAL MATCH (p)-[:EXTRACTED_FROM|GROUNDED_IN]->(source) "
    "UNWIND [p.conversationId, source.conversationId] AS run "
    "MATCH (c:Conversation {id:run}) WHERE coalesce(c.agentId,'')=$agentId "
    "WITH s, collect(DISTINCT c.userId) AS users WHERE size(users)=1 SET s.boundUserId=users[0]",
    exact=True,
)

# Workspace entities use the same aliases, descriptive fields and revision
# checks as explicit writes. Keep the extraction marker for later resolution.
_contributed = _rewrite(
    _ENTITIES_WRITE, "ON CREATE SET e.id",
    f"ON CREATE SET e.{v1.ENTITY_ORIGIN_PROPERTY} = '{v1.ENTITY_ORIGIN_EXTRACT}', e.id",
)
_contributed = _rewrite(_contributed, "SET live.updatedAt = $now",
                        "SET live.updatedAt = CASE WHEN mint THEN $now ELSE live.updatedAt END")
_contributed = _rewrite(_contributed, "row.description IS NULL AND live.embedding IS NOT NULL",
                        "row.embedding IS NULL AND live.embedding IS NOT NULL")
ENTITIES_CONTRIBUTED = _stage(_contributed + " SET live.ontologyRevision = row.ontologyRevision", bound=True, write=True)
ENTITY_CONTRIBUTIONS = (
    "UNWIND $keys AS requested MATCH (n:Entity {key:requested}) WHERE n.space = 'org:' "
    "OPTIONAL MATCH (target:Entity {id:n.mergedInto}) WITH requested, coalesce(target, n) AS e "
    "OPTIONAL MATCH (c:EntityContribution)-[:CONTRIBUTES_TO]->(e) "
    "RETURN requested, e.key AS key, e.id AS id, e.name AS name, e.description AS description, "
    "collect(properties(c)) AS contributions"
)
CONTRIBUTIONS_WRITE = _stage(
    "UNWIND $contributions AS row MATCH (e:Entity {key:row.key}) WHERE <<derived_entity>>e.space = 'org:' "
    "MERGE (c:EntityContribution {id:row.id}) ON CREATE SET c.createdAt = $now, c.entityId = e.id "
    "WITH e, c, row, c.rev AS previous, c.description AS old "
    "SET c.description = row.description, c.source = row.source, c.agentId = row.agentId, "
    "c.updatedAt = row.updatedAt, c.runIds = row.runIds, c.forUserId = row.forUserId "
    "FOREACH (_ IN CASE WHEN previous IS NULL OR (old IS NULL) <> (row.description IS NULL) OR old <> row.description THEN [1] ELSE [] END | "
    "SET c += coalesce(row.stamp, {}), c.rev = row.rev, c.revAt = $now, "
    "c.parentRevs = CASE WHEN previous IS NULL THEN null ELSE [previous] END) "
    "MERGE (c)-[:CONTRIBUTES_TO]->(e)", write=True
)
CONTRIBUTION_ENTITIES = scoped(
    "MATCH (c:EntityContribution)-[:CONTRIBUTES_TO]->(e:Entity) "
    "WHERE c.agentId = $agentId RETURN DISTINCT e.key AS key, e.id AS id ORDER BY key", exact=True
)
CONTRIBUTIONS_DELETE = scoped("UNWIND $ids AS id MATCH (c:EntityContribution {id:id}) DETACH DELETE c", exact=True)
ERASE_USER_CONTRIBUTIONS = scoped(
    "MATCH (c:EntityContribution {forUserId:$user})-[:CONTRIBUTES_TO]->(e:Entity) "
    "WHERE $run IS NULL OR $run IN c.runIds RETURN DISTINCT e.id AS id", exact=True
)
# A relationship has no node of its own. Link its private support to both
# endpoints, separately from the CONTRIBUTES_TO descriptions used by lookup.
# A previous cleanup may have removed either public edge. Find copies
# through the member's original assignments and the survivor's marked end.
UNDO_RELATION_COPIES = scoped(
    "MATCH (m:Entity {id:$sourceId})<-[:SUPPORTED_BY|TARGETS]-(a:EntityContribution) "
    "WHERE m.space='org:' AND a.source='relationship' WITH collect(a.id) AS origins "
    "MATCH (e:Entity {id:$targetId})<-[link:SUPPORTED_BY|TARGETS]-(c:EntityContribution) "
    "WHERE e.space='org:' AND c.source='relationship' AND "
    "(CASE type(link) WHEN 'SUPPORTED_BY' THEN c.copiedSource ELSE c.copiedTarget END) IN origins "
    "MATCH (s:Entity)<-[:SUPPORTED_BY]-(c)-[:TARGETS]->(t:Entity) "
    "RETURN s.id AS sourceId, t.id AS targetId, c.entityId AS id, collect({id:c.id,rev:c.rev}) AS lost",
    exact=True
)
RELATION_CONTRIBUTIONS = scoped(
    "MATCH (s:Entity {id:$sourceId}), (t:Entity {id:$targetId}) "
    "WHERE s.space='org:' AND t.space='org:' "
    "OPTIONAL MATCH (s)-[r]->(t) WHERE r.id=$id "
    "OPTIONAL MATCH (s)<-[o:SUPPORTED_BY]-(c:EntityContribution {entityId:$id})-[p:TARGETS]->(t) "
    "WITH r, o, c, p WHERE r IS NOT NULL OR c IS NOT NULL "
    "RETURN coalesce(properties(r), {}) AS edge, collect(CASE WHEN c IS NOT NULL THEN "
    "{item:properties(c), positions:properties(o), values:properties(p)} END) AS contributions", exact=True
)
RELATION_CONTRIBUTIONS_WRITE = scoped(
    "UNWIND $rows AS row MATCH (s:Entity {id:row.sourceId}), (t:Entity {id:row.targetId}) "
    "WHERE s.space='org:' AND t.space='org:' "
    "MERGE (c:EntityContribution {id:row.item.id}) ON CREATE SET c.createdAt=$now "
    "SET c += row.item, c.updatedAt=$now "
    "MERGE (c)-[o:SUPPORTED_BY]->(s) SET o += row.positions "
    "MERGE (c)-[p:TARGETS]->(t) SET p += row.values", exact=True
)
ERASE_USER_RELATIONS = scoped(
    # Bind the indexed candidates first. A single pattern can start with
    # a scan of every TARGETS link, including unrelated proposals.
    # Keep the attributed revisions even when an older undo lost the edge.
    "MATCH (c:EntityContribution {forUserId:$user}) "
    "WHERE c.source='relationship' AND ($run IS NULL OR $run IN c.runIds) "
    "OPTIONAL MATCH (c)-[:SUPPORTED_BY]->(s:Entity) OPTIONAL MATCH (c)-[:TARGETS]->(t:Entity) "
    "RETURN s.id AS sourceId, t.id AS targetId, c.entityId AS id, collect({id:c.id,rev:c.rev}) AS lost", exact=True
)
ERASE_RELATION_CHOICE = scoped(
    "MATCH (s:Entity {id:$sourceId})-[r]->(t:Entity {id:$targetId}) "
    "WHERE s.space='org:' AND t.space='org:' AND r.id=$id SET r += $props "
    "FOREACH (_ IN CASE WHEN $unsupported AND size(r.sourceMessages)>0 THEN [1] ELSE [] END | SET r.method='llm') "
    "FOREACH (_ IN CASE WHEN $unsupported AND size(coalesce(r.sourceMessages,[]))=0 THEN [1] ELSE [] END | DELETE r)",
    exact=True
)
ERASE_OTHER_RELATIONS = scoped(
    "MATCH (e:Entity {key:$key})<-[:SUPPORTED_BY|TARGETS]-(c:EntityContribution) "
    "WHERE NOT c.entityId IN $ids AND ($user IS NULL OR c.forUserId IS NULL OR c.forUserId <> $user "
    "OR ($run IS NOT NULL AND NOT $run IN c.runIds)) RETURN c.id AS id LIMIT 1 UNION ALL "
    "MATCH (e:Entity {key:$key})-[r]-(:Entity) WHERE NOT r.id IN $ids UNWIND r.sourceMessages AS source "
    "WITH r, source WHERE NOT EXISTS { MATCH (m:Message {id:source}) WHERE m.userId=$user "
    "AND ($run IS NULL OR m.conversationId=$run) } RETURN r.id AS id LIMIT 1", exact=True
)
CONTRIBUTION_CHOICE = _stage(
    "UNWIND $rows AS row MATCH (e:Entity {key:row.key}) WHERE <<derived_entity>>e.space = 'org:' "
    + identity.update("e", "Entity", changed=identity.differs("e.description", "row.description"), row=True, at="row.now")
    + "SET e.description = row.description, e.embedding = row.embedding, e.aliases = coalesce(row.aliases, e.aliases), "
    "e.updatedAt = row.now", write=True
)
UNSUPPORTED_ENTITY_DELETE = (
    "MATCH (e:Entity {key:$key}) WHERE e.space = 'org:' "
    "AND NOT EXISTS { MATCH (e)-[:CONTRIBUTES_TO|MENTIONS|EXTRACTED_FROM|ABOUT|GROUNDED_IN]-() } "
    + delete_with_revisions("e")
)


def _erase_level_runs(anchor: str) -> str:
    return scoped(
        f"MATCH (c:Conversation{anchor}) WHERE {_in_user('c')} AND {_in_conversation('c', 'id')} "
        "AND ($message IS NULL OR EXISTS { MATCH (c)-[:HAS_MESSAGE]->(:Message {id:$message}) }) "
        "OPTIONAL MATCH (c)-[:HAS_OBSERVATION|HAS_REFLECTION]->(s)<-[:PROPOSES]-(:Proposal) "
        "WHERE $message IS NULL OR s.id IN $drawnSummaries "
        "RETURN c.id AS id, collect(DISTINCT s.id) AS proposedSummaries"
    )


ERASE_LEVEL_RUNS_USER = _erase_level_runs("")
ERASE_LEVEL_RUNS_SHARED = _erase_level_runs(" {space:'org:'}")


# Cross-level erasure starts with authorized runs, then uses their exact keys.
# A binding filter on a provenance edge would miss released and published items.
_ERASE_MESSAGE = {"message": "MATCH (m:Message {id:$message})", "run": "MATCH (m:Message {conversationId:$run})"}
_ERASE_ITEM = " WHERE n.identifier IS NOT NULL AND NOT n.space STARTS WITH 'user:' RETURN DISTINCT n.id AS id"
ERASE_ENTITY_KEYS = {
    shape: scoped(anchor + "-[:MENTIONS|EXTRACTED_FROM]-(e:Entity) WHERE e.space='org:' RETURN DISTINCT e.id AS id",
                  exact=True)
    for shape, anchor in _ERASE_MESSAGE.items()
}
ERASE_RELATION_SOURCES = {
    # Merging copies entity relationships to the live endpoint but leaves
    # the original mention and extraction edges on the tombstone.
    shape: scoped(anchor + "-[:MENTIONS|EXTRACTED_FROM]-(e:Entity) WHERE e.space='org:' "
                  "WITH m,e UNWIND [e.id,e.mergedInto] AS id "
                  "MATCH (x:Entity {id:id})-[r]-(:Entity) WHERE x.space='org:' AND m.id IN r.sourceMessages "
                  "WITH r, collect(DISTINCT m.id) AS gone "
                  "SET r.sourceMessages=[id IN r.sourceMessages WHERE NOT id IN gone], "
                  "r.mergedMessages=[id IN r.mergedMessages WHERE NOT id IN gone] "
                  "WITH r, startNode(r) AS s WHERE r.method='llm' AND size(r.sourceMessages)=0 AND NOT EXISTS { "
                  "MATCH (s)<-[:SUPPORTED_BY]-(c:EntityContribution) WHERE c.entityId=r.id } DELETE r", exact=True)
    for shape, anchor in _ERASE_MESSAGE.items()
}
# Read the actual owner. ENTITY_CONTRIBUTIONS follows mergedInto, which
# would discard the merged-away entity's identity and provenance here.
_entity_support = (
    "OPTIONAL MATCH (c:EntityContribution)-[:CONTRIBUTES_TO]->(e) "
    # Compare timestamps in their stored representation. A driver round trip
    # can change the zone representation or discard sub-microsecond precision.
    "WITH e, collect(properties(c)) AS contributions, collect(CASE WHEN c IS NOT NULL THEN "
    "{id:c.id, rev:c.rev, agent:c.agentId, source:c.source, runs:coalesce(c.runIds,[]), "
    "description:coalesce(c.description,''), created:coalesce(toString(c.createdAt),''), "
    "updated:coalesce(toString(c.updatedAt),'')} END) AS versions "
    "OPTIONAL MATCH (e)-[:MENTIONS|EXTRACTED_FROM]-(m:Message) "
    "OPTIONAL MATCH (r:Conversation {id:m.conversationId}) "
    "WITH e, contributions, versions, collect(DISTINCT CASE WHEN m IS NOT NULL THEN "
    "{id:m.id, run:coalesce(m.conversationId,''), agent:coalesce(r.agentId,m.agentId,'')} END) AS sources "
    "OPTIONAL MATCH (member:Entity {space:'org:', mergedInto:e.id}) "
    "WITH e, contributions, versions, sources, collect(CASE WHEN member IS NOT NULL THEN "
    "{id:member.id, name:member.name, aliases:coalesce(member.aliases,[])} END) AS members "
)
ERASE_ENTITY = scoped(
    "UNWIND $ids AS id MATCH (e:Entity {space:'org:', id:id}) " + _entity_support +
    "RETURN e.id AS id, e.identifier AS identifier, e.rev AS rev, e.key AS key, e.space AS space, "
    "e.name AS name, e.aliases AS aliases, e.description AS description, e.mergedInto AS mergedInto, "
    "contributions, versions, sources, members", exact=True
)
ERASE_CONTRIBUTION_RUNS = scoped("MATCH (c:EntityContribution {id:$id}) SET c.runIds=$runs", exact=True)
ERASE_ENTITY_FACTS = scoped(
    "UNWIND $ids AS id MATCH (e:Entity {id:id, space:'org:'})<-[:ABOUT]-(f:Statement:Fact) "
    "MATCH (t:Entity {id:$target, space:'org:'}) MERGE (f)-[:ABOUT]->(t)", exact=True
)
ERASE_RESTORE_MEMBERS = scoped(
    "MATCH (s:Entity {mergedInto:$target, space:'org:'}) REMOVE s.mergedInto, s.mergedAt", exact=True
)
ERASE_MENTIONS = scoped("MATCH (e:Entity {key:$key}) SET e.mentionCount=$count", exact=True)

ERASE_STATEMENTS = {
    label: scoped(f"MATCH (s:{label} {{conversationId:$run}})<-[:EXTRACTED_FROM|GROUNDED_IN]-(n:Statement)"
                  + _ERASE_ITEM, exact=True)
    for label in _STATEMENT_SOURCES
}
ERASE_MESSAGE_STATEMENTS = scoped(
    _ERASE_MESSAGE["message"] + "<-[:EXTRACTED_FROM|GROUNDED_IN]-(n:Statement)" + _ERASE_ITEM, exact=True
)
ERASE_DIRECT = scoped(
    "MATCH (n:Statement {conversationId:$run})" + _ERASE_ITEM +
    " UNION ALL MATCH (:Conversation {id:$run})<-[:SUPPORTED_BY]-(p:Proposal)-[:PROPOSES]->(n:Statement) "
    "WHERE p.status='promoted' AND p.previousConversation=$run RETURN n.id AS id", exact=True
)
ERASE_BOUND = scoped(
    "MATCH (n:Statement {boundUserId:$user})" + _ERASE_ITEM +
    " UNION ALL MATCH (n:Statement {forUserId:$user})" + _ERASE_ITEM, exact=True
)
ERASE_PREVIOUS = scoped(
    "MATCH (p:Proposal {previousBinding:$user})-[:PROPOSES]->(n) "
    "RETURN DISTINCT n.id AS id, labels(n) AS labels", exact=True
)
ERASE_PEERS = scoped(
    "MATCH (n:Statement {id:$id})-[:RESTATES]-(p:Statement) WHERE p.space=n.space RETURN DISTINCT p.id AS id",
    exact=True
)
ERASE_REFLECTIONS = scoped(
    "MATCH (c:Conversation {id:$run})-[:HAS_OBSERVATION|HAS_REFLECTION]->(s) "
    "WHERE $message IS NULL OR s.id IN $ids "
    "MATCH (s)<-[:GROUNDED_IN*0..2]-(n:Reflection)" + _ERASE_ITEM, exact=True
)
ERASE_SKILLS = scoped(
    "MATCH (t:ReasoningTrace {conversationId:$run})<-[:DISTILLED_FROM]-(:SkillVersion)<-[:HAS_VERSION]-(n:Skill)"
    + _ERASE_ITEM, exact=True
)


def _erase_support(label: str, path: str) -> str:
    version = ", version:v.id" if label == "Skill" else ""
    same = " WHERE peer.space=n.space" if label == "Statement" else ""
    served = "n.forUserId AS served, " if label == "Statement" else ""
    return scoped(
        f"MATCH (n:{label} {{id:$id}}) WHERE n.identifier IS NOT NULL AND NOT n.space STARTS WITH 'user:' "
        "OPTIONAL MATCH (n)<-[:PROPOSES]-(p:Proposal) "
        "WITH n, count(p)>0 AS proposed, collect(DISTINCT p.previousBinding) AS bindings, "
        "collect(DISTINCT CASE WHEN p.status='promoted' THEN p.previousConversation END) AS previous "
        f"OPTIONAL MATCH (n)-{path}->(s){same} "
        "OPTIONAL MATCH (c:Conversation {id:s.conversationId}) "
        "RETURN n.identifier AS identifier, n.id AS id, n.space AS space, n.boundUserId AS bound, "
        f"{served}n.conversationId AS direct, previous[0] AS privateRun, proposed, bindings, "
        "collect(DISTINCT CASE WHEN c.id IS NOT NULL THEN "
        f"{{id:s.id, run:c.id, user:c.userId{version}}} END) AS sources", exact=True
    )


ERASE_SUPPORT = {
    "Statement": _erase_support("Statement", "[:RESTATES*0..1]-(peer:Statement)-[:GROUNDED_IN|EXTRACTED_FROM]"),
    "Reflection": _erase_support("Reflection", "[:GROUNDED_IN*1..2]"),
    "Skill": _erase_support("Skill", "[:HAS_VERSION]->(v:SkillVersion)-[:DISTILLED_FROM]"),
}
ERASE_EMPTY_HEADS = {
    field: scoped(f"MATCH (r:MemoryRevision {{{field}:$id}}) "
                  "WHERE r.emptied=true AND r.head=true AND r.space IS NOT NULL "
                  "RETURN r.identifier AS identifier, r.space AS space", exact=True)
    for field in ("conversationId", "space", "boundUserId", "userId")
}
ERASE_SETS = scoped(
    "MATCH (c:Conversation {id:$id})<-[i:INCLUDES]-(r:RunSet) "
    "SET r.erasedMembers=coalesce(r.erasedMembers,0) + 1 DELETE i", exact=True
)
ERASE_VERDICTS = scoped(
    "MATCH (c:Conversation {id:$id})-[:HAS_VERDICT]->(v:Verdict) DETACH DELETE v", exact=True
)
ERASE_AGENT_ITEMS = {
    label: scoped(f"MATCH (n:{label} {{space:$space}}) "
                  "RETURN n.id AS id, n.identifier AS identifier, n.space AS space", exact=True)
    for label in ("Statement", "Observation", "Reflection", "Skill", "Entity", "Community", "MemoryRevision")
}
ERASE_AGENT_RECORDS = {
    label: scoped(f"MATCH (n:{label} {{agentId:$agentId}}) DETACH DELETE n", exact=True)
    for label in ("RunSet", "Marker", "DistillationRun")
}
ERASE_AGENT_ASSIGNMENTS = {
    label: scoped(f"MATCH (n:{label} {{agentId:$agentId}}) SET n.formerAgentId=$agentId, n.agentId=''", exact=True)
    for label in ("Conversation", "Message", "ReasoningTrace", "AgentStep", "ToolCall")
}
ERASE_VERSION_COUNTS = scoped(
    "UNWIND $counts AS row MATCH (v:SkillVersion {id:row.id}) SET v.memberCount=row.count", exact=True
)
ERASE_LOST_VERSIONS = scoped(
    "MATCH (s:Skill {identifier:$identifier})-[:HAS_VERSION]->(v:SkillVersion) WHERE v.id IN $lost "
    "RETURN properties(s) AS skill, properties(v) AS version", exact=True
)
ERASE_VERSION_PARTS = scoped(
    "MATCH (v:SkillVersion {id:$id})-[:HAS_STEP|HAS_COMPONENT]->(part) DETACH DELETE part", exact=True
)
ERASE_VERSION = scoped("MATCH (v:SkillVersion {id:$id}) SET v = $props", exact=True)
ERASE_ARCHIVE = scoped("MATCH (s:Skill {identifier:$identifier}) SET s = $props", exact=True)
ERASE_RETAIN = {
    label: scoped(f"MATCH (n:{label} {{identifier:$identifier}}) "
                  f"FOREACH (_ IN CASE WHEN $bind THEN [1] ELSE [] END | SET n.{field}=$user) "
                  "FOREACH (_ IN CASE WHEN $clearRun THEN [1] ELSE [] END | REMOVE n.conversationId,n.messageIndex)"
                  + (" FOREACH (_ IN CASE WHEN size($gone)>0 THEN [1] ELSE [] END | "
                     "SET n.sourceIds=[i IN n.sourceIds WHERE NOT i IN $gone])" if label == "Reflection" else ""),
                  exact=True)
    for label, field in (("Statement", "boundUserId"), ("Reflection", "userId"))
}
_ERASE_HISTORY = ("MATCH (n:Statement {identifier:$identifier})-[:EARLIER_REVISION]->(r:MemoryRevision) "
                  "WHERE r.head=false ")
ERASE_HISTORY_TARGETS = scoped(
    _ERASE_HISTORY + "RETURN n.identifier AS identifier, n.space AS space, r.rev AS revision", exact=True
)
ERASE_HISTORY = scoped(_ERASE_HISTORY + "DETACH DELETE r", exact=True)
ERASE_MEMBERS = scoped(
    "UNWIND $ids AS id MATCH (s:Statement {id:id})<-[:PROMOTED_FROM]-(m:Statement) "
    "WHERE m.mergedInto=s.id RETURN s.id AS owner, collect(DISTINCT m.id) AS members", exact=True
)
ERASE_UNHIDE = scoped(
    "MATCH (s:Statement {id:$owner})<-[:PROMOTED_FROM]-(m:Statement) "
    "WHERE m.mergedInto=s.id AND m.id IN $ids REMOVE m.mergedInto", exact=True
)
ERASE_PROPOSALS = {
    label: scoped(f"UNWIND $ids AS id MATCH (n:{label} {{id:id}})<-[:PROPOSES|SUPPORTED_BY|TARGETS]-(p:Proposal) "
                  "WHERE p.itemId=id OR id IN p.supportIds OR p.targetId IN $gone "
                  "RETURN DISTINCT properties(p) AS props", exact=True)
    for label in ("Statement", "Observation", "Reflection")
}
ERASE_MERGED_PROPOSALS = scoped(
    "UNWIND $ids AS id MATCH (n:Statement {id:id})-[:PROMOTED_FROM]->(:Statement)<-[:PROPOSES]-(p:Proposal) "
    "WHERE id IN p.supportIds RETURN DISTINCT properties(p) AS props", exact=True
)
ERASE_PROPOSAL = scoped("MATCH (p:Proposal {id:$id}) DETACH DELETE p", exact=True)
_PRUNE_SUPPORT = (
    " WITH p OPTIONAL MATCH (p)-[r:SUPPORTED_BY]->(s) WHERE "
    "(s:Conversation AND (p.status<>'promoted' OR p.previousConversation IS NULL OR s.id<>p.previousConversation)) "
    "OR (s:Statement AND NOT s.id IN p.supportIds) DELETE r"
)
# Supporters are independent of the representative and of the (optional)
# comparison target. Read the final stored membership, including on rewrites.
PROPOSAL_SUPPORT = scoped(
    "UNWIND $ids AS key MATCH (p:Proposal {id:key}) WHERE p.kind IN ['fact','decision']"
    + _PRUNE_SUPPORT +
    # Released explicit statements have no user binding or message edge. Use
    # the private proposal to reach them from an indexed conversation id.
    " WITH DISTINCT p OPTIONAL MATCH (c:Conversation {id:p.previousConversation}) "
    "FOREACH (_ IN CASE WHEN c IS NULL OR p.status<>'promoted' THEN [] ELSE [1] END | "
    "MERGE (p)-[:SUPPORTED_BY]->(c)) "
    "WITH p UNWIND p.supportIds AS member MATCH (s:Statement {id:member}) "
    "MERGE (p)-[:SUPPORTED_BY]->(s)", exact=True
)
ERASE_RECOUNT = scoped("MATCH (p:Proposal {id:$id}) SET p += $changes" + _PRUNE_SUPPORT, exact=True)
ERASE_WORDING = scoped(
    "UNWIND $ids AS id MATCH (s:Statement {id:id})<-[:SUPPORTED_BY]-(p:Proposal)-[:PROPOSES]->(n:Statement) "
    "WHERE p.textFrom=id AND p.itemId<>id AND p.status IN ['promoted','demoted'] "
    "RETURN DISTINCT n.id AS id, n.identifier AS identifier, n.space AS space", exact=True
)
ERASE_SUPPORT_ITEMS = {
    label: scoped(f"UNWIND $ids AS id MATCH (n:{label} {{id:id}}) RETURN n.id AS id, "
                  "n.agentId AS agentId, n.promotedFrom AS promotedFrom, n.conversationId AS conversationId"
                  + (", n.subject AS subject, n.predicate AS predicate, n.object AS object, n.text AS text"
                     if label == "Statement" else ""), exact=True)
    for label in ERASE_PROPOSALS
}
ERASE_SUPPORT_MESSAGES = {
    peers: scoped("UNWIND $ids AS id MATCH (s:Statement {id:id})" + path +
                  "RETURN s.id AS id, m.role AS role, c.id AS run, "
                  "c.userId AS user, c.agentId AS agent, m.id AS message", exact=True)
    for peers, path in (
        (False, "-[:EXTRACTED_FROM]->(m:Message)<-[:HAS_MESSAGE]-(c:Conversation) "),
        (True, "-[:RESTATES*0..1]-(peer:Statement)-[:EXTRACTED_FROM|GROUNDED_IN]->(m:Message)"
               "<-[:HAS_MESSAGE]-(c:Conversation) WHERE peer.space=s.space "),
    )
}
VERDICT_HISTORY = scoped(
    "UNWIND $ids AS cid MATCH (c:Conversation {id: cid})-[:HAS_VERDICT]->(v:Verdict) "
    "RETURN c.id AS id, properties(v) AS verdict ORDER BY v.createdAt DESC, v.id DESC", exact=True
)


def erase_owned(label: str, *, history: bool = True) -> list[str]:
    """Remove owned children before removing the node they are reached through."""
    from neo4j_agent_memory.schema.v2 import MEMORY_LABELS

    if label == "MemoryRevision":
        return [scoped("MATCH (r:MemoryRevision {identifier:$identifier}) WHERE r.rev IS NOT NULL DETACH DELETE r",
                       exact=True)]
    if label not in MEMORY_LABELS:
        raise ValueError("unknown memory label")
    base = f"MATCH (n:{label} {{identifier:$identifier}})"
    statements = []
    summary_touch = {"Observation": SUMMARY_TOUCH_OBSERVATION, "Reflection": SUMMARY_TOUCH_REFLECTION}
    if label in summary_touch:
        statements.append(summary_touch[label])
    if label == "Entity":
        statements.append(scoped(base + "<-[:SUPPORTED_BY|TARGETS]-(c:EntityContribution) DETACH DELETE c",
                                 exact=True))
        statements.append(scoped(base + "<-[:ALIAS_OF|CONTRIBUTES_TO]-(x) DETACH DELETE x", exact=True))
    if label == "Skill":
        statements.extend([
            scoped(base + "-[:HAS_VERSION]->(:SkillVersion)-[:HAS_STEP|HAS_COMPONENT]->(x) DETACH DELETE x", exact=True),
            scoped(base + "-[:HAS_VERSION]->(x:SkillVersion) DETACH DELETE x", exact=True),
        ])
    if history:
        statements.append(scoped(base + "-[:EARLIER_REVISION]->(x:MemoryRevision) DETACH DELETE x", exact=True))
    statements.append(scoped(base + " DETACH DELETE n", exact=True))
    return statements


class PlacedDecision:
    """Pin every write and its read-back to the same public identity.

    When two Memory instances both saw a free id, only one candidate
    identifier can satisfy Statement.id uniqueness. The losing transaction
    rolls back before it can replace links or a different space's content.
    """

    EXISTING = _rewrite(DECISION_EXISTING, "RETURN labels(s)", "RETURN s.identifier AS identifier, labels(s)")
    RECORD = scoped(
        "MERGE (d:Statement {id:$id, identifier:$identifier, space:$space}) "
        "ON CREATE SET d:Decision, d.userId = $userId, d.saidAt = $now "
        f"WITH d WHERE {_RECORDABLE_D} {identity.update('d', 'Decision')}SET d += $props"
    )
    OUTCOME = scoped(
        f"MATCH (d:Statement {{identifier:$identifier}}) WITH d WHERE d.id = $id AND d.space = $space AND {_RECORDABLE_D} "
        + identity.update("d", "Decision", changed=identity.differs("d.outcome", "$outcome"))
        + "SET d.outcome = $outcome, d.updatedAt = $now"
    )
    _OWNER = (
        "MATCH (s:Statement {identifier:$identifier}) WITH s WHERE s:Decision AND s.id = $id AND s.space = $space "
        "AND (s.boundUserId IS NULL OR s.boundUserId = $boundUserId) "
    )
    READ = _OWNER + _DECISION_ROW
    LINKS = _OWNER + (
        "MATCH (s)-[r]->(x:Statement) WHERE x.space = $personalSpace "
        "AND type(r) IN ['HAS_PRECEDENT', 'GOVERNED_BY'] "
        "RETURN s.id AS decisionId, type(r) AS type, x.id AS targetId, r.method AS method, r.score AS score "
        "ORDER BY decisionId, type, targetId"
    )


class Workbench:
    """Statements for agent records, run metadata and step influences."""

    INFLUENCE = (
        "UNWIND $links AS link MATCH (s:AgentStep {id: link.stepId}), (e:Entity {id: link.entityId}) "
        "MERGE (s)-[r:INFLUENCED]->(e) ON CREATE SET r.createdAt = $now, r.source = $source"
    )
    ONTOLOGY_CREATE = "CREATE (o:Ontology {id:$id, name:$name, source:$source, createdAt:$at, workspaceDefault:false})"
    ONTOLOGY_REVISE = (
        "MATCH (o:Ontology {id:$id}) CREATE (r:OntologyRevision) SET r += $revision MERGE (o)-[:HAS_REVISION]->(r)"
    )
    ONTOLOGY_ASSIGN = (
        "MATCH (a:Agent {id:$agent}), (r:OntologyRevision {id:$revision}) MERGE (a)-[:USES_ONTOLOGY]->(r)"
    )
    AGENT_CREATE = "CREATE (a:Agent {id: $agentId}) SET a += $props"
    AGENT_UPDATE = "MATCH (a:Agent {id: $agentId}) SET a += $props"
    CRITERIA = (
        "MATCH (a:Agent {id: $agentId}) CREATE (r:CriteriaRevision {id: $id}) SET r += $props "
        "MERGE (a)-[:HAS_CRITERIA]->(r)"
    )
    VERDICT_APPEND = (
        "MATCH (c:Conversation {id: $conversationId}) "
        "CREATE (v:Verdict) SET v += $props MERGE (c)-[:HAS_VERDICT]->(v)"
    )
    VERDICT_JUDGE = (
        "MATCH (c:Conversation {id: $conversationId}) WHERE toString(c.judgeRequestedAt) = $request "
        "AND NOT EXISTS { MATCH (c)-[:HAS_VERDICT]->(j:Verdict) WHERE j.source = 'judge' AND j.createdAt >= c.judgeRequestedAt } "
        "CREATE (v:Verdict) SET v += $props MERGE (c)-[:HAS_VERDICT]->(v) REMOVE c.judgeFailures, c.judgeError"
    )
    RUN_SET_CREATE = "CREATE (s:RunSet) SET s += $props"
    RUN_SET_INCLUDE = (
        "MATCH (s:RunSet {id: $id}) UNWIND $members AS member MATCH (c:Conversation {id: member.id}) "
        "MERGE (s)-[:INCLUDES {id: member.key}]->(c)"
    )
    MARKER = "CREATE (m:Marker {id: $id}) SET m += $props"
    DELETE_AGENT = (
        "MATCH (c:Conversation {agentId: $agentId}) SET c.formerAgentId = c.agentId REMOVE c.agentId"
    )
    ASSIGN = "UNWIND $ids AS id MATCH (c:Conversation {id: id}) SET c.agentId = $agentId"
    RUN_UPDATE = "MATCH (c:Conversation {id: $conversationId}) SET c += $props"
    RUN_MESSAGES = (
        "MATCH (c:Conversation {id: $conversationId})-[:HAS_MESSAGE]->(m:Message) "
        "WHERE m.space = c.space "
        f"RETURN {_MESSAGE_ROW}, m.afterStepId AS afterStepId, m.tokenCount AS tokenCount ORDER BY m.index, m.id"
    )
    RUN_STEPS = (
        "MATCH (c:Conversation {id: $conversationId})-[:HAS_TRACE]->(rt:ReasoningTrace)-[:HAS_STEP]->(s:AgentStep) "
        "WHERE rt.space = c.space AND s.space = c.space "
        "OPTIONAL MATCH (s)-[:USED_TOOL]->(tc:ToolCall) WHERE coalesce(tc.space, s.space) = c.space "
        f"RETURN {_STEP_ROW}, tc.id AS toolId, properties(tc) AS tool ORDER BY createdAt, stepNumber, id, tc.createdAt, tc.id"
    )
CONTRIBUTION_MOVE = (
    "MATCH (c:EntityContribution {id:$id}) SET c.id = $newId, c.agentId = $agentId"
)

CONTRIBUTION_REFRESH = (
    "MATCH (c:EntityContribution)-[:CONTRIBUTES_TO]->(e:Entity) "
    "WHERE $runId IS NULL OR $runId IN c.runIds RETURN DISTINCT e.key AS key ORDER BY key"
)

# A unit can contain both personal statements and agent statements. The
# candidate lanes, repair and writes run once for each exact source space.
RECONCILE_SPACE_WORK = _stage(_rewrite(_RECONCILE_WORK, "RETURN ", "RETURN s.space AS space, "))
_space_messages = _rewrite(RECONCILE_WORK_OF_MESSAGES, "MATCH (m:Message) WHERE m.id IN $messageIds",
                           "UNWIND $messageIds AS id MATCH (m:Message {id:id})")
_space_messages = _rewrite(_space_messages, _in_user("s"), _in_user("m"))
RECONCILE_SPACE_MESSAGES = scoped(_rewrite(_space_messages, "RETURN ", "RETURN s.space AS space, "))
ANALYSIS_AGENT_SIZES = (
    "MATCH (s:Statement) WHERE s.space STARTS WITH 'agent:' "
    "RETURN s.space AS space, count(s) + sum(COUNT { (s)-[:ABOUT]->(:Entity) }) AS size ORDER BY space"
)
AGENT_REFLECTIONS = (
    "MATCH (r:Reflection {space:$space}) WHERE r.conversationId IS NULL "
    f"RETURN {_USER_REFLECTION_FIELDS} ORDER BY id"
)
_agent_summaries = _rewrite(_SUMMARY_NODES.format(where="coalesce(c.agentId,'') = $agentId"),
                            "WHERE x.supersededById", "WHERE x.space = $space AND x.supersededById")
AGENT_SUMMARIES = _rewrite(_agent_summaries, "RETURN c.id", "RETURN c.userId AS userId, c.id")
AGENT_CONVERSATION_STARTS = _stage(_CONVERSATION_STARTS.format(
    where="<<run_owner>><<message_in_run>>coalesce(c.agentId,'') = $agentId", fields="c.userId AS userId, ",
))
AGENT_REFLECTION_GROUNDING = _stage(
    "MATCH (r:Reflection {id:$reflectionId}) WHERE <<derived_reflection>>r.space = $space "
    "UNWIND $sourceIds AS source MATCH (t:Reflection|Observation {id:source}) WHERE t.space = $space "
    "MERGE (r)-[g:GROUNDED_IN]->(t) ON CREATE SET g.id = " + grounding_id("r", "t"), write=True
)


class WorkbenchSkills:
    """Job records are not memories. Drafts have neither a status nor a published version."""

    CREATE_JOB = "CREATE (j:DistillationRun) SET j += $props"
    JOB = "MATCH (j:DistillationRun {id:$id}) RETURN properties(j) AS job"
    # Lock the job before testing the stage, as for FLUSH_CLAIM.
    CLAIM = (
        "MATCH (j:DistillationRun {id:$id}) SET j.id = j.id WITH j "
        "WHERE j.stage = 'selecting' AND j.agentId = $agentId "
        "WITH CASE WHEN count(j) = 1 THEN 'committed' ELSE 'changed' END AS outcome RETURN outcome"
    )
    PROGRESS = "MATCH (j:DistillationRun {id:$id}) SET j += $props"
    REQUESTABLE = (
        "UNWIND $ids AS id MATCH (c:Conversation {id:id}) WHERE coalesce(c.agentId,'') = $agentId RETURN c.id AS id"
    )
    _ELIGIBLE = "NOT EXISTS { MATCH (:RunSet {heldOut:true})-[:INCLUDES]->(c) } "
    SELECT = (
        "MATCH (c:Conversation) WHERE coalesce(c.agentId,'') = $agentId AND c.completedAt IS NOT NULL AND "
        + _ELIGIBLE + "RETURN c.id AS id, c.userId AS userId, c.completedAt AS at ORDER BY at DESC, id LIMIT $limit"
    )
    _REQUEST = "($workspace OR coalesce(c.agentId, '') = $agentId) AND " + _ELIGIBLE
    SELECT_IDS = (
        "UNWIND $ids AS id MATCH (c:Conversation {id:id}) WHERE " + _REQUEST +
        "RETURN c.id AS id, c.userId AS userId"
    )
    _TRACE = _REQUEST + "AND rt.completedAt IS NOT NULL AND EXISTS { MATCH (rt)-[:HAS_STEP]->(:AgentStep) } "
    CHECK_TRACES = (
        "UNWIND $sources AS src MATCH (c:Conversation {id:src.conversationId})-[:HAS_TRACE]->"
        "(rt:ReasoningTrace {id:src.id}) WHERE " + _TRACE +
        "AND rt.conversationId=c.id AND coalesce(c.userId,'')=src.userId AND coalesce(rt.userId,'')=src.userId "
        "SET rt.id=rt.id WITH CASE WHEN count(DISTINCT rt)=size($sources) THEN 'committed' ELSE 'erased' END AS outcome RETURN outcome"
    )
    TRACES = (
        "UNWIND $ids AS id MATCH (c:Conversation {id:id})-[:HAS_TRACE]->(rt:ReasoningTrace) WHERE " + _TRACE +
        "RETURN rt.id AS id, rt.conversationId AS conversationId, rt.task AS task, rt.userId AS userId, "
        "rt.success AS success, rt.outcome AS outcome, rt.startedAt AS startedAt, rt.completedAt AS completedAt, "
        f"CASE WHEN $judged AND {_LEARN_JUDGED} THEN rt.judgedVerdict ELSE null END AS judgedVerdict "
        "ORDER BY startedAt, conversationId, id"
    )
    DRAFT = scoped(_rewrite(SKILL_WRITE, _LEARN_ORIGIN, "'skills'", count=2))
    VERSION = scoped(_rewrite(SKILL_VERSION_WRITE, _LEARN_ORIGIN, "'skills'"))
    MEMBERS = (
        "UNWIND $traceIds AS id MATCH (sv:SkillVersion {id:$versionId}), (rt:ReasoningTrace {id:id}) "
        "MERGE (sv)-[:DISTILLED_FROM]->(rt)"
    )
    SKILLS = (
        "UNWIND $ids AS id MATCH (sk:Skill {id:id})-[:HAS_VERSION]->(sv:SkillVersion) "
        "WHERE sk.agentId IS NOT NULL AND sk.latestVersionId = sv.id "
        "OPTIONAL MATCH (sv)-[:HAS_STEP]->(s:SkillStep) WITH sk, sv, s ORDER BY s.position "
        "WITH sk, sv, collect(properties(s)) AS steps "
        "OPTIONAL MATCH (sv)-[:DISTILLED_FROM]->(rt:ReasoningTrace) "
        "RETURN properties(sk) AS skill, properties(sv) AS version, steps, collect(rt.id) AS traces"
    )
    PUBLISH = (
        "MATCH (sk:Skill {id:$id}) "
        + identity.update("sk", "Skill", changed=identity.differs("sk.space", "$space")) +
        # The next publication will name the departure as its direct parent.
        # Retain the withdrawn workspace revision too for snapshot recovery.
        "FOREACH (_ IN CASE WHEN sk.space = 'org:' AND $space <> 'org:' AND previousRev IS NOT NULL "
        "THEN [1] ELSE [] END | SET sk.withdrawnRevs = coalesce(sk.withdrawnRevs, []) + [previousRev]) "
        "SET sk.space = $space, sk.status = $status, sk.publishedBy = $by, sk.publishedByKind = $byKind, "
        "sk.publishedAt = $now, sk.updatedAt = $now, "
        "sk.publishedVersionId = CASE WHEN $status = 'published' THEN sk.latestVersionId ELSE null END "
        "WITH sk MATCH (sk)-[:HAS_VERSION]->(sv:SkillVersion) WHERE sv.id = sk.latestVersionId "
        "SET sv.space = $space, sv.publishedAt = CASE WHEN $status = 'published' THEN $now ELSE null END "
        "WITH sv MATCH (sv)-[:HAS_STEP|HAS_COMPONENT]->(part) SET part.space = $space"
    )
    LATER_CALLS = (
        "MATCH (c:Conversation)-[:HAS_TRACE]->(:ReasoningTrace)-[:HAS_STEP]->(:AgentStep)-[:USED_TOOL]->(tc:ToolCall) "
        "WHERE coalesce(c.agentId,'') = $agentId AND coalesce(c.startedAt,c.createdAt) > $since "
        "AND tc.createdAt > $since AND tc.toolName IN $tools "
        "RETURN tc.toolName AS tool, tc.status AS status"
    )
    DRIFT = "MATCH (s:Skill {id:$id}) SET s.driftStatus = $status, s.driftReason = $reason"


TOMBSTONE_RECORD = scoped(
    "UNWIND $rows AS row MERGE (t:Tombstone {id:row.tombstoneId}) ON CREATE SET "
    "t.identifier=row.identifier, t.rev=row.rev, t.space=row.space, t.origin=$origin, "
    "t.reason=$reason, t.forgottenAt=$at, t.forgottenBy=$by, t.forgottenByKind=$byKind", exact=True
)
WITHDRAWAL_RECORD = "MERGE (w:Withdrawal {id:$id}) ON CREATE SET w += $props"

JOURNAL_APPEND = (
    "MERGE (counter:PipelineMeta {id:$counterId, workspaceId:''}) "
    "SET counter.seq=coalesce(counter.seq,0) + 1 WITH counter "
    "MERGE (j:JournalEntry {id:$entry.id, op:$entry.op, args:$entry.args}) "
    "ON CREATE SET j += $entry, j.seq=counter.seq"
)

CURATION_MERGE_MEMBERS = (
    "MATCH (owner:Statement {id:$id}) WITH owner UNWIND $ids AS id "
    "MATCH (member:Statement {id:id}) SET member.mergedInto=owner.id "
    "MERGE (member)-[:PROMOTED_FROM]->(owner)"
)
