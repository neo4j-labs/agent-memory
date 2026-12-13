"""Schema version 1.

Version 1 is NAMS's tenant-database schema plus a small set of additions the
core needs. It is a starting point: later versions change it under the rules in
DESIGN.md section 6.6.

Every index and constraint is declared as data, a `SchemaObject` (its name,
kind, label, properties and the pattern variable its statement uses), and the
statements are generated from the declarations. The NAMS_* tables below are
transcribed from NAMS's tenant-database schema. The CORE_* tables further down
are this project's additions. `SCHEMA_OBJECTS` is
version 1 for a fresh store, in the order `setup()` created it; version 2
(`v2.py`) is declared as a difference from it.
"""

from __future__ import annotations

from neo4j_agent_memory.schema.shared import (
    SCOPED_VECTOR_INDEX_TEMPLATE, SchemaKind, SchemaObject, constraint_names, index_names, statements_of,
)

SCHEMA_VERSION = 1


def _range(name: str, label: str, prop: str, variable: str, *, relationship: bool = False) -> SchemaObject:
    return SchemaObject(name, SchemaKind.RANGE, label, (prop,), variable, relationship)


def _fulltext(name: str, label: str, props: tuple[str, ...], variable: str) -> SchemaObject:
    return SchemaObject(name, SchemaKind.FULLTEXT, label, props, variable)


def _unique(name: str, label: str, props: tuple[str, ...], variable: str) -> SchemaObject:
    return SchemaObject(name, SchemaKind.UNIQUE, label, props, variable)


# --- NAMS baseline (transcribed from NAMS's tenant-database schema) ----------

NAMS_NODE_OBJECTS: tuple[SchemaObject, ...] = (
    _range("idx_conversation_workspace", "Conversation", "workspaceId", "c"),
    _range("idx_conversation_id", "Conversation", "id", "c"),
    _range("idx_conversation_user", "Conversation", "userId", "c"),
    _range("idx_conversation_updated_at", "Conversation", "updatedAt", "c"),
    _range("idx_message_conversation", "Message", "conversationId", "m"),
    _range("idx_entity_workspace", "Entity", "workspaceId", "e"),
    _range("idx_entity_id", "Entity", "id", "e"),
    _range("idx_entity_name", "Entity", "name", "e"),
    _range("idx_entity_type", "Entity", "type", "e"),
    _range("idx_entity_canonical_name", "Entity", "canonicalName", "e"),
    _range("idx_entity_updated_at", "Entity", "updatedAt", "e"),
    _range("idx_entity_confidence", "Entity", "confidence", "e"),
    _range("idx_toolcall_step", "ToolCall", "stepId", "tc"),
    _range("idx_agentstep_conversation", "AgentStep", "conversationId", "s"),
    _range("idx_reasoningtrace_id", "ReasoningTrace", "id", "rt"),
    _range("idx_reasoningtrace_conversation", "ReasoningTrace", "conversationId", "rt"),
    _range("idx_reasoningtrace_user", "ReasoningTrace", "userId", "rt"),
    _range("idx_reasoningtrace_success", "ReasoningTrace", "success", "rt"),
    _range("idx_reasoningtrace_error_kind", "ReasoningTrace", "errorKind", "rt"),
    _range("idx_agentstep_trace", "AgentStep", "traceId", "s"),
    _range("idx_tool_toolname", "Tool", "toolName", "t"),
    _range("idx_toolcall_status", "ToolCall", "status", "tc"),
    _range("idx_observation_conversation", "Observation", "conversationId", "o"),
    _range("idx_reflection_conversation", "Reflection", "conversationId", "r"),
    _range("idx_message_id", "Message", "id", "m"),
    _range("idx_agentstep_id", "AgentStep", "id", "s"),
    _range("idx_toolcall_id", "ToolCall", "id", "tc"),
    _range("idx_observation_id", "Observation", "id", "o"),
    _range("idx_reflection_id", "Reflection", "id", "r"),
    _range("idx_conversation_created_at", "Conversation", "createdAt", "c"),
    _range("idx_message_created_at", "Message", "createdAt", "m"),
    _range("idx_agentstep_created_at", "AgentStep", "createdAt", "s"),
    _range("idx_toolcall_created_at", "ToolCall", "createdAt", "tc"),
    _range("idx_toolcall_conversation", "ToolCall", "conversationId", "tc"),
    _range("idx_message_extraction_status", "Message", "extractionStatus", "m"),
    _range("idx_agentstep_extraction_status", "AgentStep", "extractionStatus", "s"),
    _range("idx_toolcall_extraction_status", "ToolCall", "extractionStatus", "tc"),
    _range("idx_entity_norm_name", "Entity", "normName", "e"),
    _range("idx_alias_norm", "Alias", "norm", "a"),
    _unique("pipeline_meta_key", "PipelineMeta", ("id", "workspaceId"), "m"),
    _range("idx_entity_user_id", "Entity", "userId", "e"),
    _range("idx_skill_id", "Skill", "id", "s"),
    _range("idx_skill_workspace", "Skill", "workspaceId", "s"),
    _range("idx_skill_status", "Skill", "status", "s"),
    _range("idx_skillversion_id", "SkillVersion", "id", "sv"),
    _range("idx_skillversion_skill", "SkillVersion", "skillId", "sv"),
    _range("idx_skillcomponent_version", "SkillComponent", "skillVersionId", "sc"),
    _range("idx_distillationrun_id", "DistillationRun", "id", "dr"),
    _range("idx_distillationrun_workspace", "DistillationRun", "workspaceId", "dr"),
    _range("idx_distillationrun_status", "DistillationRun", "status", "dr"),
)
NAMS_NODE_STATEMENTS = tuple(o.statement() for o in NAMS_NODE_OBJECTS)


NAMS_RELATIONSHIP_INDEX_OBJECTS: tuple[SchemaObject, ...] = (
    _range("idx_sameas_status", "SAME_AS", "status", "r", relationship=True),
)
NAMS_RELATIONSHIP_INDEX_STATEMENTS = tuple(o.statement() for o in NAMS_RELATIONSHIP_INDEX_OBJECTS)


NAMS_FULLTEXT_INDEX_OBJECTS: tuple[SchemaObject, ...] = (
    _fulltext("idx_entity_fulltext", "Entity", ("name", "description"), "e"),
)
NAMS_FULLTEXT_INDEX_STATEMENTS = tuple(o.statement() for o in NAMS_FULLTEXT_INDEX_OBJECTS)


NAMS_VECTOR_INDEX_SPECS = (
    ('idx_message_embedding', 'm:Message', 'm.embedding'),
    ('idx_entity_embedding', 'e:Entity', 'e.embedding'),
    ('idx_entity_name_embedding', 'e:Entity', 'e.nameEmbedding'),
    ('idx_observation_embedding', 'o:Observation', 'o.embedding'),
    ('idx_reflection_embedding', 'r:Reflection', 'r.embedding'),
    ('idx_reasoningtrace_task_embedding', 'rt:ReasoningTrace', 'rt.taskEmbedding'),
    ('idx_agentstep_embedding', 's:AgentStep', 's.embedding'),
)

NAMS_VECTOR_INDEX_TEMPLATE = "CREATE VECTOR INDEX %s IF NOT EXISTS FOR (%s) ON (%s) OPTIONS {indexConfig: {`vector.dimensions`: %d, `vector.similarity_function`: 'cosine'}}"


def nams_vector_index_statements(dimensions: int) -> tuple[str, ...]:
    """NAMS's vector index DDL, sized to the configured embedding dimension."""
    return tuple(
        NAMS_VECTOR_INDEX_TEMPLATE % (name, on, prop, dimensions)
        for name, on, prop in NAMS_VECTOR_INDEX_SPECS
    )


def nams_statements(dimensions: int) -> tuple[str, ...]:
    """Every DDL statement NAMS applies to a tenant database, in NAMS's order."""
    return (
        *NAMS_NODE_STATEMENTS,
        *nams_vector_index_statements(dimensions),
        *NAMS_RELATIONSHIP_INDEX_STATEMENTS,
        *NAMS_FULLTEXT_INDEX_STATEMENTS,
    )


# --- Core additions -----------------------------------------------------------
#
# Everything below is this project's. Each construct is in the portable subset that
# runs on both Neo4j 2026.10 and embedded Relate 1.2.

# NAMS creates its vector indexes without filterable properties. A scoped search
# (`SEARCH ... WHERE n.userId = $user`) fails on such an index, and `IF NOT
# EXISTS` will not change an index that already exists. Version 1 therefore
# declares the same seven indexes, under NAMS's names, with the properties the
# core filters on. A store NAMS provisioned has to drop and re-create them once;
# `upgrade_from_nams_statements` gives the statements.
SCOPE_FILTERS: dict[str, tuple[str, ...]] = {
    "idx_message_embedding": ("userId", "conversationId"),
    "idx_entity_embedding": ("userId",),
    "idx_entity_name_embedding": ("userId",),
    "idx_observation_embedding": ("conversationId",),
    "idx_reflection_embedding": ("conversationId",),
    "idx_reasoningtrace_task_embedding": ("userId", "conversationId"),
    "idx_agentstep_embedding": ("conversationId", "traceId"),
}

# Vector indexes the core adds: (name, pattern, property, filterable properties).
CORE_VECTOR_INDEX_SPECS = (
    ("idx_statement_embedding", "s:Statement", "s.embedding", ("userId", "conversationId")),
    ("idx_skill_embedding", "sk:Skill", "sk.embedding", ("namespace",)),
)

CORE_CONSTRAINT_OBJECTS: tuple[SchemaObject, ...] = (
    # One property built from scope, type and normalised name. NAMS has no
    # uniqueness on Entity and serialises writers with a lock instead.
    _unique("entity_key", "Entity", ("key",), "e"),
    _unique("statement_id", "Statement", ("id",), "s"),
)
CORE_CONSTRAINT_STATEMENTS = tuple(o.statement() for o in CORE_CONSTRAINT_OBJECTS)

CORE_RANGE_INDEX_OBJECTS: tuple[SchemaObject, ...] = (
    _range("idx_statement_user", "Statement", "userId", "s"),
    _range("idx_statement_conversation", "Statement", "conversationId", "s"),
    _range("idx_message_user", "Message", "userId", "m"),
    _range("idx_conversation_session", "Conversation", "sessionId", "c"),
)
CORE_RANGE_INDEX_STATEMENTS = tuple(o.statement() for o in CORE_RANGE_INDEX_OBJECTS)


CORE_FULLTEXT_INDEX_OBJECTS: tuple[SchemaObject, ...] = (
    _fulltext("idx_message_fulltext", "Message", ("content",), "m"),
    _fulltext("idx_statement_fulltext", "Statement", ("text",), "s"),
    _fulltext("idx_skill_fulltext", "Skill", ("name", "description"), "sk"),
)
CORE_FULLTEXT_INDEX_STATEMENTS = tuple(o.statement() for o in CORE_FULLTEXT_INDEX_OBJECTS)


# Properties the core adds to labels NAMS already has. A NAMS store needs these
# backfilled before scoped search over the label is complete.
CORE_ADDED_PROPERTIES: dict[str, tuple[str, ...]] = {
    "Conversation": ("sessionId",),
    "Message": ("userId", "index", "ingestedAt"),
    "Entity": ("key",),
    "Observation": ("startIndex", "endIndex", "startTime", "endTime"),
    "Skill": ("namespace", "embedding"),
    # Summaries (ADR 0093): `inputKey` on every reflection the core
    # writes; the rest on user-level reflections (no conversationId) and, for the times, on
    # conversation reflections too. Written only while `summarize.enabled` is on.
    "Reflection": ("inputKey", "userId", "kind", "sourceIds", "startTime", "endTime", "updatedAt"),
}

# Where the schema version and embedding configuration are recorded. It reuses
# NAMS's PipelineMeta label and its (id, workspaceId) uniqueness constraint.
META_LABEL = "PipelineMeta"
META_ID = "schema"
META_PROPERTIES = ("schemaVersion", "embeddingModel", "embeddingDimensions")

# Stage cursors: where each write stage has got to in each conversation, so that a
# flush resumes after the last message a stage finished. Core bookkeeping on NAMS's
# PipelineMeta label, in an id namespace of its own (`stage:<stage>:<conversationId>`,
# workspaceId ''); NAMS reads none of them. No index or constraint is added. Like
# CORE_ADDED_PROPERTIES, these are the written record and nothing reads them at
# run time. Part of version 1, added after it first shipped without a version change
# (schema/CHANGELOG.md; ADR 0083).
STAGE_CURSOR_ID_PREFIX = "stage:"
STAGE_CURSOR_PROPERTIES = (
    "leaseHolder", "leaseUntil",
    "id", "workspaceId", "stage", "conversationId", "userId", "conversationCreatedAt",
    "throughIndex", "throughId", "throughCount", "prompt", "failures", "lastError", "skipped", "updatedAt",
)

# The origin marker (ADR 0084): an Entity the extract stage creates carries
# `origin: 'extract'`, set on create only; an entity with no `origin` counts as stored
# explicitly (add_entity, NAMS, or written before the marker), and add_entity clears it
# while a write stage is enabled. Resolution's merge keeps the explicit one (ADR 0082).
# No index or constraint. The written record, like CORE_ADDED_PROPERTIES; part of version
# 1, added after it first shipped without a version change (schema/CHANGELOG.md).
ENTITY_ORIGIN_PROPERTY = "origin"
ENTITY_ORIGIN_EXTRACT = "extract"

# Reconciliation's decisions (ADR 0091): the properties
# a SUPERSEDED_BY or CONTRADICTS link written by the `reconcile` stage carries, both kinds
# (`prompt` and `model` on a judged decision; `similarity` on a vector or KNN candidate) and
# SUPERSEDED_BY's alone. The stage alone writes `Statement.validUntil`. No index, constraint or
# label; like CORE_ADDED_PROPERTIES, the written record, and nothing reads it at run time.
RECONCILE_DECISION_PROPERTIES = (
    "id", "probability", "method", "reason", "prompt", "model", "lane", "similarity", "stage", "decidedAt",
)
SUPERSEDED_BY_ONLY_PROPERTIES = ("closed",)
RECONCILE_LINK_PROPERTIES = (*RECONCILE_DECISION_PROPERTIES, *SUPERSEDED_BY_ONLY_PROPERTIES)

# Entity communities and their summaries (ADR 0094): one
# `Community` node per community of a user's entities, linked from each live member by
# `IN_COMMUNITY`, written only while `communities.enabled` or `communities.summaries` is
# on. No index or constraint. The written record, like CORE_ADDED_PROPERTIES; part of
# version 1, added after it first shipped without a version change (schema/CHANGELOG.md).
COMMUNITY_LABEL = "Community"
IN_COMMUNITY = "IN_COMMUNITY"
COMMUNITY_PROPERTIES = (
    "id", "userId", "size", "algorithm", "runSize", "runConfig", "runHash", "createdAt", "updatedAt",
    "name", "summary", "summaryInputHash", "summaryPrompt", "summaryModel", "summarizedAt",
    "summaryFailures", "summaryError",
)

# The graph analysis results (ADR 0105), each written only while its value is on: per-user
# analysis records on PipelineMeta, in an id namespace of their own (`analysis:<step>:<userId>`,
# workspaceId ''), whose MERGE is also the per-user write lock of the after-pass steps; and
# `salience` on Message, Statement and live Entity. No index or constraint. The written record,
# like CORE_ADDED_PROPERTIES; part of version 1, added after it first shipped without a version
# change (schema/CHANGELOG.md).
ANALYSIS_ID_PREFIX = "analysis:"
ANALYSIS_RECORD_PROPERTIES = (
    "leaseHolder", "leaseUntil",
    "id", "workspaceId", "step", "userId", "runConfig", "runSize", "runHash", "lockedAt", "updatedAt",
)
SALIENCE_PROPERTY = "salience"
# Structural embeddings: `structEmbedding` on Message, Statement and live Entity, and STRUCT_SIMILAR {score, runHash}
# from each node to its nearest of the same user.
STRUCT_EMBEDDING_PROPERTY = "structEmbedding"
STRUCT_SIMILAR = "STRUCT_SIMILAR"
# Path embeddings: one EntityPath per sampled chain of a user's entities, linked to each by THROUGH {position}.
ENTITY_PATH_LABEL = "EntityPath"
THROUGH = "THROUGH"
ENTITY_PATH_PROPERTIES = (
    "id", "userId", "method", "text", "textHash", "embedding", "length", "entityIds", "weight", "runHash",
    "createdAt", "updatedAt",
)
# Link prediction: SUGGESTED_RELATION from the smaller id to the larger, between two live entities
# of one user; never a relation type. Betweenness: `betweenness` on live Entity. Entity resolution's
# structure-aware embeddings: `neighbourhoodEmbedding` on live Entity (ADR 0105).
SUGGESTED_RELATION = "SUGGESTED_RELATION"
SUGGESTED_RELATION_PROPERTIES = ("id", "score", "method", "commonNeighbours", "runHash", "createdAt")
BETWEENNESS_PROPERTY = "betweenness"
NEIGHBOURHOOD_EMBEDDING_PROPERTY = "neighbourhoodEmbedding"
# Retention (ADR 0113):
# properties on Message, Statement and Observation, written only while `retention.enabled` is on
# (and by the internal reinstate, release and clear_states), and two more on the per-user record
# `analysis:retention:<userId>`. No label, index or constraint; nothing reads these at run time.
RETENTION_PROPERTIES = (
    "retention", "retentionReason", "retentionPolicy", "retentionSince", "retentionDecidedAt",
    "retentionTouchedAt", "retentionRetrievedAt", "retentionRetrievals",
)
RETENTION_STATES = ("demoted", "archived", "kept")
RETENTION_REASONS = (
    "covered:superseded", "age:superseded", "covered:statements", "covered:reflection", "age", "never_retrieved",
    "low_salience", "kept:caller",
)
RETENTION_RECORD_PROPERTIES = (*ANALYSIS_RECORD_PROPERTIES, "retentionReference", "retentionReads")
# The outcome scorer (ADR 0144): a model's judgement of whether a run or a
# conversation accomplished what was asked, on `ReasoningTrace` and on `Conversation` themselves,
# written only by the `outcome` stage while `outcome.enabled` (and, for conversations,
# `outcome.conversations`) is on. Never `success` or `outcome`, which stay the caller's. What the
# judgement saw is `judgedTraceUpdatedAt` on a trace (its `updatedAt`, else `completedAt`, as the engine's text of it) and
# `judgedMessageCount` (messages of `outcome.roles`) with `judgedLastMessageId` (the last of them)
# on a conversation. No label, index or constraint; the written record, like
# CORE_ADDED_PROPERTIES. Part of version 1, added after it first shipped without a version
# change (schema/CHANGELOG.md).
OUTCOME_VERDICTS = ("succeeded", "failed", "cannot_tell")
OUTCOME_JUDGED_BY = ("model",)
OUTCOME_PROPERTIES = (
    "judgedVerdict", "judgedScore", "judgedReason", "judgedBy", "judgedModel", "judgedPrompt", "judgedAt",
    "judgedFailures", "judgedError", "judgedSkipped",
)
OUTCOME_TRACE_PROPERTIES = (*OUTCOME_PROPERTIES, "judgedTraceUpdatedAt")
OUTCOME_CONVERSATION_PROPERTIES = (*OUTCOME_PROPERTIES, "judgedMessageCount", "judgedLastMessageId")

NAMS_LABELS = (
    "Conversation", "Message", "Entity", "Alias", "PipelineMeta",
    "ReasoningTrace", "AgentStep", "ToolCall", "Tool", "Observation", "Reflection",
    "Skill", "SkillVersion", "SkillStep", "SkillComponent", "DistillationRun",
)
CORE_LABELS = ("Statement", "Fact", "Preference", "Decision")

# NAMS writes an entity relationship with its real type when the type is on the
# workspace's allowlist, and as RELATED_TO with the raw name in `predicate`
# otherwise.
NAMS_DEFAULT_ALLOWED_RELATIONS = (
    "WORKS_AT", "FOUNDED_BY", "LIVES_IN", "LOCATED_IN",
    "MEMBER_OF", "SUBSIDIARY_OF", "PARTICIPATED_IN", "KNOWS",
)
NAMS_FALLBACK_RELATION = "RELATED_TO"

NAMS_RELATIONSHIP_TYPES = (
    "HAS_MESSAGE", "HAS_STEP", "HAS_TRACE", "USED_TOOL", "INSTANCE_OF",
    "INITIATED_BY", "TRIGGERED_BY", "TOUCHED", "INFLUENCED", "MENTIONS",
    "EXTRACTED_FROM", "SAME_AS", "MERGED_REL", "ALIAS_OF",
    "HAS_OBSERVATION", "HAS_REFLECTION", "GROUNDED_IN",
    "HAS_VERSION", "DERIVED_BY", "HAS_COMPONENT", "DISTILLED_FROM", "SUPERSEDES", "CALLS",
    NAMS_FALLBACK_RELATION, *NAMS_DEFAULT_ALLOWED_RELATIONS,
)
CORE_RELATIONSHIP_TYPES = ("ABOUT", "SUPERSEDED_BY", "RESTATES", "CONTRADICTS", "CHOSE", "REJECTED",
                           "GOVERNED_BY", "HAS_PRECEDENT")

# Procedural and decision memory (ADR 0099). Written only while `learn.enabled` is on. A verbatim
# policy rule is a `Statement` with this extra label, found by the statement indexes.
# It is kept out of CORE_LABELS, which the snapshot's queries are built from, so the
# snapshot does not change with the switch off; a store holding rules cannot be snapshotted.
RULE_LABEL = "Rule"
# `origin` on a Skill and on a Statement:Decision that `learn` wrote (as ADR 0084 marks entities).
LEARN_ORIGIN = "learn"
LEARN_SKILL_PROPERTIES = ("userId", "origin", "leaderTraceId", "intent", "topics", "toolChain", "retiredAt", "retiredReason")
LEARN_SKILL_VERSION_PROPERTIES = ("settingsDigest", "prompt", "model", "memberCount", "laterSuccesses", "laterFailures",
                                  "checkedAt")
LEARN_DECISION_PROPERTIES = ("outcome", "traceId", "origin", "precedentCheckedAt")


def _vector(name: str, on: str, prop: str, filters: tuple[str, ...]) -> SchemaObject:
    """A VECTOR index from a spec's pattern (`m:Message`) and property (`m.embedding`)."""
    variable, label = on.split(":", 1)
    return SchemaObject(name, SchemaKind.VECTOR, label, (prop.split(".", 1)[1],), variable, filters=filters)


# NAMS's seven vector indexes plus the core's, all with filterable properties.
SCOPED_VECTOR_INDEX_OBJECTS: tuple[SchemaObject, ...] = (
    *(_vector(name, on, prop, SCOPE_FILTERS[name]) for name, on, prop in NAMS_VECTOR_INDEX_SPECS),
    *(_vector(name, on, prop, filters) for name, on, prop, filters in CORE_VECTOR_INDEX_SPECS),
)

# The core's constraints and non-vector indexes.
CORE_OBJECTS: tuple[SchemaObject, ...] = (*CORE_CONSTRAINT_OBJECTS, *CORE_RANGE_INDEX_OBJECTS, *CORE_FULLTEXT_INDEX_OBJECTS)

# Schema version 1 for an empty store, in the order setup() creates it.
SCHEMA_OBJECTS: tuple[SchemaObject, ...] = (
    *NAMS_NODE_OBJECTS,
    *NAMS_RELATIONSHIP_INDEX_OBJECTS,
    *NAMS_FULLTEXT_INDEX_OBJECTS,
    *SCOPED_VECTOR_INDEX_OBJECTS,
    *CORE_OBJECTS,
)

# What the schema declares, by name: the indexes, the constraints, and the properties each
# fulltext index covers.
DECLARED_INDEXES = index_names(SCHEMA_OBJECTS)
DECLARED_CONSTRAINTS = constraint_names(SCHEMA_OBJECTS)
FULLTEXT_PROPERTIES: dict[str, tuple[str, ...]] = {o.name: o.properties for o in SCHEMA_OBJECTS if o.kind == SchemaKind.FULLTEXT}


def scoped_vector_index_statements(dimensions: int) -> tuple[str, ...]:
    """NAMS's seven vector indexes plus the core's, all with filterable properties."""
    return tuple(o.statement(dimensions) for o in SCOPED_VECTOR_INDEX_OBJECTS)


def core_statements() -> tuple[str, ...]:
    """The core's constraints and non-vector indexes."""
    return tuple(o.statement() for o in CORE_OBJECTS)


def fresh_store_statements(dimensions: int) -> tuple[str, ...]:
    """Schema version 1 for an empty store."""
    return statements_of(SCHEMA_OBJECTS, dimensions)


def upgrade_from_nams_statements(dimensions: int) -> tuple[str, ...]:
    """Bring a store that NAMS provisioned to schema version 1.

    Drops and re-creates NAMS's vector indexes so they carry filterable
    properties, then adds the core's constraints and indexes. Re-creating an
    index re-indexes the nodes it covers; until that finishes, vector search over
    the label is incomplete. `entity_key` fails to create while two entities
    share a key, so `Entity.key` must be backfilled and duplicates merged first.
    """
    drops = tuple(f"DROP INDEX {name} IF EXISTS" for name, _, _ in NAMS_VECTOR_INDEX_SPECS)
    return (*drops, *scoped_vector_index_statements(dimensions), *core_statements())
