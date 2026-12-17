"""Schema version 2 and its resumable upgrade from version 1 (ADR 0355).
Development drafts are rebuilt, never treated as stores at the final version.

Version 2 is declared as a difference from version 1 (`v1.SCHEMA_OBJECTS`): its keys replace
NAMS's range index on the same label and property, because neither engine creates a uniqueness
constraint over a range index (`tests/test_constraint_plan.py`), and it adds the indexes below.
Draft 1 holds:

- a uniqueness constraint on `id` for every label the core writes that had none, on
  `Tool.toolName` (ADR 0242), and on `Alias.id`, which the core now writes (ADR 0250);
- the range indexes the EXPLAIN gate (`tests/test_query_plans.py`) shows a statement scans
  without and seeks with, on both engines (ADR 0249). The evidence for each is in the schema
  changelog.

Draft 2 adds a fulltext index on `ReasoningTrace.task`, so trace keyword search can run.
Draft 3 retires Skill.namespace and rebuilds the skill vector index without it.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import replace
from typing import TYPE_CHECKING

from neo4j_agent_memory import keys
from neo4j_agent_memory.errors import SchemaError, UpgradeRequiredError
from neo4j_agent_memory.keys import alias_id
from neo4j_agent_memory.schema import v1
from neo4j_agent_memory.schema.shared import (
    BACKFILL_BATCH, SchemaKind, SchemaObject, constraint_names, grounding_id, index_names, statements_of, through_id,
)
from neo4j_agent_memory.stores.base import GUARD_ABORT_KEYS, GUARD_ABORT_LABEL

if TYPE_CHECKING:
    from neo4j_agent_memory.stores.base import GraphStore

SCHEMA_VERSION = 2
META_PROPERTIES = v1.META_PROPERTIES

# Properties version 2 adds to labels version 1 has, written by every statement that creates the
# node and backfilled by the step from version 1 (ADR 0250). Like `v1.CORE_ADDED_PROPERTIES`, the
# written record.
MEMORY_LABELS = ("Statement", "Entity", "Observation", "Reflection", "Community", "Skill")
MEMORY_REVISION_LABEL = "MemoryRevision"
EARLIER_REVISION = "EARLIER_REVISION"
ADDED_PROPERTIES: dict[str, tuple[str, ...]] = {
    "Alias": ("id", "userId"),
    "PipelineMeta": ("origin", "levelEntityKeys"),
    "Conversation": ("summaryInputs",),
    "SkillVersion": ("rev", "parentRevs", "revAt"),
    **{label: ("identifier", "rev", "parentRevs", "revAt", "conflictId") for label in MEMORY_LABELS},
    MEMORY_REVISION_LABEL: (
        "id", "identifier", "rev", "parentRevs", "revAt", "kind", "head", "conflictId", "saidAt",
        "subject", "predicate", "object", "text", "denial", "eventDate", "preference", "category", "context",
        "preferenceKind", "chosen", "alternatives", "reason", "outcome", "status", "effectiveDate",
        "name", "type", "description", "canonicalName", "aliases", "content", "summary", "skillMd",
    ),
}


# Children with no userId inherit their parent's partition. Order matters for migration.
SPACE_PARENTS = {
    "Message": "(n)<-[:HAS_MESSAGE]-(p:Conversation)",
    "Observation": "(n)<-[:HAS_OBSERVATION]-(p:Conversation)",
    "Reflection": "(n)<-[:HAS_REFLECTION]-(p:Conversation)",
    "Alias": "(n)-[:ALIAS_OF]->(p:Entity)",
    "AgentStep": "(n)<-[:HAS_STEP]-(p:ReasoningTrace)",
    "ToolCall": "(n)<-[:USED_TOOL]-(p:AgentStep)",
    "SkillVersion": "(n)<-[:HAS_VERSION]-(p:Skill)",
    "SkillStep": "(n)<-[:HAS_STEP]-(p:SkillVersion)",
    "SkillComponent": "(n)<-[:HAS_COMPONENT]-(p:SkillVersion)",
}
SPACE_LABELS = ("Conversation", "Statement", "Entity", "ReasoningTrace", "Skill", "Community", "EntityPath", *SPACE_PARENTS)
for _label in SPACE_LABELS:
    ADDED_PROPERTIES[_label] = (*ADDED_PROPERTIES.get(_label, ()), "space")
for _label in ("Conversation", "Message", "Statement", "ReasoningTrace", "AgentStep", "ToolCall"):
    ADDED_PROPERTIES[_label] += ("agentId",)
ADDED_PROPERTIES["Statement"] += ("boundUserId", "teamId", "forUserId")
ADDED_PROPERTIES["Entity"] += ("createdByAgent",)
ADDED_PROPERTIES["Observation"] += ("summaryGeneration", "summaryInputVersion")
ADDED_PROPERTIES["Reflection"] += ("summaryInputVersion",)

for _label in ("Observation", "Reflection", "Community", "EntityPath", "Skill", "SkillVersion", "SkillStep", "SkillComponent"):
    ADDED_PROPERTIES[_label] += ("agentId",)
ADDED_PROPERTIES["PipelineMeta"] += ("used",)
ADDED_PROPERTIES["EntityContribution"] = (
    "id", "entityId", "agentId", "source", "description", "runIds", "createdAt", "updatedAt", "rev", "parentRevs", "revAt",
    "forUserId", "copiedSource", "copiedTarget",
)
WORKBENCH_LABELS = ("Ontology", "OntologyRevision", "Agent", "CriteriaRevision", "Marker", "EntityContribution", "Tombstone", "Withdrawal")
WORKBENCH_LABELS += ("Verdict", "RunSet", "JournalEntry", "Proposal")

# Labels the library writes, in snapshot primary-label order (ADR 0450).
# PipelineMeta is handled separately in snapshots. WriteGuardAbort rolls back.
LIBRARY_LABELS = (
    *v1.NAMS_LABELS, *v1.CORE_LABELS, v1.RULE_LABEL, v1.COMMUNITY_LABEL, v1.ENTITY_PATH_LABEL,
    "Ontology", "OntologyRevision", MEMORY_REVISION_LABEL, "Agent", "CriteriaRevision", "Marker",
    "EntityContribution", "Tombstone", "Withdrawal", "Verdict", "RunSet", "Proposal", "JournalEntry",
    GUARD_ABORT_LABEL,
)

ADDED_PROPERTIES["JournalEntry"] = (
    "id", "seq", "op", "scope", "args", "createdAt", "state", "ackedAt", "ackResult", "error",
    "conversationId", "identifier", "createdHere", "deliveryUncertain", "stepId", "traceId", "runProjection",
)
ADDED_PROPERTIES["PipelineMeta"] += (
    "seq", "digest", "sliceId", "issuedAt", "expiresAt", "agent", "users", "spaces", "expired", "applying", "unitState",
    "eraseGeneration", "erasePage", "eraseRequestedAt", "eraseRequestedReason", "eraseRequestedBy", "eraseRequestedByKind",
    "publishers",
)
WORKBENCH_RELATIONSHIPS = ("HAS_REVISION", "USES_ONTOLOGY", "INFLUENCED", "HAS_CRITERIA", "CONTRIBUTES_TO", "HAS_VERDICT", "INCLUDES")
ADDED_PROPERTIES["Conversation"] += ("judgeRequestedAt", "judgeFailures", "judgeError")
ADDED_PROPERTIES["Verdict"] = (
    "id", "source", "value", "score", "rationale", "criteria", "criteriaRevisionId",
    "model", "prompt", "by", "byKind", "createdAt",
)
WORKBENCH_RELATIONSHIPS += ("PROPOSES", "SUPPORTED_BY", "TARGETS", "PROMOTED_FROM")
ADDED_PROPERTIES["Proposal"] = (
    "id", "kind", "itemId", "agentId", "score", "inputs", "band", "status", "rule", "stage",
    "targetSpace", "createdAt", "decidedAt", "decidedBy", "reason", "supportIds", "targetId",
    "supportRevs", "comparisonRevs", "closeEarlier", "decidedByKind", "autoAgents", "autoAt", "supersedesId", "reviewText", "sourceSpace", "promotedRev", "previousBinding", "priorPromotion",
    "previousConversation", "previousMessageIndex", "textFrom", "textEditedBy",
    "demotedAt", "demotedBy", "demotedByKind", "demotionReason",
    "removedAt", "removedBy", "removedByKind", "removalReason",
    "erasedAt", "erasedBy", "erasedByKind",
)
for _label in ("Statement", "Observation", "Reflection"):
    ADDED_PROPERTIES[_label] += ("curated", "promotedAt", "promotedFrom")
ADDED_PROPERTIES["Statement"] += ("mergedInto",)
for _label in ("Observation", "Reflection"):
    ADDED_PROPERTIES[_label] += ("teamId",)
ADDED_PROPERTIES["SkillVersion"] += ("redacted",)
ADDED_PROPERTIES["RunSet"] = ("id", "agentId", "name", "description", "createdAt", "filter", "heldOut", "erasedMembers")
ADDED_PROPERTIES["INCLUDES"] = ("id",)
ADDED_PROPERTIES["GROUNDED_IN"] = ("id",)
ADDED_PROPERTIES["THROUGH"] = ("id",)
ADDED_PROPERTIES["Conversation"] += (
    "task", "outcome", "success", "kind", "subject", "startedAt", "completedAt", "durationMs",
    "tokenCount", "summarizeRequestedAt", "formerAgentId",
)
for _label in ("Message", "ReasoningTrace", "AgentStep", "ToolCall"):
    ADDED_PROPERTIES[_label] += ("formerAgentId",)
ADDED_PROPERTIES["Message"] += ("afterStepId", "tokenCount")
ADDED_PROPERTIES["INFLUENCED"] = ("source", "createdAt")
ADDED_PROPERTIES["Agent"] = (
    "id", "workspaceId", "slug", "name", "description", "domain", "framework", "status",
    "deletedAt", "judgeOnComplete", "expectedTools", "criteriaRevision", "createdAt", "updatedAt",
)
ADDED_PROPERTIES["CriteriaRevision"] = ("id", "agentId", "revision", "criteria", "createdAt", "createdBy", "createdByKind")
ADDED_PROPERTIES["SAME_AS"] = ("reviewReason", "reviewedByKind", "itemId")
ADDED_PROPERTIES["Statement"] += ("releasedBy", "releasedByKind", "releasedAt")
ADDED_PROPERTIES["Ontology"] = ("id", "name", "source", "createdAt", "workspaceDefault")
ADDED_PROPERTIES["OntologyRevision"] = ("id", "ontologyId", "revision", "schema", "createdAt", "createdBy", "createdByKind")
ADDED_PROPERTIES["Entity"] += ("ontologyRevision",)
for _kind in (*v1.NAMS_DEFAULT_ALLOWED_RELATIONS, v1.NAMS_FALLBACK_RELATION):
    ADDED_PROPERTIES[_kind] = (*ADDED_PROPERTIES.get(_kind, ()), "ontologyRevision")
ADDED_PROPERTIES["PipelineMeta"] += ("ontologyRevision",)
ADDED_PROPERTIES["Skill"] += (
    "driftStatus", "driftReason", "publishedBy", "publishedByKind", "publishedAt", "withdrawnRevs",
)
ADDED_PROPERTIES["SkillVersion"] += ("qualityWarnings", "coverage")
ADDED_PROPERTIES["SkillStep"] += ("dependsOn", "coverage")
ADDED_PROPERTIES["DistillationRun"] = (
    "id", "stage", "agentId", "conversationIds", "maxRuns", "workspaceSelection", "name", "skillId", "error", "createdAt",
)
ADDED_PROPERTIES["Marker"] = ("id", "agentId", "kind", "label", "at", "createdAt")


STAMP_PROPERTIES = keys.STAMP_PROPERTIES
for _label in (*MEMORY_LABELS, "SkillVersion", MEMORY_REVISION_LABEL, "EntityContribution"):
    ADDED_PROPERTIES[_label] += STAMP_PROPERTIES
ADDED_PROPERTIES["PipelineMeta"] += ("erasedAt", "erasureReason", "erasedBy", "erasedByKind")
ADDED_PROPERTIES["SkillVersion"] += ("emptied",)
ADDED_PROPERTIES[MEMORY_REVISION_LABEL] += ("curated", "emptied", "space", "boundUserId", "userId", "conversationId")
ADDED_PROPERTIES["Tombstone"] = (
    "id", "identifier", "rev", "origin", "space", "reason", "forgottenAt", "forgottenBy", "forgottenByKind", "provisionalEntry",
)
ADDED_PROPERTIES["Withdrawal"] = (
    "id", "identifier", "rev", "origin", "space", "withdrawnAt", "withdrawnBy", "withdrawnByKind",
)


def _key(name: str, label: str, prop: str, variable: str) -> SchemaObject:
    return SchemaObject(name, SchemaKind.UNIQUE, label, (prop,), variable)


# Optional local metadata is deliberately separate from the wire vocabulary.
# Every transferred node has a refresh owner. Only local work has a journal owner.
LOCAL_PROPERTIES = {
    label: ("syncState", "sliceId", "pulledAt") for label in (
        "Conversation", "Message", "Entity", "Alias", "ReasoningTrace", "AgentStep", "ToolCall", "Tool",
        "Observation", "Reflection", "Skill", "SkillVersion", "SkillStep", "SkillComponent", "Statement",
        "Community", "EntityPath", "Ontology", "OntologyRevision", "Agent", "CriteriaRevision",
    )
}
LOCAL_PROPERTIES["EntityContribution"] = ("syncState",)
for _label in ("Conversation", "Message", "Entity", "EntityContribution", "ReasoningTrace", "AgentStep",
               "ToolCall", "Statement"):
    LOCAL_PROPERTIES[_label] += ("journalId", "priorSpace", "pendingLinks")
for _label, _properties in LOCAL_PROPERTIES.items():
    ADDED_PROPERTIES[_label] = (*ADDED_PROPERTIES.get(_label, ()), *_properties)


def _relationship_key(kind: str) -> SchemaObject:
    # Dynamic schema identifiers cannot be bound as Cypher parameters.
    if not re.fullmatch(r"[A-Z_][A-Z0-9_]*", kind):
        raise SchemaError(f"invalid relationship type {kind!r}")
    name = "includes_id" if kind == "INCLUDES" else f"rel_{kind.lower()}_id"
    return SchemaObject(name, SchemaKind.UNIQUE, kind, ("id",), "r", relationship=True)


REPEATABLE_RELATIONS = ("INCLUDES", "THROUGH", "GROUNDED_IN", v1.NAMS_FALLBACK_RELATION,
                        *v1.NAMS_DEFAULT_ALLOWED_RELATIONS)


def additional_relationship_keys(kinds: Iterable[str]) -> tuple[SchemaObject, ...]:
    """An allowlist or ontology can admit relation types beyond the fixed schema."""
    return tuple(_relationship_key(t) for t in sorted(set(kinds).difference(REPEATABLE_RELATIONS)))


async def ensure_relationship_keys(store: GraphStore, kinds: Iterable[str]) -> None:
    """Install new constraints before activating an ontology or an extended allowlist."""
    for key in additional_relationship_keys(kinds):
        await store.write(key.statement(), {})


# Each label's key (ADR 0242's labels, in its order, then Tool's name and ADR 0250's Alias). An
# alias's id is derived from its entity and normalised name (`keys.alias_id`).
KEY_CONSTRAINT_OBJECTS: tuple[SchemaObject, ...] = (
    _key("conversation_id", "Conversation", "id", "c"),
    _key("message_id", "Message", "id", "m"),
    _key("reasoningtrace_id", "ReasoningTrace", "id", "rt"),
    _key("agentstep_id", "AgentStep", "id", "s"),
    _key("toolcall_id", "ToolCall", "id", "tc"),
    _key("observation_id", "Observation", "id", "o"),
    _key("reflection_id", "Reflection", "id", "r"),
    _key("skill_id", "Skill", "id", "s"),
    _key("skillversion_id", "SkillVersion", "id", "sv"),
    _key("skillstep_id", "SkillStep", "id", "ss"),
    _key("skillcomponent_id", "SkillComponent", "id", "sc"),
    _key("distillationrun_id", "DistillationRun", "id", "dr"),
    _key("community_id", "Community", "id", "cm"),
    _key("entitypath_id", "EntityPath", "id", "p"),
    _key("tool_toolname", "Tool", "toolName", "t"),
    _key("alias_id", "Alias", "id", "a"),
    *(_key(f"{label.lower()}_id", label, "id", "n") for label in WORKBENCH_LABELS),
    *(_relationship_key(kind) for kind in REPEATABLE_RELATIONS),
    *(_key(f"{label.lower()}_identifier", label, "identifier", "n") for label in MEMORY_LABELS),
    SchemaObject("memoryrevision_identifier_rev", SchemaKind.UNIQUE, MEMORY_REVISION_LABEL, ("identifier", "rev"), "r"),
    *(_key(name, GUARD_ABORT_LABEL, prop, "g") for name, prop in GUARD_ABORT_KEYS),
)

# What each key's constraint replaces: NAMS's range index on the same label and property, by the
# constraint's name (empty for a label NAMS does not index by its key).
REPLACED_INDEXES: dict[str, tuple[SchemaObject, ...]] = {
    c.name: tuple(o for o in v1.SCHEMA_OBJECTS
                  if o.kind == SchemaKind.RANGE and not o.relationship and (o.label, o.properties) == (c.label, c.properties))
    for c in KEY_CONSTRAINT_OBJECTS
}

# ADR 0249: the range indexes the gate shows a statement scans without and seeks with, on both
# engines; the statements are in the schema changelog's "Version 2" entry. Of ADR 0249's
# candidates, `Message(conversationId, index)` and `Entity(userId, normName)` removed no scan on
# either engine, so they are left out; ADR 0250's `Alias(userId)` serves DELETE_USER_ALIASES.
# Draft 2 adds the trace task's fulltext index.
# Draft 7: the labels whose space equality removes a scan on both engines.
SPACE_INDEX_LABELS = ("Conversation", "ReasoningTrace", "Message", "Statement", "Entity", "Reflection", "Community")
# Independent equality seeks serve different erasure routes. A composite
# key would omit records missing any one field, e.g. released statements.
ERASURE_INDEXES = tuple(
    SchemaObject(f"idx_{label.lower()}_{prop.lower()}", SchemaKind.RANGE, label, (prop,), "n")
    for prop, labels in (
        ("agentId", ("EntityContribution", "RunSet", "Marker", "DistillationRun", "Conversation",
                     "Message", "ReasoningTrace", "AgentStep", "ToolCall")),
        ("space", ("Observation", "Skill", "MemoryRevision")),
        ("conversationId", ("MemoryRevision",)),
        ("boundUserId", ("Statement", "MemoryRevision")),
        ("userId", ("MemoryRevision",)),
        ("forUserId", ("EntityContribution", "Statement")),
        ("previousBinding", ("Proposal",)),
    )
    for label in labels
)
REVIEW_INDEXES = (
    SchemaObject("idx_sameas_itemid_ft", SchemaKind.FULLTEXT, "SAME_AS", ("itemId",), "r", relationship=True),
    SchemaObject("idx_proposal_status_created", SchemaKind.RANGE, "Proposal", ("status", "createdAt"), "p"),
)
SKILL_JOB_INDEX = SchemaObject("idx_distillationrun_stage", SchemaKind.RANGE, "DistillationRun", ("stage",), "j")
ADDED_INDEX_OBJECTS: tuple[SchemaObject, ...] = (
    *ERASURE_INDEXES,
    *REVIEW_INDEXES,
    SKILL_JOB_INDEX,
    *(SchemaObject(f"idx_{label.lower()}_space", SchemaKind.RANGE, label, ("space",), "n")
      for label in SPACE_INDEX_LABELS),
    SchemaObject("idx_tombstone_identifier", SchemaKind.RANGE, "Tombstone", ("identifier",), "t"),
    SchemaObject("idx_conversation_agent_started", SchemaKind.RANGE, "Conversation", ("agentId", "startedAt"), "c"),
    SchemaObject("idx_community_user", SchemaKind.RANGE, "Community", ("userId",), "cm"),
    SchemaObject("idx_entitypath_user", SchemaKind.RANGE, "EntityPath", ("userId",), "p"),
    SchemaObject("idx_reflection_user", SchemaKind.RANGE, "Reflection", ("userId",), "r"),
    SchemaObject("idx_skill_user", SchemaKind.RANGE, "Skill", ("userId",), "s"),
    SchemaObject("idx_entity_merged_into", SchemaKind.RANGE, "Entity", ("mergedInto",), "e"),
    SchemaObject("idx_alias_user", SchemaKind.RANGE, "Alias", ("userId",), "a"),
    SchemaObject("idx_reasoningtrace_task_fulltext", SchemaKind.FULLTEXT, "ReasoningTrace", ("task",), "rt"),
)

REMOVED_PROPERTIES = {"Skill": ("namespace",)}
SPACE_VECTORS = {
    o.name: replace(o, filters=("space",) if o.name == "idx_skill_embedding" else ("space", *o.filters))
    for o in v1.SCHEMA_OBJECTS if o.kind == SchemaKind.VECTOR
}
SKILL_VECTOR = SPACE_VECTORS["idx_skill_embedding"]

# Schema version 2 for an empty store, in the order setup() creates it.
SCHEMA_OBJECTS: tuple[SchemaObject, ...] = (
    *(SPACE_VECTORS.get(o.name, o) for o in v1.SCHEMA_OBJECTS
      if not any(o in replaced for replaced in REPLACED_INDEXES.values())),
    *KEY_CONSTRAINT_OBJECTS,
    *ADDED_INDEX_OBJECTS,
)

DECLARED_INDEXES = index_names(SCHEMA_OBJECTS)
DECLARED_CONSTRAINTS = constraint_names(SCHEMA_OBJECTS)
FULLTEXT_PROPERTIES: dict[str, tuple[str, ...]] = {
    o.name: o.properties for o in SCHEMA_OBJECTS if o.kind == SchemaKind.FULLTEXT
}


async def library_objects(store: GraphStore) -> list[SchemaObject]:
    """Match the catalog against declarations, including keys installed by earlier ontologies."""
    declared = {obj.name: obj for obj in SCHEMA_OBJECTS}
    rows = await store.read(
        "SHOW INDEXES YIELD name, type, entityType, labelsOrTypes, properties, owningConstraint "
        "WHERE owningConstraint IS NULL RETURN *", {})
    rows += await store.read("SHOW CONSTRAINTS YIELD name, type, entityType, labelsOrTypes, properties RETURN *", {})
    owned = []
    for row in rows:
        obj = declared.get(row["name"])
        if obj is None:
            if row["type"] != "RELATIONSHIP_PROPERTY_UNIQUENESS" or row["properties"] != ["id"]:
                continue
            try:
                obj = _relationship_key(row["labelsOrTypes"][0])
            except SchemaError:  # Other applications can use types outside the library's vocabulary.
                continue
        # Names alone could select another application's schema after an index was replaced.
        entity = "RELATIONSHIP" if obj.relationship else "NODE"
        kind = entity + "_PROPERTY_UNIQUENESS" if obj.constraint else obj.kind.upper()
        if (row["name"] == obj.name and row["type"] == kind and row["entityType"] == entity
                and row["labelsOrTypes"] == [obj.label] and row["properties"] == [*obj.properties, *obj.filters]):
            owned.append(obj)
    return owned


async def review_keys(store: GraphStore, *, write: bool) -> None:
    """Check every directed pair, including prior batches of an interrupted upgrade.

    Stop other writers during migration. The ordered endpoint ids never change, so each
    page stays put as we fill its missing keys. The indexes are installed only at the end.
    """
    from neo4j_agent_memory import queries as Q

    offset = 0
    previous = None
    while True:
        rows = await store.read(Q.REVIEW_MIGRATION, {"skip": offset, "limit": BACKFILL_BATCH})
        missing = []
        for row in rows:
            pair = row["aid"], row["bid"]
            if not all(isinstance(key, str) and key for key in pair) or pair == previous:
                raise SchemaError("SAME_AS has missing or duplicate endpoint keys")
            previous = pair
            expected = keys.review_item_id(*pair)
            if row["itemId"] is None:
                missing.append({**row, "itemId": expected})
            elif row["itemId"] != expected:
                raise SchemaError("SAME_AS.itemId disagrees with its endpoint keys")
        if write and missing:
            await store.write(Q.REVIEW_BACKFILL, {"pairs": missing})
        if len(rows) < BACKFILL_BATCH:
            return
        offset += len(rows)


async def backfill_support(store: GraphStore) -> None:
    """Rebuild proposal links in restartable pages. Missing members have no endpoint."""
    from neo4j_agent_memory import queries as Q

    after = None
    while True:
        rows = await store.read(
            "MATCH (p:Proposal) WHERE $after IS NULL OR p.id > $after RETURN p.id AS id ORDER BY id LIMIT $limit",
            {"after": after, "limit": BACKFILL_BATCH})
        if not rows:
            return
        await store.write(Q.PROPOSAL_SUPPORT, {"ids": [r["id"] for r in rows]})
        after = rows[-1]["id"]


def fresh_store_statements(dimensions: int) -> tuple[str, ...]:
    """Schema version 2 for an empty store."""
    return statements_of(SCHEMA_OBJECTS, dimensions)


def _missing_node_keys(*, before_backfill: bool = False) -> str:
    properties: dict[str, set[str]] = {}
    for obj in SCHEMA_OBJECTS:
        if obj.constraint and not obj.relationship:
            if before_backfill and (obj.label in ("Entity", "Alias")
                                    or (obj.label in MEMORY_LABELS and obj.properties == ("identifier",))):
                # Separate read-only checks validate entity and alias inputs.
                # The migration mints identifiers for the other memory labels.
                continue
            properties.setdefault(obj.label, set()).update(obj.properties)
    return " UNION ALL ".join(
        f"MATCH (n:{label}) WHERE " + " OR ".join(f"n.{p} IS NULL" for p in sorted(props))
        + f" WITH count(n) AS missing WHERE missing > 0 RETURN '{label}' AS label, missing"
        for label, props in properties.items()
    )


MISSING_NODE_KEYS = _missing_node_keys()
MISSING_LEGACY_KEYS = _missing_node_keys(before_backfill=True)


async def check_literal_ids(store: GraphStore) -> None:
    """Reject ambiguous legacy owners before setup can change the store."""
    import json

    from neo4j_agent_memory._workspace import _owned
    from neo4j_agent_memory.schema.erasure_records import ERASURE_PREFIX
    from neo4j_agent_memory.schema.sync_records import SLICE
    from neo4j_agent_memory.scope import _literal_id

    # Session attribution can survive the agent. A human or an untyped
    # program-supplied name is ordinary text, even when it contains '*'.
    agent_attribution = " OR ".join(
        f"(n.{field}Kind = 'agent' AND n.{field} CONTAINS '*')"
        for field in ("by", "createdBy", "decidedBy", "demotedBy", "removedBy", "erasedBy",
                      "eraseRequestedBy", "releasedBy", "publishedBy", "forgottenBy", "withdrawnBy")
    )
    # A grant pattern must never double as a stored identity. Record ids such
    # as conversation and message ids, in contrast, may contain asterisks.
    rows = await store.read(
        f"MATCH (n) WHERE {_owned('n')} AND ("
        "any(value IN [n.userId, n.agentId, n.teamId, n.space, n.boundUserId, n.formerAgentId, "
        "n.forUserId, n.createdByAgent, n.promotedFrom, n.priorSpace, n.sourceSpace, n.targetSpace, "
        "n.previousBinding] "
        "WHERE value CONTAINS '*') OR (n:Agent AND n.id CONTAINS '*') "
        f"OR {agent_attribution} "
        "OR (n.principalKind = 'agent' AND n.principalId CONTAINS '*') "
        "OR (n:Proposal AND any(agent IN n.autoAgents WHERE agent CONTAINS '*')) "
        "OR (n:PipelineMeta AND ((n.id CONTAINS '*' AND any(prefix IN $prefixes WHERE n.id STARTS WITH prefix)) "
        "OR n.agent CONTAINS '*' OR any(user IN n.users WHERE user CONTAINS '*') "
        "OR any(space IN n.spaces WHERE space CONTAINS '*')))) RETURN 1 AS invalid LIMIT 1",
        {"owned": list(LIBRARY_LABELS),
         "prefixes": [ERASURE_PREFIX, v1.ANALYSIS_ID_PREFIX, SLICE.prefix, "quota:", "curation:", "curation-review:"]},
    )
    message = "A stored user, agent or team id contains '*'. Please move or erase the affected records before setup()."
    if rows or await store.read(
        "MATCH (:Entity)-[r]->(:Entity) WHERE r.createdByAgent CONTAINS '*' OR r.space CONTAINS '*' "
        "OR (type(r) = 'SAME_AS' AND r.reviewedByKind = 'agent' AND r.reviewedBy CONTAINS '*') "
        "OR (r.principalKind = 'agent' AND r.principalId CONTAINS '*') RETURN 1 AS invalid LIMIT 1", {},
    ):
        raise SchemaError(message)

    # Journal scopes are serialized as JSON. Asterisks in conversation
    # and workspace ids must not prevent an otherwise valid cache reopening.
    for row in await store.read(
        "MATCH (j:JournalEntry) WHERE j.scope CONTAINS '*' RETURN DISTINCT j.scope AS scope", {},
    ):
        scope = json.loads(row["scope"])
        try:
            for field in ("user_id", "agent_id", "team_id"):
                _literal_id(scope.get(field))
        except ValueError:
            raise SchemaError(message) from None


async def check_node_keys(store: GraphStore) -> None:
    """Property uniqueness alone allows absent properties on both backends."""
    rows = await store.read(MISSING_NODE_KEYS, {})
    if rows:
        counts = ", ".join(f"{r['label']}: {r['missing']}" for r in rows)
        raise SchemaError(f"nodes missing required key properties ({counts})")


def upgrade_from_v1_statements(dimensions: int, *, relations: Iterable[str] = ()) -> tuple[str, ...]:
    """The DDL of the step from version 1, each statement idempotent: for each key, drop the range
    index it replaces and create its constraint; then the added indexes."""
    statements: list[str] = []
    for constraint in (*KEY_CONSTRAINT_OBJECTS, *additional_relationship_keys(relations)):
        statements += [index.drop_statement() for index in REPLACED_INDEXES.get(constraint.name, ())]
        statements.append(constraint.statement())
    for vector in SPACE_VECTORS.values():
        statements.extend((vector.drop_statement(), vector.statement(dimensions)))
    return (*statements, *(o.statement() for o in ADDED_INDEX_OBJECTS))


# --- The draft (ADR 0241) ------------------------------------------------------------------------


def draft_refusal(version: int, draft: object) -> UpgradeRequiredError | None:
    """Reject all development drafts, even one with a malformed draft number."""
    if version != SCHEMA_VERSION or draft is None:
        return None
    return UpgradeRequiredError(
        f"The store is at schema version {SCHEMA_VERSION} with draft {draft!r}",
        "rebuild the store: setup() on an empty store, then load the data again",
    )


# --- The step from version 1 -------------------------------------------------------------------------

STEP_DESCRIPTION = (
    "Bring a version 1 store to schema version 2: refuse while a key holds duplicate "
    "values, give every alias its id and userId, replace NAMS's range index on each key with a uniqueness "
    "constraint, backfill relationship ids, retire Skill.namespace, assign spaces, rebuild vector indexes, "
    "assign public identifiers and revisions, prefix entity keys, record the store origin and add indexes."
)


_BACKFILL_IDS = {"THROUGH": through_id("a", "r.position"), "GROUNDED_IN": grounding_id("a", "b", "r.role")}


def _duplicate_values(key: SchemaObject) -> str:
    """Count duplicates, including collisions with the ids the backfill would assign."""
    v = key.variable
    if key.relationship:
        match = f"MATCH (a)-[r:{key.label}]->(b)"
        expr = _BACKFILL_IDS.get(key.label)
        match += f" WITH coalesce(r.id, {expr}) AS value0" if expr else " WHERE r.id IS NOT NULL WITH r.id AS value0"
        count = match + " WITH value0, count(*) AS held "
    else:
        present = " AND ".join(f"{v}.{prop} IS NOT NULL" for prop in key.properties)
        group = ", ".join(f"{v}.{prop} AS value{i}" for i, prop in enumerate(key.properties))
        count = f"MATCH ({v}:{key.label}) WHERE {present} WITH {group}, count({v}) AS held "
    return (count +
            "WHERE held > 1 RETURN count(held) AS values, coalesce(sum(held), 0) AS nodes")


# Per key, by constraint name.
DUPLICATE_KEYS: dict[str, str] = {key.name: _duplicate_values(key) for key in KEY_CONSTRAINT_OBJECTS}

# A missing or malformed part leaves an alias without a usable key.
MALFORMED_ALIASES = (
    "MATCH (a:Alias) WHERE a.id IS NULL AND (NOT a.entityId IS :: STRING NOT NULL "
    "OR NOT a.norm IS :: STRING NOT NULL) RETURN count(a) AS n"
)
# The others, a page at a time: the check reads every page; the backfill reads the first until none is left.
ALIASES_WITHOUT_ID = (
    "MATCH (a:Alias) WHERE a.id IS NULL AND a.entityId IS :: STRING NOT NULL AND a.norm IS :: STRING NOT NULL "
    "RETURN a.entityId AS entityId, a.norm AS norm ORDER BY entityId, norm SKIP $skip LIMIT $limit"
)
# How many aliases already hold one of these ids.
ALIAS_IDS_HELD = "UNWIND $ids AS id MATCH (a:Alias {id: id}) RETURN a.id AS id, count(a) AS held"
# The id, and, where the entity `entityId` names exists, that entity's userId (none for a shared
# entity); where it is gone, the alias keeps the userId it holds, if any.
ALIAS_IDS_WRITE = (
    "UNWIND $rows AS row MATCH (a:Alias {entityId: row.entityId, norm: row.norm}) WHERE a.id IS NULL "
    "OPTIONAL MATCH (e:Entity {id: row.entityId}) WITH row, a, count(e) AS entities, collect(e.userId)[0] AS userId "
    "SET a.id = row.id, a.userId = CASE WHEN entities > 0 THEN userId ELSE a.userId END "
    "WITH a SET a.space = coalesce('user:' + a.userId, 'org:')"
)


async def normalize_hosted_users(store: GraphStore) -> None:
    """Normalize shared owners and copy personal conversation owners onto their messages.

    Hosted writers can add these records both before and after the upgrade to
    version 1. Default reads filter on userId even after space is assigned.
    """
    from neo4j_agent_memory import queries as Q

    for clear, count in Q.EMPTY_USER_CLEANUPS:
        await _backfill(store, clear, count)
    await _backfill(store, Q.BACKFILL_MESSAGE_USER, Q.COUNT_MESSAGES_MISSING_USER)


async def _backfill(store: GraphStore, write: str, count: str) -> None:
    """Run a batched backfill until nothing is left, failing if a batch makes no progress."""
    remaining = (await store.read(count, {}))[0]["n"]
    while remaining:
        await store.write(write, {"limit": BACKFILL_BATCH})
        left = (await store.read(count, {}))[0]["n"]
        if left >= remaining:
            raise SchemaError(f"backfill made no progress ({left} rows left): {write}")
        remaining = left


async def upgrade_from_v1(
    store: GraphStore, dimensions: int, *, relations: Iterable[str] = (), convert_judgements: bool = False,
) -> None:
    """Read-only preflight followed by resumable changes, with application writers stopped."""
    found = [*await _duplicate_keys(store, relations), *await _alias_refusals(store)]
    for row in await store.read(MISSING_LEGACY_KEYS, {}):
        found.append(f"{row['label']}: {row['missing']} nodes missing required key properties")
    entities = await _entity_keys(store, found)
    for kind, expr in _BACKFILL_IDS.items():
        rows = await store.read(f"MATCH (a)-[r:{kind}]->(b) WHERE r.id IS NULL AND ({expr}) IS NULL "
                                "RETURN count(r) AS missing", {})
        if missing := rows[0]["missing"]:
            found.append(f"{kind}.id: no usable key for {missing} relationships")
    if found:
        raise SchemaError(
            f"migrate() cannot add schema version {SCHEMA_VERSION}'s uniqueness constraints while these hold "
            f"duplicate or unusable values: {'; '.join(found)}. Remove or correct them, then call migrate() "
            "again; the store stays at schema version 1, unchanged by this step"
        )
    await review_keys(store, write=False)
    await create_origin(store)
    await store.write(f"MATCH {_STORE} SET m.levelEntityKeys = true", {})
    await normalize_hosted_users(store)
    await _backfill_spaces(store)
    await _backfill_memories(store)
    for start in range(0, len(entities), BACKFILL_BATCH):
        await store.write("UNWIND $batch AS row MATCH (e:Entity {id:row.id}) "
                          "WITH e, row ORDER BY size(row.key) DESC SET e.key = row.key",
                          {"batch": entities[start:start + BACKFILL_BATCH]})
    await _backfill_alias_ids(store)
    await review_keys(store, write=True)
    for kind, expr in _BACKFILL_IDS.items():
        match = f"MATCH (a)-[r:{kind}]->(b) WHERE r.id IS NULL "
        while await store.read(match + "RETURN 1 AS found LIMIT 1", {}):
            await store.write(match + f"WITH a, r, b LIMIT $limit SET r.id = {expr}", {"limit": BACKFILL_BATCH})
    await _retire_skill_namespaces(store)
    for statement in upgrade_from_v1_statements(dimensions, relations=relations):
        await store.write(statement, {})
    if convert_judgements:
        await _backfill_verdicts(store)


async def _entity_keys(store: GraphStore, found: list[str]) -> list[dict]:
    """Replace only the escaped owner part. Preserve qualified and conversation suffixes.

    A legacy user named `p:alice` owns a key that Alice may need. Move longer
    old prefixes first so the existing uniqueness constraint holds throughout.
    """
    changes = []
    prospective: Counter[str] = Counter()
    ids: Counter[str] = Counter()
    bad = offset = 0
    while rows := await store.read(
        "MATCH (e:Entity) RETURN e.id AS id, e.key AS old, e.name AS name, e.type AS kind, "
        "e.userId AS userId, e.space AS space ORDER BY id SKIP $skip LIMIT $limit",
        {"skip": offset, "limit": BACKFILL_BATCH},
    ):
        offset += len(rows)
        for row in rows:
            if not isinstance(row["id"], str) or not row["id"]:
                bad += 1
                continue
            ids[row["id"]] += 1
            user = row["userId"]
            space = row["space"] or ("user:" + user if user else "org:")
            try:
                prefix = keys.entity_owner_prefix(space)
            except KeyError:
                bad += 1
                continue
            old = row["old"]
            if isinstance(old, str) and old.count("|") >= 2:
                suffix = old.partition("|")[2]
            elif old is None and isinstance(row["kind"], str) and isinstance(row["name"], str):
                kind = row["kind"].strip().lower()
                name = keys.normalise_name(row["name"])
                if not kind or not name:
                    bad += 1
                    continue
                suffix = keys._key_part(kind) + "|" + keys._key_part(name)
            else:
                bad += 1
                continue
            key = prefix + "|" + suffix
            prospective[key] += 1
            if old != key:
                changes.append({"id": row["id"], "key": key})
    for prop, counts in (("id", ids), ("key", prospective)):
        duplicates = [n for n in counts.values() if n > 1]
        if duplicates:
            found.append(_held("Entity", prop, len(duplicates), sum(duplicates)))
    if bad:
        found.append(f"Entity.key: no usable key for {bad} nodes")
    return sorted(changes, key=lambda r: len(r["key"]), reverse=True)


async def _backfill_verdicts(store: GraphStore) -> None:
    """Convert each stored conversational judgement once, leaving its original fields intact."""
    batch = (
        "MATCH (c:Conversation) WHERE c.id IS NOT NULL AND c.judgedVerdict IS NOT NULL "
        "AND NOT EXISTS { MATCH (c)-[:HAS_VERDICT]->(v:Verdict) WHERE v.id = 'v1:' + c.id } "
        "WITH c LIMIT $limit "
    )
    params = {"limit": BACKFILL_BATCH}
    while await store.read(batch + "RETURN 1 AS found LIMIT 1", params):
        await store.write(
            batch + "CREATE (v:Verdict {id:'v1:' + c.id, source:'judge'}) "
            "SET v.value = CASE c.judgedVerdict WHEN 'succeeded' THEN 'success' WHEN 'failed' THEN 'failure' "
            "WHEN 'partial' THEN 'partial' ELSE 'cannot_tell' END, v.model = c.judgedModel, "
            "v.prompt = c.judgedPrompt, v.score = c.judgedScore, v.rationale = c.judgedReason, "
            "v.createdAt = coalesce(c.judgedAt,c.updatedAt,c.createdAt,datetime()) "
            "MERGE (c)-[:HAS_VERDICT]->(v)", params)


async def _retire_skill_namespaces(store: GraphStore) -> None:
    """Remove the legacy partition in bounded batches, including skills with no id."""
    logger = logging.getLogger(__name__)
    # As for alias backfill, migration runs without concurrent application writers.
    # The same ordering selects the batch in both statements. Ties have identical warnings.
    batch = ("MATCH (s:Skill) WHERE s.namespace IS NOT NULL "
             "WITH s ORDER BY s.id, s.userId, s.namespace LIMIT $limit ")
    params = {"limit": BACKFILL_BATCH}
    while rows := await store.read(
        batch + "RETURN s.id AS id, s.userId AS userId, s.namespace AS former", params,
    ):
        await store.write(batch + "REMOVE s.namespace", params)
        for row in rows:
            logger.warning("Retired Skill.namespace for id=%r userId=%r namespace=%r",
                           row["id"], row["userId"], row["former"])


def _held(label: str, prop: str, values: int, nodes: int) -> str:
    return f"{label}.{prop}: {values} value(s) held by {nodes} nodes"


async def _duplicate_keys(store: GraphStore, relations: Iterable[str]) -> list[str]:
    """Each key whose label holds a value on more than one node, with the counts (ADR 0125's
    procedure, ADR 0242)."""
    found = []
    for key in (*KEY_CONSTRAINT_OBJECTS, *additional_relationship_keys(relations)):
        (row,) = await store.read(DUPLICATE_KEYS.get(key.name) or _duplicate_values(key), {})
        if row["values"]:
            if key.relationship:
                found.append(f"{key.label}.id: {row['values']} value(s) held by {row['nodes']} relationships")
            else:
                found.append(_held(key.label, ", ".join(key.properties), row["values"], row["nodes"]))
    return found


def _alias_rows(rows: list[dict]) -> list[dict[str, str]]:
    """Each alias pair with the id `keys.alias_id` derives for it."""
    return [{"entityId": row["entityId"], "norm": row["norm"], "id": alias_id(row["entityId"], row["norm"])}
            for row in rows]


async def _alias_refusals(store: GraphStore) -> list[str]:
    """The aliases the backfill could not key: those with a part that is not a string, and the ids
    it would derive that more than one alias would then hold (a duplicate pair, two pairs whose
    parts join to the same text, or an alias that holds the id already)."""
    found = []
    (malformed,) = await store.read(MALFORMED_ALIASES, {})
    if malformed["n"]:
        found.append(f"Alias: {malformed['n']} alias(es) whose entityId or norm is not a string")
    holders: Counter[str] = Counter()
    skip = 0
    while rows := await store.read(ALIASES_WITHOUT_ID, {"skip": skip, "limit": BACKFILL_BATCH}):
        ids = [row["id"] for row in _alias_rows(rows)]
        unseen = sorted(set(ids) - holders.keys())
        holders.update(ids)
        for held in await store.read(ALIAS_IDS_HELD, {"ids": unseen}):
            holders[held["id"]] += held["held"]
        skip += len(rows)
    shared = [n for n in holders.values() if n > 1]
    if shared:
        found.append(_held("Alias", "id (as the step would derive it)", len(shared), sum(shared)))
    return found


async def _backfill_alias_ids(store: GraphStore) -> None:
    """Give each alias written before version 2 its id and its entity's userId, a batch at a time."""
    previous: list[dict] = []
    while rows := await store.read(ALIASES_WITHOUT_ID, {"skip": 0, "limit": BACKFILL_BATCH}):
        if rows == previous:
            raise SchemaError(f"backfill made no progress ({len(rows)} aliases left without an id)")
        await store.write(ALIAS_IDS_WRITE, {"rows": _alias_rows(rows)})
        previous = rows


_STORE = "(m:PipelineMeta {id: 'store', workspaceId: ''})"


async def create_origin(store: GraphStore) -> None:
    """MERGE under the PipelineMeta key makes interrupted setup and migration resumable."""
    await store.write(f"MERGE {_STORE} ON CREATE SET m.origin = $origin", {"origin": keys.new_origin()})


async def read_origin(store: GraphStore) -> str | None:
    rows = await store.read(f"MATCH {_STORE} RETURN m.origin AS origin", {})
    return rows[0]["origin"] if rows else None


async def _backfill_memories(store: GraphStore) -> None:
    """Assign fresh values in bounded batches, including memories with no internal id.

    Migration is exclusive. Count a batch first so a small store needs only as many
    UUIDs as it has memories. Keep all identities already written on an interrupted run.
    """
    for label in ("SkillVersion", *MEMORY_LABELS):
        missing = "n.rev IS NULL"
        assignments = "n.rev = coalesce(n.rev, row.rev)"
        latest = ""
        if label == "Skill":
            # Use the current version's revision on the first assignment. A
            # restart must never overwrite a skill revision already recorded.
            latest = "OPTIONAL MATCH (n)-[:HAS_VERSION]->(sv:SkillVersion) WHERE sv.id = n.latestVersionId "
            assignments = ("n.rev = coalesce(n.rev, sv.rev, row.rev), "
                           "n.parentRevs = coalesce(n.parentRevs, sv.parentRevs)")
        if label != "SkillVersion":
            missing += " OR n.identifier IS NULL"
            assignments += (
                ", n.identifier = coalesce(n.identifier, row.identifier), "
                "n.revAt = coalesce(n.revAt, n.updatedAt, n.createdAt, n.saidAt)"
            )
        batch = f"MATCH (n:{label}) WHERE {missing} WITH n LIMIT $limit "
        while True:
            (count,) = await store.read(batch + "RETURN count(n) AS n", {"limit": BACKFILL_BATCH})
            if not count["n"]:
                break
            await store.write(
                batch + "WITH collect(n) AS nodes UNWIND range(0, size(nodes) - 1) AS i "
                "WITH nodes[i] AS n, $rows[i] AS row " + latest + "SET " + assignments,
                {"rows": [keys.mint() for _ in range(count["n"])], "limit": count["n"]},
            )

        if label == "SkillVersion":
            # Preserve the version ancestry that existed before public ids.
            await store.write(
                "MATCH (sv:SkillVersion)-[:SUPERSEDES]->(prev:SkillVersion) "
                "WHERE sv.parentRevs IS NULL WITH sv, collect(prev.rev) AS parents SET sv.parentRevs = parents", {}
            )


async def _backfill_spaces(store: GraphStore) -> None:
    """Migrate the store's existing partitions without widening personal entities."""
    for label in SPACE_LABELS:
        batch = f"MATCH (n:{label}) WHERE n.space IS NULL WITH n LIMIT $limit "
        owner = "'user:' + n.userId"
        if parent := SPACE_PARENTS.get(label):
            batch += f"OPTIONAL MATCH {parent} "
            owner += ", p.space"
        params = {"limit": BACKFILL_BATCH}
        while await store.read(batch + "RETURN 1 AS found LIMIT 1", params):
            await store.write(batch + f"SET n.space = coalesce({owner}, 'org:')", params)
