# Schema changelog

Keep one entry per schema version, newest last. Prefer additive changes and
include the evidence for each change. Explain what an existing store needs,
including stores populated by another application. State what `migrate()`
changes, which indexes rebuild and when no migration is needed.

Each version has a module (`v1.py`, ...) holding its DDL, and every version after the first has a step in `manager.MIGRATIONS` that `migrate()` runs. The store records its version in the `PipelineMeta` node with `id: 'schema'` and `workspaceId: ''`, together with the embedding model and dimension.

## Version 1 (2026-11-24)

**What it is.** Version 1 extends the workspace schema of the hosted Neo4j
Agent Memory Service (NAMS). Its 59 DDL statements and the core's additions
give 70 statements for an empty store (`v1.fresh_store_statements`).

**Additions to the hosted schema**

- Filterable properties on the seven existing vector indexes, under the same names (`v1.SCOPE_FILTERS`).
- Labels `Statement`, `Fact`, `Preference`, `Decision`, and relationship types `ABOUT`, `SUPERSEDED_BY`, `RESTATES`, `CONTRADICTS`, `CHOSE`, `REJECTED`.
- Constraints on `Entity.key` and `Statement.id`.
- Range indexes on `Statement(userId)`, `Statement(conversationId)`, `Message(userId)`, `Conversation(sessionId)`.
- Vector indexes on `Statement.embedding` and `Skill.embedding`, with filterable properties.
- Fulltext indexes on `Message.content`, `Statement.text`, `Skill.name` and `Skill.description`.
- Properties on existing labels: `Conversation.sessionId`; `Message.userId`, `index`, `ingestedAt`; `ToolCall.payloadFormat`; `Entity.key`; `Observation.startIndex`, `endIndex`, `startTime`, `endTime`; `Skill.namespace`, `embedding`.
- The schema record: `schemaVersion`, `embeddingModel`, `embeddingDimensions` on `PipelineMeta {id: 'schema', workspaceId: ''}`.

**Evidence.** A scoped vector search fails on an index without filterable properties, and the statements above apply on Neo4j 2026.10 and embedded Relate 1.2.

**Upgrading an unversioned store.** A store provisioned by NAMS has no schema
record and its seven vector indexes lack filterable properties. `setup()`
raises `UpgradeRequiredError` on such a store. Stop writers, take a native
backup and call `migrate(store, config)` with matching embedding dimensions.
If a populated database has neither a schema record nor a recognizable hosted
schema, `setup()` and `migrate()` raise `SchemaError` and leave it unchanged.

The first step (from pre-version 0) removes `userId: ''` from conversations,
messages, entities and reasoning traces. Shared items have no `userId`.
Personal messages missing an owner inherit the conversation's non-empty
`userId`. The step retains the existing label, property, relationship type
and index names. It drops and re-creates the seven vector indexes with filters
and adds the core's constraints and indexes (`v1.upgrade_from_nams_statements`).
Vector search can miss matches while an index rebuilds. `migrate()` waits for
all indexes to come online before recording version 1.

This step leaves `Message.index` and `Entity.key` unset where absent. Messages
without an index fall back to `createdAt` order. The uniqueness constraint
allows an absent entity key. The same call continues to version 2, which
derives missing entity keys and normalizes ownership again. This catches
shared items with empty owners and personal messages without owners added
by other applications at version 1. On an empty store, `setup()` creates the current
version directly.

**Additions within version 1.** The following additions required no data
migration or index rebuild on existing version 1 stores.

Added 2026-11-26 (ADR 0083). Stage cursors use `PipelineMeta` nodes with
`id` equal to `stage:<stage>:<conversationId>`, `workspaceId` equal to `''`
and the properties in `v1.STAGE_CURSOR_PROPERTIES`. Only `flush()` with a
write stage enabled creates them. They use the existing label and key.

Added 2026-11-27 without a version change (ADR 0084; ADR 0059): `Entity.origin`, set to `'extract'` on create by the extract stage (`ENTITIES_EXTRACT_WRITE`), and cleared by `add_entity` while a write stage is enabled; `v1.ENTITY_ORIGIN_PROPERTY`, `v1.ENTITY_ORIGIN_EXTRACT`. An entity without it counts as stored explicitly, including every entity written before the marker. Entity resolution's merge keeps the explicit one (ADR 0082). **Evidence:** ADR 0082 needs the two told apart, and schema version 1 cannot do it reliably (ADR 0084). No index, constraint or label; with every write stage off nothing writes it. This also treats externally extracted entities without the marker as explicit. No backfill is needed.

Added 2026-11-27 without a version change (ADRs 0088 and 0089; ADR 0059), for property-aware entity resolution, written only while its values are on:

- `Statement:Fact.kind = "property"` on a fact the extract stage makes from an entity property (ADR 0088). `kind` was on `Statement:Preference` only. No index, constraint or label.
- A qualified `Entity.key`, four parts instead of three (`<user>|<type>|<normName>|<property>=<value>`), for an entity the extract stage keys apart from another of the same name because an identifying property conflicts (ADR 0089). The constraint on `Entity.key` is unchanged.

Evidence: none yet; the feature is built behind switches that are off by default. Existing keys need no change. A backfill of missing keys must preserve the property qualifiers on existing keys.

Added 2026-11-27 without a version change (ADR 0091; ADR 0059), for reconciliation: properties on `SUPERSEDED_BY` and `CONTRADICTS` (`v1.RECONCILE_LINK_PROPERTIES`), `CONTRADICTS` between any two statements of one family, and `Statement.validUntil` written by reconciliation alone; written only while `reconcile.enabled` is on. No label, relationship type, index or constraint. Evidence: none yet; the feature is built behind switches that are off by default. Existing statements need no reconciliation fields or links.

Added 2026-11-27 without a version change (ADR 0093; ADR 0059), for observations and reflections: `Observation` written in the hosted format with version 1's added properties; `Reflection.inputKey`, and on conversation reflections `startTime` and `endTime`; user-level reflections, `Reflection` nodes with `userId`, `kind` (`"period"`, `"recurring"`), `content`, `embedding`, `inputKey`, `sourceIds`, `startTime`, `endTime`, `createdAt` and `updatedAt`, no `conversationId`, rewritten in place, and `(Reflection)-[:GROUNDED_IN]->(Reflection | Observation)` to what they were drawn from (`v1.CORE_ADDED_PROPERTIES["Reflection"]`). Written only while `summarize.enabled` is on, and user-level reflections only while `"period"` is in `summarize.levels` (off by default). No label, relationship type, index or constraint. Evidence: none yet; the feature is built behind switches that are off by default. Existing observations and conversation reflections remain readable. A tool that infers ownership only from conversations can expose a user-level reflection as shared and miss it during user erasure (ADR 0093).

Added 2026-11-27 without a version change (ADR 0094; ADR 0059), for entity communities, community summaries and community retrieval, written only while `communities.enabled` or `communities.summaries` is on: a `Community` label, one node per community of a user's entities, with the properties in `v1.COMMUNITY_PROPERTIES` (`v1.COMMUNITY_LABEL`), and `(:Entity)-[:IN_COMMUNITY]->(:Community)` from each live member (`v1.IN_COMMUNITY`), within one user. `Community` is appended to `queries.SNAPSHOT_LABELS`. No index or constraint: communities are found by a label scan or from their members, and `MERGE` by community id has no constraint behind it. **Evidence:** none yet; the features are built behind switches that are off by default. Existing stores can omit communities and membership links.

Added 2026-11-27 without a version change (ADR 0099; ADR 0059), for procedural memory, decision traces and skill grounding, written only while `learn.enabled` is on:

- A `Rule` label on `Statement` nodes (`v1.RULE_LABEL`): a verbatim policy rule, user-level (no `conversationId`), with `text`, `category`, `saidAt`, `createdAt`, `updatedAt`, `embedding`. Found by the existing statement indexes.
- On `Skill` (in addition to the existing hosted properties): `userId`, `origin: 'learn'`, `leaderTraceId`, `intent`, `topics`, `toolChain`, `retiredAt`, `retiredReason` (`v1.LEARN_SKILL_PROPERTIES`). In version 1 the library left `namespace` unset and refused `Scope.namespace`.
- On `SkillVersion`: `settingsDigest`, `prompt`, `model`, `memberCount`, `laterSuccesses`, `laterFailures`, `checkedAt` (`v1.LEARN_SKILL_VERSION_PROPERTIES`). With `learn.grounding`, the library also uses the existing `groundingScore` and `provenanceJson`. The library stores node ids in `provenanceJson`. The hosted format uses a claim map.
- On `Statement:Decision`: `outcome`, `traceId`, `origin: 'learn'`, `precedentCheckedAt` (`v1.LEARN_DECISION_PROPERTIES`).
- Relationship types `GOVERNED_BY` (`SkillVersion` or `Statement:Decision` to `Statement:Rule`) and `HAS_PRECEDENT {score, method}` (decision to an earlier decision; `method` `'similar'`, since the explicit recorder of ADR 0098 is not built), added to `v1.CORE_RELATIONSHIP_TYPES`.
- New uses of `GROUNDED_IN`: from `Statement:Rule` and `Statement:Decision` (with `role`) to `AgentStep` and `ToolCall`; from `SkillStep` and `SkillComponent` (skill grounding) with `sourceType`, `claimId` and the call's `status`.
- Values written into existing properties: `Skill.status` `'published'` or `'archived'`; `SkillVersion.procedureFormat` `'graph'`; `SkillComponent.kind` `success_criteria`, `anti_pattern` or `domain_model`.

No index, constraint or DDL statement is added. Evidence: none yet; the features are built behind values that are off by default. Existing skills need no rewrite. Queries that ignore `Skill.userId` can expose one user's learned skills across a workspace.

Added 2026-11-27 without a version change (ADR 0103; ADR 0059): `Statement:Rule` `GROUNDED_IN` `Message` (`sourceType: 'Message'`) for rules written under ADR 0103, in place of `ToolCall` and `AgentStep`; the message is the system message the rule was copied from. Written only while `learn.rules` is on. No label, property, relationship type, index or constraint is added. Evidence: none yet. Earlier links remain valid.
- 2026-11-27: `reasoning.record_decision` (ADR 0098) now writes `HAS_PRECEDENT {method: 'explicit', score: null}`, and a recorded decision's `GROUNDED_IN {sourceType, role: 'based_on'}` may also end at a `Message` or a `Statement` of the user, which ADR 0098 names among what a decision is based on. No version change, no index, constraint or DDL statement. No backfill is needed.

Added 2026-11-27 without a version change (ADR 0105; ADR 0059), for salience and paths, structural node embeddings, path embeddings, the graph-analytics experiments and two uses of them in entity resolution, each written only while its value is on: `salience` on `Message`, `Statement` and live `Entity` (`salience.enabled`); `structEmbedding` and `(a)-[:STRUCT_SIMILAR {score, runHash}]->(b)` (`structural.enabled`); an `EntityPath` label with `(:EntityPath)-[:THROUGH {position}]->(:Entity)` (`path_embeddings.enabled`); `(a:Entity)-[:SUGGESTED_RELATION {...}]->(b:Entity)` (`link_prediction.enabled`); `betweenness` on live `Entity` (`betweenness.enabled`); `neighbourhoodEmbedding` on live `Entity` (`resolve.structure`); and per-user analysis records on `PipelineMeta`, id `analysis:<step>:<userId>`, workspaceId `''`, whose `MERGE` is also the per-user write lock of every after-pass step (entity communities included, which closes the duplicate-communities race ADR 0094 recorded). The constants are in `schema/v1.py` after ADR 0094's: the analysis records (`v1.ANALYSIS_ID_PREFIX`, `v1.ANALYSIS_RECORD_PROPERTIES`), `salience` (`v1.SALIENCE_PROPERTY`), `structEmbedding` and `STRUCT_SIMILAR` (`v1.STRUCT_EMBEDDING_PROPERTY`, `v1.STRUCT_SIMILAR`) and `EntityPath` with `THROUGH` (`v1.ENTITY_PATH_LABEL`, `v1.ENTITY_PATH_PROPERTIES`, `v1.THROUGH`; `EntityPath` appended to `queries.SNAPSHOT_LABELS`); `SUGGESTED_RELATION`, `betweenness` and `neighbourhoodEmbedding` are not written by any code yet. No index, constraint or DDL statement. **Evidence:** none yet; the features are built behind values that are off by default. Existing stores can omit the analysis records and results.

- 2026-11-27, under ADR 0105 with no change to it: `SUGGESTED_RELATION` (`link_prediction.enabled`), `betweenness` on live `Entity` (`betweenness.enabled`) and `neighbourhoodEmbedding` on live `Entity` (`resolve.structure`) are now written, each only while its value is on, with the analysis records `entity_structure`, `node_similarity`, `resolve_structure`, `link_prediction` and `betweenness`; their constants are `v1.SUGGESTED_RELATION`, `v1.SUGGESTED_RELATION_PROPERTIES`, `v1.BETWEENNESS_PROPERTY` and `v1.NEIGHBOURHOOD_EMBEDDING_PROPERTY`. `forget` removes them for the scope's user whatever the switches say (ADR 0100). No index, constraint or DDL statement; no version change. **Evidence:** none yet. No backfill is needed.

Added 2026-11-27 without a version change (ADR 0113; ADR 0059), for retention (time-based and relevance-based forgetting): on `Message`, `Statement` and `Observation` the properties `retention` (`'demoted'`, `'archived'`, `'kept'`; absent when active), `retentionReason`, `retentionPolicy`, `retentionSince`, `retentionDecidedAt`, `retentionTouchedAt`, `retentionRetrievedAt` and `retentionRetrievals` (`v1.RETENTION_PROPERTIES`, `v1.RETENTION_STATES`, `v1.RETENTION_REASONS`), and on the per-user analysis record `analysis:retention:<userId>` (ADR 0105's shape) `retentionReference` and `retentionReads` (`v1.RETENTION_RECORD_PROPERTIES`). Written only by the `retention` step while `retention.enabled` is on, and by the internal `retention.reinstate`, `release` and `clear_states`. No label, relationship type, index or constraint. `forget(Scope(u, c))` gains `FORGET_RETENTION_COVERS` (ADR 0100). **Evidence:** none yet; the features are built behind values that are off by default. Items without a retention state remain active. External tools that ignore retention can show archived items as current.

Noted 2026-11-28, without a version change (ADR 0124): the qualified `Entity.key` above is also written for a mention whose value of a unique property is none of the same-named entity's values, as `<user>|<type>|<normName>|<property>=<identifier form>` (for the shipped ontology, `email`). Nothing else changes; the constraint on `Entity.key` is the same.

Added 2026-11-30 without a version change (ADR 0144; ADR 0059), for the outcome scorer: on `ReasoningTrace` and on `Conversation` the properties `judgedVerdict` (`'succeeded'`, `'failed'` or `'cannot_tell'`), `judgedScore` (0 to 1), `judgedReason` (one sentence), `judgedBy` (`'model'`), `judgedModel`, `judgedPrompt`, `judgedAt`, `judgedFailures`, `judgedError` and `judgedSkipped`; and what a judgement saw, `judgedTraceUpdatedAt` on a trace (the text of its `updatedAt`, else `completedAt`, as the engine's `toString` gives it) and `judgedMessageCount` on a conversation (`v1.OUTCOME_PROPERTIES`, `v1.OUTCOME_TRACE_PROPERTIES`, `v1.OUTCOME_CONVERSATION_PROPERTIES`, `v1.OUTCOME_VERDICTS`). Written only by the `outcome` stage of `flush()`, on traces while `outcome.enabled` is on and on conversations while `outcome.conversations` is on too; never `success`, `outcome` or `updatedAt`, which stay the caller's. Read by `context.trace_lines` (the Traces section and `recall_traces`) while `outcome.enabled` is on; since ADR 0147, a conversation's verdict also by `short_term.get_conversation` and `list_sessions` while the reading `Memory` has `outcome.conversations` on, and by the timeline mark (`context.timeline_outcomes`). No label, relationship type, index or constraint; the properties go with their nodes, so `forget` and `delete_message` send no new statement. **Evidence:** none yet; built behind values that are off by default. No backfill is needed. Replacing an entire trace or conversation without copying its judgement fields loses that judgement. Added 2026-11-30, the same day (ADR 0147): `Conversation.judgedLastMessageId`, with `judgedMessageCount` now counting the messages of `outcome.roles` only, so a judgement is current only while the judged part of the conversation is unchanged.

Noted 2026-12-01, without a version change (ADR 0154; ADR 0059): with `extract.key_scope = "conversation"` (off by default), an entity the extract stage writes has a conversation part after its name, `<user>|<type>|<normName>|@c=<conversation id>`, and a qualified key keeps its property part after that (`...|@c=<conversation id>|<property>=<value>`). The user's own entity and entities stored with `add_entity` keep the three-part key. A part after the third is a conversation part when it begins with `@c=` and a property qualifier otherwise. One name and type can then be several live entities of one user, joined only by resolution's judge (`SAME_AS`). The judge's evidence item on such a pair may carry `"sources"`. The constraint on `Entity.key` is unchanged. Evidence: none yet. Existing keys need no backfill. The version 2 migration preserves both conversation and property qualifiers when replacing the owner prefix.

## Version 2

Version 2 adds space-based isolation, public memory identities and revisions,
deletion records, provenance, workbench records, merge keys for parallel
relationships and a composite range index on `Conversation(agentId, startedAt)`.
The `JournalEntry.id` constraint identifies committed offline operations.
Local caches track ownership, expiry and delivery order. Server receipts
store a digest of each operation. Graph recovery retains this metadata and
excludes temporary worker leases.
The final schema record and graph snapshot header omit `schemaDraft`.
Rebuild development stores. Restoring a development draft is refused.

2026-12-14 (ADR 0448). Graph snapshots now include `Rule` in
`queries.SNAPSHOT_LABELS` with `Statement` as the primary label.
Earlier graph snapshots restore unchanged because the exporter refused
stores with rules. No DDL, schema version change or migration is required.
See [snapshot tests](../../../tests/test_snapshot.py).

2026-12-14 (ADR 0464). On existing stores, `setup()` checks for
asterisks in stored user, agent and team ids. Move or erase affected
records before retrying setup. No DDL, version change or automatic
migration. Wildcard grants retain their meaning.

**Reaching version 2.** Call `setup()` on an empty store. Stop writers and
take a native backup before calling `migrate()` on an existing store.
One call takes an unversioned hosted store through version 1 and then version 2.
The step from version 1 first checks for duplicate and unusable keys, including
keys it would derive. A failure leaves the store at version 1. Correct the
reported values and retry. The step normalizes empty owners, fills missing
message owners from conversations, establishes one persistent origin, assigns
spaces and first revisions and rewrites entity keys while preserving ids and
qualifiers. On upgraded stores,
new entity ids use a separate derivation domain to prevent collisions with
legacy user names that resemble level prefixes. Migration fills in missing
alias, `THROUGH` and `GROUNDED_IN` ids, replaces range indexes on keys with
uniqueness constraints, rebuilds all nine vector indexes and adds indexes.
Search can miss results until the vector indexes finish rebuilding.
Embeddings are reused.
Pass `convert_judgements=True` to convert existing conversation judgements
to verdicts. Repeat with the same options after an interruption. Only a
completed step advances the version record.

**Limits.** Shared records enter `org:` without curation. The first revision
holds the content at migration. Earlier edits and writer stamps cannot be
recovered. Version 1 had no withdrawals, tombstones or erasure cutoffs.
Restoring an older copy before migrating can bring forgotten data back with
new identifiers. Verify deletion history separately.

**Compatibility with other applications.** The library refuses writes until
the store reaches the current version. Externally created records need the
same node keys and stable relationship ids. Scoped reads depend on `space`.
Each memory keeps its public `identifier` across edits and gets a new `rev`
with its provenance on each content change. Recovery depends on tombstones
for forgotten memories. A successful migration does not establish that the
hosted service can continue to serve the upgraded store.

**Evidence.** ADR 0355 and `tests/test_schema_v2.py`, `tests/test_schema_manager.py`,
`tests/test_schema_migration.py`, `tests/test_snapshot.py`, `tests/test_relationship_keys.py`, `tests/test_slice_schema.py`
and `tests/test_sync_snapshot.py`.

### Development history

The draft entries below describe earlier builds. The migration from
version 1 includes those changes in a single step.
During development the schema record and graph snapshot header included
`schemaDraft` alongside `schemaVersion` (ADR 0241). Each DDL change advanced
the draft number. Those builds required a matching integer draft for setup,
migration, writes and graph restore. Reads could still run. Final version 2
has no draft number. `setup()`, `migrate()` and writes reject development
stores with `UpgradeRequiredError`. Rebuild them from an empty store.

`v2.py` declares the differences from `v1.SCHEMA_OBJECTS` using `shared.py`
and defines the step from version 1 listed in `manager.MIGRATIONS`. Draft 1
introduced the procedure and five constraints of ADR 0125.

### Draft 1 (2026-12-06)

**What it is.** Version 1 with:

- A uniqueness constraint on `id` for `Conversation`, `Message`, `ReasoningTrace`, `AgentStep`, `ToolCall`, `Observation`, `Reflection`, `Skill`, `SkillVersion`, `SkillStep`, `SkillComponent`, `DistillationRun`, `Community`, `EntityPath` and `Alias`, and on `Tool.toolName` (ADRs 0242 and 0250, `v2.KEY_CONSTRAINT_OBJECTS`). Each replaces the version 1 range index on the same label and property where there is one (`v2.REPLACED_INDEXES`): `idx_conversation_id`, `idx_message_id`, `idx_reasoningtrace_id`, `idx_agentstep_id`, `idx_toolcall_id`, `idx_observation_id`, `idx_reflection_id`, `idx_skill_id`, `idx_skillversion_id`, `idx_distillationrun_id`, `idx_tool_toolname`. The constraint's own index, under the constraint's name, serves the same lookups.
- Range indexes `idx_community_user` (`Community.userId`), `idx_entitypath_user` (`EntityPath.userId`), `idx_reflection_user` (`Reflection.userId`), `idx_skill_user` (`Skill.userId`), `idx_entity_merged_into` (`Entity.mergedInto`) and `idx_alias_user` (`Alias.userId`) (ADRs 0249 and 0250; `v2.ADDED_INDEX_OBJECTS`).
- `Alias.id` (`keys.alias_id(entityId, norm)`, a derived id) and `Alias.userId` (the userId of the entity the alias names, absent for a shared entity), written by every statement that creates an alias (`RESOLVE_ALIASES_WRITE`) and backfilled by the step (ADR 0250; `v2.ADDED_PROPERTIES`). The alias write merges on `id`, as conversations, messages and tools merge on theirs: two writers creating one alias make one node with no error, and an alias another writer stored for the same pair without an id is left beside it. Forgetting a user removes every alias attached to one of the user's entities, whatever the alias's own userId (`DELETE_SCOPE_ALIASES`, unchanged), and every alias holding the user's userId, whether or not its entity is still there (`DELETE_USER_ALIASES`, new; a plain equality, so in the shared scope it reaches nothing: the scope's fragment would there be `userId IS NULL` and reach every alias written without a userId, other users' included). `RESOLVE_ALIAS_CANDIDATES` still reaches aliases through their entity and does not filter by `Alias.userId`: an alias from a hosted store can lack that property, and any filter on it would change which aliases are found (`Alias.userId` is used, with results unchanged).
- `schemaDraft` on the schema record.

An empty store gets 81 statements: 62 indexes and 19 constraints. Not in draft 1: relationship-type constraints (planned for a later draft), a shared-scope sentinel.

**Evidence.** The constraints: ADRs 0125, 0184, 0215 and 0242 (on Neo4j, two transactions that `MERGE` the same new key with no constraint behind it can make two nodes); `tests/test_schema_v2.py` shows eight concurrent first writes into one new conversation, from two connections, leave one `Conversation` node on Neo4j 2026.10. The indexes enter on the EXPLAIN gate's plans (ADR 0249): each is in because, on the gate's seeded store (`tests/test_query_plans.py`), a scoped statement scans without it and not with it, on both relate-db 1.2.0 and Neo4j 2026.10 (measured 2026-12-06 by planning every scoped statement in every shape with each candidate left out in turn):

| Index | Statements that stop scanning, on both engines (shape) | Also on one engine |
|---|---|---|
| `idx_community_user` | `CLEAR_SCOPE_COMMUNITY_SUMMARIES` and `DELETE_SCOPE_COMMUNITIES` (user); `DELETE_USER_COMMUNITIES`, `COMMUNITY_LARGEST`, `COMMUNITY_RUN_TOUCH`, `COMMUNITY_SUMMARY_CANDIDATES` | Relate: `COMMUNITIES_PRUNE`, `COMMUNITY_SUMMARIES_READ` |
| `idx_entitypath_user` | `DELETE_SCOPE_PATHS`, `PATHS_STORED` | Relate: `PATHS_PRUNE` |
| `idx_reflection_user` | `DELETE_SCOPE_USER_REFLECTIONS`, `DELETE_MESSAGE_USER_REFLECTION_SOURCES` | Relate: `DELETE_MESSAGE_USER_REFLECTIONS_DRAWN` |
| `idx_skill_user` | `DELETE_SCOPE_SKILLS`, `LEARN_SKILLS` (user) | Relate: `SKILLS_ARCHIVE`; Neo4j: `DELETE_SCOPE_SKILL_STEPS`, `DELETE_SCOPE_SKILL_COMPONENTS` (user) |
| `idx_alias_user` | `DELETE_USER_ALIASES` (the user's id) | |
| `idx_entity_merged_into` | `RESOLVE_TOMBSTONES`, `ENTITY_MERGE_REPOINT`, `MENTION_COUNTS_WRITE_SHARED`, `FORGET_MENTION_COUNTS_SHARED`, `DELETE_MESSAGE_MENTION_COUNTS_SHARED`, `PROPERTY_FACTS_OF_ENTITIES_SHARED` (shared) | Neo4j: eight more shared shapes (`ANCHORED_*_SHARED`, `CONTEXT_ENTITY_STATEMENTS_SHARED`, `ENTITY_SOURCE_COUNTS`, `PATH_STEP_*`, `SPREAD_*_LINKS_SHARED`); Relate: one scan fewer in `ENTITY_SOURCE_COUNTS` (shared) |

The keys' own indexes removed scans too (Relate: `COMMUNITY_SUMMARY_FAILURE`, `COMMUNITY_SUMMARY_GIVE_UP`, `COMMUNITY_SUMMARY_WRITE`; Neo4j: those three, `COMMUNITIES_PRUNE`, `COMMUNITIES_WRITE`, `COMMUNITY_SUMMARIES_READ`, `PATHS_PRUNE`, `PATHS_WRITE`), and replacing the eleven range indexes with them made no statement scan on either engine. Left out, because no statement's plan changed from a scan with them on either engine: `Message(conversationId, index)`, `Entity(userId, normName)` (ADR 0249; both properties of each already have single-property indexes). The `Alias(userId)` index (ADR 0250) is in: `DELETE_USER_ALIASES` scans `Alias` without it and seeks it with it, on both engines (`DELETE_SCOPE_ALIASES` keeps its plans: a seek on `Entity(userId)` for a user, and on Neo4j an `Alias` scan for the shared scope, allowed as before). The gate's allow-list lost 62 engine and shape entries (Relate 101 scanning plans to 75, Neo4j 65 to 29).

**Migration from version 1.** In this draft, `setup()` on an empty store
recorded version 2, draft 1. Stores at another draft required a rebuild
(ADR 0012, rule 4). The checks in `v2.upgrade_from_v1` also apply to hosted
stores after the first step in the same `migrate()` call.

Before writing, the step checks for duplicate key values (`v2.DUPLICATE_KEYS`).
Every alias missing an id needs strings for both `entityId` and `norm`
(`v2.MALFORMED_ALIASES`). The step derives ids with `keys.alias_id` one page
at a time. A repeated pair, an id already in use or two pairs that join to
the same text can cause a collision. For example, `keys.derived_id` joins with
U+001F, so `('e1', 'a\x1fb')` and `('e1\x1fa', 'b')` derive one id.

If these checks fail, `SchemaError` reports the counts and the store stays
at version 1. Neither engine creates a uniqueness constraint over duplicates.
Relate 1.2.0 raises `IntegrityError ... ConstraintCreationFailed: ConstraintValidationFailed`.
Neo4j 2026.10 reports `Neo.DatabaseError.Schema.ConstraintCreationFailed`
and names two of the nodes (see `tests/test_schema_v2.py`).

The step fills `Alias.id` and `Alias.userId` in batches
(`v2.ALIASES_WITHOUT_ID`, `v2.ALIAS_IDS_WRITE`). If the entity named by
`entityId` exists, the alias takes its owner's id even without an `ALIAS_OF`
link. This clears any previous owner for a shared entity. If the entity is
gone, the alias keeps its existing `userId`, if any, so `DELETE_USER_ALIASES`
can still reach it.

For each key, `v2.upgrade_from_v1_statements()` drops any range index it
replaces with `DROP INDEX <replaced> IF EXISTS` and creates the constraint
with `CREATE CONSTRAINT ... IF NOT EXISTS`. The six range indexes follow.
The statements are idempotent and the version record is written last.
Run `migrate()` again after an interruption. A read-only store raises
`ReadOnlyError` before any writes.

**Index and alias compatibility.** This change replaces eleven named range
indexes, builds sixteen constraint indexes and adds six range indexes.
A duplicate `CREATE` fails under the new constraints. A `MERGE` on the key
can reuse the existing node. Reapplying all 59 hosted schema statements with
`IF NOT EXISTS` leaves the upgraded schema unchanged on both engines, including
the replacement for `idx_message_id` (see `tests/test_constraint_plan.py` and
`tests/test_schema_migration.py`).

An alias from another application needs the same version 5 UUID
(`derived_id("alias", entityId, norm)`) and its entity's `userId` when personal.
An alias added without an id after migration can coexist with a keyed alias
for the same name and entity. `setup()` and `snapshot_graph` reject a missing
id. Lookup and erasure can still reach the alias through its entity. Once the
entity is gone, user erasure misses an alias with no `userId` (ADR 0250).
A version 1 store remains unwritable through this library until migration
(ADR 0252).

### Draft 2 (2026-12-10)

**What it is.** Draft 1 plus fulltext index `idx_reasoningtrace_task_fulltext` on `ReasoningTrace.task`. Trace keyword legs now run in `search()`, `context()` and `recall_traces()` on both engines, instead of reporting that schema version 1 has no such index. An empty store gets 82 statements: 63 indexes and 19 constraints. The step from version 1 creates this index with draft 1's six range indexes.

**Evidence.** `tests/test_memory.py`, `tests/test_context_traces.py` and `tests/test_recall_traces.py` find a trace by keywords with no embedder on both engines; `tests/test_schema_v2.py` checks the declaration and migration. The eight compatibility recordings keep their fixtures: the translation table accounts only for the added trace fulltext reads and results and for schema draft 2.

In this draft, `setup()` on an empty store and `migrate()` from version 1
both recorded version 2, draft 2. Draft 1 stores required a rebuild.
Migration builds the fulltext index over existing trace tasks without
changing their labels or properties.

Added 2026-12-10 without a version or draft change: pending whole-user forget jobs are `PipelineMeta {id: 'forget:<userId>', workspaceId: ''}` (`'forget:'` for the shared scope), with `nextStatement` recording the next statement of the user-forget list to run. The job is written before bounded deletion starts, hides the user from the public API while it exists, and is deleted after a confirming pass deletes nothing. It uses the existing `(id, workspaceId)` uniqueness constraint; no label, index, constraint or DDL statement is added. Existing stores need no migration.

### Draft 3 — Retire skill namespaces

The library no longer accepts a namespace on a scope (ADR 0213). Migration removes
`Skill.namespace` in batches and logs each affected skill's id, user and former
namespace. This draft rebuilt `idx_skill_embedding` without a filterable
property. In final version 2 the rebuilt index filters on `space` (draft 7).

Allow time for the rebuild and review the warnings. Recall ignores any
`namespace` written after migration. Published skills are eligible in every
conversation of their owner. The user and publication filters still apply.

### Draft 4 (2026-12-12)

Each `Statement`, `Entity`, `Observation`, `Reflection`, `Community` and `Skill` now has a public UUID `identifier`, unique within its label. An edit keeps it, writes a fresh `rev` and `revAt`, and records the previous revision in `parentRevs`. Each `SkillVersion` carries its revision and parents. Embeddings, counters, validity, judgement and retention updates leave revisions alone. The separate `PipelineMeta` record with `id` `store` and empty `workspaceId` holds the persistent `origin`. Graph snapshots carry it in their header.

The version 1 migration fills missing identifiers and revisions in batches. For older memories the revision time is the first available of `updatedAt`, `createdAt` and `saidAt`. Skill revision ancestry follows `SUPERSEDES`. Earlier development drafts require a rebuild. See `tests/test_identifiers.py`, `tests/test_schema_v2.py` and `tests/test_snapshot.py`.

Migration adds six uniqueness indexes and one origin record per store.
It leaves internal ids and caller ids unchanged.

### Draft 5 (2026-12-12)

Revising a statement saves its replaced content in a `MemoryRevision` in the
same transaction. It shares the statement's public identifier and is linked
by `EARLIER_REVISION`. The pair `(identifier, rev)` is unique. A snapshot
uses the UUID and revision joined by a colon as the revision node's `id`.
An additional current revision of any kind of memory is stored with
`head: true` and shares the memory's opaque `conflictId`.
The migration creates the constraint. Existing data has no history to backfill.

Allow space for one composite constraint index and one extra node and
relationship per replaced statement. Erasure covers earlier revisions too.
See `tests/test_revisions.py` for conflict handling and bounded deletion.

### Draft 6 (2026-12-12)

Memory items and run records carry `space`, even with agents disabled. A personal
item has `user:<id>` and shared data has `org:`. Migration fills missing keys in
batches, following traces, conversations and skills for their child records.
This draft left existing entity keys unchanged. With agents enabled, new entities are
workspace items keyed with `w:`. The first agent is recorded in `createdByAgent`.
A conversation and its run items carry `agentId`. Agent statements carry
`agentId` and may have `boundUserId`. Team statements carry `teamId`.
See `tests/test_levels_write.py` and `tests/test_schema_v2.py`.

Each item needs one additional string. Reads with agents enabled match the
stored space key against permitted spaces, including team grants. A missing
user id alone cannot identify shared data.

### Draft 7 (2026-12-12)

All nine vector indexes accept an equality on `space`. Message, trace task
and statement indexes keep `userId` and `conversationId`, and the step index
keeps `conversationId` and `traceId`. Entity and entity name indexes keep
`userId`, observations and reflections keep `conversationId`, and the skill
index filters on `space` alone. Both engines accept three filterable properties.
See `tests/test_levels_read.py` for per-space fan-out and tie order.

**Range indexes.** EXPLAIN on embedded Relate and Neo4j 2026.10.2 showed
a label scan without each index and an index seek with it on the following
queries. The shape names are those of `tests/support/space_queries.py`.

| Label indexed on `space` | Statement | Shape |
|---|---|---|
| Conversation | `CONVERSATIONS_LIST` | levels-user-agent |
| ReasoningTrace | `TRACES_LIST` | levels-team |
| Message | `RETENTION_LIST[Message]` | levels-team |
| Statement | `RETENTION_LIST[Statement]` | levels-org |
| Entity | `ENTITIES_BY_NAME` | levels-agent |
| Reflection | `OUTLINE_USER_SUMMARIES` | levels-agent |
| Community | `COMMUNITY_LARGEST` | levels-agent |

Migration from version 1 adds these seven range indexes and rebuilds all nine vector
indexes. Allow time and disk space to rebuild them and wait for them to be
online before serving vector searches.

### Draft 8 (2026-12-12)

Conversations record run details, completion time, duration and summary requests.
Messages can link to the preceding step and record token counts. A step can link
to an entity through `INFLUENCED`. The run reads use conversation ids and user
partitions. Only recorded run details are available for display. These fields
and links require no backfill.

### Draft 9 (2026-12-12)

Agents, immutable criteria revisions and timeline markers have unique ids.
An agent links to its criteria history through `HAS_CRITERIA`. Deleting an agent
preserves the record and marks its old runs with `formerAgentId`. Migration
from version 1 creates the three uniqueness constraints. Agent creation and
updates maintain criteria history and markers. No history is inferred.

### Draft 10 (2026-12-12)

With agents enabled, stages store entities and relations in the workspace,
domain statements and summaries in the agent's space, and personal statements
in the user's space.
Agent-owned results carry the agent id. Observations and conversation summaries
retain the user id. An agent statement carries `boundUserId` until messages
from two distinct users of that agent corroborate it. Migration preserves
existing personal ownership and does not infer agent assignments.

### Draft 11 (2026-12-12)

`EntityContribution` has a unique id and links to its entity by `CONTRIBUTES_TO`.
Migration adds the constraint and leaves existing descriptions without
contributions. A description without a contribution can be replaced at the
next selection. The quota uses `PipelineMeta.used` per agent per UTC day.

### Draft 12 (2026-12-12)

Memory writes record the stage, prompt, model and principal where available.
Revision history retains the attribution of each write. The fields are
optional. Migration cannot reconstruct earlier attribution. An edit clears
obsolete stamps so the new revision identifies only its own sources.

### Draft 13 (2026-12-12)

Forgetting writes a content-free `Tombstone` and whole-user jobs retain the
erasure cutoff and requester on `PipelineMeta`. A `Withdrawal` records a revision
leaving a space. Both labels have a unique id and tombstones have a range index
on the memory identifier. An emptied revision retains its place in history. An emptied head retains its
space and the user or conversation binding needed to authorize later revisions.
Migration creates the constraints and range index. It cannot reconstruct earlier
erasures. These records survive wipes and let recovery account for deletions
and withdrawals since a backup.

### Draft 14 (2026-12-12)

The conversation records the latest judge request and any failure. Human and model
assessments are immutable `Verdict` nodes with unique ids linked by `HAS_VERDICT`.
Each assessment adds to the history. Migration creates the constraint and
leaves earlier conversation judgements intact. With `convert_judgements=True`,
it also creates a verdict for each stored conversation judgement.

### Draft 15 (2026-12-12)

Each frozen `RunSet` has a unique id, a held-out flag and an erased-member count.
Each `INCLUDES` relationship also has a unique id. Migration creates both
constraints. Copies need the original membership ids to identify the same
memberships. Workspaces with agents off need no data rewrite for run sets.

### Draft 16 (2026-12-12)

Distillation jobs record the requested conversations, agent and stage.
Skills record drift and publication metadata. On leaving the workspace, a skill
adds its old revision to `withdrawnRevs`. Preserve these ids so recovery can
distinguish a later publication from a stale copy. Versions and steps record coverage,
with warnings on the version and dependencies on the steps. Recall depends
on the skill's space and publication status. The quality fields are optional
and need no backfill.

### Flush coordination (2026-12-12, no version or draft change)

Stage cursors and per-user analysis records on `PipelineMeta` can carry the temporary
`leaseHolder` and `leaseUntil` properties. The existing `(id, workspaceId)` key covers
claims. No DDL or data migration is required. See [ADR 0349](../../../docs/adr/ADR/0349.md).

### Draft 17 (2026-12-12)

Relationship property uniqueness on `id` covers `RELATED_TO`, typed entity relations,
`THROUGH`, `GROUNDED_IN` and `INCLUDES` (already constrained). Setup installs keys for
additional allowlisted types. Activating an ontology installs keys for its types.
Setup checks that nodes have every property required by their uniqueness constraints,
including `Entity.key` on entities written by a hosted service.

The step from version 1 checks existing and prospective relationship ids for
duplicates before making changes and fills missing path and grounding ids in batches.
Migration creates the relationship constraints. Each keyed relationship
needs a stable id, including relationships added after migration. If an
externally created entity lacks `Entity.key`, migration derives it from its owner, type and
normalized name. Missing or conflicting key inputs stop the step before writes.
See ADR 0351, `tests/test_schema_v2.py` and `tests/test_schema_migration.py`.

### Draft 18 (2026-12-12)

Add a uniqueness constraint on `JournalEntry.id`. A local Relate store
uses that key to associate acknowledgements with a committed offline
operation. The journal sequence, slice metadata and server replay receipts
use the existing compound key on `PipelineMeta`. The server does not store
journal arguments in its receipts. Existing draft stores need a rebuild.
Version 1 stores gain the constraint during migration. See
[the transaction tests](../../../tests/test_journal.py) and
[the delivery tests](../../../tests/test_outbox_push.py).

The optional local `JournalEntry.deliveryUncertain` flag records a submission
that might have reached the server. A client that reopens after losing a reply
can still distinguish a local-only creation from a memory that needs a server
forget. No new key or index is required.

Curation adds uniqueness on `Proposal.id`. Each proposal records its evidence,
destination, comparison revisions and review decision. Private proposal fields
hold the former binding and prior promotion for one-step demotion. A team
statement, observation or reflection carries its team's id. `PROPOSES` identifies the candidate and
`TARGETS` an equivalent curated fact. Hidden statements have `mergedInto` and a
`PROMOTED_FROM` link to the curated item. The item keeps its public identifier
across moves. Promotions and demotions use the existing revision history,
withdrawals and tombstones. A skill version records whether the draft passed
through a redaction hook. See the promotion, redaction and erasure tests.

Rebuild earlier draft stores. Migration from version 1 checks proposal ids
and creates the constraint and its backing index. Curation depends on stable
proposal ids and intact review and merge links, including after a copy.

On 2026-12-14, erasing a curated fact clears `mergedInto` on surviving
members. A retained publication's `Proposal.previousBinding` now follows
its surviving evidence if the previous user was forgotten. Each discarded
earlier revision of a retained statement in an agent, team or workspace
space gets a revision tombstone. These are existing fields and records.
No backfill, DDL or migration is required.
See [ADR 0449](../../../docs/adr/ADR/0449.md).

### Publication history and private sources (2026-12-15, schema version 2)

`Proposal.previousConversation` and `previousMessageIndex` hold source fields
removed from a shared memory. A private `SUPPORTED_BY` link to its conversation
lets erasure find a published statement even after release. Links to statements
continue to track `supportIds`. Demotion restores the source fields and removes
the conversation link.

A proposal keeps its original decision. Demotion adds `demotedAt`, `demotedBy`,
`demotedByKind` and `demotionReason`. Removal adds `removedAt`, `removedBy`,
`removedByKind` and `removalReason`. Erasure adds `erasedAt`, `erasedBy` and
`erasedByKind`. Removal and erasure clear private content and earlier reasons.
Promotion and demotion stamp the new revision with `curation`.

No new label, relationship type, index, constraint or migration is required.
The optional audit fields preserve the decision history. Erasure depends on
the private source link. Existing publications may still expose source fields.
Earlier demotions, removals and erasures can have overwritten the
approver. There is no backfill. See [ADR 0456](../../../docs/adr/ADR/0456.md)
and [the move tests](../../../tests/test_curation_moves.py).

### Published wording (2026-12-15, schema version 2)

An approved fact proposal records the member id in `textFrom` or the editor
in `textEditedBy`. A reviewer edit uses the existing `stage` property with
value `review`. Member links let erasure find a publication that took its
wording from another member. Removal and erasure clear `textFrom`.

Both proposal properties are optional. No DDL, backfill or migration is
required. Erasure depends on retaining the source fields and membership links.
See [ADR 0459](../../../docs/adr/ADR/0459.md)
and the [erasure tests](../../../tests/test_curation_agent_erasure.py).

### Additive sync and processing fields (2026-12-13)

Local journal entries retain `stepId` and `traceId` for dependency checks and
`runProjection` on the latest acknowledged run edit. The cache can backfill
step references and reconstruct the projection from older entries as needed.
Summary stage cursors carry `unitState` during resumable work. Observations
carry the corresponding `summaryGeneration` during reconciliation so stale
observations can be removed safely after a rebuild. All fields are optional.
Whole-partition erasure records keep an `eraseGeneration` and optional
`eraseRequested*` fields. Recovery uses the generation to finish the selected
job and preserves the original explicit deletion reason and requester. These
additions require no DDL or migration. See ADRs 0359, 0360 and 0361.

Version 2 installs `write_guard_abort_key` on `WriteGuardAbort(id)`. A
protocol-only store can use that constraint to abort an entire guarded batch.
Refused writes leave no guard nodes behind. On a writable version 2 store,
`setup()` and `migrate()` install missing guard constraints without rewriting
existing data.

Conversation records track `summaryInputs` once their observations change.
Conversation reflections check that version when committing their provenance.

Additional rollback keys on `WriteGuardAbort` preserve the refusal reason
for a store using the batch protocol. Pending erase jobs carry `erasePage`
to guard the selected page and write its progress with deletion evidence.
Observations and conversation reflections carry an internal
`summaryInputVersion` to detect changed text under an existing source ID.

The version 2 inventory `v2.LIBRARY_LABELS` identifies the labels the library
writes for workspace counts and wipes. Snapshots retain their primary label
order, handle `PipelineMeta` separately and exclude the transaction guard
label. No labels, properties, indexes or constraints change. No migration
is required. See [ADR 0450](../../../docs/adr/ADR/0450.md) and
[the shared database tests](../../../tests/test_workspace.py).

Local Relate caches use optional `PipelineMeta.applying` on `slice:<agent>`
for the identity, digest, pins and time of an unfinished refresh. Temporary
`refresh-link:` metadata records use this field for local links awaiting
reconnection. See [ADR 0453](../../../docs/adr/ADR/0453.md) and the
[interruption tests](../../../tests/test_slice_refresh.py). No new labels,
DDL or migration are required.

### Bounded erasure lookups (2026-12-15, schema version 2)

`Proposal` links to every existing statement in `supportIds` with
`SUPPORTED_BY`. The single `PROPOSES` edge still identifies the representative.
The library updates the links and list atomically. Reverse list membership
requires a label scan on Neo4j and Relate. An exact statement seek and reverse
traversal also finds nonrepresentative supporters.

The erasure queries use single-property range indexes on the following fields.

- `agentId` on EntityContribution, RunSet, Marker, DistillationRun, Conversation,
  Message, ReasoningTrace, AgentStep and ToolCall.
- `space` on Observation, Skill and MemoryRevision.
- `conversationId`, `boundUserId` and `userId` on MemoryRevision.
- `boundUserId` on Statement and `previousBinding` on Proposal.

The EXPLAIN tests cover these lookups on both engines. The existing composite
Conversation index excludes assignments without a start time. The composite
MemoryRevision key serves history deletion with a non-null revision predicate.

**Upgrading within version 2.** If any erasure indexes are missing, `setup()`
raises `UpgradeRequiredError`. Stop writers, take a native backup and call
`migrate(store, config)`. The upgrade reads proposal ids in pages and
merges links to live supporters, skipping missing endpoints. It installs the indexes after the links so a retry repeats the
backfill safely. Repeat with the same options after an interruption and run
`setup()` before resuming writes. A current store needs no further migration.
Fresh stores and upgrades from version 1 include the indexes. Graph restoration
also builds missing links. Allow time and storage for the builds and one edge
per live statement membership. Edits from other applications also need to
keep `supportIds` and the links in sync.

### Pending skill jobs (ADR 0454, proposed)

New version 2 stores and upgrades from version 1 include `idx_distillationrun_stage`, a range index on `DistillationRun(stage)`. Both engines can find jobs at `selecting` with one indexed read. The existing `status` index covers a different property. Earlier version 2 stores remain usable without this index. An operator can add it to improve discovery without rewriting any job. No migration or new property is required.

### Served users of workspace contributions (ADR 0457, proposed)

Version 2 adds optional `EntityContribution.forUserId` and the range index
`idx_entitycontribution_foruserid` to the erasure indexes. Without it the
Neo4j plan scans the contribution label. The existing erasure upgrade installs
it. No missing user id is inferred or backfilled. Older records stay unless
existing evidence ties them to the erasure. Use `forget_memory` with the
entity identifier and contribution revision for a known legacy description.

Entity contributions are keyed by entity, agent and served user. Explicit
writes use `runIds` for their source conversation when present. The
`relationship` variant records an edge id in `entityId` and separates
contributors by conversation. Its `SUPPORTED_BY` link to the source entity
holds the write order for each caller property. Its `TARGETS` link to the
destination holds the values. A merge keys each copy by destination edge id
and original contribution id so undo can distinguish it from an independent
assignment by the same writer. The optional `copiedSource` and `copiedTarget`
hold the original contribution id across successive merges at each endpoint.
When both ends merge, copies retain both markers so either merge can be undone first.
On the survivor's relationship, `mergedMessages` lists only the source message
ids added by a resolver merge. Undo preserves earlier observations of the same
message. The library reserves this field and omits it from slices.
Earlier copies cannot be distinguished from independent assignments by writer
alone. No user id, copy identity or message provenance is backfilled.
The private records and links take extra space. Edits and copies of an edge
need this support so undo and erasure can identify each contribution.
Returned records and exported slices omit the attribution.
See [ADR 0457](../../../docs/adr/ADR/0457.md).

### Explicit team statements (ADR 0460, proposed)

Version 2 adds optional `Statement.forUserId` for the end user served by an
explicit team fact, preference or decision. The erasure upgrade adds the
range index `idx_statement_foruserid`. Without it Relate scans statements.
Promotion and demotion preserve this field. Returned records and exported
slices omit it. Whole-user erasure removes the statement in its current space,
even without a source conversation. An emptied statement head
uses the existing indexed `MemoryRevision.userId` for the private erasure
route to retained history. Lookup and revival recover the private field
before projecting the statement.

Migration leaves older statements unattributed. They remain unless other
evidence ties them to the erasure. Use `forget_memory` with the public
identifier for individual removal. See
[ADR 0460](../../../docs/adr/ADR/0460.md).

### Daily review admissions (ADR 0466, proposed)

When curation admits a new unscored review, each supporting agent's
`PipelineMeta` record with id `curation-review:<UTC date>:<agent>` and empty
`workspaceId` increments `used` in the proposal transaction. The date uses
`YYYY-MM-DD`. This reuses the version 2 quota fields and compound key.
No new label, property, index, constraint or migration is required.
See [ADR 0466](../../../docs/adr/ADR/0466.md).

### In-place reset (ADR 0467, proposed)

`Memory.reset()` temporarily changes the version record's `PipelineMeta.id`
from `schema` to `schema:reset` and removes its embedding settings. This marks
a deliberate rebuild even when unrelated data and erasure evidence remain.
Reset drops the library's declared indexes and constraints, including keys
for additional relationship types. The next `setup()` restores the schema
record with the new embedding settings and keeps the origin and key format.
No new labels, properties, schema version or migration are required.
See [ADR 0467](../../../docs/adr/ADR/0467.md).

### Erased history (2026-12-14, ADR 0468, proposed)

Deleting a message or conversation records each revision cut from a retained
statement. Clearing a community's name or summary replaces its `rev`, sets
`revAt` and lists the old revision in `parentRevs`. That old revision and
any discarded history each leave a revision tombstone in the same transaction.
Version 2 already has these fields. No DDL or migration is required.
Earlier deletions cannot be backfilled. See [ADR 0468](../../../docs/adr/ADR/0468.md).

### Directed review item ids (2026-12-16, ADR 0475, proposed)

`SAME_AS.itemId` stores the existing UUID derived from `"same_as"`, source id
and target id in relationship order. Updates leave it alone. The resolver
and undo write it when creating a relationship. Restoring a graph snapshot
also reconstructs the key. The `idx_sameas_status` index remains in use.

On 512 pairs a range index on `SAME_AS(itemId)` gave Neo4j 2026.10.2 a
directed relationship seek. Relate 1.2 still expanded from the space index
and read 1,012 nodes. With `idx_sameas_itemid_ft` both engines found each
directed id through a relationship fulltext search. Relate reported one
database hit and zero node reads. Neo4j used
`DirectedRelationshipFulltextIndexSearch`. The query checks exact equality
and the space and merge guards after the quoted UUID lookup.

With 12 proposed records among 512 proposals, the range index
`idx_proposal_status_created` on `Proposal(status, createdAt)` gave both
engines a node index seek before expansion. This replaced a proposal label
scan on Neo4j and an expansion without a seek on Relate.

For existing stores, pause all writers, take a native backup and call
`migrate(store, config)` before `setup()`. The version 1 upgrade also runs
the backfill. It checks all pairs for missing endpoint ids, duplicate directed
pairs and inconsistent ids before filling missing ids in batches. The review
indexes are installed last. Retry with the same configuration after an
interruption. The schema version remains 2. See [ADR 0475](../../../docs/adr/ADR/0475.md).

### Incremental curation (ADR 0473)

Version 2 uses the existing `PipelineMeta(id, workspaceId)` constraint for
private curation records. The id is `curate:<kind>:<id>` with empty
`workspaceId`. Kinds are `Statement`, `Observation`, `Reflection`, `Curated`
and `Entity`. Existing cursor fields hold the input id (`throughId`),
structural state (`unitState`), dependency digests (`digest`), group digest
(`runHash`), scoring fingerprint (`runConfig`) and pending work or a UTC
allowance day (`skipped`). A private redaction policy digest in
`Proposal.inputs` validates a summary's `reviewText`. A missing digest
requires revalidation on the next pass. The cursors rebuild from current
inputs. There is no DDL change, migration or backfill. The stage reuses the
existing space indexes including `idx_observation_space`.

### Named slice publication (ADR 0479)

Server exports temporarily record a list of slice ids in
`PipelineMeta.publishers` for each named user. Reserve the prefix
`publishing:forget:` with empty `workspaceId`. The existing composite key
suffices on both engines. There is no DDL change, backfill or migration.
Upgrade all writers together so every whole-user erasure checks the marker.
Wipe and reset preserve interrupted publications for explicit recovery.
See [ADR 0479](../../../docs/adr/ADR/0479.md) and the
[publication tests](../../../tests/test_slice_publication.py).
