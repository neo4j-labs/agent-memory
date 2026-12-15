# Schema changelog

One entry per schema version, newest last. The rules: a change enters with the evidence that justified it, additive changes are preferred, and every change says what it costs NAMS (a Go change, a workspace migration, or nothing).

Each version has a module (`v1.py`, ...) holding its DDL, and every version after the first has a step in `manager.MIGRATIONS` that `migrate()` runs. The store records its version in the `PipelineMeta` node with `id: 'schema'` and `workspaceId: ''`, together with the embedding model and dimension.

## Version 1 (2026-11-24)

**What it is.** NAMS's tenant-database schema (its 59 DDL statements, transcribed) plus the core's additions. An empty store gets 70 statements (`v1.fresh_store_statements`).

**Added to NAMS's schema:**

- Filterable properties on NAMS's seven vector indexes, under the same names (`v1.SCOPE_FILTERS`).
- Labels `Statement`, `Fact`, `Preference`, `Decision`, and relationship types `ABOUT`, `SUPERSEDED_BY`, `RESTATES`, `CONTRADICTS`, `CHOSE`, `REJECTED`.
- Constraints on `Entity.key` and `Statement.id`.
- Range indexes on `Statement(userId)`, `Statement(conversationId)`, `Message(userId)`, `Conversation(sessionId)`.
- Vector indexes on `Statement.embedding` and `Skill.embedding`, with filterable properties.
- Fulltext indexes on `Message.content`, `Statement.text`, `Skill.name` and `Skill.description`.
- Properties on existing labels: `Conversation.sessionId`; `Message.userId`, `index`, `ingestedAt`; `ToolCall.payloadFormat`; `Entity.key`; `Observation.startIndex`, `endIndex`, `startTime`, `endTime`; `Skill.namespace`, `embedding`.
- The schema record: `schemaVersion`, `embeddingModel`, `embeddingDimensions` on `PipelineMeta {id: 'schema', workspaceId: ''}`.

**Evidence.** A scoped vector search fails on an index without filterable properties, and the statements above apply on Neo4j 2026.10 and embedded Relate 1.2.

**Reaching it.**

- From an empty store: `setup()`.
- From a store NAMS provisioned (no schema record, vector indexes without filterable properties): `migrate()` runs the step from pre-version 0. It removes `userId: ''` (NAMS's shared conversations; the core stores shared items with no `userId`) from conversations, messages, entities and reasoning traces, copies a non-empty `Conversation.userId` onto messages that lack it, drops and re-creates the seven vector indexes (`v1.upgrade_from_nams_statements`, which re-indexes the nodes they cover), and adds the core's constraints and indexes.

**Cost to NAMS.** No Go change is needed for NAMS to keep reading and writing a version 1 store: every NAMS label, property, relationship type and index name is unchanged. The upgrade is a workspace migration: vector search over each label is incomplete while its index rebuilds. Not yet done by the step: backfilling `Message.index` (readers fall back to `createdAt` order) and `Entity.key` (its format is set by the entity resolution stage, which does not exist yet; entities without a key do not violate the constraint). NAMS's Go code does not write `Message.userId`, so messages it writes after the upgrade need the same copy until it does, and a shared conversation NAMS creates after the upgrade still gets `userId: ''`.

Added 2026-11-26 without a version change: stage cursors, `PipelineMeta` nodes with `id` `stage:<stage>:<conversationId>` and `workspaceId` `''`, with the properties in `v1.STAGE_CURSOR_PROPERTIES`. No index, constraint or label. Cost to NAMS: nothing; its Go code neither reads nor writes these nodes. They are written only while a write stage is enabled (`flush()`), and fit version 1 with no version change (ADR 0083).

Added 2026-11-27 without a version change (ADR 0084; ADR 0059): `Entity.origin`, set to `'extract'` on create by the extract stage (`ENTITIES_EXTRACT_WRITE`), and cleared by `add_entity` while a write stage is enabled; `v1.ENTITY_ORIGIN_PROPERTY`, `v1.ENTITY_ORIGIN_EXTRACT`. An entity without it counts as stored explicitly, including every entity written before the marker. Entity resolution's merge keeps the explicit one (ADR 0082). **Evidence:** ADR 0082 needs the two told apart, and schema version 1 cannot do it reliably (ADR 0084). No index, constraint or label; with every write stage off nothing writes it. **Cost to NAMS:** nothing required; its Go code neither reads nor writes the property. Entities NAMS's own pipeline extracts count as explicit unless NAMS sets `origin` on them (a draft issue for NAMS).

Added 2026-11-27 without a version change (ADRs 0088 and 0089; ADR 0059), for property-aware entity resolution, written only while its values are on:

- `Statement:Fact.kind = "property"` on a fact the extract stage makes from an entity property (ADR 0088). `kind` was on `Statement:Preference` only. No index, constraint or label.
- A qualified `Entity.key`, four parts instead of three (`<user>|<type>|<normName>|<property>=<value>`), for an entity the extract stage keys apart from another of the same name because an identifying property conflicts (ADR 0089). The constraint on `Entity.key` is unchanged.

Evidence: none yet; the feature is built behind switches that are off by default. Cost to NAMS: nothing; its Go code reads neither statements nor `Entity.key`. A NAMS backfill of `Entity.key` must leave a qualified key as it is.

Added 2026-11-27 without a version change (ADR 0091; ADR 0059), for reconciliation: properties on `SUPERSEDED_BY` and `CONTRADICTS` (`v1.RECONCILE_LINK_PROPERTIES`), `CONTRADICTS` between any two statements of one family, and `Statement.validUntil` written by reconciliation alone; written only while `reconcile.enabled` is on. No label, relationship type, index or constraint. Evidence: none yet; the feature is built behind switches that are off by default. Cost to NAMS: nothing; its Go code reads neither statements nor these links.

Added 2026-11-27 without a version change (ADR 0093; ADR 0059), for observations and reflections: `Observation` written in NAMS's shape with version 1's added properties; `Reflection.inputKey`, and on conversation reflections `startTime` and `endTime`; user-level reflections, `Reflection` nodes with `userId`, `kind` (`"period"`, `"recurring"`), `content`, `embedding`, `inputKey`, `sourceIds`, `startTime`, `endTime`, `createdAt` and `updatedAt`, no `conversationId`, rewritten in place, and `(Reflection)-[:GROUNDED_IN]->(Reflection | Observation)` to what they were drawn from (`v1.CORE_ADDED_PROPERTIES["Reflection"]`). Written only while `summarize.enabled` is on, and user-level reflections only while `"period"` is in `summarize.levels`, which its default is not (ADR 0093: their visibility on a NAMS-served store is not yet decided). No label, relationship type, index or constraint. Evidence: none yet; the feature is built behind switches that are off by default. Cost to NAMS: no Go change needed to keep working; NAMS reads the observations and conversation reflections as its own, and sees a user-level reflection as shared memory (no owning conversation), which its user-memory delete does not remove (a draft issue for NAMS; ADR 0093).

Added 2026-11-27 without a version change (ADR 0094; ADR 0059), for entity communities, community summaries and community retrieval, written only while `communities.enabled` or `communities.summaries` is on: a `Community` label, one node per community of a user's entities, with the properties in `v1.COMMUNITY_PROPERTIES` (`v1.COMMUNITY_LABEL`), and `(:Entity)-[:IN_COMMUNITY]->(:Community)` from each live member (`v1.IN_COMMUNITY`), within one user. `Community` is appended to `queries.SNAPSHOT_LABELS`. No index or constraint: communities are found by a label scan or from their members, and `MERGE` by community id has no constraint behind it. **Evidence:** none yet; the features are built behind switches that are off by default. **Cost to NAMS:** nothing required; its Go code neither reads nor writes the label or the relationship type, which was asserted and not checked against every NAMS endpoint (a draft issue for NAMS).

Added 2026-11-27 without a version change (ADR 0099; ADR 0059), for procedural memory, decision traces and skill grounding, written only while `learn.enabled` is on:

- A `Rule` label on `Statement` nodes (`v1.RULE_LABEL`): a verbatim policy rule, user-level (no `conversationId`), with `text`, `category`, `saidAt`, `createdAt`, `updatedAt`, `embedding`. Found by the existing statement indexes.
- On `Skill` (NAMS's label; the core writes NAMS's own properties too): `userId`, `origin: 'learn'`, `leaderTraceId`, `intent`, `topics`, `toolChain`, `retiredAt`, `retiredReason` (`v1.LEARN_SKILL_PROPERTIES`). In version 1 the library left `namespace` unset and refused `Scope.namespace`.
- On `SkillVersion`: `settingsDigest`, `prompt`, `model`, `memberCount`, `laterSuccesses`, `laterFailures`, `checkedAt` (`v1.LEARN_SKILL_VERSION_PROPERTIES`); and NAMS's `groundingScore` and `provenanceJson` (node ids, not NAMS's claim map) with `learn.grounding`.
- On `Statement:Decision`: `outcome`, `traceId`, `origin: 'learn'`, `precedentCheckedAt` (`v1.LEARN_DECISION_PROPERTIES`).
- Relationship types `GOVERNED_BY` (`SkillVersion` or `Statement:Decision` to `Statement:Rule`) and `HAS_PRECEDENT {score, method}` (decision to an earlier decision; `method` `'similar'`, since the explicit recorder of ADR 0098 is not built), added to `v1.CORE_RELATIONSHIP_TYPES`.
- New uses of NAMS's `GROUNDED_IN`: from `Statement:Rule` and `Statement:Decision` (with `role`) to `AgentStep` and `ToolCall`; from `SkillStep` and `SkillComponent` (skill grounding) with `sourceType`, `claimId` and the call's `status`.
- Values written into NAMS's properties: `Skill.status` `'published'` or `'archived'`; `SkillVersion.procedureFormat` `'graph'`; `SkillComponent.kind` `success_criteria`, `anti_pattern` or `domain_model`.

No index, constraint or DDL statement is added. Evidence: none yet; the features are built behind values that are off by default. Cost to NAMS: no Go change is required to keep reading and writing a version 1 store. NAMS's skill serving does not filter by `userId`, so in a NAMS workspace a user's learned skills would be served workspace-wide (a draft issue for NAMS).

Added 2026-11-27 without a version change (ADR 0103; ADR 0059): `Statement:Rule` `GROUNDED_IN` `Message` (`sourceType: 'Message'`) for rules written under ADR 0103, in place of `ToolCall` and `AgentStep`; the message is the system message the rule was copied from. Written only while `learn.rules` is on. No label, property, relationship type, index or constraint is added. Evidence: none yet. Cost to NAMS: none; NAMS reads `GROUNDED_IN` from skill components and steps only.
- 2026-11-27: `reasoning.record_decision` (ADR 0098) now writes `HAS_PRECEDENT {method: 'explicit', score: null}`, and a recorded decision's `GROUNDED_IN {sourceType, role: 'based_on'}` may also end at a `Message` or a `Statement` of the user, which ADR 0098 names among what a decision is based on. No version change, no index, constraint or DDL statement; NAMS reads a version 1 store as before.

Added 2026-11-27 without a version change (ADR 0105; ADR 0059), for salience and paths, structural node embeddings, path embeddings, the graph-analytics experiments and two uses of them in entity resolution, each written only while its value is on: `salience` on `Message`, `Statement` and live `Entity` (`salience.enabled`); `structEmbedding` and `(a)-[:STRUCT_SIMILAR {score, runHash}]->(b)` (`structural.enabled`); an `EntityPath` label with `(:EntityPath)-[:THROUGH {position}]->(:Entity)` (`path_embeddings.enabled`); `(a:Entity)-[:SUGGESTED_RELATION {...}]->(b:Entity)` (`link_prediction.enabled`); `betweenness` on live `Entity` (`betweenness.enabled`); `neighbourhoodEmbedding` on live `Entity` (`resolve.structure`); and per-user analysis records on NAMS's `PipelineMeta`, id `analysis:<step>:<userId>`, workspaceId `''`, whose `MERGE` is also the per-user write lock of every after-pass step (entity communities included, which closes the duplicate-communities race ADR 0094 recorded). The constants are in `schema/v1.py` after ADR 0094's: the analysis records (`v1.ANALYSIS_ID_PREFIX`, `v1.ANALYSIS_RECORD_PROPERTIES`), `salience` (`v1.SALIENCE_PROPERTY`), `structEmbedding` and `STRUCT_SIMILAR` (`v1.STRUCT_EMBEDDING_PROPERTY`, `v1.STRUCT_SIMILAR`) and `EntityPath` with `THROUGH` (`v1.ENTITY_PATH_LABEL`, `v1.ENTITY_PATH_PROPERTIES`, `v1.THROUGH`; `EntityPath` appended to `queries.SNAPSHOT_LABELS`); `SUGGESTED_RELATION`, `betweenness` and `neighbourhoodEmbedding` are not written by any code yet. No index, constraint or DDL statement. **Evidence:** none yet; the features are built behind values that are off by default. **Cost to NAMS:** nothing required; its Go code reads none of these, which was asserted and not checked against every NAMS endpoint (a draft issue for NAMS).

- 2026-11-27, under ADR 0105 with no change to it: `SUGGESTED_RELATION` (`link_prediction.enabled`), `betweenness` on live `Entity` (`betweenness.enabled`) and `neighbourhoodEmbedding` on live `Entity` (`resolve.structure`) are now written, each only while its value is on, with the analysis records `entity_structure`, `node_similarity`, `resolve_structure`, `link_prediction` and `betweenness`; their constants are `v1.SUGGESTED_RELATION`, `v1.SUGGESTED_RELATION_PROPERTIES`, `v1.BETWEENNESS_PROPERTY` and `v1.NEIGHBOURHOOD_EMBEDDING_PROPERTY`. `forget` removes them for the scope's user whatever the switches say (ADR 0100). No index, constraint or DDL statement; no version change. **Evidence:** none yet. **Cost to NAMS:** nothing required, as ADR 0105 states.

Added 2026-11-27 without a version change (ADR 0113; ADR 0059), for retention (time-based and relevance-based forgetting): on `Message`, `Statement` and `Observation` the properties `retention` (`'demoted'`, `'archived'`, `'kept'`; absent when active), `retentionReason`, `retentionPolicy`, `retentionSince`, `retentionDecidedAt`, `retentionTouchedAt`, `retentionRetrievedAt` and `retentionRetrievals` (`v1.RETENTION_PROPERTIES`, `v1.RETENTION_STATES`, `v1.RETENTION_REASONS`), and on the per-user analysis record `analysis:retention:<userId>` (ADR 0105's shape) `retentionReference` and `retentionReads` (`v1.RETENTION_RECORD_PROPERTIES`). Written only by the `retention` step while `retention.enabled` is on, and by the internal `retention.reinstate`, `release` and `clear_states`. No label, relationship type, index or constraint. `forget(Scope(u, c))` gains `FORGET_RETENTION_COVERS` (ADR 0100). **Evidence:** none yet; the features are built behind values that are off by default. **Cost to NAMS:** nothing required; its Go code reads none of these, so on a store NAMS also serves its readers show archived items as current (a draft issue for NAMS).

Noted 2026-11-28, without a version change (ADR 0124): the qualified `Entity.key` above is also written for a mention whose value of a unique property is none of the same-named entity's values, as `<user>|<type>|<normName>|<property>=<identifier form>` (for the shipped ontology, `email`). Nothing else changes; the constraint on `Entity.key` is the same.

Added 2026-11-30 without a version change (ADR 0144; ADR 0059), for the outcome scorer: on `ReasoningTrace` and on `Conversation` the properties `judgedVerdict` (`'succeeded'`, `'failed'` or `'cannot_tell'`), `judgedScore` (0 to 1), `judgedReason` (one sentence), `judgedBy` (`'model'`), `judgedModel`, `judgedPrompt`, `judgedAt`, `judgedFailures`, `judgedError` and `judgedSkipped`; and what a judgement saw, `judgedTraceUpdatedAt` on a trace (the text of its `updatedAt`, else `completedAt`, as the engine's `toString` gives it) and `judgedMessageCount` on a conversation (`v1.OUTCOME_PROPERTIES`, `v1.OUTCOME_TRACE_PROPERTIES`, `v1.OUTCOME_CONVERSATION_PROPERTIES`, `v1.OUTCOME_VERDICTS`). Written only by the `outcome` stage of `flush()`, on traces while `outcome.enabled` is on and on conversations while `outcome.conversations` is on too; never `success`, `outcome` or `updatedAt`, which stay the caller's. Read by `context.trace_lines` (the Traces section and `recall_traces`) while `outcome.enabled` is on; since ADR 0147, a conversation's verdict also by `short_term.get_conversation` and `list_sessions` while the reading `Memory` has `outcome.conversations` on, and by the timeline mark (`context.timeline_outcomes`). No label, relationship type, index or constraint; the properties go with their nodes, so `forget` and `delete_message` send no new statement. **Evidence:** none yet; built behind values that are off by default. **Cost to NAMS:** no change is expected to be needed, but whether NAMS's Go code reads, lists or overwrites these properties was not checked by anyone here; a NAMS writer that replaces a whole trace or conversation node would remove them. There is a draft issue for NAMS. Added 2026-11-30, the same day (ADR 0147): `Conversation.judgedLastMessageId`, with `judgedMessageCount` now counting the messages of `outcome.roles` only, so a judgement is current only while the judged part of the conversation is unchanged.

Noted 2026-12-01, without a version change (ADR 0154; ADR 0059): with `extract.key_scope = "conversation"` (off by default), an entity the extract stage writes has a conversation part after its name, `<user>|<type>|<normName>|@c=<conversation id>`, and a qualified key keeps its property part after that (`...|@c=<conversation id>|<property>=<value>`). The user's own entity and entities stored with `add_entity` keep the three-part key. A part after the third is a conversation part when it begins with `@c=` and a property qualifier otherwise. One name and type can then be several live entities of one user, joined only by resolution's judge (`SAME_AS`). The judge's evidence item on such a pair may carry `"sources"`. The constraint on `Entity.key` is unchanged. Evidence: none yet. Cost to NAMS: no Go change; a backfill must leave every key of more than three parts as it is.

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
stores with rules. No DDL, schema version change, migration or NAMS
change is required. See [snapshot tests](../../../tests/test_snapshot.py).

2026-12-14 (ADR 0464). On existing stores, `setup()` checks for
asterisks in stored user, agent and team ids. Move or erase affected
records before retrying setup. No DDL, version change or automatic
migration. Wildcard grants retain their meaning.

**Reaching version 2.** Call `setup()` on an empty store. Stop writers and
take a native backup before calling `migrate()` on an existing store.
One call takes a hosted-service store through version 1 and then version 2.
The second step checks for duplicate and unusable keys before writing,
normalizes empty owners and fills missing message owners from conversations,
establishes one persistent origin, assigns spaces and first revisions and
rewrites entity keys while preserving ids and qualifiers. On upgraded stores,
new entity ids use a separate derivation domain to prevent collisions with
legacy user names that resemble level prefixes. It fills in alias
and relationship ids, replaces indexes on keys with uniqueness constraints,
rebuilds the nine vector indexes and adds indexes. Search can miss results
until the vector indexes finish rebuilding. Embeddings are reused.
Pass `convert_judgements=True` to convert existing conversation judgements
to verdicts. Repeat with the same options after an interruption. Only a
completed step advances the version record.

**Limits.** Shared records enter `org:` without curation. The first revision
holds the content at migration. Earlier edits and writer stamps cannot be
recovered. Version 1 had no withdrawals, tombstones or erasure cutoffs.
Restoring an older copy before migrating can bring forgotten data back with
new identifiers. Verify deletion history separately.

**Cost to NAMS.** A workspace migration and writer and reader changes.
Supply all ids on keyed nodes and relationships, write `space`, assign a
public `identifier` on creation, preserve it on edit, mint a `rev` at each
change and record provenance. Write tombstones for forget operations and
filter reads by `space`. Workspaces using version 1 stay on it until upgraded.

**Evidence.** ADR 0355 and `tests/test_schema_v2.py`, `tests/test_schema_manager.py`,
`tests/test_snapshot.py`, `tests/test_relationship_keys.py`, `tests/test_slice_schema.py`
and `tests/test_sync_snapshot.py`.

### Development history

Schema version 2 is built in steps and recorded, until it is final, as version 2 with a draft number (ADR 0241): the schema record holds `schemaDraft` beside `schemaVersion` (`v2.META_PROPERTIES`), every change to version 2's statements bumps `v2.SCHEMA_DRAFT`, and `setup()` and `migrate()` refuse a store recorded at version 2 with another draft (older, newer or none; only an integer is a draft) with `UpgradeRequiredError` saying to rebuild it (`v2.draft_refusal`). So does every write through a `Memory`, before anything is written, as it does for a store at another version (`manager.require_schema_record`); reads go through. A graph snapshot's header records the draft, and `restore_graph` refuses a snapshot of another draft (a header without one, written before drafts, has none). The module is `v2.py`: version 2's declarations, as a difference from version 1's table (`v1.SCHEMA_OBJECTS`), its draft rule, and its step from version 1 with that step's statements, which `manager.MIGRATIONS` names; the vocabulary every version is declared with is `shared.py`. ADR 0125's procedure and its five constraints are in draft 1.

### Draft 1 (2026-12-06)

**What it is.** Version 1 with:

- A uniqueness constraint on `id` for `Conversation`, `Message`, `ReasoningTrace`, `AgentStep`, `ToolCall`, `Observation`, `Reflection`, `Skill`, `SkillVersion`, `SkillStep`, `SkillComponent`, `DistillationRun`, `Community`, `EntityPath` and `Alias`, and on `Tool.toolName` (ADRs 0242 and 0250; `v2.KEYS`). Each replaces the version 1 (NAMS) range index on the same label and property where there is one (`v2.REPLACED_INDEXES`): `idx_conversation_id`, `idx_message_id`, `idx_reasoningtrace_id`, `idx_agentstep_id`, `idx_toolcall_id`, `idx_observation_id`, `idx_reflection_id`, `idx_skill_id`, `idx_skillversion_id`, `idx_distillationrun_id`, `idx_tool_toolname`. The constraint's own index, under the constraint's name, serves the same lookups.
- Range indexes `idx_community_user` (`Community.userId`), `idx_entitypath_user` (`EntityPath.userId`), `idx_reflection_user` (`Reflection.userId`), `idx_skill_user` (`Skill.userId`), `idx_entity_merged_into` (`Entity.mergedInto`) and `idx_alias_user` (`Alias.userId`) (ADRs 0249 and 0250; `v2.ADDED_INDEX_OBJECTS`).
- `Alias.id` (`keys.alias_id(entityId, norm)`, a derived id) and `Alias.userId` (the userId of the entity the alias names, absent for a shared entity), written by every statement that creates an alias (`RESOLVE_ALIASES_WRITE`) and backfilled by the step (ADR 0250; `v2.ADDED_PROPERTIES`). The alias write merges on `id`, as conversations, messages and tools merge on theirs: two writers creating one alias make one node with no error, and an alias another writer stored for the same pair without an id is left beside it. Forgetting a user removes every alias attached to one of the user's entities, whatever the alias's own userId (`DELETE_SCOPE_ALIASES`, unchanged), and every alias holding the user's userId, whether or not its entity is still there (`DELETE_USER_ALIASES`, new; a plain equality, so in the shared scope it reaches nothing: the scope's fragment would there be `userId IS NULL` and reach every alias written without a userId, other users' included). `RESOLVE_ALIAS_CANDIDATES` still reaches aliases through their entity and does not filter by `Alias.userId`: an alias the hosted service writes has none, and any filter on it would change which aliases are found (`Alias.userId` is used, with results unchanged).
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

**Reaching it.**

- From an empty store: `setup()`, which records version 2, draft 1.
- From a store at version 1 (NAMS-provisioned ones after the step from pre-version 0, in the same `migrate()` call): `migrate()` runs the step from 1 to 2 (`v2.upgrade_from_v1`). It first reads, changing nothing, what would make a constraint fail: for each key, the values held by more than one node (`v2.DUPLICATE_KEYS`); aliases whose `entityId` or `norm` is not a string (`v2.MALFORMED_ALIASES`); and the ids the backfill would derive (`keys.alias_id`, for every alias without one, a page at a time) that more than one alias would then hold: a repeated pair, two pairs whose parts join to the same text (`keys.derived_id` joins with U+001F, so `('e1', 'a\x1fb')` and `('e1\x1fa', 'b')` derive one id), or an alias already holding that id. When there are any it raises `SchemaError` naming each with the number of values and of nodes, changing nothing: the store stays at version 1. Neither engine creates a uniqueness constraint over duplicates: the statement fails and leaves no constraint (relate-db 1.2.0: `IntegrityError ... ConstraintCreationFailed: ConstraintValidationFailed`; Neo4j 2026.10: `Neo.DatabaseError.Schema.ConstraintCreationFailed`, naming two of the nodes; `tests/test_schema_v2.py`), so the check comes first. It then backfills `Alias.id` and `Alias.userId` in batches (`v2.ALIASES_WITHOUT_ID`, `v2.ALIAS_IDS_WRITE`): where the entity the alias's `entityId` names exists, linked by `ALIAS_OF` or not, the alias takes that entity's userId (none for a shared entity), replacing any it held; where that entity is gone, the alias keeps the userId it holds, so the forget of that user (`DELETE_USER_ALIASES`) still reaches it, and one holding none keeps none and is reached by no forget; an alias missing `entityId` or `norm` keeps no id. and runs `v2.upgrade_from_v1_statements()`: for each key, `DROP INDEX <replaced> IF EXISTS` then its `CREATE CONSTRAINT ... IF NOT EXISTS`, then the six indexes. Every statement is idempotent and the record is written last, so an interrupted run is finished by running `migrate()` again. On a store opened read-only, `migrate()` raises `ReadOnlyError` before writing.
- From a store at version 2 of another draft: rebuild it (ADR 0012's rule 4: no durable store exists before 1.0).

**Cost to NAMS.** No Go change is needed for NAMS to keep its own DDL running: after the step, NAMS's `CREATE INDEX idx_message_id IF NOT EXISTS` (and the other ten) is accepted and creates nothing, on both engines (`tests/test_constraint_plan.py`, and `tests/test_schema_v2.py` re-runs all 59 of NAMS's statements on a migrated store and finds its schema unchanged). What NAMS must accept: the step drops those eleven range indexes, by name, and its constraints refuse a second node with the same id, so a NAMS writer that `CREATE`s a node whose id exists now fails instead of duplicating it (one that `MERGE`s is unaffected); a NAMS writer of aliases must set `Alias.id` (`derived_id("alias", entityId, norm)`, the core's version 5 UUID) and `Alias.userId` (ADR 0250's hand-off): until it sets both, the library finds and forgets its aliases through their entities as before, but an alias it writes without an id stands beside the library's own alias for the pair (two nodes for one name), `snapshot_graph` refuses a store holding one (a snapshot identifies an alias by its id), and one it leaves without a userId after its entity is deleted is reached by no forget; and the workspace migration builds 16 constraint indexes and six range indexes and is refused while a workspace holds duplicate ids. A workspace not yet migrated cannot be written through this library (ADR 0252).

### Draft 2 (2026-12-10)

**What it is.** Draft 1 plus fulltext index `idx_reasoningtrace_task_fulltext` on `ReasoningTrace.task`. Trace keyword legs now run in `search()`, `context()` and `recall_traces()` on both engines, instead of reporting that schema version 1 has no such index. An empty store gets 82 statements: 63 indexes and 19 constraints. The step from version 1 creates this index with draft 1's six range indexes.

**Evidence.** `tests/test_memory.py`, `tests/test_context_traces.py` and `tests/test_recall_traces.py` find a trace by keywords with no embedder on both engines; `tests/test_schema_v2.py` checks the declaration and migration. The eight compatibility recordings keep their fixtures: the translation table accounts only for the added trace fulltext reads and results and for schema draft 2.

**Reaching it.** `setup()` on an empty store records version 2, draft 2; `migrate()` from version 1 creates the index and records draft 2. A store already at draft 1 is rebuilt, as for every draft change.

**Cost to NAMS.** No Go change is required. The added index builds over existing trace tasks during setup or migration; NAMS reads and writes the same labels and properties as before.

Added 2026-12-10 without a version or draft change: pending whole-user forget jobs are `PipelineMeta {id: 'forget:<userId>', workspaceId: ''}` (`'forget:'` for the shared scope), with `nextStatement` recording the next statement of the user-forget list to run. The job is written before bounded deletion starts, hides the user from the public API while it exists, and is deleted after a confirming pass deletes nothing. It uses the existing `(id, workspaceId)` uniqueness constraint; no label, index, constraint or DDL statement is added. Cost to NAMS: nothing; its Go code neither reads nor writes these job nodes.

### Draft 3 — Retire skill namespaces

The library no longer accepts a namespace on a scope (ADR 0213). Migration removes
`Skill.namespace` in batches and logs each affected skill's id, user and former
namespace. It rebuilds `idx_skill_embedding` without a filterable property.

**Cost to NAMS.** Allow time to rebuild the vector index. Stop writing the property
and review the warnings. Published skills are eligible for recall in every
conversation of their owner. The user and publication filters still apply.

### Draft 4 (2026-12-12)

Each `Statement`, `Entity`, `Observation`, `Reflection`, `Community` and `Skill` now has a public UUID `identifier`, unique within its label. An edit keeps it, writes a fresh `rev` and `revAt`, and records the previous revision in `parentRevs`. Each `SkillVersion` carries its revision and parents. Embeddings, counters, validity, judgement and retention updates leave revisions alone. The separate `PipelineMeta` record with `id` `store` and empty `workspaceId` holds the persistent `origin`. Graph snapshots carry it in their header.

The version 1 migration fills missing identifiers and revisions in batches. For older memories the revision time is the first available of `updatedAt`, `createdAt` and `saidAt`. Skill revision ancestry follows `SUPERSEDES`. Earlier development drafts require a rebuild. See `tests/test_identifiers.py`, `tests/test_schema_v2.py` and `tests/test_snapshot.py`.

**Cost to NAMS.** Six more uniqueness indexes and one origin record per store. Writers must assign identifiers and revisions on creation, keep the identifier stable, and advance the revision when content changes. Internal ids and caller ids remain unchanged.

### Draft 5 (2026-12-12)

Revising a statement saves its replaced content in a `MemoryRevision` in the
same transaction. It shares the statement's public identifier and is linked
by `EARLIER_REVISION`. The pair `(identifier, rev)` is unique. A snapshot
uses the UUID and revision joined by a colon as the revision node's `id`.
An additional current revision of any kind of memory is stored with
`head: true` and shares the memory's opaque `conflictId`.
The migration creates the constraint. Existing data has no history to backfill.

**Cost to NAMS.** One composite constraint index and one extra node and
relationship per replaced statement. Writers must preserve the previous
content when changing a statement. Erasure must reach its revisions too.
See `tests/test_revisions.py` for conflict handling and bounded deletion.

### Draft 6 (2026-12-12)

Memory items and run records carry `space`, even with agents disabled. A personal
item has `user:<id>` and shared data has `org:`. Migration fills missing keys in
batches, following traces, conversations and skills for their child records.
Existing entity keys remain unchanged. With agents enabled, new entities are
workspace items keyed with `w:`. The first agent is recorded in `createdByAgent`.
A conversation and its run items carry `agentId`. Agent statements carry
`agentId` and may have `boundUserId`. Team statements carry `teamId`.
See `tests/test_levels_write.py` and `tests/test_schema_v2.py`.

**Cost to NAMS.** Store one additional string on each item. Write the exact
space key on every new item and filter reads by the permitted spaces,
including any team grants. A missing user id alone cannot identify shared data.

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

**Cost to NAMS.** Seven extra range indexes. The version 1 migration drops and rebuilds all nine vector
indexes. Allow time and disk space to rebuild them and wait for them to be
online before serving vector searches.

### Draft 8 (2026-12-12)

Conversations record run details, completion time, duration and summary requests.
Messages can link to the preceding step and record token counts. A step can link
to an entity through `INFLUENCED`. The run reads use conversation ids and user
partitions. NAMS writers should set the run fields they want the library to show.

### Draft 9 (2026-12-12)

Agents, immutable criteria revisions and timeline markers have unique ids.
An agent links to its criteria history through `HAS_CRITERIA`. Deleting an agent
preserves the record and marks its old runs with `formerAgentId`. NAMS should use
the agent creation and update calls to maintain revisions and markers.

### Draft 10 (2026-12-12)

Agents place stage results by space. NAMS writers must use the workspace for entities
and relations, agent keys for domain statements and summaries, and user keys for
personal statements. Record the agent on agent-owned results. Keep the user's id on
observations and conversation summaries. Set `boundUserId` on an agent statement until
messages from two distinct users of the same agent corroborate it.

### Draft 11 (2026-12-12)

`EntityContribution` has a unique id and links to its entity by `CONTRIBUTES_TO`.
NAMS writers must record a contribution for a description or the next choice can
replace it. The quota uses `PipelineMeta.used` per agent per UTC day.

### Draft 12 (2026-12-12)

Memory writes record the stage, prompt, model and principal where available.
Revision history retains the attribution of each write. NAMS readers may
omit unavailable attribution fields. Writers must clear obsolete stamps on edits.

### Draft 13 (2026-12-12)

Forgetting writes a content-free `Tombstone` and whole-user jobs retain the
erasure cutoff and requester on `PipelineMeta`. A `Withdrawal` records a revision
leaving a space. Both labels have a unique id and tombstones have a range index
on the memory identifier. An emptied revision retains its place in history. An emptied head retains its
space and the user or conversation binding needed to authorize later revisions.
NAMS must retain the records across wipes and consult them during restore.

### Draft 14 (2026-12-12)

The conversation records the latest judge request and any failure. Human and model
assessments are immutable `Verdict` nodes with unique ids linked by `HAS_VERDICT`.
NAMS must append each assessment and keep the previous ones to retain the history.

### Draft 15 (2026-12-12)

Each frozen `RunSet` has a unique id, a held-out flag and an erased-member count.
Each `INCLUDES` relationship also has a unique id. NAMS must create both constraints
and preserve membership ids on copy. Workspaces with agents off need no data rewrite.

### Draft 16 (2026-12-12)

Distillation jobs record the requested conversations, agent and stage.
Skills record drift and publication metadata. On leaving the workspace, a skill
adds its old revision to `withdrawnRevs`. Preserve these ids so recovery can
distinguish a later publication from a stale copy. Versions and steps record coverage,
with warnings on the version and dependencies on the steps. NAMS readers must filter
by space and publication status. They can ignore the new quality fields.


### Flush coordination (2026-12-12, no version or draft change)

Stage cursors and per-user analysis records on `PipelineMeta` can carry the temporary
`leaseHolder` and `leaseUntil` properties. The existing `(id, workspaceId)` key covers
claims. No DDL, data migration or NAMS change is required. See [ADR 0349](../../../docs/adr/ADR/0349.md).

### Draft 17 (2026-12-12)

Relationship property uniqueness on `id` covers `RELATED_TO`, typed entity relations,
`THROUGH`, `GROUNDED_IN` and `INCLUDES` (already constrained). Setup installs keys for
additional allowlisted types. Activating an ontology installs keys for its types.
Setup checks that nodes have every property required by their uniqueness constraints,
including `Entity.key` on entities written by a hosted service.

The step from version 1 checks existing and prospective relationship ids for
duplicates before making changes and fills missing path and grounding ids in batches.
See ADR 0351 and `tests/test_schema_v2.py`. NAMS needs a workspace migration.
Its writers must supply the stable id on every `CREATE` of a keyed relationship
and populate node keys, including the entity resolution key.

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
and creates the constraint and its backing index. NAMS writers that support
curation must maintain proposal ids and preserve the review and merge links.

On 2026-12-14, erasing a curated fact clears `mergedInto` on surviving
members. A retained publication's `Proposal.previousBinding` now follows
its surviving evidence if the previous user was forgotten. Each discarded
earlier revision of a retained statement in an agent, team or workspace
space gets a revision tombstone. These are existing fields and records.
No backfill, DDL, workspace migration or NAMS change is required.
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
NAMS writers supporting curation must preserve the optional audit fields and
maintain the private source link. Existing publications may still expose source
fields. Earlier demotions, removals and erasures can have overwritten the
approver. There is no backfill. See [ADR 0456](../../../docs/adr/ADR/0456.md)
and [the move tests](../../../tests/test_curation_moves.py).

### Published wording (2026-12-15, schema version 2)

An approved fact proposal records the member id in `textFrom` or the editor
in `textEditedBy`. A reviewer edit uses the existing `stage` property with
value `review`. Member links let erasure find a publication that took its
wording from another member. Removal and erasure clear `textFrom`.

Both proposal properties are optional. No DDL, backfill or migration is
required. NAMS writers supporting curation must preserve the source fields
and links for erasure. See [ADR 0459](../../../docs/adr/ADR/0459.md)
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
additions require no DDL, workspace migration, or change to NAMS. See ADRs
0359, 0360 and 0361.

Version 2 installs `write_guard_abort_key` on `WriteGuardAbort(id)`. A
protocol-only store can use that constraint to abort an entire guarded batch.
Refused writes leave no guard nodes behind.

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
label. No labels, properties, indexes or constraints change. No migration or
NAMS change is required. See [ADR 0450](../../../docs/adr/ADR/0450.md) and
[the shared database tests](../../../tests/test_workspace.py).

Local Relate caches use optional `PipelineMeta.applying` on `slice:<agent>`
for the identity, digest, pins and time of an unfinished refresh. Temporary
`refresh-link:` metadata records use this field for local links awaiting
reconnection. See [ADR 0453](../../../docs/adr/ADR/0453.md) and the
[interruption tests](../../../tests/test_slice_refresh.py). No labels, DDL,
workspace migration or NAMS changes are required.

### Bounded erasure lookups (2026-12-15, schema version 2)

`Proposal` links to every existing statement in `supportIds` with
`SUPPORTED_BY`. The single `PROPOSES` edge still identifies the representative.
Writers update these links and the list atomically. Reverse list membership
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

**Upgrade and cost to NAMS.** Stop writers, take a native backup and call
`migrate(store, config)` on an existing version 2 store. The upgrade pages
through proposal ids, merging links to live supporters and skipping missing
endpoints. It installs the indexes after the links so a retry repeats the
backfill safely. Repeat with the same options after an interruption and run
`setup()` before resuming writes. A current store needs no further migration.
Fresh stores and upgrades from version 1 include the indexes. Graph restoration
also builds missing links. Allow time and storage for the builds and one edge
per live statement membership. Writers that edit proposals must maintain both
representations.

### Pending skill jobs (ADR 0454, proposed)

New version 2 stores and upgrades from version 1 include `idx_distillationrun_stage`, a range index on `DistillationRun(stage)`. Both engines can find jobs at `selecting` with one indexed read. The existing `status` index covers a different property. Earlier version 2 stores remain usable without this index. An operator can add it to improve discovery without rewriting any job. No migration, NAMS change or new property is required.

### Served users of workspace contributions (ADR 0457, proposed)

Version 2 adds optional `EntityContribution.forUserId` and the range index
`idx_entitycontribution_foruserid` to the erasure indexes. Without it the
Neo4j plan scans the contribution label. The existing erasure upgrade installs
it. No missing user id is inferred or backfilled. Older records stay unless
existing evidence ties them to the erasure. Use `forget_memory` with the
entity identifier and contribution revision for a known legacy description.

Writers key entity contributions by entity, agent and served user. Explicit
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
These private records and links cost additional storage. NAMS writers must
retain this support when editing or copying an edge. Readers and slice
exporters omit the attribution. See
[ADR 0457](../../../docs/adr/ADR/0457.md).

### Explicit team statements (ADR 0460, proposed)

Version 2 adds optional `Statement.forUserId` for the end user served by an
explicit team fact, preference or decision. The erasure upgrade adds the
range index `idx_statement_foruserid`. Without it Relate scans statements.
Writers must preserve the field across promotion and demotion. Readers and
slice exporters omit it. Whole-user erasure removes the statement in its
current space, even without a source conversation. An emptied statement head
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
No new labels, properties, schema version, migration or NAMS changes are required.
See [ADR 0467](../../../docs/adr/ADR/0467.md).

### Erased history (2026-12-14, ADR 0468, proposed)

Deleting a message or conversation records each revision cut from a retained
statement. Clearing a community's name or summary replaces its `rev`, sets
`revAt` and lists the old revision in `parentRevs`. That old revision and
any discarded history each leave a revision tombstone in the same transaction.
Version 2 already has these fields. No DDL, migration or NAMS change is required.
Earlier deletions cannot be backfilled. See [ADR 0468](../../../docs/adr/ADR/0468.md).
