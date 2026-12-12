# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **Entity-linking feedback for facts and preferences (#90).** Direct writes
  return transient `linking_results`, and the integration/MCP responses expose
  them as `linked_entities` with resolved entity IDs and per-reference outcomes.
  Omitted preference references report `not_requested`; operational failures
  report `linking_failed`. These outcomes are not persisted in node metadata.
- **Session distillation** (`client.distillation`, `memory/distillation.py`).
  After a conversation is stored, `distill_session()` reads the user's
  messages and writes what they state as long-term memory, each item linked
  to the message it came from:
  - `extract_statements()` stores `:Fact` and `:Preference` nodes (a
    preference of `kind="instruction"` is a standing instruction), with the
    message's position and date. A fact about a dated event carries the date
    it refers to. `decisions=True` also stores `:Decision` nodes: what was
    chosen, what was passed over, why, whether it is settled, and when it
    takes effect. `reply_context=True` shows the extractor the message being
    replied to.
  - `reconcile()` links a fact to the earlier one it replaces
    (`SUPERSEDED_BY`, and `valid_until` on the earlier fact), to one it
    repeats (`RESTATES`), and a denial ("has never ...") to earlier
    statements it conflicts with (`CONTRADICTS`). Decisions are linked to the
    earlier decision they replace.
  - `summarize_session()` stores an outline of the conversation as `:Summary`
    nodes.
  - `link_statements_to_entities()` adds `ABOUT` from a statement to each
    entity of the session it names.
- **Context assembly** (`client.assemble_context`, `memory/context.py`).
  `get_context(strategy="hybrid")` builds a context for one session within a
  token budget: message excerpts chosen by fusing vector, entity and
  statement rankings, then the outline, the statements that match the query
  with what replaced them, the user's decisions, a timeline of dated
  statements, standing instructions and preferences, and detected
  contradictions. The default strategy is unchanged.
- **Judges** (`neo4j_agent_memory.judge`, `MemorySettings.judge`). A `Judge`
  answers closed questions (`YesNo`, `OneOf`) about a piece of state with a
  probability. `LLMJudge` asks the configured LLM through structured output;
  `TypeSafeJudge` asks TypeSafe's Jev decision model (new `[typesafe]`
  extra). With a judge configured, distillation checks each statement
  against its message, recovers numbers and dates the first reading missed,
  and stores a `probability` on the links it draws; context assembly judges
  which contradictions, instructions and decisions bear on the query, ranks
  candidate exchanges by relevance, and resolves the two events of an
  elapsed-time question so the span is computed in code. Without a judge
  nothing changes. `JudgeUnavailable` (a refused key, an account without
  credits) stops distillation instead of leaving a memory in which nothing
  was judged.
- **Messages:** `Message.index`, the position of a message in its
  conversation; `add_message(timestamp=)` for when a message was said;
  `max_concurrency` on `add_messages_batch()` and
  `extract_entities_from_session()`, which runs extraction concurrently while
  writes stay in order.
- **Extraction:** with a custom ontology and a structured-output provider the
  LLM picks one of the ontology's labels (an enum in the response schema)
  instead of a POLE+O type plus a free-text subtype.
  `ShortTermMemory.extraction_drops` counts the entities and relations the
  ontology dropped. `MemoryClient` refuses an ontology whose labels collide
  with the library's own node labels; `OntologyDocument.reserved_labels()`
  reports them.
- **Entity-graph options for context assembly**, all off by default:
  `graph_walk="walk"`, `entity_statements`, `enumerate_entities` and
  `judge_entities` on `ContextAssembler.assemble()`.
- **An outline with a line per exchange.**
  `summarize_session(detail="exchange")` writes one bullet per exchange,
  with the position of its message, saying what the user brought up and
  what the assistant gave in reply. It is stored next to the existing
  outline (`Summary.detail`); `distill_session(exchange_outline=True)`
  writes both. `get_context(strategy="hybrid")` shows it to a question that
  asks for a summary when the session has it (`outline_detail="auto"`, the
  default; `breadth_of()` recognises such a question) and closes the context
  with a note on how to summarize from it; other questions get the shorter
  outline as before. `outline_detail` and `outline_share` choose the outline
  and its share of the budget outright. An outline entry that does not fit
  is now cut at the end of a bullet.
- **Communities** (`client.distillation.detect_communities`,
  `memory/communities.py`). Entities that come up in the same exchanges are
  clustered with hierarchical Louvain in Neo4j Graph Data Science
  (`gds.louvain` with intermediate communities, over a projection weighted by
  how much two entities' exchanges overlap). Every exchange is given to the
  community most of its entities belong to, so a community is a thread: a set
  of exchanges spread over the conversation. An LLM writes a title and
  bullet points for each, from the exchanges themselves. Stored as
  `(:Entity)-[:IN_COMMUNITY]->(:Community)`,
  `(:Community)-[:PARENT_COMMUNITY]->(:Community)` between levels and
  `(:Conversation)-[:HAS_COMMUNITY]->(:Community)`; the weighted links live
  in the projection only. `distill_session(communities=True)` runs it with
  the rest. Needs the Graph Data Science plugin on the server and raises
  `GraphDataScienceUnavailable` without it; nothing else in the library
  needs the plugin.
- **The graph around what was retrieved**, off by default.
  `get_context(chunk_entities=N)` takes the entities that the best exchanges
  mention, those in most of them first, and walks the relationships out from
  each: two out from an entity that matches the question closely, one from
  an entity that is related to it, none from the rest. The relationships
  reached are shown, and the messages they were taken from join the ranking
  of excerpts. `entity_neighbours=N` names the entities most connected to
  the question's own and what connects them, and `entity_communities=N`
  shows the communities those entities belong to as threads, for any
  question. `detect_communities(links=...)` chooses what links two entities:
  sharing exchanges, a relationship between them, or both (the default), and
  a community's summary is now written knowing how its entities are related.
- **Threads in context assembly**, off by default.
  `get_context(strategy="hybrid", communities=N)` searches the community
  summaries by embedding and shows the nearest N as "Threads of the
  conversation", at most one per line of descent, to a question that asks
  for a summary (`thread_scope="broad"` adds questions about the order in
  which things came up, `"all"` every question). The messages the bullets
  point at join the ranking of excerpts.
- **More searches for context assembly**, all off by default:
  - `keyword=True` searches messages, statements and community summaries by
    keyword as well, through new full-text indexes, and fuses the result
    with the vector rankings.
  - `summary_search=N` searches the outline's summaries by embedding (they
    are now embedded when written) and ranks the exchanges of the nearest N
    stretches. `distillation.embed_summaries()` embeds summaries written
    before.
  - `preference_search=N` lets the source messages of the nearest
    preferences and instructions join the ranking.
  - `feedback_entities=N` takes the entities the best exchanges mention
    most and ranks the other messages that mention them, weighted by how
    near each entity is to the question; an entity that matches the
    question closely also brings in the entities of its community.
- Schema: a uniqueness constraint for `:Community`; vector indexes
  `summary_embedding_idx` and `community_embedding_idx`; full-text indexes
  `message_content_fulltext_idx`, `fact_text_fulltext_idx` and
  `community_summary_fulltext_idx`. `SchemaManager.drop_all()` now also
  drops objects named `summary_*`, `decision_*` and `community_*`.
- **OpenAI reasoning models** (the gpt-5 family, o-series) are accepted by
  `OpenAIProvider`: no sampling temperature is sent, an output limit becomes
  `max_completion_tokens` with room for reasoning, and a request is allowed
  ten minutes.
- **`neo4j_agent_memory.llm.usage`**: a process-wide count of requests and
  tokens by model, fed by the OpenAI chat and embedding adapters
  (`snapshot()`, `since()`).
- Schema: a uniqueness constraint and a vector index
  (`decision_embedding_idx`) for `:Decision`.

### Fixed

- **Facts and preferences can be linked to entities at write time (#77).**
  `add_fact()` links its subject/object through the normal entity-resolution path;
  `add_preference()` accepts optional `subject` / `object_value` references.
  Exact-name lookup now covers entities without embeddings, and `get_context()`
  and MCP entity lookup include statements linked with `ABOUT`.
- **Orphaned stdio MCP servers now shut down on POSIX when their direct parent
  exits and the process is reparented to PID 0/1.** The watchdog is enabled by
  default, with `--no-parent-death-check` and
  `--parent-death-poll-interval` controls. Starting under PID 0/1 is not treated
  as orphaning; Windows and HTTP transports are unchanged.
- **A bare hosted NAMS endpoint no longer falls back to the bridge protocol
  (#129).** `NamsConfig(endpoint="https://memory.neo4jlabs.com")` — the base
  URL as printed in the docs, without the `/v1` suffix — was auto-detected as
  the TCK bridge protocol, so the SDK spoke the wrong wire format to the
  REST-only hosted service and failed silently. The endpoint is now normalized
  to `https://memory.neo4jlabs.com/v1` when it targets the hosted host and
  carries no `/v<N>` segment, via both `NamsConfig` and the `MEMORY_ENDPOINT`
  env alias. Version-less on-prem and `localhost` endpoints are untouched and
  keep their bridge behavior.
- `MemoryIntegration.add_entity()` now handles the NAMS backend's single-`Entity`
  return shape while preserving Bolt deduplication metadata.
- Migrated `MemoryEntry` to Pydantic's `ConfigDict`, removing the import-time
  `PydanticDeprecatedSince20` warning while preserving `from_attributes=True`;
  a fresh-interpreter regression test now keeps the import warning-free.
- `search_messages()` honours `session_id`, which it accepted and ignored, and
  `ShortTermMemory.get_context()` searches within the session it is given.

- `short_term.get_conversation(limit=N)` on the bolt backend now returns the
  **most recent** N messages, oldest first. It returned the first N messages
  of the conversation, so every bounded read of a long history saw its
  beginning and never its end. This also corrects the "Recent Conversation"
  block of `get_context()`, the session history loaded by the LangChain,
  LlamaIndex, OpenAI Agents, Microsoft Agent, AgentCore and Strands
  integrations, and the MCP `memory_get_conversation` tool, all of which pass
  a limit. The NAMS backend already bounded a conversation this way.
  Conversations shorter than the limit are unaffected.

## [0.8.0] - 2026-10-22

### Changed

- **Breaking:** Remove the ignored `user_identifier` / `user_id` keywords from
  NAMS feedback tools in MCP, Pydantic AI, and Strands. Callers must omit them;
  backend isolation is unchanged.
- Enforce positive limits for MCP history/reflections and Pydantic AI history.
- **Breaking:** Python 3.10 support is removed; `requires-python` is now
  `>=3.11`, the floor the CI matrix and the toolchain already enforce.

### Fixed

- The OpenAI embedder's missing-dependency error now names the exact extras
  and configuration for OpenAI and local (`sentence-transformers`) embeddings
  instead of a single install hint.

### Dependencies

- Security upgrades across the lockfile (part of the 528-alert Dependabot
  resolution): transitive pins refreshed. No direct dependency floor in
  `pyproject.toml` changed.

## [0.7.0] - 2026-10-07

Release 0.7 replaces the local extraction stack. `gliner` v1 and the separate
GLiREL relation model are gone; GLiNER2.5 decodes entities and typed relations
in one pass against an ontology, and the ontology is now a first-class object on
both backends.

**Naming**, applied throughout the docs and code: **GLiNER** = the removed v1
package and its community checkpoints; **GLiNER2.5** = the
`fastino/gliner2.5-{small,base,multi}-v1` checkpoints on the `gliner2` package.
"GLiNER2" is never used for the old setup — it collides with the new package
name.

### Added

- **`GLiNER2Extractor`** (`extraction/gliner2_extractor.py`) — joint entity and
  relation extraction with a GLiNER2.5 checkpoint through its JointIE engine.
  Endpoint types declared by the ontology are enforced *during* beam search
  rather than filtered afterwards, so relations come back carrying mention ids
  (`source_id`/`target_id`) and every endpoint is guaranteed to be an entity in
  the same result. Constructors: `GLiNER2Extractor(...)`,
  `.for_schema(name)`, `.for_poleo()`, `.for_ontology(doc)`. Identity surface:
  `name == "gliner2"`, `version` (the installed `gliner2` version), `model_id`,
  `ontology`. Input longer than `max_words` (384) is windowed through
  `extract_long`; `extract_batch()` decodes a slice per forward pass and returns
  `list[ExtractionResult]` in input order. Opt-in `extract_attributes=True` runs
  a second pass that recovers the ontology's enum properties as span attributes,
  joined back onto the entity spans by `(label, start)` within
  `attribute_tolerance` characters. Two quiet failure modes are surfaced as
  `RuntimeWarning`: `feasible=False` (the decoder could not satisfy the
  ontology's hard constraints — *not* "no facts in this text") and long input
  (relation recall collapses past roughly 400 words). `is_gliner2_available()`
  and `DEFAULT_GLINER2_5_MODEL` are exported alongside it.
- **`neo4j_agent_memory.ontology`** — a backend-neutral ontology package.
  `OntologyDocument` + `EntityTypeDef` / `RelationshipDef` / `PropertyDef` /
  `DomainInfo` (promoted out of `nams/ontology.py`, which keeps re-exports),
  extended with descriptions used as annotation guidelines, gazetteer aliases,
  per-label and per-relation thresholds, and the decoding constraints
  `unique_source` / `unique_target` / `acyclic` / `allow_self` / `inverse`.
  `builtin.py` ships `POLEO_ONTOLOGY` (5 labels, 16 relationship types) and the
  eight domain templates (`get_template`, `list_templates`); `compile.py`
  produces the JointIE schema, the attribute schema, the label map and the LLM
  prompt fragment; `convert.py` converts `EntitySchemaConfig`, `DomainSchema`
  and arrows.app JSON in both directions and provides `load_ontology(path)`;
  `diff.py` provides `diff_documents`. Parsing stays lenient (`extra="ignore"`,
  every extension field defaulted, so any payload that parsed before still
  parses) and `validate_structure()` is the single validator — it returns every
  structural problem at once (duplicate labels, a `pole_type` outside POLE+O, an
  undeclared relationship endpoint, a duplicate triple, an `allow_self` on
  differing endpoints, a non-mirroring `inverse`) and raises `ValueError`
  through `BoltOntology.create` / `update` and `compile_joint_schema`. Lookups:
  `labels()`, `label_map()`, `label_for(pole_type, subtype)` (with base-type
  fallback), `declares()`, `relationship_types()`, `patterns()`, `permits()`,
  and `content_key()` for content-addressed schema caching. `no_self_loops`
  (default `True`) is applied per relation rather than as a global flag, so an
  explicit `allow_self` still wins, and `symmetric=True` is never passed to a
  compiled relation (it rejects every candidate edge in `gliner2` 2.0.0 — use
  `inverse=`).
- **`client.ontology` on bolt** (`ontology/store.py`, `BoltOntology`) — the same
  method surface as the hosted `NamsOntology`, persisted as
  `(:Ontology)-[:HAS_VERSION]->(:OntologyVersion)` with a single active version
  per database. `SchemaConfig` gains `ontology_path`, `use_active_ontology`,
  `ontology_template` and `validation_mode`, and `MemoryClient(ontology=...)`
  takes a document, path or `None`; the effective ontology is resolved once per
  connection and handed to the extractor factory, the resolver and both memory
  layers, and read back through the new `MemoryClient.ontology_document` /
  `MemoryClient.validation_mode` properties. Precedence: the `ontology=` keyword,
  `ontology_path`, `custom_schema_path`, the active stored version (when
  `use_active_ontology`), `SchemaModel.CUSTOM` + `entity_types`, then
  `ontology_template` — resolved at connect time, so activating a version
  affects the next connection rather than the client that activated it. Where
  the backends differ, `BoltOntology` raises `NotSupportedError` naming NAMS:
  `import_` converts `json` / `yaml` / `native` / `arrows` / `auto` locally and
  refuses `url=` and the extraction-backed formats (`rdf`, `graphql`, `cypher`,
  `linkml`, ...); `migrate` runs **synchronously**, one transaction per label
  pair, returning an already-terminal `MigrationJob` persisted as
  `(:OntologyMigration)` (`batch_size` is accepted and ignored); `get_active()`
  raises when nothing is bound and never silently falls back to POLE+O; and the
  eight built-in domain templates are read-only rows with `template:<name>`
  ids, turned into editable ontologies by `clone()`. Constraints on
  `Ontology.id` / `OntologyVersion.id` and an index on `Ontology.name` are
  created by `graph/schema.py`.
- **Bolt entity nodes carry their ontology label.** Message ingestion,
  `LongTermMemory.add_entity` and explicit mentions add the label the client's
  ontology declares for the entity's exact `(pole_type, subtype)` pair — a
  `Ticket = OBJECT:TICKET` entity is written as `:Entity:Object:Ticket` — in
  PascalCase that keeps the label's own capitals (`SupportCase` stays
  `SupportCase`; the templates' `tv_show` becomes `TvShow`). A base declaration
  applies only to an entity with no subtype, a pair two labels declare adds
  nothing, and a label equal to the type or built-in subtype label is not
  repeated, so the default POLE+O ontology writes exactly the labels it always
  did. `OntologyDocument.node_label()` is the exact-match lookup;
  `label_for()` keeps its fallbacks for validation. Labels are added on match
  as well as on create, including when ingest-time resolution or an
  `add_entity` dedup merge reuses an existing node, so re-mentioning a node
  written under an earlier revision labels it for the active one. Explicit
  mentions with a `type` now also get their type label, like every other
  entity write.
  `BoltOntology.migrate` matches and writes labels in the same form; it used
  `sanitize_label`, which re-cased a rename to `SupportCase` into
  `:Supportcase`.
- **Extraction drops mentions that only name their own type.** Span
  extractors type the class noun along with the instances: in "which tickets
  does Grace have?" GLiNER2.5 returns `tickets` as a Ticket, and no type
  description talks it out of that. `ExtractionResult.filter_invalid_entities()`
  now also drops a mention whose whole name, ignoring case, a leading article
  or possessive ("my ticket") and regular plurals, is its POLE+O type, its
  subtype, the label the extractor produced it under, or (with the new optional
  `ontology` argument) the label the ontology declares for its pair — so
  `support cases` goes too under a `SupportCase` label. Relations to a dropped
  mention go with it. Message ingestion passes the client's ontology. The check
  is `extraction.base.is_type_name_mention()`.
- **No more "does not exist" warnings from the library's own queries.** On a
  fresh or lightly used database Neo4j logged a `label / relationship type /
  property key does not exist` warning for correct library queries that
  reference schema nothing has written yet — `e.aliases` in entity resolution
  (once per ingested message), `:SchemaMigration`, `HAS_VERSION`. The bolt
  client's `execute_read` / `execute_write` now ask the server not to report
  the UNRECOGNIZED notification classification (`report_unrecognized=False`
  by default); the read-only `client.query.cypher` accessor and
  `Neo4jClient.session()` keep reporting it, so a typo in Cypher you write
  still warns.
- **`BoltOntology.diff` reports a validation-mode change.** `mode_change` is
  `{"from": "permissive", "to": "strict"}` when the two revisions' modes
  differ, the shape NAMS returns; it was always `None` on bolt, because the
  mode lives on the version row that `diff_documents()` never sees.
- **Ontology enforcement on the write paths** — `schema_config.validation_mode`
  (`"permissive"` | `"strict"` | `None` to derive). Relations the ontology
  forbids are dropped in *both* modes, because writing an edge the schema
  forbids is never the intent. `strict` adds entity-level enforcement:
  `LongTermMemory.add_entity` / `add_relationship` raise `ValidationError` for an
  undeclared entity type, an undeclared relationship name, an endpoint whose
  stored type maps onto no declared label, or an endpoint pair the ontology does
  not permit; and message ingestion drops extracted entities whose
  `(type, subtype)` the ontology does not declare, together with any relation
  that referenced them.
- **Relation validation** — `ExtractionResult.validate_relations(ontology, mode=)`
  checks relationship names and endpoint labels against the ontology
  (`"warn"` / `"drop"` / `"raise"`). `ExtractionPipeline` runs it as a final
  stage with `mode="drop"` when an ontology is configured, because merging
  several stages can only ever add relations the ontology forbids.
- **Typed relation provenance** on `RELATED_TO`: `support`, `derived`,
  `extractor`, `source_message_ids` (capped at 25) and `evidence` (capped at 3).
- **`ExtractedEntity.id`** (per-result mention id) and
  **`ExtractedRelation.source_id` / `target_id` / `derived`**.
- **Extraction and resolution benchmarks** — `RelationMetrics`,
  `ExpectedRelation`, `MatchPolicy` (with `DEFAULT_MATCH_POLICY` /
  `STRICT_MATCH_POLICY`), `calculate_relation_metrics`, `bcubed` /
  `BCubedScore`, `ResolutionGold` / `ResolutionMention` / `load_resolution_gold`
  and `normalize_name`, living in the new shared
  `neo4j_agent_memory/core/metrics.py` and re-exported from `benchmarks`. Gold
  data lands in `benchmarks/data/` (`poleo_gold.json`,
  `poleo_resolution_gold.json`). `benchmarks/compare_extractors.py` is the
  comparison and threshold-sweep script: entity and relation P/R/F1, latency,
  throughput and ontology endpoint-type violations across checkpoints, with
  `--relation-thresholds` for the sweep, `--ontology` / `--gliner-schema` for
  the schema, `--policy strict|lenient`, `--output` for JSON, and
  `--legacy-model` for a before/after run through an in-script GLiNER v1 adapter
  (needs `gliner` installed separately; the library no longer depends on it).
- **Eval dimensions** — `EvalSuite` gains `extraction` (`ExtractionCase`, scored
  on relation F1) and `resolution` (`ResolutionCase`, scored with B-cubed F1),
  folded into `EvalReport.overall_score`. Both are skipped cleanly (and noted in
  `report.skipped`) when no extractor or resolver is configured.
- **CLI** — `neo4j-agent-memory ontology validate <file>` and
  `ontology compile <file>`; `extract` gains `--ontology`, `--gliner-schema` and
  `--model`.
- **`examples/ontology-extraction/`** — a keyless, bolt end-to-end demo of the
  whole path: author an ontology, `create`/`activate` it, ingest messages with
  alias variation across two sessions, read the typed edges back with their
  `support` counts, inspect the review band, then `update` and `diff`.
- **`examples/ontology-lifecycle-bolt/`** — the keyless bolt twin of
  `examples/ontology-lifecycle/` (NAMS), on the same Arrows diagram and
  transcript: import the diagram locally, repair the POLE+O types the
  conversion guesses, activate revision 1 (and see that a connected client keeps
  its old ontology until it reconnects), ingest with GLiNER2.5 so tickets land as
  `:Entity:Event:Ticket`, rename `Ticket` -> `SupportCase` in a strict revision
  2, diff, and migrate the extracted entities inline. It keeps everything it
  writes and leaves revision 2 active, so it runs only through
  `make example-ontology-lifecycle-bolt`, never `make examples`.
- **`examples/support-desk-agent/`** — a full-stack app (FastAPI + PydanticAI
  2.x, Next.js 16 + Chakra UI v3) seeded with 24 customer-support conversations
  from Microsoft's STATE-Bench (MIT; data and the benchmark's environment copied
  unchanged). The tasks' records are entities typed by a `customer-support`
  ontology, and every recorded tool call is a seeded reasoning trace with
  `TOUCHED` edges. The agent has the benchmark's eleven tools; they run the
  benchmark's environment against the graph and write confirmed returns,
  refunds, exchanges and cancellations back. It recalls similar past traces
  before acting. Memory, Graph, Ontology (revisions, diff, a one-click rename +
  migration) and Reasoning panels.
- **How-to "Rename an ontology type and migrate a Bolt graph"**
  (`how-to/migrate-a-bolt-ontology.adoc`), which runs the
  `ontology-lifecycle-bolt` program.

### Changed

- `extraction.gliner_model` now defaults to `fastino/gliner2.5-base-v1`. The
  `gliner_*` field names and `NAM_EXTRACTION__GLINER_*` environment variables
  keep their spelling — in those names "gliner" means GLiNER2.5.
- `ExtractionPipeline` built by `create_extraction_pipeline()` without an
  explicit ontology now validates relations against the built-in POLE+O
  ontology (previously no validation ran); pass `ontology=` to use your own.
- New `ExtractionConfig` fields: `gliner_relation_threshold` (`None`),
  `gliner_max_words` (384), `gliner_chunk_overlap` (64),
  `gliner_overlap_policy` (`None`), `gliner_extract_attributes` (`False`),
  `gliner_quantize` (`False`), `gliner_compile` (`False`).
- The `extraction` and `full` extras now carry `gliner2` instead of `gliner`,
  plus `sentencepiece` and `protobuf` — the GLiNER2.5 checkpoints use a
  DeBERTa-v3 SPM tokenizer and fail confusingly without them. `gliner2[local]`
  caps `transformers<5`, so a relock downgrades `transformers` to 4.x.
- **`RELATED_TO` merge key now includes the relationship name**
  (`MERGE (a)-[r:RELATED_TO {type: $relation_type}]->(b)`), so one pair of
  entities can carry several differently-typed edges where a second type
  previously overwrote the first. `r.type` is the canonical property that every
  reader uses; `r.relation_type` is kept as a mirror for one release.
- `ExtractedEntity.extractor` is `"gliner2"` (was `"gliner"`), and the
  `attributes` keys are `gliner2_label` / `gliner2_score` / `rescued` /
  `sentence_id`. Provenance filters on the old strings stop matching.
- `ExtractorBuilder` keeps its spelling. `with_gliner()` builds the GLiNER2.5
  stage and accepts `relation_threshold=` and `model_name=`; `with_schema()`
  stores the whole `EntitySchemaConfig` (converted to an ontology) instead of
  only its type names; new `with_ontology(doc)`.
- `create_extractor()` / `create_extraction_pipeline()` / `create_*_extractor()`
  take an `ontology=` keyword and thread it to every stage.
- `LLMEntityExtractor` takes `ontology=`; when set, the prompt's type guidance
  is generated from the ontology (annotation guidelines plus the legal
  `SOURCE -[REL]-> TARGET` catalogue) instead of the hardcoded POLE+O block.
- `BenchmarkConfig.extract_relations` defaults to `True`, and
  `BenchmarkRunner.run_test_case` no longer discards `result.relations`.
- `DomainSchema` moved to `extraction/domain_schemas.py` and gained
  `to_ontology(relationships=None)`; `DEFAULT_LABEL_MAPPING` and
  `map_label_to_poleo()` moved to `extraction/label_mapping.py`. All are still
  re-exported from `neo4j_agent_memory.extraction`.
- **BREAKING (behavioural): `client.ontology.get_active()` reports the bound
  revision.** It now reads `version_id`, `ontology_id`, `revision` and
  `validation_mode` from the `version` object in the `GET /ontologies/active`
  response, in one request. 0.6.0 ignored
  that object and composed the metadata from `list()` and `get()`, which describe
  the ontology's latest revision. When an older revision was active, those fields
  named the wrong one. A response without a `version` object now leaves the four
  fields `None` instead of inferring them. Malformed version metadata (a missing
  id, a non-positive `revision`, an unknown `validation_mode`, a `schema_json` that
  is not a JSON string holding a document) raises `ValueError`, and so does a
  version schema that differs from the active document. `ActiveOntology` gains
  `schema_hash`.
- **Clock-stamped message timestamps never sort before the tail.** A single or
  batch append whose clock reads earlier than the stored tail's timestamp (for
  example after a batch imported with future explicit timestamps) is stamped one
  microsecond after the tail, so timestamp order and `NEXT_MESSAGE` order agree.
  Explicit `timestamp` values passed to `add_messages_batch` are stored exactly
  as given and are not clamped, so a batch message with an explicit timestamp
  earlier than the tail, or an implicit one that follows a future explicit one,
  can still sort out of `NEXT_MESSAGE` order.
- **Explicit mentions take the ingestion path.** With
  `add_message(extraction_mode="explicit")`, a typed `EntityRef` gets
  strict-mode validation and ingest-time resolution, like an extracted mention.
  A name-only `EntityRef` links the one existing entity with that surface form
  and no longer creates a node without a type. When no entity, or more than
  one, carries the name, it is skipped with a warning.
- **spaCy under a subtyped ontology** maps a label only onto a pair it decides:
  spaCy's own subtype, the label as the subtype, or the bare POLE+O type. A
  label that matches none of these is not extracted (`drop_unmapped`). Before
  this, every label went to the first ontology label of its type: amounts
  became diseases under `medical`, and every person became an author under
  `scientific`.
- `ontology_node_label` re-cases an all-capitals label part (`INDIVIDUAL` ->
  `:Individual`), matching the type label the same name gets.
- `add_relationship` stores the ontology's spelling of a relationship type, so
  `employed_by` and `EMPLOYED_BY` are one edge.

### Removed

- `gliner` v1 and GLiREL support, and `extraction/gliner_extractor.py`.
  `GLiNEREntityExtractor`, `GLiNERConfig`, `GLiNERWithRelationsExtractor`,
  `GLiRELExtractor`, `GLiRELConfig`, `DEFAULT_RELATION_TYPES`,
  `is_gliner_available` and `is_glirel_available` now raise an `ImportError`
  from `extraction.__getattr__` naming their replacement.
- `ExtractorBuilder.with_gliner_relations()` — relations come from the same pass
  as the entities, so it has no job left to do.
- `factory._get_entity_labels_for_schema()` — labels come from the ontology.
- The `GET_LAST_MESSAGE` and `CREATE_MESSAGE_LINKS` constants are gone from
  `neo4j_agent_memory.graph.queries`. `CREATE_MESSAGES_BATCH` now reads the tail
  and links the batch itself.
- The `docs` dependency group no longer installs MkDocs. The documentation is an
  Antora site built from `docs/package.json`.

### Deprecated

- The **`gliner` extra** is now an alias of `gliner2`, kept for one release so
  existing install commands keep working. It is removed in 0.8; switch to
  `pip install "neo4j-agent-memory[gliner2]"`.
- **`r.relation_type`** on `RELATED_TO` edges is a mirror of `r.type` for one
  release. Read `r.type`.

### Migration

- **Install:** `pip install "neo4j-agent-memory[gliner2]"`. `gliner` and
  `glirel` can be uninstalled — nothing imports them any more.
- **Model ids:** legacy checkpoints (`urchade/*`, `gliner-community/*`,
  `numind/*`) raise a `ValueError` from the `GLiNER2Extractor` constructor,
  before any download, naming the GLiNER2.5 replacements. Settings validation
  does *not* reject them, so a stale `NAM_EXTRACTION__GLINER_MODEL` surfaces at
  first extraction rather than at startup.
- **Code:** `GLiNEREntityExtractor.for_schema(x)` →
  `GLiNER2Extractor.for_schema(x)`; `schema=` → `ontology=` (which also accepts
  an `OntologyDocument`, an `EntitySchemaConfig`, or anything with
  `to_ontology()`); `GLiNERWithRelationsExtractor` / `GLiRELExtractor` → one
  `GLiNER2Extractor`.
- **Relations need a relationship-declaring ontology.** A bare `DomainSchema` is
  a label catalog with no endpoint typing, so an extractor built from one
  returns entities only. The `poleo`, `podcast` and `news` templates declare
  relationships; the other five do not until you attach some with
  `to_ontology(relationships=[...])`.
- **Stored data:** `graph/schema.py setup_all()` runs a **one-shot** backfill on
  connect — `MATCH ()-[r:RELATED_TO]->() WHERE r.type IS NULL AND
  r.relation_type IS NOT NULL SET r.type = r.relation_type, r.support =
  coalesce(r.support, 1)`. The query is idempotent but it is still a write
  transaction over every `RELATED_TO` edge, so completion is recorded on a
  `(:SchemaMigration {name: "relation_type_backfill", completed_at})` marker
  node and later connections skip the scan entirely. Set
  `schema_config.backfill_relation_types=False`
  (`NAM_SCHEMA_CONFIG__BACKFILL_RELATION_TYPES=false`) to skip it altogether
  and run the equivalent in batches (`apoc.periodic.iterate`) on a very large
  graph. Delete the marker node to make a later `connect()` re-run it, e.g.
  after bulk-loading pre-0.7 data. Expect the `RELATED_TO` edge count to grow
  on re-ingestion, because the merge key now includes the type. A second
  one-shot backfill, recorded as `entity_keys_backfill`, writes the resolver's
  `name_key` / `surface_keys` lookup keys onto every existing `:Entity` under
  the same switch and marker scheme; until it has run, pre-0.7 entities are
  invisible to the exact and prefix resolution buckets.
- **Ingest-time resolution is on.** If you already deduplicate downstream, or
  you are bulk-loading a source you trust, opt out with
  `MemorySettings(resolution=ResolutionConfig(resolve_on_ingest=False))`. Leave
  it on and expect fewer entity nodes than mentions, growing `aliases` lists,
  and a review queue: work it with `find_potential_duplicates()` /
  `review_duplicate()`. Thresholds moved to `ResolutionConfig`
  (`auto_merge_threshold` / `review_threshold`) — a `DeduplicationConfig` you
  pass to `LongTermMemory` yourself is now best derived with
  `DeduplicationConfig.from_resolution_config(settings.resolution)`. There has
  never been a `deduplication` settings section; `NAM_DEDUPLICATION__*` is
  ignored.
- **Quality expectations:** entity F1 is roughly flat against the previous
  stack (0.80 for `base-v1` on `benchmarks/data/poleo_gold.json`, CPU; 0.75 for
  `small-v1`); relation F1 is 0.37 lenient / 0.27 strict at ~1.6 docs/s, with
  zero endpoint-type violations. What 2.5 buys is typed joint decoding, long
  context and the boundary architecture — not an accuracy jump. Per-relation
  thresholds are unswept for POLE+O; `benchmarks/compare_extractors.py` is the
  sweep tool.
- **Docs:** see the new
  [Migrate to GLiNER2.5](https://neo4j.com/labs/agent-memory/how-to/migrate-to-gliner2.html),
  [Drive Extraction From an Ontology](https://neo4j.com/labs/agent-memory/how-to/ontology-driven-extraction.html)
  and [Tune Entity Resolution](https://neo4j.com/labs/agent-memory/how-to/tune-entity-resolution.html)
  guides.

### Added (resolution)

- **`OntologyResolver`** (`resolution/ontology.py`) — ontology-aware,
  type-constrained entity resolution in five separable stages: **normalize**
  (`normalize_name()`, module-level and model-free, shared with
  `core/metrics.py` so benchmarks compare names exactly the way the resolver
  does — NFC, casefold, punctuation and determiners stripped, legal suffixes off
  organizations, titles and generational suffixes off people, plus head/tail
  token, initials, an acronym flag and Shannon entropy); **block** in Cypher and
  never across a POLE+O type (one exact-key query per episode and type, with the
  token-prefix and vector-index buckets fetched only when no exact match turned
  up, oversized prefix buckets discarded); **score** (exact normalized match
  1.0, declared ontology alias 1.0, acronym expansion 0.97 — organizations
  only, and at least three letters, since "IT" is not Isabel Turner —
  whole-token-prefix 0.92 for *any* type when independent context corroborates
  it and 0.88 — the review band — when it does not (name embeddings do not
  corroborate a prefix: a name and its extension embed alike whether or not
  they are one entity), else `0.45·fuzzy +
  0.40·embedding + 0.15·context` renormalized over the available components,
  minus 0.25 when the *lower*-entropy side of the pair is below 2.5 bits, and
  capped at `review_threshold` when fuzzy similarity is the only component and
  the two names are a substring pair); **band**; and **cluster**. It composes the
  existing fuzzy and semantic resolvers rather than replacing them, and
  `ExactMatchResolver` / `FuzzyMatchResolver` / `SemanticMatchResolver` remain
  selectable. `resolve_episode()` resolves a whole message in two passes —
  without the second pass, a message that mentions "Acme" and "Acme Corp" for
  the first time creates two nodes, since neither had a stored entity to anchor
  to. `resolve_one()` is the single-name entry point, and `EntityResolution`
  reports the decision (`action`, `score`, `match_type`, `matched_entity_id`).
- **Three bands, not two.** At or above `auto_merge_threshold` a mention merges
  onto the matched entity (no new node; the surface form is appended to its
  `aliases`). At or above `review_threshold` the node is created *plus* a
  pending `SAME_AS` edge to the match, so `find_potential_duplicates()` /
  `review_duplicate()` surface the pair without blocking ingestion. Below that
  it is created as before. The decision is recorded in the created node's
  `metadata` as `resolution.action` / `.score` / `.match_type`, alongside the
  character offsets and the context window — which is what lets a *later*
  mention be compared on context rather than on name alone.
- **Per-type thresholds** — `EntityTypeDef.resolution_threshold` and
  `review_threshold` override the global bands for mentions that map onto that
  label, and `EntityTypeDef.aliases` is the resolver's gazetteer (a blocking key
  *and* a 1.0 match rule that works with embeddings switched off). The gazetteer
  is indexed **per canonical**: a surface form two canonicals share
  (`{"Apple Inc": ["Apple"], "Apple Records": ["Apple"]}`) identifies neither
  and falls through to the blend, rather than making the two canonicals aliases
  of each other.
- **Same-episode contexts do not corroborate.** Two mentions extracted from one
  message share a context window, so their contexts agree at 1.0 whatever the
  sentence says. The context component is dropped for such a comparison —
  otherwise "Apple Bank has no relationship with Apple, the phone maker" merged
  Apple into Apple Bank. Independent contexts still corroborate as before.
- **`ResolutionConfig`**: `resolve_on_ingest` (`True`),
  `auto_merge_threshold` (`0.90`), `review_threshold` (`0.85`),
  `candidate_limit` (`12`), `use_alias_gazetteer` (`True`),
  `use_embedding_blocking` (`True`), `context_window_chars` (`90`) and
  `scope` (`"global"` | `"user"`). `review_threshold > auto_merge_threshold` is
  rejected at settings construction rather than silently reordered.
  `scope="user"` blocks through
  `(:Conversation {user_identifier})-[:HAS_MESSAGE]->(:Message)-[:MENTIONS]->(:Entity)`;
  it narrows candidate generation, not storage — `:Entity` nodes stay global and
  the create path merges on `(name, type)`, so two tenants using the *identical*
  surface form still share a node.
- **Blocking queries** — `FIND_ENTITIES_BY_NORMALIZED_KEYS`,
  `FIND_ENTITIES_BY_TOKEN_PREFIX`, `FIND_SIMILAR_ENTITIES_BY_EMBEDDING` and a
  `_FOR_USER` variant of each, plus `ADD_ENTITY_ALIAS` (a single write, so two
  concurrent ingesters cannot drop each other's alias). All three buckets honour
  `scope="user"`; the vector index is global, so without its `_FOR_USER` variant
  one tenant's "Alice Chen" could merge onto another's node. Blocking keys
  include the mention's raw surface form with and without trailing punctuation,
  so a mention of "Acme Corp." reaches the exact bucket for a stored
  "Acme Corp".
- **`DeduplicationConfig.from_resolution_config(config)`** — projects the
  resolution bands onto the older deduplication shape, so code that constructs
  `LongTermMemory` directly bands identically to the client. The
  `DeduplicationConfig` *defaults* now mirror `ResolutionConfig` too
  (`auto_merge_threshold` 0.90, `flag_threshold` 0.85, `fuzzy_threshold` 0.85,
  `max_candidates` 12, previously 0.95 / 0.85 / 0.9 / 10), so `add_entity`
  without an ontology resolver bands the way ingestion does.
- **No self-loop `RELATED_TO` edges.** When both endpoints of an extracted
  relation resolve to the same node — the normal outcome for
  "X is not affiliated with Y" once the two names merge — the relation is
  skipped with a debug log instead of writing an edge from an entity to itself.
  Guarded in Python on the by-id path and in Cypher on both.
- **`extract_entities_from_session()` reports node counts.** `entities_created`
  and `entities_merged` join the existing `entities_extracted`, which has always
  been (and remains) the *mention* count — with resolution on, several mentions
  routinely land on one node.

### Changed (resolution)

- **Behaviour change: message ingestion resolves entities by default.**
  `resolution.resolve_on_ingest=True`, so `add_message`,
  `add_messages_batch` and `extract_entities_from_session` now resolve the
  mentions they extract against the entities already in the graph. Expect fewer
  entity nodes than mentions, aliases accumulating on the survivors, and pending
  `SAME_AS` edges appearing without anyone calling `add_entity`. One line
  restores the pre-0.7 behaviour (one node per distinct surface form):

  ```python
  MemorySettings(resolution=ResolutionConfig(resolve_on_ingest=False))
  ```

  Only an `OntologyResolver` resolves on ingest — every other strategy, and
  `None`, leaves the path exactly as it was. Resolution never gates a write: a
  failed blocking query is logged and the mentions are stored unresolved.
  Measured overhead is about +1.7 ms for a two-mention message (~8% of that
  write path), because blocking is one round trip per message and type rather
  than per mention.
- `ShortTermMemory.__init__` takes `resolver=`, `resolution_config=`,
  `ontology=` and `validation_mode=`, and one private `_persist_entities()`
  helper replaced the three duplicated entity-writing loops
  (`add_message`, the batch path, `extract_entities_from_session`).
- One dedup mechanism: `LongTermMemory._check_for_duplicates` is an adapter over
  `OntologyResolver.resolve_one()` when that is the configured resolver — same
  normalization, same blocking, same thresholds as ingestion — still returning a
  `DeduplicationResult`. Any other resolver keeps the original
  embedding-similarity path unchanged.
- `MemoryClient._create_resolver()` returns `OntologyResolver` for
  `ResolverStrategy.COMPOSITE` on bolt (it needs the connected client, so it is
  constructed after `_connect_bolt` has one) and falls back to
  `CompositeResolver` when there is none.
- **Entity resolution blocking is index-backed.** Every entity write now
  maintains two lookup keys: `name_key` (the lower-cased name) and
  `surface_keys` (every surface form between `|` delimiters). The exact and
  prefix buckets match those keys through three new indexes,
  `entity_name_key_idx`, `entity_name_key_text_idx` and
  `entity_surface_keys_idx`, instead of scanning every entity of the type on
  each `add_message`. A one-time `entity_keys_backfill` fills the keys on
  existing graphs; `schema_config.backfill_relation_types=False` skips it, as
  it skips the relation-type backfill. Entities written by your own Cypher need
  the keys too (`queries.entity_keys_set_clause()`).
- `core.metrics.normalize_name` now reuses the resolver's type-agnostic key,
  which also folds punctuation, so scoring and resolution agree on when two
  names are the same.

### Fixed

- **Concurrent sentence-transformers embeds no longer crash on Apple Silicon.**
  `SentenceTransformerEmbedder` ran `encode` on the default executor with no
  serialization, and the provider string (`sentence-transformers/...`) picks the
  `mps` device on Apple Silicon. Two concurrent embeds there could compile a
  Metal kernel on two threads at once and segfault the process. `encode` now
  runs under one process-wide lock.
- **`MENTIONS` links for pre-existing entity nodes.** The entity `MERGE` keys on
  `(name, type)`, so `ON CREATE` does not run when the node already exists and
  the freshly generated uuid is discarded. The ingestion path now adopts the id
  the database returns; previously it kept the generated one, and every
  subsequent write keyed on it — the `MENTIONS` edge and the typed relations —
  silently did nothing whenever a message mentioned an entity that was already
  in the graph.
- **Entity merge no longer fails on un-backfilled relations.** `MERGE_ENTITIES`
  keyed its `RELATED_TO` transfer on `{type: r.type}`, which Neo4j rejects when
  `r.type` is null (an edge written before the v0.7 provenance rework, or one
  `BACKFILL_RELATION_TYPE` has not reached) — taking the whole merge down with
  it. The key is now `coalesce(r.type, r.relation_type, 'RELATED_TO')`, and the
  transfer carries the edge's provenance (`support`, `derived`, `extractor`,
  `source_message_ids`, `evidence`) instead of dropping it, folding `support`
  and the id lists together when the surviving entity already has an edge of
  that type.
- **`r.evidence` no longer stacks duplicates.** The append on the three relation
  `MERGE` queries lacked the `NOT x IN` guard that `source_message_ids` has, so
  re-observing a relation filled all three evidence slots with the same snippet.
- **`EvalMemory`'s `resolution` dimension actually measures resolution.** It
  called `resolve_batch()`, which for `OntologyResolver` resolves each mention
  against the live graph one at a time and never clusters the batch, making
  B-cubed independent of resolver quality. When the resolver exposes
  `resolve_episode` the whole case now goes through it in one call and the
  predicted clusters come from what each mention merged onto; other resolvers
  keep the `resolve_batch` path. `DimensionReport.details` records which was
  used under `clustered_by`.
- **`add_messages_batch` reads back in input order.** The batch query stamped
  every message without an explicit `timestamp` with the same `datetime()`, and
  `get_conversation` orders by timestamp, so batched messages came back in
  arbitrary order. They now get strictly increasing timestamps in input order,
  starting after the conversation's tail. Explicit timestamps are kept, and
  `get_conversation` breaks remaining ties by message id so readback is stable.
- **Concurrent appends no longer fork a conversation's message chain.**
  `add_message` takes a write lock on the conversation before it reads the tail,
  so concurrent appends serialize. `add_messages_batch` read the tail, created the
  messages and linked them in three transactions, so an `add_message` in between
  forked the chain. It now does all three in one transaction under the same lock.
  Finding the tail inside that transaction reads every message in the
  conversation, once per batch, which is what one `add_message` call costs.
- **Appending to an already-forked conversation no longer raises
  `ConstraintError`.** A chain forked by an earlier concurrent append has several
  tails; `add_message` created its message once per tail and hit the uniqueness
  constraint on `Message.id`, wedging every later append. It now links to the
  newest tail. Finding the tail reads every message in the conversation, as
  `add_message` already did.
- **`short_term.migrate_message_links()` leaves one linear chain.** It links each
  conversation's messages in timestamp order and deletes every `FIRST_MESSAGE` or
  `NEXT_MESSAGE` link that disagrees, so a chain forked by concurrent appends is
  repaired. Messages that share a timestamp, as every batch written by
  `add_messages_batch` in 0.6.0 does, keep the order of the single chain that
  already links them; tied messages that no chain start reaches, or that are
  not linked at all, fall back to message id order. On a batch where the 0.6.0
  migration overlaid its id-ordered links, the tied messages still end up in
  one chain, but their order can mix input and id order. Previously it only
  added links: it left a fork's stale branch in place, and on a batch with tied
  timestamps it could add the reverse link and a second `FIRST_MESSAGE`,
  leaving a cycle with no tail that the next append could not attach to.
  Running the new migration on such a conversation repairs it. Links that are
  already correct are left alone, so a rerun writes nothing. The migration's
  cost grows linearly with the number of messages, including databases where
  many messages share one timestamp.
- **Entities created by message auto-extraction are embedded.**
  `add_message(..., extract_entities=True)`, `add_messages_batch(...,
  extract_entities=True)` and `extract_entities_from_session()` stored extracted
  entities with no embedding, so `long_term.search_entities()`, a vector search,
  never returned them. When an embedder is configured, the entity names from each
  extraction are now embedded in one `embed_batch` call, as `add_entity` embeds a
  name, and ingest-time resolution reuses those vectors instead of embedding the
  names again. `add_message(generate_embedding=False)` and
  `add_messages_batch(generate_embeddings=False)` never call the embedder: their
  extracted entities are stored without an embedding (an entity that already has
  one keeps it), resolution runs without its embedding component, and a later
  `extract_entities_from_session(skip_existing=False)` embeds them. Extraction runs after the message is written, so with embeddings
  on, an embedder error raises after the message is stored, as an extractor error
  already did in 0.6.0. A caller that retries `add_message` on that error writes
  the message again under a new id; retry `extract_entities_from_session()`
  instead.
- **A Bolt client no longer needs `httpx`.** `MemoryClient.connect()` on Bolt
  imported `neo4j_agent_memory.nams` for its unsupported-accessor sentinel, and
  that package imports `httpx`, which only the `nams` extra installs. With no
  extra providing `httpx`, connecting failed with `ModuleNotFoundError: No module
  named 'httpx'`. The sentinel now lives in `core`, and Bolt never imports the
  `nams` package.
- **`long_term.find_potential_duplicates()` returns each flagged pair once, with
  its score.** It matched the `SAME_AS` edge in both directions, so every pair
  came back twice, and it read `confidence` off a relationship that the driver
  had already flattened, so the score was always `0.0`. Each pair now comes back
  once, as the flagged entity then its match, with the edge's `confidence`.
- **NAMS: `get_conversation` returns messages oldest first again.** The hosted
  service now lists a conversation's messages newest first, returning at most
  the newest 200 (50 by default). Over REST the client asks for 200 when no
  `limit` is given, clamps a larger `limit` to 200 with a warning, and reverses
  the page into insertion order, as the bolt backend returns it.
- **NAMS: `list_conversations` pages past 200.** The service caps a page at
  200 conversations and answers a larger `limit` with 400 `invalid_limit`. That
  broke the Strands `Neo4jMemoryStore` and `Neo4jSessionManager` on hosted
  NAMS, which list 1000 conversations to find theirs. The client now follows
  `next_cursor` until `limit` conversations are collected, and defaults `limit`
  to 100 as bolt does.
- The `mcp serve --port` help now names the endpoint `/mcp`, the path FastMCP
  serves. It said `/mcp/`, which FastMCP redirects.
- `extraction.gliner_schema` is now the client's resolved ontology when the
  client builds a `gliner` or `pipeline` extractor. Before, ingest-time
  validation dropped every relation the template's extractor decoded.
- The pipeline's confidence floor no longer drops GLiNER2.5 relations whose
  endpoint was kept as another stage's copy. The surviving copy inherits the
  mention id.
- `EntitySchemaConfig` types outside POLE+O (`PATIENT`) convert onto a POLE+O
  type instead of producing a document `validate_structure` rejects.
- `BoltOntology.migrate` swaps the POLE+O type and built-in subtype labels with
  the type, judged from each node's stored `type`/`subtype`. A node no longer
  keeps `:Person` after becoming an organization, and an undeclared source
  label no longer has to be refused.
- Vector blocking skips merged-away entities.
- Re-running a merge of the same pair no longer adds the source edges' support
  again.
- Relationship types declared for several endpoint pairs constrain JointIE to
  exactly those pairs, not their cross product.
- An intra-message merge links to the anchor of its own type, and a name-based
  relation endpoint shared by two types is chosen by the ontology.
- `add_entity` deduplicates through the ontology resolver without an
  embedding (no embedder, or `generate_embedding=False`).
- NAMS: a malformed active ontology, or a malformed version `schema_json`,
  raises `ValueError` instead of reading as "nothing bound" / `document=None`.
- `BoltOntology.create` / `update` reject a `validation_mode` other than
  `permissive` / `strict` (any casing), which was stored and then ignored.

## [0.6.0] - 2026-09-14

### Added

- **Strands MemoryStore** (`Neo4jMemoryStore`) — cross-session recall for Strands
  agents via `MemoryManager(stores=[...])`: long-term search, plus writes that feed
  server-side extraction. Entities only on NAMS. Needs `strands.memory`, added in
  `strands-agents` 1.44 — the `[strands]` extra floors at 1.52, so it is always there.
  `get_tools()` adds `{name}_get_entity_graph` (multi-hop bolt, 1-hop NAMS) and, bolt-only with a configured user_id, the user-scoped `{name}_get_user_preferences`.
  A store built from `settings=` owns its client and rebinds it when the event
  loop changes (Strands' synchronous `Agent(...)` runs every call on a fresh
  loop); a client passed as `client=` is never closed or reconnected, and a
  loop change raises a named error instead of an opaque driver `RuntimeError`.
  With a `user_id` set, preference recall is scoped to that user in both the
  store and `Neo4jSessionManager` injection (`search_preferences` applies no
  user filter, so an unscoped call could surface another tenant's
  preferences).
  Tool names are prefixed with the store's `name` so they coexist with
  `context_graph_tools`' identically-named tools rather than silently
  replacing them in the agent's registry, and `max_search_results` caps the
  *total* rows per `search()` — shared across entities, preferences and facts
  so no kind is crowded out.
- **Strands SessionManager** (`Neo4jSessionManager`) — automatic conversation
  persistence/restore for AWS Strands agents via `Agent(session_manager=...)`,
  backed by any `MemoryClient` (bolt or NAMS). Includes opt-in long-term
  memory injection (`Neo4jRetrievalConfig`), a write-behind buffer for
  guardrail redaction, optional tool-call mirroring into reasoning memory
  (`record_tool_calls=True`), and `Neo4jSessionManager.for_nams()` for the
  hosted service.
- **Ontology `import` / `diff` / `migrate` on `client.ontology`.** Closes the gap
  where these shipped server-side + REST but weren't reachable from the SDK.
  `import_(content=/url=, format=)` converts an external graph/ontology document
  (Arrows / Neo4j Data Importer / RDF / GraphQL / Cypher / LinkML / native) into a
  non-persisted draft; `diff(id, from_revision, to_revision)` returns a structural
  diff; `migrate(id, ...)` enqueues an async label-rename job and `get_migration(job_id)`
  polls it. New models: `OntologyImportResult`, `ImportWarning`, `OntologyDiff`,
  `MigrationJob`. Mirrored in the TypeScript SDK (`OntologyClient.import/diff/migrate/getMigration`).
- **`client.auth` — API-key management (NAMS).** New Python accessor mirroring the
  TypeScript `AuthClient`: `list_api_keys`, `create_api_key`, `reveal_api_key`,
  `rotate_api_key`, `revoke_api_key`, and `refresh_access_token`, with `ApiKey` /
  `AccessTokenPair` models. On bolt it is a `NotSupportedError` sentinel. Also adds
  `rotateApiKey` to the TypeScript `AuthClient` (was missing).
- **`short_term.get_extraction_status(...)`** — the authoritative per-conversation
  extraction rollup (`ExtractionStatus` with `is_complete` / `pending_count`),
  backed by `GET /v1/conversations/{id}/extraction-status`.
- **`long_term.expand_graph(node_id, loaded_ids=...)`** — 1-hop entity-neighborhood
  expansion (`POST /v1/graph/expand`) for graph visualization; mirrored in the
  TypeScript SDK as `longTerm.expandGraph(nodeId, loadedIds)`.
- **`Neo4jClient.session()`** — public accessor returning a new driver session for
  raw Cypher access (session-level control the `execute_read`/`execute_write`
  helpers don't offer, e.g. streaming GDS algorithm results). Thin wrapper over the
  existing private `_get_session()`.
- **The self-hosted (bolt) memory classes now implement the full memory
  Protocols.** `ShortTermMemory` gains the Gold-tier conversation-lifecycle
  methods `create_conversation()`, `list_conversations()`, and `bulk_add_messages()`
  (real, graph-backed — `bulk_add_messages` delegates to the existing
  `add_messages_batch`). The Platinum-tier NAMS features that have no self-hosted
  semantics — `ShortTermMemory.get_observations()` / `get_reflections()` and
  `LongTermMemory.set_entity_feedback()` / `get_entity_history()` — are now present
  and raise `NotSupportedError(backend="bolt", …)` with a workaround hint (previously
  they raised `AttributeError`). This lets `client.short_term` / `client.long_term`
  type-check without per-call-site `attr-defined` suppressions.

### Fixed

- **Enrichment results now reach `entity.metadata`.** `LongTermMemory._parse_entity`
  dropped every field background enrichment had written, so
  `entity.metadata["enriched_description"]` / `["wikipedia_url"]` /
  `["wikidata_id"]` / `["image_url"]` / `["enriched_at"]` were always missing even
  after a successful enrichment (CLAUDE.md implementation note 22 promised
  attributes no code path produced). The node properties and the
  `enrichment_data` JSON blob are now folded back into `Entity.metadata`, using the
  same names as `EnrichmentResult.to_entity_attributes()`. Relatedly,
  `BackgroundEnrichmentService._update_entity` now also writes `e.wikipedia_url`,
  `e.wikidata_id` and `e.image_url` as node properties — `MemoryClient.get_locations`
  already selected `e.wikipedia_url` and could only ever return `None` for it.
- **`ExactMatchResolver` no longer reports `match_type="exact"` when nothing
  matched.** Both non-matching paths (no candidates supplied, and no candidate
  equal to the name) now return `match_type="none"`, matching `CompositeResolver`.
  The field was previously unreadable for this resolver: callers had to re-compare
  names to tell a hit from a miss.
- **`LongTermProtocol.wait_for_extraction()` accepts the readiness arguments its
  implementations do.** The Protocol declared a no-argument method while the NAMS
  implementation takes `session_id` / `conversation_id` / `query` /
  `expected_names` / `min_results` / `predicate` / `timeout` / `interval`, so
  portable code calling it through `client.long_term` failed `mypy --strict`. All
  parameters are keyword-only and optional; bolt still returns `True` immediately.
- **Entity aliases are now readable by alias.** `add_entity` wrote `aliases`
  into the JSON `metadata` blob while `get_entity_by_name` looks for a top-level
  `aliases` property, so an entity was never findable by an alias passed to
  `add_entity`. `aliases` is now a top-level list property everywhere, matching
  what `MERGE_ENTITIES` already wrote; rows written earlier still read back via
  the `metadata` fallback.
- **`add_relationship` no longer acknowledges a write that matched nothing.**
  The query `MATCH`es both endpoints before `MERGE`ing the edge, so ids that
  address no node wrote zero rows and returned a relationship the graph did not
  contain. It now raises `NotFoundError` naming both ids, and on a re-add it
  returns the stored id instead of a newly minted one.
- **`add_entity` returns the id the graph stored.** The `MERGE` is keyed on
  `(name, type)`, so a repeat add hits `ON MATCH`, keeps the original `id` and
  discards the freshly minted one — the returned entity then addressed no node,
  and every later write keyed on it (`add_relationship`,
  `link_entity_to_message`) silently did nothing.
- **`merge_duplicate_entities` no longer orphans edges.** It migrated only
  `MENTIONS` and `SAME_AS`, so a merge dropped the entity's `RELATED_TO` edges
  (both directions) and both provenance edges (`EXTRACTED_FROM`,
  `EXTRACTED_BY`), plus the v0.2 `APPLIES_TO` and `TOUCHED` audit edges. All of
  them are now copied onto the surviving entity and tagged `migrated_from`; the
  merged-away entity keeps its own edges so the merge stays reversible.
- **`add_messages_batch` now accepts `user_identifier`**, enforcing `multi_tenant`
  and linking the conversation to its `:User`; previously the bulk path silently
  wrote unscoped, unlinked conversations — so a bulk write that used to succeed
  now raises `ValueError` when `multi_tenant=True` and `user_identifier` is omitted.

### Changed

- **`[mcp]` extra moves to `fastmcp>=4.0,<5`** (was `>=2.0.0,<3`), which brings MCP
  Python SDK 2 (`mcp>=2`, `mcp-types`). The self-hosted MCP server was migrated to
  the FastMCP 4 API; tools, resources, prompts and both profiles are unchanged on
  the wire.
  - **Streamable HTTP replaces HTTP+SSE for networked deployments.**
    `mcp serve --transport http` (or the explicit `streamable-http`) serves the
    single `POST`/`GET` endpoint at `/mcp/`. `--transport sse` is kept as a
    **deprecated alias** so existing launch configurations keep starting: it logs a
    warning and serves Streamable HTTP rather than the retired transport. Client
    URLs must change from `/sse` + `/messages` to `/mcp/`.
    `run_server(transport=...)` accepts all four names through the new
    `mcp.server.normalize_transport()`; `Neo4jMemoryMCPServer.run_sse()` is a
    deprecated shim for the new `run_http()`.
  - `deploy/cloudrun` now launches with `--transport http --host 0.0.0.0`, and its
    `service.yaml` probes the listening socket instead of a `/health` route that the
    server never served (an `httpGet` startup probe could not pass).
  - Lifespan access moved to FastMCP 4's `Context.lifespan_context` (it reads the
    owning server's lifespan result, which stays correct when this server is mounted
    under another one) instead of `ctx.request_context.lifespan_context`.
  - Tool annotations key on the MCP SDK 2 field names (`read_only_hint`,
    `destructive_hint`, `idempotent_hint`). FastMCP still bridges the legacy
    camelCase spelling through a shim that can be switched off, so the native names
    keep the hints working either way.
  - The FastMCP startup banner is suppressed on `stdio`, where the MCP host owns
    stderr and the banner is only noise in its logs.
  - `pydantic-ai` stays on the `-slim` distribution, but no longer for collision
    reasons: `fastmcp` 4 is itself a wrapper over `fastmcp-slim` 4.x, so the two
    extras now resolve to the same distribution and the suffix is purely about
    install weight. Installing `[mcp]` alongside `[pydantic-ai]` is supported.
  - NAMS is unaffected: `mcp` 2 pulls `httpx2`, a separately-named distribution, so
    the NAMS transport keeps resolving `httpx` 0.28.

- **`[strands]` extra floors at `strands-agents>=1.52,<2`** (was `>=1.44.0`,
  itself up from `>=0.1.0`). 1.52 is the oldest release carrying every surface the
  two adapters bind to: the `SessionManager` base class with its multi-agent *and*
  bidirectional hooks, and the `strands.memory` package (`MemoryStore`,
  `MemoryManager`, `AddMessagesContext`, `ExtractionConfig`) that `Neo4jMemoryStore`
  implements. Re-verified against 1.55.1, which the lock now resolves; both
  adapters are unchanged in behaviour. Documented limitation sharpened: attaching
  `Neo4jSessionManager` to a Strands Graph/Swarm or a `BidiAgent` raises
  `NotImplementedError` from the base class (naming the adapter), so those
  topologies want one of Strands' own repository-backed managers.
- **Bedrock model ids in `integrations.strands.config` refreshed to
  inference-profile ids, and made resolvable from the environment.**
  `BEDROCK_LLM_MODELS` carried `anthropic.claude-sonnet-4-20250514-v1:0`,
  `anthropic.claude-3-haiku-20240307-v1:0` and `anthropic.claude-3-opus-20240229-v1:0`
  — two retired generations and three bare foundation-model ids, which current
  Claude models on Bedrock cannot be invoked by. Values are now
  `<prefix>.anthropic.…` cross-region inference-profile ids (default prefix `us`),
  derived from the new `BEDROCK_CLAUDE_BASE_MODELS` map. New resolvers
  `bedrock_llm_model(alias)` / `bedrock_embedding_model(alias)` honour
  `BEDROCK_MODEL_ID`, `BEDROCK_INFERENCE_PROFILE_PREFIX` and
  `BEDROCK_EMBEDDING_MODEL_ID` so a deployment can pin an id without a release.
  Dict keys are unchanged. `BEDROCK_EMBEDDING_MODELS` is unchanged on purpose: it
  lists only the payload shapes `BedrockEmbedder` can build (Titan text, Cohere
  embed v3), so Nova multimodal embedding ids are deliberately absent.
- **LangChain integration moved to the 1.x line** (BREAKING for the extra). The
  `[langchain]` extra now installs `langchain-core>=1.0,<2` (was
  `langchain-core>=0.2.0`, a floor spanning the whole v0→v1 migration), and a new
  `[langchain-agents]` extra adds `langchain>=1.0,<2` for the agent middleware.
  What changed, and why:

  - **`Neo4jAgentMemory` now implements `langchain_core.chat_history.BaseChatMessageHistory`.**
    It previously imitated the pre-v1 `BaseMemory` protocol (`memory_variables` /
    `load_memory_variables` / `save_context`) while subclassing nothing —
    and `langchain_core.memory` does not exist in 1.x, so the shape it mimicked
    was not pluggable into anything. It is now a real chat history: `aget_messages()`,
    `aadd_messages()`, `aclear()` (plus the sync twins), so it drops straight into
    `RunnableWithMessageHistory` and into a classic `ConversationBufferMemory(chat_memory=…)`.
    The context-assembly surface is kept, with public async names:
    **`aload_memory_variables()` / `asave_context()`** replace
    `_load_memory_variables_async()` / `_save_context_async()`, which remain as
    aliases for one release. New `session_id`-scoped `extract_entities` /
    `generate_embeddings` constructor options. The class is no longer a
    `pydantic.BaseModel`; it takes the same keyword arguments.
  - **`Neo4jMemoryRetriever` implements the async hook LangChain actually calls.**
    Its coroutine was named `_get_relevant_documents_async`, which
    `BaseRetriever.__init_subclass__` never sees: LangChain synthesised an
    `_aget_relevant_documents` that ran the *sync* path in a worker thread, so
    `await retriever.ainvoke(...)` called `asyncio.run()` on a fresh loop against
    a Neo4j driver bound to the caller's loop. The hook is now
    `_aget_relevant_documents` and `ainvoke` runs on the caller's loop. New
    `session_id=` field, threaded into `short_term.search_messages` (required on
    NAMS, whose message search is conversation-scoped). `_get_relevant_documents_async`
    remains as an alias for one release.
  - **New `Neo4jMemoryMiddleware`** — a `langchain.agents.middleware.AgentMiddleware`
    for `create_agent`. `abefore_model` persists new user turns, `awrap_model_call`
    appends `client.get_context(...)` to the request's system message (leaving agent
    state untouched, the way `TodoListMiddleware` does), and `aafter_model` persists
    the reply, de-duplicated by message id so a tool loop does not re-store the same
    history. Only the async hooks are implemented; the sync hooks raise
    `NotImplementedError` naming `ainvoke` rather than silently skipping memory.
    Requires `[langchain-agents]`; omitted from the package's exports when the
    `langchain` distribution is absent.
  - **Both adapters are NAMS-tolerant.** `search_preferences` and
    `get_similar_traces` are bolt-only and raise `NotSupportedError` on the hosted
    backend; they now degrade to `[]` / `""` / a skipped retrieval layer instead of
    failing the call, and `long_term.get_context` returning `""` on NAMS falls back
    to `long_term.search_entities`. Previously `Neo4jAgentMemory` had to be
    constructed with `include_long_term=False, include_reasoning=False` on NAMS.
  - **The sync surfaces no longer deadlock.** `Neo4jAgentMemory` used to schedule a
    coroutine onto the caller's *running* loop and then block on the result, and the
    retriever ran `asyncio.run()` in a worker thread against a loop-bound driver.
    Both now raise a `RuntimeError` naming the coroutine to await when called from
    inside a running event loop.

  `how-to/integrations/langchain.adoc` is rewritten against 1.x (`create_agent` +
  middleware, `RunnableWithMessageHistory`, the retriever, async `@tool` functions,
  a reasoning-trace middleware) and carries a table mapping the retired
  `ConversationChain` / `AgentExecutor` / `ConversationBufferMemory` imports to their
  `langchain_classic` locations.

- **Microsoft Agent Framework integration moved to the 1.x GA line** (BREAKING
  for the extra). The `[microsoft-agent]` extra now installs
  `agent-framework-core>=1.13,<2` (was `agent-framework>=1.0.0b260212`, the
  public-preview pin). The GA line removed exactly the two base classes the
  adapter extended, so the old pin no longer imported at all:
  `Neo4jContextProvider` now subclasses `agent_framework.ContextProvider`
  (was `BaseContextProvider`) and `Neo4jChatMessageStore` subclasses
  `agent_framework.HistoryProvider` (was `BaseHistoryProvider`). The
  keyword-only `before_run(*, agent, session, context, state)` /
  `after_run(...)` hook signatures are unchanged, so no caller code changes —
  `chat_client.as_agent(context_providers=[provider])` works as before.
  `Neo4jChatMessageStore.get_messages()` / `save_messages()` now declare the
  GA keyword-only `state` parameter that `HistoryProvider` passes them.
  `MICROSOFT_AGENT_FRAMEWORK_VERSION` is `1.18.0` and
  `MICROSOFT_AGENT_FRAMEWORK_MIN_VERSION` is `1.13.0`.

  The extra deliberately requires `agent-framework-core` rather than the
  `agent-framework` meta-package: at GA the meta-package resolves to
  `agent-framework-core[all]`, pulling ~30 provider distributions (anthropic,
  bedrock, gemini, mistral, ollama, redis, devui's fastapi/uvicorn, powerfx, …)
  that this adapter never imports. Everything it does import is exported from
  the top-level `agent_framework` package that `-core` ships. Install your chat
  client alongside it (`agent-framework-openai`, `agent-framework-azure-ai`, or
  the `agent-framework` meta-package).

  New tests cover the contract that silently broke: the adapters are asserted to
  subclass the GA base classes, the hook signatures are compared against the
  framework's own, and three integration tests drive a real `Agent` run loop
  over a fake chat client (previously every test called `before_run` /
  `after_run` by hand, so nothing noticed the providers no longer loaded).
- **Google ADK integration moved to google-adk 2.x** (BREAKING for the extra).
  The `[google-adk]` extra now installs `google-adk>=2.0,<3` plus
  `google-genai>=1.0` (was `google-adk>=0.1.0`, which resolved to the 1.1.1
  preview era); the "Google ADK is in preview" warning on `Neo4jMemoryService`
  is gone, and the lock also moves OpenTelemetry to 1.42.1 / semconv 0.63b1
  because `google.adk.runners` imports semantic-convention attributes that
  0.60b1 does not ship. `Neo4jMemoryService` now implements the full 2.x
  `BaseMemoryService` contract and really subclasses it, so `Runner` and `App`
  accept it: `search_memory()` takes ADK's keyword call (`app_name=`,
  `user_id=`, `query=`; `query` stays positional for 0.5.0 callers) and returns
  a `SearchMemoryResponse` of ADK `MemoryEntry` objects whose `content` is a
  `google.genai.types.Content` — with `author`, ISO-8601 `timestamp`, `id` and
  `custom_metadata` (`memory_type`, `score`) populated, which is what
  `load_memory` / `preload_memory` render. The 2.x write paths
  `add_events_to_memory(...)` (incremental event deltas) and
  `add_memory(app_name=, user_id=, memories=[MemoryEntry(...)])` are
  implemented; the 0.5.0 convenience form `add_memory(content=...,
  memory_type=...)` is unchanged and still returns the library's own
  `MemoryEntry`.
- **Fixed: ADK agent turns were silently dropped on write.** ADK authors model
  events with the *agent name* (`memory_demo`, `supervisor`, …), which the
  adapter passed straight into `short_term.add_message(role=...)`, where it
  failed `MessageRole` validation — and the per-message `except Exception:
  logger.warning` hid it, so a real `Runner` session stored only its user
  turns. Authors are now mapped to `MessageRole` (unknown author → `assistant`,
  original kept as `adk_author` in the message metadata and re-attributed on
  search), and write failures are logged at error level with a failure count.
- **PydanticAI integration moved to PydanticAI 2.x** (BREAKING for the extra).
  The `[pydantic-ai]` extra now installs `pydantic-ai-slim[openai]>=2.0,<3`
  (was `pydantic-ai>=0.1.0`) — the same `pydantic_ai` import package as the
  meta-package, minus the ~20 provider SDKs the adapter never imports. (The
  original reason was a file collision between the meta-package's
  `pydantic-ai-slim[mcp]` → `fastmcp-slim>=3` and the `fastmcp<3` distribution
  behind `[mcp]`; that is moot now that `[mcp]` is on `fastmcp` 4, which itself
  wraps `fastmcp-slim` 4.x. The two extras can be installed together.)
  `record_agent_trace` now reads `AgentRunResult.output` (`.data` was removed
  in PydanticAI 1.0, so the recorded outcome was silently always
  `"Completed"`), records the model name from `result.response.model_name`,
  and completes the trace with a `TraceOutcome` whose `metrics` carry the run
  usage (`input_tokens` / `output_tokens` / `requests` / `tool_calls`) from the
  `result.usage` property. `create_memory_tools` still returns plain callables
  — valid `Agent(tools=...)` members on 2.x — and the docstrings now show the
  2.x idioms (`@agent.instructions` with `ctx.prompt`, model instances,
  `FunctionToolset` for `toolsets=`). `how-to/integrations/pydantic-ai.adoc`
  was swept for `result_type=` → `output_type=`, `result.data` →
  `result.output`, `system_prompt` → `instructions`, `OpenAIModel` →
  `OpenAIChatModel`, `GeminiModel` → `GoogleModel`, and states the supported
  range.
- **Vertex AI embeddings default to `gemini-embedding-001`** (BREAKING).
  `text-embedding-004` (shut down by Google on 2026-01-14) and the
  `textembedding-gecko*` family (shut down 2025-04-09) are now rejected with an
  `EmbeddingError` that names the replacement, instead of failing at request
  time. Supported ids: `gemini-embedding-001` (default), `text-embedding-005`,
  `text-multilingual-embedding-002` — see the new
  `neo4j_agent_memory.embeddings.vertex_models` tables.
  `VertexAIEmbedder` gains `output_dimensionality`, defaulting to **768** even
  though `gemini-embedding-001` emits 3072 natively: Neo4j vector index
  dimensionality is fixed at creation time and `MemoryClient` sizes its indexes
  from `embedder.dimensions`, so the default keeps existing databases working
  with no re-embedding. Pass `output_dimensionality=None` (3072) or `1536` on a
  fresh database for better retrieval quality. `EmbeddingConfig` gains a
  matching `output_dimensionality` field and, when `provider=VERTEX_AI` with no
  explicit `model`, defaults to `gemini-embedding-001`/768.
  `embed_batch` now respects a per-model request cap (`gemini-embedding-001`
  accepts one text per request; the other two accept 250), and the embedder
  falls back to the `google-genai` client when `vertexai.language_models` is
  absent (removed in `google-cloud-aiplatform` 2.x) — the legacy 1.x path is
  unchanged otherwise.
- **The remaining provider and framework extras now floor at the current major**
  (BREAKING for the extras; no API change in this library apart from the Anthropic
  note below). New ranges, each verified against the newest release it admits:
  `neo4j>=5.20,<7` (core dependency — floor unchanged, cap added; resolves 6.3),
  `[openai]` / `[openai-agents]` `openai>=2.0,<4` (was `>=1.0.0`),
  `[anthropic]` `anthropic>=1.0,<2` (was `>=0.20.0`),
  `[sentence-transformers]` `sentence-transformers>=3.0,<7` (was `>=2.2.0`),
  `[vertex-ai]` / `[google]` `google-cloud-aiplatform>=2.0,<3` plus an explicit
  `google-genai>=1.66` (was `>=1.38.0`), `[crewai]` `crewai>=1.0,<2` (was `>=0.50.0`),
  `[llamaindex]` `llama-index-core>=0.14,<1` (was `>=0.10.0`),
  `[instructor]` `instructor>=1.7,<2` and `[litellm]` `litellm>=1.50,<2` (caps
  normalized). Notes:
  - **Anthropic 1.x dropped `temperature` / `top_p` / `top_k` from
    `messages.create()`** — passing one is a `TypeError`, mirroring the API, which
    rejects sampling parameters on current Claude models. `AnthropicProvider` still
    accepts `temperature` (it is part of the provider protocol) but no longer sends
    it, and logs once when a non-default value is discarded; use Anthropic's
    `output_config.effort` instead. Prompt caching, forced-tool-use structured
    extraction, usage translation and error mapping are unchanged. anthropic 1.x is
    also built on `httpx2`, like `mcp` 2 — the NAMS transport keeps resolving `httpx`.
  - **openai 3.x likewise ships on `httpx2` and no longer installs `httpx`.** Both
    majors were exercised end-to-end against a mock transport (chat, strict-mode
    structured output, embeddings with `dimensions=`), and `httpx` 0.28 + `httpx2`
    2.12 coexist in one process. The lock still resolves openai 2.x because litellm
    and crewai both cap it at `<3`; the range is what lets an application without
    those extras run openai 3.
  - `[openai-agents]` deliberately keeps carrying only the `openai` SDK: the adapter
    never imports the `agents` package, and pulling `openai-agents` in would force
    `openai>=3` and make `[all]` unresolvable.
  - **sentence-transformers 6.0 renamed `get_sentence_embedding_dimension()` to
    `get_embedding_dimension()`.** `SentenceTransformerEmbedder` now probes for both,
    so nothing emits a deprecation warning on 6.x while the 3.x-5.x floor still
    works. `encode(texts, convert_to_numpy=True)` is unchanged.
  - Lock consequences worth knowing: sentence-transformers 6 pulls `transformers` 5.x
    and `huggingface-hub` 1.x (GLiNER and spaCy extraction re-verified on both), and
    the lock holds `crewai` at 1.6.1 — the 1.15.x dev line conflicts with
    `fastmcp>=4`. The CrewAI test guards still imported `from crewai.memory import
    Memory`, the path removed in 1.x, so every CrewAI test silently skipped; they now
    probe `crewai.memory.memory` like the adapter and actually run.
- **`Neo4jSessionManager` now guards against a paired `Neo4jMemoryStore` duplicating its work**: raises if both would extract the same turns (always, on NAMS), warns once if both would inject context.
- `ShortTermProtocol.bulk_add_messages` takes explicit keyword-only params
  (`generate_embeddings`, `extract_entities`, `extract_relations`, `user_identifier`)
  instead of `**kwargs`.
- **`MemoryClient` is now generic over its backend memory types**
  (`MemoryClient[ST, LT, RT]`, PEP 696 defaults). `client.short_term` /
  `.long_term` / `.reasoning` return the base `ShortTermProtocol` /
  `LongTermProtocol` / `ReasoningProtocol` (the backend-agnostic contract) by
  default. **Public-API typing change** (runtime unchanged): for bolt-only
  methods (geospatial, geocoding, dedup, provenance, tool-usage stats,
  `add_messages_batch`, `extract_entities_from_session`) obtain a bolt-typed
  client — `await connect(BoltSettings(...))` → `BoltMemoryClient`, or
  `connect(NamsSettings(...))` → `NamsMemoryClient`. `connect()` returns an
  already-connected client (call `await client.close()`; not a context
  manager); `async with MemoryClient(settings)` is unchanged. New exports:
  `connect`, `BoltMemoryClient`, `NamsMemoryClient`, `BoltSettings`,
  `NamsSettings`.
- **NAMS honors a subset of the agnostic surface.** `add_message(metadata=)`
  and `add_entity(subtype=/aliases=/metadata=)` are not persisted on NAMS;
  `extract_entities=` / `generate_embedding=` are no-ops there (done
  server-side). `supersede_preference` and `get_entity_relationships` are not
  on the base Protocol (backend contracts diverge); `add_fact`'s third
  parameter is `obj`, `get_similar_traces` takes `task`.
- **`ToolCallStatus` moved to `core.memory`** (re-exported from
  `memory.reasoning`; no import break); added `typing-extensions>=4.4` runtime
  dependency (PEP 696 defaults).
- **Type safety: the Python SDK is now `mypy --strict` + `ty` clean and enforced in
  CI.** Both checkers run as blocking CI steps (and via `make check` / `make
  pre-commit`) over `src/`, `benchmarks/`, and the `examples/*.py` demos, kept at zero
  errors/diagnostics. Adds the strictness flags `warn_unreachable`,
  `warn_redundant_casts`, `warn_unused_ignores`, and `extra_checks`; makes all nine
  framework integrations checker-clean (`integrations/base.run_sync` is now
  `ParamSpec`-generic); reduces `# type: ignore` to a fully coded-and-justified
  minimum; and removes statically-unreachable dead branches (no runtime effect).
  Contributor typing conventions are documented in `CONTRIBUTING.md`. Runtime bug
  fixes and public-API typing changes surfaced by this work are listed individually
  below.
- **Fixed: Microsoft Agent GDS integration never used the GDS library.**
  `GDSIntegration` called `self._client._client.session()`, but `Neo4jClient` has no
  `session()` method — so every algorithm query raised `AttributeError`, was swallowed
  by the surrounding `try/except`, and silently fell back to basic Cypher even when
  GDS was installed. The unit-test mock had drifted to expose a `.session` attribute
  the real object lacked, masking the bug. Fixed by adding `Neo4jClient.session()` and
  routing GDS through it.
- **Fixed: `context_graph_tools()` (AWS Strands) raised `ValidationError` at runtime.**
  It built `Neo4jConfig(user=..., password=<str>)`, but the field is `username` and
  `password` is a `SecretStr`, with `extra="forbid"` — so every client cache-miss
  raised. Now `username=...` + `password=SecretStr(...)`.
- **Fixed: `Neo4jCrewMemory` (CrewAI) never subclassed the real base class.** The
  import `from crewai.memory import Memory` raised `ImportError` (the class lives at
  `crewai.memory.memory.Memory`), so the class silently fell back to the
  `except ImportError` stub even when CrewAI was installed. Fixed the import.
- **`transport_mode` narrowed to `Literal["auto", "rest", "bridge"]`** on the Strands
  `nams_context_graph_tools()` public function (was `str`), matching
  `NamsConfig.transport_mode` and the documented values. **Public-API typing
  change** — downstream callers passing an unconstrained `str` variable will see a
  type-checker error; the runtime contract is unchanged.
- **`GDSIntegration.find_shortest_path()` return type corrected** from
  `list[dict[str, Any]] | None` to `dict[str, Any] | None` — the annotation was a lie
  (the method has always returned a `{"nodes": ..., "relationships": ...}` dict).
  **Public-API typing change.**
- **Fixed: `neo4j-agent-memory schemas show` crashed with `AttributeError`.** The
  command called `EntitySchemaConfig.to_dict()`, which does not exist on the
  Pydantic v2 model — so every `schemas show` invocation raised before producing
  JSON or YAML output. Now uses `model_dump()`.
- **`ReasoningMemory.add_step()` / `complete_trace()` accept `trace_id: UUID | str`.**
  Both are `str(trace_id)`-normalized internally for the Cypher match, so the strict
  `UUID`-only parameter was widened to `UUID | str` for parity with the sibling id
  parameters (`link_trace_to_message`, `record_tool_call`, `start_trace`'s
  `triggered_by_message_id`). This lets the MCP `memory_record_step` /
  `memory_complete_trace` tools forward the caller-supplied id directly instead of
  requiring UUID-formatted ids. Backward compatible (a `UUID` is still accepted).
- **Fixed: `MemoryIntegration.add_fact()` parses `valid_from` / `valid_until`.**
  These public parameters accept ISO date strings but were forwarded as `str`
  straight into `LongTermMemory.add_fact`, which expects `datetime | None` — a
  silent type mismatch. They are now parsed
  with `datetime.fromisoformat()` (a malformed string now raises `ValueError` at
  the call site instead of corrupting the stored value).
- **Fixed: `LongTermMemory.add()` now returns `Entity`** (per its `BaseMemory[Entity]`
  contract) instead of a `tuple[Entity, DeduplicationResult]`. The tuple return was a
  latent contract violation; no in-tree caller
  destructured it. Use `add_entity(...)` (unchanged) if you need the
  `(Entity, DeduplicationResult)` pair.
- **Memory timestamps are now timezone-aware (UTC).** All default timestamps in the
  library — the `memory/` layer (`Conversation.created_at`,
  `ConversationSummary.generated_at`, `ReasoningTrace.started_at`), the base
  `core.MemoryEntry.created_at` (inherited by `Entity`, `Preference`, `Fact`, and
  every other memory model), `EnrichmentResult.retrieved_at` /
  `EnrichmentTask.created_at`, and the `_to_python_datetime` fallbacks — switched from
  naive `datetime.utcnow()` to `datetime.now(timezone.utc)`. Reads already produced
  aware datetimes; the write side is now consistent.
- **BREAKING: `InstructorProvider.__init__` no longer accepts `async_client`.**
  The parameter (default `True`) was removed.
  `async_client=False` produced a synchronous `instructor.Instructor`, which
  crashed at call time because the provider always `await`s `self._client.create(...)`
  — the sync path never worked. The provider is now unconditionally async. Callers
  that explicitly passed `async_client=True` (the working default) must drop the
  argument; `async_client=False` was already non-functional.
- **`long_term.wait_for_extraction(...)` now uses the authoritative extraction-status
  endpoint** when a `session_id` / `conversation_id` is supplied (polls until no
  message is pending), instead of only the workspace-scoped entity-search heuristic.
  When entity-level assertions (`expected_names` / `predicate` / `query`) are also
  given, it waits for the conversation to finish *then* confirms via search. Fully
  backward-compatible: the search-only path is unchanged when no conversation id is
  passed.
- **`LongTermMemory.get_entity_provenance()` first parameter is now
  `entity_id: Entity | UUID | str`** (was `entity: Entity | UUID`, positional).
  The runtime already accepted an id string (it does `entity.id if isinstance(…,
  Entity) else …`); only the annotation was too narrow. **Public-API typing change** — the
  parameter was renamed `entity` → `entity_id` (all in-tree callers pass it
  positionally); code using the `entity=` keyword must switch to `entity_id=`.

### Fixed

- **NAMS `add_entity` no longer raises `ValidationError` when the server
  auto-merges the create onto an existing entity.** NAMS resolves-before-create:
  a sufficiently similar name responds `{id, resolution: "merged", merged_into,
  confidence}` with no `name`/`type`, which previously failed Pydantic `Entity`
  parsing. The client now follows up with `GET /entities/{id}` and returns the
  canonical merged-into entity. Fallback is limited to 404 or empty/incomplete
  canonical responses with a valid merge ID; authentication, rate-limit,
  transport, and malformed-data errors propagate. HTTP 404 now raises the
  exported `NotFoundError`, a `MemoryError` subclass. Merge details are preserved
  in `metadata.nams_resolution`, including a `fallback` flag and the separate
  `merge_confidence` score; fallback entity confidence uses the model default.
  Null confidence and collection fields use meaningful defaults, while invalid
  server IDs and explicit null/invalid creation timestamps fail validation.

## [0.5.0] - 2026-05-30

The NAMS-alignment release. Adds workspace addressing, a first-class
ontology surface (`client.ontology`), `conversation_id`/`type` parameter
aliases across the NAMS methods, and an explicit
`long_term.wait_for_extraction(...)` await for the asynchronous NAMS
extraction pipeline. Also makes the Google ADK `Neo4jMemoryService`
NAMS-compatible (#130). This is the first release cut from the polyglot
repository, published under namespaced `python-v*` tags.

### Added

- **Workspace addressing for NAMS.** `NamsConfig.workspace_id` (and the
  `MEMORY_WORKSPACE_ID` environment variable) is transmitted automatically
  as the `X-Workspace-Id` header on every request. This is required by
  deployments that scope by header (e.g. the development/staging service)
  rather than encoding the workspace in the API key (production, unchanged).
  An explicit `X-Workspace-Id` entry in `headers` still wins. The
  `validate_on_connect` probe sends the header so misconfiguration fails fast.
- **Ontology surface (`client.ontology`).** Drive the NAMS domain-ontology
  engine from the SDK: `list()`, `get()`, `get_active()`, `clone()`,
  `create()`, `update()`, `activate()`, `delete()` over the ~28 system
  templates, versioned revisions, and `permissive`/`strict` validation modes.
  Returns typed Pydantic models (`OntologySummary`, `OntologyVersion`,
  `OntologyDocument`, `EntityTypeDef`, …); `get_active()` surfaces the active
  version's `validation_mode`. On the bolt backend the accessor raises
  `NotSupportedError` (define a custom schema with `SchemaModel.CUSTOM`).
- **`conversation_id` alias** accepted across NAMS short-term methods
  (`add_message`, `get_conversation`, `search_messages`, `clear_session`,
  `create_conversation`, `bulk_add_messages`, …) as an alias for `session_id`.
  `session_id` wins when both are supplied; a clear error names both when
  neither is. `entity_type` gains `type`/`label` aliases on `add_entity`.
- **`long_term.wait_for_extraction(...)`** — await the asynchronous NAMS
  extraction pipeline explicitly (polls entity search for `expected_names` /
  a `predicate`; returns a boolean, no raise). A no-op returning `True` on
  bolt, where extraction is synchronous.

### Fixed

- **Google ADK `Neo4jMemoryService` is now NAMS-compatible (#130).**
  `search_memory()` is conversation-scoped on NAMS (it threads the active
  session id and skips message search gracefully when none is known, instead
  of crashing with the unscoped-search `ValueError`); tool events
  (`FunctionCall`/`FunctionResponse`) are filtered out of the entity pipeline
  rather than stringified into it, so they no longer produce empty knowledge
  graphs. Documentation parameter names are reconciled (`session_id` /
  `conversation_id`, `entity_type` / `type`). `MemoryClient` gains `backend`
  and `is_nams` properties.

### Repository

- The repository at `neo4j-labs/agent-memory` is now polyglot. A
  TypeScript SDK (`@neo4j-labs/agent-memory`, in `typescript/`) ships
  alongside the Python SDK with the same memory model and the same NAMS
  backend. _For the TypeScript SDK changelog see
  [`typescript/CHANGELOG.md`](typescript/CHANGELOG.md)._
- Python release tags are now namespaced as `python-v*` (e.g.
  `python-v0.4.1`) so they cannot collide with TypeScript tags
  (`typescript-v*`). The publish workflow has been renamed from
  `release.yml` to `publish-python.yml`.
- The CI workflow has been renamed from `ci.yml` to `ci-python.yml` and
  is now path-filtered. TypeScript-only PRs no longer trigger the
  Python test matrix.

## [0.4.0] - 2026-05-17

The "hosted backend" release. Headline feature is **NAMS (Neo4j Agent Memory Service) backend support** — write once against `MemoryClient`, choose between local bolt-to-Neo4j or the hosted REST service at config time. The change is purely additive — existing v0.3.x code keeps working unchanged on bolt.

### Added

- **NAMS backend** — `MemorySettings(backend="nams", nams=NamsConfig(api_key=...))` routes every `client.short_term`, `client.long_term`, `client.reasoning`, and `client.query` call to the hosted REST API at `https://memory.neo4jlabs.com/v1` (default endpoint, overridable). SPEC tier conformance targets Bronze, Silver, Gold, and Platinum.
- **`neo4j_agent_memory.nams` package** — new public surface:
  - `NamsConfig` — endpoint, api_key (`SecretStr`), timeout, retries, headers, `validate_on_connect`, `transport_mode`.
  - `AuthProvider` Protocol + `StaticApiKeyAuth` (`Authorization: Bearer {api_key}`).
  - `HttpTransport` — httpx-based async client with retry policy (429 honors `Retry-After`, 5xx + network errors retried with exponential backoff), structured error mapping, and OpenTelemetry-style span attributes.
  - Auto-protocol detection: `/v\d+`-shaped endpoints → REST; otherwise TCK bridge protocol (`POST /{snake_case_method}`).
  - `NamsBackend` — composition root that owns the transport + three memory implementations + Cypher accessor. Used by `MemoryClient.connect()` when `backend == "nams"`.
- **`neo4j_agent_memory.core.protocols`** — three new `@runtime_checkable` Protocols (`ShortTermProtocol`, `LongTermProtocol`, `ReasoningProtocol`) plus `CypherQueryProtocol`. Existing `ShortTermMemory`/`LongTermMemory`/`ReasoningMemory` bolt classes structurally satisfy them; new `NamsShortTermMemory`/`NamsLongTermMemory`/`NamsReasoningMemory` implement them over HTTP.
- **`client.query.cypher(query, params)`** — unified read-only Cypher accessor. Works on both backends. On bolt, forwards to `Neo4jClient.execute_read`; on NAMS, forwards to `POST /v1/query` (Platinum). Read-only enforcement uses a shared `is_read_only_query` validator.
- **Platinum-tier methods** on `client.long_term` and `client.short_term`:
  - `set_entity_feedback(entity_id, feedback, user_identifier=...)`
  - `get_entity_history(entity_id, limit=...)`
  - `get_entity_provenance(entity_id)` (Gold; available on bolt and NAMS)
  - `bulk_add_messages(session_id, messages)`
  - `get_observations(session_id, limit=...)`
  - `get_reflections(session_id, limit=...)`
  - `create_conversation(session_id, ...)`
  - `list_conversations(user_identifier=..., limit=...)`

  NAMS implements them via REST; bolt is missing the Platinum surface and raises `NotSupportedError` at call time.
- **New exceptions** in `neo4j_agent_memory.core.exceptions`:
  - `TransportError(ConnectionError)` — HTTP transport failures (5xx, network).
  - `AuthenticationError(MemoryError)` — 401/403.
  - `NotSupportedError(MemoryError)` — structured with `backend`, `method`, `workaround`.
  - `RateLimitError(MemoryError)` — 429, carries `retry_after`.
  - `ValidationError(MemoryError)` — 400, carries `details`.

  Existing `except ConnectionError` blocks still catch transport failures (since `TransportError` is a subclass).
- **NAMS-flavored framework helpers**:
  - `integrations.pydantic_ai.nams_memory_tools(memory)` — base tools + Platinum tools (`set_entity_feedback`, `get_entity_history`, `get_entity_provenance`, `cypher_query`) as Pydantic AI tools.
  - `integrations.strands.nams_context_graph_tools(endpoint=..., api_key=...)` — Strands `@tool` functions for NAMS Platinum operations. Auto-reads `MEMORY_API_KEY`/`MEMORY_ENDPOINT` from env.
- **MCP server**:
  - Four new Platinum tools (`memory_set_entity_feedback`, `memory_get_entity_history`, `memory_get_entity_provenance`, `memory_get_reflections`) registered automatically when the underlying `MemoryClient` uses `backend == "nams"`.
  - `register_tools(mcp, *, profile, register_platinum)` parameter.
- **CLI** — `neo4j-agent-memory mcp serve` accepts new flags:
  - `--backend {bolt,nams}` (env: `NAM_BACKEND`)
  - `--api-key` (env: `MEMORY_API_KEY`)
  - `--endpoint` (env: `MEMORY_ENDPOINT`)
- **Environment variables** — `MEMORY_API_KEY` and `MEMORY_ENDPOINT` are recognized by `MemorySettings`. When `MEMORY_API_KEY` is set and `backend` is unspecified, the backend defaults to NAMS (otherwise bolt — preserving the historical default).
- **Documentation**:
  - `explanation/backends.adoc` — bolt vs NAMS trade-offs and feature matrix.
  - `how-to/use-nams.adoc` — first-time NAMS setup.
  - `how-to/migrate-to-nams.adoc` — porting bolt code; full `NotSupportedError` table.
  - `tutorials/nams-quickstart.adoc` — 5-minute walkthrough.
- **Examples**:
  - `examples/nams-quickstart/` — minimal end-to-end NAMS usage.
  - `examples/nams-langchain/` — LangChain `ConversationChain` backed by NAMS.
  - `examples/nams-fastapi/` — FastAPI app with lifespan-managed NAMS client.
- **Tests** — `tests/unit/nams/` (12 test files, respx-based, 320+ tests). `tests/integration/nams/` scaffold for TCK conformance suite (Bronze/Silver/Gold/Platinum) once the TCK reference Docker image is available.

### Changed

- **`MemoryClient.connect()`** dispatches on `MemorySettings.backend`. When unset, NAMS if `MEMORY_API_KEY` is in the environment, otherwise bolt.
- **`client.graph`** raises `NotSupportedError` on NAMS — use `client.query.cypher()` for portable read-only queries. On bolt, returns a deprecation proxy that emits a one-time `DeprecationWarning` on `execute_read` calls; `execute_write` continues to work without deprecation.
- **`client.users`, `client.buffered`, `client.consolidation`** — on NAMS, accessors return a `_NamsUnsupported` sentinel that raises `NotSupportedError` with workaround hints on any method call.
- **`client.schema`** — on NAMS, returns a `_NamsUnsupported` sentinel (`adopt_existing_graph` and other schema operations are server-managed by NAMS).
- **`client.get_stats`, `client.get_graph`, `client.get_locations`** — raise `NotSupportedError` on NAMS (rely on bolt-specific Cypher; use `client.query.cypher()` with a custom query).
- **MCP `graph_query` tool, `_get_entity_neighbors` helper, `memory://graph/stats` resource** — migrated from `client.graph.execute_read` to `client.query.cypher`. Now portable across both backends.
- **Strands `context_graph_tools` internal Cypher**, **AgentCore `HybridMemoryProvider._enrich_with_relationships`**, and **`EvalMemory._eval_audit`** — same migration. All work on both backends.

### Deprecated

- **`client.graph.execute_read`** — use `client.query.cypher` for portable read-only queries. Emits one-time `DeprecationWarning` per process. Scheduled for removal in **v0.6.0**.

### Migration

Existing v0.3.x users:

* Stay on bolt → **no code changes required**.
* Switch to NAMS → set one env var:
  ```bash
  export MEMORY_API_KEY=nams_xxxxx
  ```
  `MemoryClient()` now talks to NAMS. Methods that don't apply (geocoding, enrichment, deduplication knobs) emit a single `UserWarning` at `connect()` time listing the inactive layers.
* For custom Cypher:
  ```python
  # v0.3 (deprecated, still works on bolt)
  results = await client.graph.execute_read("MATCH (n:Entity) RETURN n LIMIT 10")
  # v0.4 (works on both backends)
  results = await client.query.cypher("MATCH (n:Entity) RETURN n LIMIT 10")
  ```

See `docs/.../how-to/migrate-to-nams.adoc` for the full migration cookbook and `NotSupportedError` reference table.

### Backward compatibility

* Every public class/function from v0.3.x is importable unchanged.
* All existing examples and integration tests pass on bolt without modification.
* The SPEC-aligned method names (`add_message`, `add_entity`, `start_trace`, ...) were already present in v0.3 — they were the source for the SPEC.
* `BaseMemory[T]` ABC stays as the bolt base class; the new Protocols supplement it without replacing it.

## [0.3.0] - 2026-05-12

The "bring your own model" release. Headline feature is **pluggable LLM and embedding providers** — Anthropic, Bedrock, Vertex AI, local sentence-transformers, and 100+ others via LiteLLM now slot in alongside OpenAI through a single Protocol. Existing v0.2.x code keeps working with a one-time `DeprecationWarning`; the legacy `EmbeddingConfig`/`LLMConfig` types are removed in v0.5.0.

### Added

- **`neo4j_agent_memory.llm` package** — new public surface for the Provider Protocol. Three `@runtime_checkable` Protocols:
  - `LLMProvider` — chat completions (Bronze tier).
  - `StructuredExtractor` — validated Pydantic outputs (Silver tier).
  - `EmbeddingProvider` — text embeddings (Bronze tier).
  Plus types (`ChatMessage`, `Completion`, `Usage`), a provider-agnostic exception hierarchy (`ProviderError`, `ProviderRateLimitError`, `ProviderTimeoutError`, `ProviderAuthError`, `ProviderInvalidRequestError`, `ProviderServiceError`, `StructuredExtractionError`, `EmbeddingDimensionMismatchError`), a defaults lookup (`EMBEDDING_DIMENSIONS`, `lookup_embedding_dimensions`), the schema-aligned retry helper (`schema_aligned_extract`), and the factory (`from_provider`).
- **Native adapters** — `OpenAIProvider`, `OpenAIEmbeddingProvider`, `AnthropicProvider` (with optional Anthropic prompt-caching via `cache_system=True`), `BedrockProvider`, `BedrockEmbeddingProvider`, `SentenceTransformersProvider`, `VertexAIEmbeddingProvider`, `InstructorProvider`.
- **Universal adapter** — `LiteLLMProvider` and `LiteLLMEmbeddingProvider` cover 100+ providers (Cohere, Voyage, Groq, Together, Mistral, Ollama, OpenRouter, ...).
- **`from_provider("provider/model", ...)`** string-shorthand factory with native-first resolution: when both a native adapter and LiteLLM are installed, the native adapter wins. Override with `prefer_litellm=True`. Unknown-extra errors include an actionable install hint.
- **Vector index dimension validation** — `SchemaManager.validate_vector_index_dimensions(expected)` runs in `MemoryClient.connect()`. A mismatch between the configured embedder's `dimensions` and an existing Neo4j vector index raises `EmbeddingDimensionMismatchError` listing every offending index and pointing at the migration runbook (`how-to/migrate-embedding-model.adoc`).
- **`MCPserve --llm` / `--embedding`** CLI flags (plus `--llm-api-key`, `--llm-api-base`, `--embedding-dimensions`) and matching `NAM_LLM` / `NAM_EMBEDDING` / `NAM_LLM_API_KEY` env vars on `neo4j-agent-memory mcp serve`.
- **LLM-driven session reflections** — `MemoryObserver(llm_provider=...)` uses the configured provider to summarize older messages when the token threshold trips. Falls back to keyword extraction on missing provider or provider error.
- **LLM-driven conversation summaries** — `ShortTermMemory(default_llm_provider=...)` wires the configured provider into `get_conversation_summary()` so the method works without an explicit `summarizer=` callable. A module-level `_llm_summarizer(provider)` helper builds the equivalent callable for user code.
- **Framework pass-through helpers** — `llm_provider_from_langchain`, `_pydantic_ai`, `_llamaindex`, `_crewai`, `_openai_agents`, `_microsoft_agent`, `_google_adk`, and `_strands` translate a framework-native model object into an `LLMProvider`. Lets users avoid double-declaring their model.
- **New installation extras** — `[litellm]` (universal fallback) and `[instructor]` (structured-output power user). `[all]` now bundles `litellm`; `[full]` adds `instructor`.
- **New tests** — `tests/unit/llm/` (foundations + contract harness + canned providers), `tests/unit/test_legacy_compat.py` (deprecation + v0.2 backward compat), `tests/unit/test_passthrough.py`, `tests/unit/test_observer_llm.py`, `tests/unit/test_short_term_summarizer.py`, `tests/unit/test_index_validate.py`.

### Changed

- **`MemorySettings.embedding` and `MemorySettings.llm`** are now union types. They accept:
  - the legacy `EmbeddingConfig` / `LLMConfig` (emits one `DeprecationWarning` per construction when user-explicit; planned removal in v0.5.0),
  - a provider-string shorthand resolved via `from_provider` (`"openai/text-embedding-3-small"`, `"anthropic/claude-3-5-sonnet-latest"`),
  - a fully-constructed Provider instance (the new canonical shape).
  Dict input is still coerced to legacy configs for v0.2 compatibility.
- **`MemoryClient.connect()`** sizes vector indexes from the resolved embedder's `dimensions`, not from the legacy `EmbeddingConfig.dimensions` field — works correctly when a Provider instance is configured.
- **`LLMEntityExtractor`** accepts an injected `provider: LLMProvider | StructuredExtractor`. The legacy `model=` / `api_key=` constructor signature continues to work and now constructs the provider internally via `from_provider`. When the provider also implements `StructuredExtractor`, the extractor uses `complete_structured` with a `LLMExtractionPayload` Pydantic model for native-quality structured outputs.
- **Strands integration** routes `embedding_provider` strings through `from_provider` instead of mapping to the legacy enum.

### Deprecated

- **`EmbeddingConfig` and `LLMConfig`** as values for `MemorySettings.embedding` / `MemorySettings.llm`. Passing either at construction time emits a single `DeprecationWarning` pointing at the migration guide. **Removal planned for v0.5.0.** The classes themselves remain importable through v0.5.0 for type-import usage in user code.

### Migration

Three patterns are common. Pick the one closest to your existing code.

**v0.2.x — legacy explicit configs (still works, one warning per construction):**

```python
from neo4j_agent_memory import MemoryClient, MemorySettings
from neo4j_agent_memory.config.settings import (
    EmbeddingConfig, EmbeddingProvider, LLMConfig, LLMProvider,
)

settings = MemorySettings(
    neo4j={"password": "p"},
    embedding=EmbeddingConfig(
        provider=EmbeddingProvider.OPENAI,
        model="text-embedding-3-small",
    ),
    llm=LLMConfig(provider=LLMProvider.OPENAI, model="gpt-4o-mini"),
)
```

**v0.3 — provider-string shorthand (recommended for most users):**

```python
from neo4j_agent_memory import MemoryClient, MemorySettings

settings = MemorySettings(
    neo4j={"password": "p"},
    embedding="openai/text-embedding-3-small",
    llm="anthropic/claude-3-5-sonnet-latest",
)
```

**v0.3 — explicit Provider instance (full control, e.g. local vLLM/Ollama):**

```python
from neo4j_agent_memory import MemoryClient, MemorySettings
from neo4j_agent_memory.llm.adapters.litellm import LiteLLMProvider

settings = MemorySettings(
    neo4j={"password": "p"},
    embedding="BAAI/bge-small-en-v1.5",
    llm=LiteLLMProvider(
        "ollama/llama3.2",
        api_base="http://localhost:11434",
    ),
)
```

See `docs/.../how-to/migrate-to-providers.adoc` for the full migration cookbook, including embedding-dimension migration when changing models.

### Backward compatibility

- All v0.2.x example code runs unmodified, emitting exactly one `DeprecationWarning` per `MemoryClient` construction. Verified by `tests/unit/test_legacy_compat.py`.
- The legacy `Embedder` Protocol in `neo4j_agent_memory.embeddings.base` remains; a new internal `_ProviderToEmbedderAdapter` bridges new Provider instances back to the old API for downstream memory layers that have not migrated.
- `extra="forbid"` on `MemorySettings` is preserved; field-name typos still raise.

## [0.2.1] - 2026-05-05

### Fixed

- **`MemorySettings(...)` no longer raises `extra_forbidden` for unrelated `.env` keys.** pydantic-settings 2.x leaks `.env` keys outside the configured `env_prefix` into the validation payload, which collided with `MemorySettings`'s `extra="forbid"` (used to catch code-level typos). Common symptoms: instantiating `MemorySettings(neo4j={...})` failed with `extra_forbidden` on `neo4j_uri` / `neo4j_password` / `openai_api_key` whenever the user's `.env` contained the unprefixed equivalents (e.g. `NEO4J_URI=...` from a Docker setup, or `OPENAI_API_KEY=...` for an unrelated tool). `MemorySettings.settings_customise_sources` now wraps the dotenv source to drop keys that aren't top-level model fields. `NAM_*`-prefixed nested loads (e.g. `NAM_NEO4J__URI`) are unchanged, and the typo guard for kwargs (`MemorySettings(schema=...)`) still raises. New `TestDotEnvFiltering` regression tests in `tests/unit/test_config.py`.

## [0.2.0] - 2026-05-04

The v0.2 feature drop. Headline feature is **adopting an existing Neo4j graph** as long-term memory; the rest are production-readiness primitives.

### Added

- **Adopt an existing graph** — `client.schema.adopt_existing_graph(label_to_type=..., name_property_per_label=...)` attaches the `:Entity` super-label and the library's required `id`/`type`/`name` properties to nodes in your existing domain graph. Idempotent. After adoption, library writes (entity extraction, MENTIONS edges, relation writes) link to your existing nodes instead of creating duplicates. New how-to: `docs/.../how-to/adopt-existing-graph.adoc`. New example: `examples/existing-graph/`.
- **Multi-tenancy** — `MemorySettings.memory.multi_tenant=True` plus a `user_identifier=` kwarg on short-term, long-term, and reasoning APIs scopes reads and writes per tenant. New `client.users` (`UserMemory`) layer for first-class `:User` identity. New how-to: `docs/.../how-to/multi-tenancy.adoc`.
- **Buffered (fire-and-forget) writes** — `MemorySettings.memory.write_mode = "buffered"` plus `client.buffered.submit(query, params)`, `client.flush()`, `client.wait_for_pending()`, and `client.write_errors`. Decouples user-visible latency from Neo4j round-trips. New how-to: `docs/.../how-to/buffered-writes.adoc`. New example: `examples/buffered-writes/`.
- **Consolidation primitives** — `client.consolidation` exposes `dedupe_entities()`, `summarize_long_traces()`, `detect_superseded_preferences()`, and `archive_expired_conversations()`. All default to `dry_run=True`. New how-to: `docs/.../how-to/consolidation.adoc`.
- **Evaluation harness** — `client.eval.run(EvalSuite(...))` for labelled regression tests over memory quality (recall@k for retrieval, audit-coverage of `:TOUCHED` paths, preference fidelity). New how-to: `docs/.../how-to/evaluation.adoc`. New example: `examples/eval-harness/`.
- **Audit-trail / TOUCHED edges** — `record_tool_call(touched_entities=[...])`, `@client.reasoning.on_tool_call_recorded` hook for domain-specific inference, `TraceOutcome` with indexable `error_kind`. Headline payoff: a one-hop `MATCH (e)<-[:TOUCHED]-(s)` audit query. New how-to: `docs/.../how-to/audit-reasoning.adoc`. New example: `examples/audit-trail/`.
- **Privacy & encryption** — `core.encryption` helper plus `docs/.../how-to/privacy-and-audit.adoc`.
- **Schema objects reference** — declarative constraints/indexes documented at `docs/.../reference/schema-objects.adoc`.
- **Glossary page** — `docs/.../glossary.adoc`.
- **README async-only callout** — explicit guidance that every memory operation is a coroutine.
- **Generic phantom-method guard** — `tests/examples/test_no_phantom_methods.py` cross-references every `client.<layer>.<method>(` call in `examples/` against the actual class API. Catches silent breakage when an example calls a method that doesn't exist (typically renamed or never landed).
- **Smoke test for `enrichment_example.py`** — `tests/examples/test_enrichment_example.py`.

### Changed

- All 14 example READMEs migrated to the Neo4j Labs branding template (Labs badge, status badge, community-supported badge, disclaimer block, support section, "verified against" footer). New top-level `examples/README.md` index.

### Fixed (during the v0.2 examples-review pass)

- `examples/google_cloud_integration/adk_memory_service.py` — printed code-example showed deprecated `await memory_client.initialize()`; corrected to `await memory_client.connect()`.
- `examples/enrichment_example.py` — called phantom `client.long_term.get_entity(entity.id)` (no such public method); fixed to `get_entity_by_name(entity.name)`.
- `examples/basic_usage.py` — called phantom `client.long_term.get_entity_coordinates()`; fixed to `get_location_coordinates()`. Also tightened `add_entity()` callers to consistently demonstrate the v0.1.1+ tuple return.
- `examples/langchain_agent.py` — same `add_entity()` consistency fix.
- `examples/lennys-memory/scripts/load_transcripts.py` — called phantom `client.short_term.get_messages()`; fixed to use `get_conversation()` and check `.messages`. The previous call was wrapped in `except Exception: pass`, so it silently failed at runtime, defeating the dedup check on transcript loads.
- `examples/lennys-memory/backend/src/api/routes/threads.py` — called phantom `client.short_term.delete_conversation()`; fixed to `clear_session()`. Also wrapped in `except Exception: pass`, so the thread-delete endpoint was silently returning success without actually deleting from Neo4j.

## [0.1.2] - 2026-04-29

### Added

- **Optional LLM (`llm=None`)**: `MemorySettings.llm` is now `Optional[LLMConfig]`. Pass `llm=None` to construct a fully working `MemoryClient` without any LLM provider — useful for air-gapped environments, deployments without an `OPENAI_API_KEY`, and deterministic local-only extraction. A new `examples/no_llm/` example and a "Run Without an LLM" how-to guide demonstrate the spaCy/GLiNER-only setup.

### Changed

- **Validator on `MemorySettings`**: setting `llm=None` together with extraction settings that require an LLM (`extractor_type=ExtractorType.LLM`, or `extractor_type=PIPELINE` with `enable_llm_fallback=True`) now raises a `ValidationError` at construction time, naming both fields and suggesting the minimal fix. Omitting the `llm` field entirely preserves the historical default of auto-filling an `LLMConfig` when an LLM stage is enabled, so existing code is unaffected.

## [0.1.1] - 2026-04-23

### Added

- **Fact and Preference Deduplication on Creation** (PR [#97](https://github.com/neo4j-labs/agent-memory/pull/97)): `add_fact()` and `add_preference()` now check for existing entries with matching subject/predicate (or category/preference) and >0.95 embedding similarity. When a duplicate is found, the existing record is returned with `metadata["deduplicated"] = True`, and confidence is updated when the new value is higher.
- **Metadata on `memory_add_fact` MCP Tool** (PR [#103](https://github.com/AhmedHamadto/agent-memory/pull/103)): Exposed the `metadata` parameter on the `memory_add_fact` MCP tool, matching the existing `memory_add_entity` interface and the underlying `LongTermMemory.add_fact()` API.
- **AWS Strands Multi-Agent Financial Services Example** (PR [#99](https://github.com/neo4j-labs/agent-memory/pull/99)): Aligned the AWS and GCP financial services examples with shared entity extraction, visualization, and persistent investigation patterns.

### Fixed

- **Google ADK `BaseMemoryService` Inheritance** (PR [#106](https://github.com/neo4j-labs/agent-memory/pull/106), PR [#107](https://github.com/neo4j-labs/agent-memory/pull/107)): `Neo4jMemoryService` now inherits from `google.adk.memory.BaseMemoryService` for proper ADK compatibility, with stricter package detection and updated method signatures (`search_memory` return type).
- **LlamaIndex Remote Timeout** (PR [#102](https://github.com/neo4j-labs/agent-memory/pull/102)): Adjusted timeout handling in the LlamaIndex integration.

### New Contributors

- [@AhmedHamadto](https://github.com/AhmedHamadto) made their first contribution in PR [#97](https://github.com/neo4j-labs/agent-memory/pull/97) and PR [#103](https://github.com/neo4j-labs/agent-memory/pull/103)
- [@kaustubh-darekar](https://github.com/kaustubh-darekar) made their first contribution in PR [#106](https://github.com/neo4j-labs/agent-memory/pull/106) and PR [#107](https://github.com/neo4j-labs/agent-memory/pull/107)

## [0.1.0] - 2026-04-02

### Added

- **MCP Server Enhancements** (PR #80): Major expansion of the MCP server with tool profiles, observational memory, and preference detection
  - **Tool Profiles**: `core` (6 tools) and `extended` (16 tools) profiles to control context overhead
  - **MemoryIntegration Layer**: High-level convenience wrapper with session strategies (`per_conversation`, `per_day`, `persistent`), auto-extraction, and preference detection — shared by MCP server and applications
  - **Observational Memory**: `MemoryObserver` tracks accumulated context per session and generates keyword-based reflections when token thresholds are exceeded
  - **Automatic Preference Detection**: Pattern-based `PreferenceDetector` identifies user preferences from messages with zero-latency, zero-cost regex patterns
  - **Server Instructions**: LLM guidance sent during MCP initialization to direct tool usage patterns
  - **Extended MCP Tools**: 10 additional tools including conversation history, session listing, entity details, graph export, relationship creation, reasoning traces, observations, and read-only Cypher queries
  - **MCP Tool Annotations**: All tools annotated with `readOnlyHint`, `destructiveHint`, `idempotentHint` for client introspection
  - **CLI MCP Command**: `neo4j-agent-memory mcp serve` with `--profile`, `--session-strategy`, `--user-id`, `--observation-threshold`, and `--no-auto-preferences` flags
  - **MCPB Manifest**: `.mcpb` manifest for Claude Desktop extension directory (`deploy/mcpb/`)
- **Documentation**: MCP server tutorial, MCP tools reference, create-context-graph how-to guide

### Fixed

- Fixed `session_id` parameter usage in `_detect_and_store_preferences` context field
- Corrected CLI flag names in Google Cloud documentation (`--uri`/`--password` not `--neo4j-uri`/`--neo4j-password`)

## [0.0.5] - 2026-03-07

### Added

- **FastMCP Migration** (PR #67): Rewrote MCP server using FastMCP v2, replacing the low-level `mcp` SDK
  - Decorator-based `@mcp.tool()` API for all 6 memory tools (search, store, entity lookup, conversation history, graph query, reasoning traces)
  - **MCP Resources**: 4 new resource endpoints (`memory://conversations/{session_id}`, `memory://entities/{entity_name}`, `memory://preferences/{category}`, `memory://graph/stats`)
  - **MCP Prompts**: 3 guided workflow prompts (`memory_search_guide`, `entity_analysis`, `conversation_summary`)
  - Lifespan-based server initialization with `create_mcp_server()` factory function
  - Shared `get_client()` context helper for accessing `MemoryClient` from tool/resource handlers
  - Read-only query validation for `graph_query` tool to prevent write operations
  - Backward-compatible `Neo4jMemoryMCPServer` wrapper preserved
- **MCP Test Suite**: Comprehensive unit tests for tools, resources, prompts, and server initialization using FastMCP's native `Client`

### Changed

- **Managed Transactions** (PR #71): `execute_read()` and `execute_write()` in `Neo4jClient` now use Neo4j managed transactions with `@unit_of_work` decorator
  - Automatic retry on transient failures
  - Query metadata tagging with `neo4j-agent-memory` version for server-side tracking
  - Better resource cleanup via driver-managed connection lifecycle
- **MCP Dependency**: Changed from `mcp>=1.0.0` to `fastmcp>=2.0.0,<3` in optional dependencies

### New Contributors

- [@MuddyBootsCode](https://github.com/MuddyBootsCode) made their first contribution in PR [#67](https://github.com/neo4j-labs/agent-memory/pull/67)
- [@darrellwarde](https://github.com/darrellwarde) made their first contribution in PR [#71](https://github.com/neo4j-labs/agent-memory/pull/71)

## [0.0.4] - 2026-02-25

### Added

- **Microsoft Agent Framework Integration** (Preview): Complete integration with Microsoft's Agent Framework (`agent-framework>=1.0.0b260212`)
  - `Neo4jMicrosoftMemory` main memory class with context retrieval, message storage, and search
  - `Neo4jContextProvider` for automatic context injection via Agent Framework hooks
  - `Neo4jChatMessageStore` implementing the `ChatMessageStore` protocol for persistent conversation history
  - `create_memory_tools()` generating `FunctionTool` instances for memory search, store, entity lookup, and preferences
  - `record_agent_trace()` for recording reasoning traces from Agent Framework runs
  - `GDSIntegration` with Graph Data Science algorithms (PageRank, shortest path, node similarity) and Cypher fallbacks
  - `GDSConfig` for configuring GDS algorithm parameters
- **MemoryClient.graph Property**: Exposes underlying `Neo4jClient` for custom Cypher queries and domain-specific services
- **Location Query Enhancements**: `get_locations()`, `search_locations_near()`, and `search_locations_in_bounding_box()` methods on long-term memory
- **Graph Export Improvements**: Filtering by memory types, session_id, and date ranges
- **New Example Application**: Google Cloud Financial Advisor — multi-agent compliance demo with AML, KYC, relationship, and compliance specialist agents using Google ADK, Vertex AI, and Neo4j
  - `Neo4jDomainService` pattern wrapping `MemoryClient.graph` for custom domain queries
  - Domain data loading for sanctions, PEP, and alerts data
- **Documentation**: Framework comparison guide updated for all 7 integrations, Microsoft Agent Framework how-to and tutorial guides
- **Test Coverage**: 55+ Microsoft Agent Framework tests, 82 financial advisor tests, 26 example validation tests

### Changed

- Framework comparison documentation expanded from 6 to 7 integrations
- README.md updated with Microsoft Agent Framework integration example

### Fixed

- Microsoft Agent Framework `FunctionTool` assertions in tests updated for object-based API (`.name` instead of dict subscript)
- Ruff linting fixes for import sorting and duplicate set items

## [0.0.3] - 2026-02-18

### Added

- **AWS Integration**: Comprehensive Amazon Web Services ecosystem support
  - AWS Strands Agents integration with 4 context graph tools (search, entity graph, add memory, user preferences)
  - Amazon Bedrock embeddings (Titan Embed v2/v1, Cohere English/Multilingual v3) with batch support
  - AWS Bedrock AgentCore `MemoryProvider` for native AgentCore memory persistence
  - `HybridMemoryProvider` with intelligent routing strategies (auto, explicit, short-term-first, long-term-first)
- **Google Cloud Integration**: Comprehensive Google Cloud ecosystem support
  - Vertex AI embeddings (`text-embedding-004`, gecko models) with async non-blocking I/O
  - Google ADK `MemoryService` for native ADK agent memory persistence
- **MCP Server**: Model Context Protocol server with 6 tools (memory search, store, entity lookup, conversation history, graph query, reasoning traces)
  - Supports stdio and SSE transports, CLI command: `neo4j-agent-memory mcp serve`
- **Cloud Run Deployment**: Production-ready Dockerfile, Cloud Build config, and Terraform templates
- **New Example Applications**:
  - Google Cloud Financial Advisor: Full-stack multi-agent compliance demo with AML, KYC, relationship, and compliance agents (FastAPI + React/TypeScript)
  - AWS Financial Services Advisor: Strands Agents multi-agent demo with Bedrock LLM and embeddings
  - Google ADK demo: Session storage with entity extraction and memory search
- **Documentation**: Antora-based docs restructuring, Strands Agent quickstart tutorial, Google Cloud and AWS integration guides

### Changed

- Centralized all Cypher queries into `graph/queries.py` module for maintainability
- Short-term memory now auto-links messages sequentially (`FIRST_MESSAGE`/`NEXT_MESSAGE` relationships)
- Optional dependency stubs now raise `ImportError` with install instructions instead of returning `None`

### Fixed

- MCP handler event dispatch fixes
- Entity type parameter error and APOC fallback handling
- Cypher query fixes for entity search, tool calls, and relationship extraction
- Lenny's Memory demo: improved initial loading speed, graph view, tool call result cards, mobile responsiveness, and entity enrichment

## [0.0.2] - 2026-01-29

### Added

- **Agent Framework Integrations**: Improved integration APIs for multiple AI frameworks
  - OpenAI Agents integration improvements
  - LangChain, Pydantic AI, LlamaIndex, and CrewAI support
  - Async handler context improvements
- **Reasoning Trace Search**: Fixed reasoning trace visibility in demo app search tools with improved exposure control for sensitive data
- **Documentation Improvements**: Comprehensive documentation restructuring using the Diataxis framework (tutorials, how-to guides, reference, explanation)
- **New Example Applications**:
  - Lenny's Podcast Memory Explorer demo with 299 episodes, 19 specialized tools, and interactive graph visualization
  - Full-Stack Chat Agent with FastAPI backend and Next.js frontend
  - Financial Services Advisor domain-specific example
  - Microsoft Agent Retail Assistant example
  - 8 domain schema examples (POLEO, podcast, news, scientific, business, entertainment, medical, legal)

### Changed

- Entity types now support string-based POLE+O classification with dynamic Neo4j label creation
- Improved deduplication configuration with auto-merge thresholds
- Enhanced provenance tracking for entity creation
- Refactored `procedural.*` memory abstraction to `reasoning.*` top level APIs

### Fixed

- Tracing API fixes for string/enum value support
- String serialization fixes in async handlers

## [0.0.1] - 2026-01-22

### Added

- Initial release of Neo4j Agent Memory
- **Three-Layer Memory Architecture**:
  - Short-Term Memory: Conversation history with temporal context and session management
  - Long-Term Memory: Entity and fact storage using POLE+O data model (Person, Object, Location, Event, Organization)
  - Reasoning Memory: Tool usage tracking and reasoning traces
- **Entity Extraction Pipeline**:
  - Multi-stage extraction with spaCy, GLiNER, and LLM fallback
  - Merge strategies: union, intersection, confidence-based, cascade, first-success
  - Batch and streaming extraction support
  - GLiNER2 domain schemas
  - GLiREL relation extraction
- **Entity Resolution & Deduplication**:
  - Multiple strategies: exact, fuzzy (RapidFuzz), semantic (embeddings), composite
  - Automatic deduplication on ingest
  - Duplicate review workflow with SAME_AS relationships
- **Vector + Graph Search**:
  - Semantic similarity search with embeddings
  - Graph traversal for relationship queries
  - Neo4j vector indexes (requires Neo4j 5.11+)
  - Metadata filtering with MongoDB-style syntax
- **Entity Enrichment**:
  - Wikipedia and Diffbot data enrichment
  - Background enrichment service
  - Geocoding with spatial indexing
- **Observability**:
  - OpenTelemetry integration
  - Opik tracing support
- **CLI Tool**: Command-line interface for entity extraction and schema management
- **Schema Persistence**: Store and version custom entity schemas in Neo4j

[0.7.0]: https://github.com/neo4j-labs/agent-memory/releases/tag/python-v0.7.0
[0.6.0]: https://github.com/neo4j-labs/agent-memory/releases/tag/python-v0.6.0
[0.5.0]: https://github.com/neo4j-labs/agent-memory/releases/tag/python-v0.5.0
[0.4.0]: https://github.com/neo4j-labs/agent-memory/releases/tag/v0.4.0
[0.1.0]: https://github.com/neo4j-labs/agent-memory/releases/tag/v0.1.0
[0.0.5]: https://github.com/neo4j-labs/agent-memory/releases/tag/v0.0.5
[0.0.4]: https://github.com/neo4j-labs/agent-memory/releases/tag/v0.0.4
[0.0.3]: https://github.com/neo4j-labs/agent-memory/releases/tag/v0.0.3
[0.0.2]: https://github.com/neo4j-labs/agent-memory/releases/tag/v0.0.2
[0.0.1]: https://github.com/neo4j-labs/agent-memory/releases/tag/v0.0.1
