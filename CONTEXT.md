# Neo4j Agent Memory 1.0 context

This branch contains the unreleased Python 1.0 rewrite: graph-native agent memory on Neo4j 2026.x or embedded Relate, with optional neo4j-graphrag models and Neo4j Graph Data Science analytics. The TypeScript client for the hosted Neo4j Agent Memory Service remains a separate package under `typescript/`.

## Product language

**Memory**:
The async Python facade constructed over a `GraphStore`. Its `short_term`, `long_term`, `reasoning` and `retention` namespaces hold the corresponding operations. `SyncMemory` exposes the same behavior to synchronous callers.
_Avoid_: `MemoryClient`, `MemorySettings` or other 0.8 entry points when describing 1.0.

**MemoryConfig**:
The frozen, grouped configuration for 1.0. Processing stages, additional context sections, procedural memory, retention and analytics are opt-in and off by default. “Off means unchanged” is a compatibility requirement, not merely a performance choice.

**GraphStore**:
The small storage protocol implemented by `Neo4jStore` and `RelateStore`. Both engines run the same portable Cypher against schema version 2, currently a draft. GDS-backed features require Neo4j; embedded Relate needs no server.

**Scope**:
The partition supplied to memory operations. `user_id` isolates a user's memory; `conversation_id` identifies a conversation; `workspace_id` is stored metadata, with actual workspace isolation determined by the selected database; `namespace` is reserved and must be `None`.
_Avoid_: treating a workspace property alone as a security boundary.

**Remember, flush, search and context**:
`remember()` explicitly stores messages and does not invoke an LLM. `flush(scope=None)` performs enabled, resumable write stages for the whole store or an explicit scope. A configured ceiling can defer work until the next call. `search()` fuses fulltext and optional vector legs and reports unavailable legs. `context()` renders enabled sections within a token budget. Do not describe `remember()` as implicitly performing extraction.

**Write stage**:
One resumable model-driven processing step, such as distill, extract, resolve, reconcile, summarize or outcome. Stages record progress and are disabled by default. Explicit namespace writes remain available without a model.

**Forget job**:
A record that hides a user or shared partition from library reads while whole-partition deletion runs in bounded transactions. `engine.reclaim()` finishes interrupted jobs. Conversation deletion is transactional.

**Architecture decision record (ADR)**:
A numbered decision with its context, consequences and evidence, tracked as a Markdown note in the [Relate vault](docs/adr/README.md). The record distinguishes a decision from its availability in the current build.

**NAMS**:
The hosted Neo4j Agent Memory Service (`memory.neo4jlabs.com`, REST `/v1`). It ships continuously and has no SDK-style product version. The existing TypeScript package is a NAMS client. Running the Python 1.0 core inside NAMS is planned, not current behavior.
_Avoid_: “NAMS v0.x”, or claiming the Python 1.0 `Memory` object is the hosted REST client.

**TypeScript client**:
`@neo4j-labs/agent-memory` under `typescript/`, an independently developed and released NAMS client with its own examples, tests, documentation and release tags. It does not implement the Python 1.0 `Memory` API.

**Framework adapters**:
The separate LangChain and Pydantic AI distributions under `integrations/`. They call the `MemoryAPI` / `SyncMemoryAPI` protocols and have independent environments and lock files. They are not the bundled 0.8 integrations.

**Compliance kit**:
The external `neo4j-labs/agent-memory-tck` behavioral suite, run through `conformance/`. Bronze, Silver, Gold and Platinum are client conformance levels, never NAMS pricing or access tiers.

**Documentation site**:
The Antora component under `docs/`, built locally and in CI but not yet published. Its examples are executable test fixtures and its generated reference comes from source introspection. `docs/README.md` is the contributor authority.

## Branch and release language

Python 1.0 is **in development and unreleased**. Installation instructions must name the `v1.0-graphrag-gds` branch until it merges. PyPI's `neo4j-agent-memory` 0.8 package is a different API; do not present it as this implementation. The schema remains a draft and may change before release.

W0 Foundations is complete. W1 Workbench core, W2 Curation and W3 Local sync track upcoming work. [DESIGN.md](DESIGN.md) describes what exists today.

Historical 0.8 entries in `CHANGELOG.md` describe earlier releases, not the current architecture. Root contributor and agent guides should describe the 1.0 layout above.
