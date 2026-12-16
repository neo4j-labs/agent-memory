# Neo4j Agent Memory 1.0 context

This branch contains the unreleased Python 1.0 rewrite: graph-native agent memory on Neo4j 2026.x or embedded Relate, with optional neo4j-graphrag models and Neo4j Graph Data Science analytics. The TypeScript client for the hosted Neo4j Agent Memory Service remains a separate package under `typescript/`.

## Product language

**Memory**:
The async Python facade constructed over a `GraphStore`. Its `short_term`, `long_term`, `reasoning` and `retention` namespaces hold the corresponding operations. `SyncMemory` exposes the same behavior to synchronous callers.
_Avoid_: `MemoryClient`, `MemorySettings` or other 0.8 entry points when describing 1.0.

**MemoryConfig**:
The frozen, grouped configuration for 1.0. Processing stages, additional context sections, procedural memory, retention and analytics are opt-in and off by default. “Off means unchanged” is a compatibility requirement, not merely a performance choice.

**GraphStore**

The storage protocol implemented by `Neo4jStore` and `RelateStore`. Both engines run the same portable Cypher against [final schema version 2](src/neo4j_agent_memory/schema/CHANGELOG.md). GDS-backed features require Neo4j, while embedded Relate needs no server.

### Identity and access

**Scope**

A [memory selection](docs/modules/ROOT/pages/explanation/scope-and-isolation.adoc) with five public fields. The selection names a user (`user_id`, empty for shared memory), a conversation (`conversation_id`) and, with agents enabled, an agent (`agent_id`) and team (`team_id`). The database isolates workspaces and `workspace_id` carries metadata only.

Use `Scope.agent()` and `Scope.workspace()` for wide views with agents enabled.

**Space**

The [unit of access](docs/modules/ROOT/pages/explanation/scope-and-isolation.adoc) for a memory. Its key identifies one user, agent, team or workspace, and its kind determines the level.

**Level**

The [audience](docs/modules/ROOT/pages/explanation/scope-and-isolation.adoc) a statement is written for, selected with `personal`, `agent`, `team` or `workspace`. Avoid assuming a strict hierarchy because an agent can serve many users.

**Grant**

One [permission](docs/modules/ROOT/pages/explanation/scope-and-isolation.adoc) on a space or pattern, supplied by the application. A write includes read access. Sharing and forgetting each require their own grant.

**Principal**

The [human, agent or system](docs/modules/ROOT/pages/explanation/scope-and-isolation.adoc) the application authenticates to act for a user. Avoid confusing the actor with the user served or the target agent of a workbench call.

**Session**

A [`MemorySession`](docs/modules/ROOT/pages/explanation/scope-and-isolation.adoc) binds operations to the principal, user, conversation, origin and grants in a `SessionContext`. The application supplies `session_id` as the conversation id. Knowing the id gives no access.

**Agent**

A [workbench identity](docs/modules/ROOT/pages/explanation/memory-model.adoc) that can serve several users and learn from their runs. Its record, agent principal and space key use the same agent id.

**Run**

A [conversation with agents enabled](docs/modules/ROOT/pages/explanation/memory-model.adoc), assigned to at most one agent. A run can include multiple reasoning traces. Runs without an agent belong to Unassigned.

**Team**

A [group sharing a space](docs/modules/ROOT/pages/explanation/scope-and-isolation.adoc) through grants chosen by the application. The library keeps no membership registry. Setting `team_id` selects a write destination without granting access.

### Memory history and sharing

**Origin**

The [identity of a store](docs/modules/ROOT/pages/explanation/memory-model.adoc), retained on restart and graph snapshot restore. A local cache has its own origin.

**Public identifier**

The stable [`identifier`](docs/modules/ROOT/pages/explanation/changing-facts.adoc) that names a memory together with its origin. Use it for lookup across edits. Avoid substituting a record's `id` or the revision id.

**Revision**

One [version of a memory](docs/modules/ROOT/pages/explanation/changing-facts.adoc), named by `rev`. Concurrent edits can leave several current revisions, called heads. Avoid confusing revision history with `SUPERSEDED_BY`, which relates distinct statements.

**Tombstone**

A [content-free record](docs/modules/ROOT/pages/explanation/forgetting-and-retention.adoc) that a memory or revision was forgotten. Avoid this term for a merged entity, which still exists and points to the survivor.

**Withdrawal**

A [record that a revision left a space](docs/modules/ROOT/pages/explanation/local-stores-and-sync.adoc), used to stop serving stale copies there. The memory can remain available elsewhere. Reserve “tombstone” for erasure.

**Proposal**

A private [curation record](docs/modules/ROOT/pages/explanation/curated-memory.adoc) that groups candidate memories and evidence for a promotion decision. Creating a proposal leaves the source memories in their original spaces.

**Slice**

A [file of selected memory](docs/modules/ROOT/pages/explanation/local-stores-and-sync.adoc) that one agent may copy from a workspace into a local Relate store. It carries the server origin and an expiry time, and conveys no permissions.

**Journal**

The local outbox's [ordered record of operations](docs/modules/ROOT/pages/explanation/local-stores-and-sync.adoc) for delivery to the server. The server checks current grants again on replay.

### Processing and recovery

**Remember, flush, search and context**:
`remember()` explicitly stores messages and does not invoke an LLM. `flush(scope=None)` performs enabled, resumable write stages for the whole store or an explicit scope. A configured ceiling can defer work until the next call. `search()` fuses fulltext and optional vector legs and reports unavailable legs. `context()` renders enabled sections within a token budget. Do not describe `remember()` as implicitly performing extraction.

**Write stage**:
One resumable model-driven processing step, such as distill, extract, resolve, reconcile, summarize or outcome. Stages record progress and are disabled by default. Explicit namespace writes remain available without a model.

**Lease**

An [expiring claim](docs/modules/ROOT/pages/explanation/write-and-read-paths.adoc) that a `flush()` worker holds for one conversation and stage, or one analysis step and user or space. Other workers defer that unit until release or expiry. Skill jobs use a separate one-time claim.

**Forget job**:
A record that hides a user or shared partition from library reads while whole-partition deletion runs in bounded transactions. `engine.reclaim()` finishes interrupted jobs. Conversation deletion is transactional.

### Project terminology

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

Python 1.0 is **in development and unreleased**. Installation instructions must name the `v1.0-graphrag-gds` branch until it merges. PyPI's `neo4j-agent-memory` 0.8 package is a different API; do not present it as this implementation.

This branch implements W0 Foundations, W1 Workbench core, W2 Curation and W3 Local sync. [DESIGN.md](DESIGN.md) describes what exists today.

Historical 0.8 entries in `CHANGELOG.md` describe earlier releases, not the current architecture. Root contributor and agent guides should describe the 1.0 layout above.
