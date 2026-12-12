# Agent Memory 1.0 design

The `v1.0-graphrag-gds` branch contains the unreleased Python rewrite. W0 Foundations is complete through [PR #449](https://github.com/neo4j-labs/agent-memory/pull/449) and [PR #465](https://github.com/neo4j-labs/agent-memory/pull/465). See the [README](README.md) for current API examples and the [ADR vault](docs/adr/README.md) for why this design was chosen.

## Boundaries

| Surface | Responsibility |
|---|---|
| `Memory`, `SyncMemory` and their namespaces | Expose the library API for conversation, long-term, reasoning and retention data. |
| `MemoryConfig` and model integrations | Select optional model calls and processing. The deterministic core works without a model or server when using Relate. |
| `GraphStore` | Execute reads, writes and transactional batches. The supplied stores wrap Neo4j and embedded Relate. |
| `MemoryAPI` and `SyncMemoryAPI` | Let separate framework adapters consume memory operations without depending on a concrete store. |
| `typescript/` | Independent TypeScript client for hosted Neo4j Agent Memory Service. |

Portable Cypher and shared scope binding keep the backends aligned. A user partitions the graph. A conversation identifies a subset of that user's records, and an empty user selects the shared partition. The selected database is the workspace boundary. A workspace property carries metadata. Schema version 2 is still a draft, with explicit verification and migration.

## Data flow

Explicit ingests validate ownership and batch contents, optionally embed text, then write through the store. The primary entities, statements and reasoning records carry stable identities and graph provenance where available. `remember()` stores messages. Opt-in write stages use `flush()` to derive facts, entities, relationships, summaries and judgments.

A scoped flush discovers its work within that selection. A stage writes each completed unit together with its cursor. Configured call, input-token or time ceilings stop admission at work boundaries, and the caller can resume deferred work with the same scope. The public `engine` functions expose direct stage runs, cursor reset, scoped analyses and forget job recovery. A store currently has one coordinating flusher.

Reads apply the requested scope and combine eligible retrieval legs. `search()` exposes hits and leg reports, while `context()` assembles typed, sourced lines under a budget. Optional graph and learning features add stored data and context when selected.

Whole-user and shared-partition forget create a job that hides the partition through library reads, fences local admission and erases data in resumable batches. Conversation erasure and message deletion remain transactional. Other database writers and out-of-store copies require application-level coordination.

## Milestones

| Milestone | Branch status |
|---|---|
| [W0 Foundations](https://github.com/neo4j-labs/agent-memory/milestone/1) | Implemented. Scoped processing, ceilings and timeouts, bounded erasure, replay and search behavior, and the regression gate are on this branch. |
| [W1 Workbench core](https://github.com/neo4j-labs/agent-memory/milestone/2) | Planned. Agent/workspace spaces, principal sessions, grants, stable public identifiers, revisions, tombstones and workbench operations. |
| [W2 Curation](https://github.com/neo4j-labs/agent-memory/milestone/3) | Planned. Proposals, review, promotion and privacy controls. |
| [W3 Local sync](https://github.com/neo4j-labs/agent-memory/milestone/4) | Planned. Slices, journal replay, a reference server and final schema migration. |
