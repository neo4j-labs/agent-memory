# Agent Memory 1.0 design

The `v1.0-graphrag-gds` branch contains the unreleased Python rewrite. The rewrite includes workbench memory, curation and local sync. See the [README](README.md) for current API examples and the [ADR vault](docs/adr/README.md) for why this design was chosen.

## Boundaries

| Surface | Responsibility |
|---|---|
| `Memory`, `SyncMemory` and their namespaces | Expose conversation, long-term, reasoning, retention and workbench operations to trusted callers. |
| `MemorySession` and its synchronous view | Bind the principal, conversation, store origin and grants supplied by the application. Enforce access on each call. |
| `MemoryConfig` and model integrations | Select optional model calls and processing. The deterministic core works without a model or server when using Relate. |
| `GraphStore` | Execute reads, writes and transactional batches. The supplied stores wrap Neo4j and embedded Relate. |
| `MemoryAPI` and `SyncMemoryAPI` | Let separate framework adapters consume memory operations without depending on a concrete store. |
| `MemoryRemote` | A dependency-free protocol for metadata, scoped slices and ordered journal batches. |
| `nams` extra | An asynchronous HTTP implementation of `MemoryRemote` and the hosted REST client. |
| `server` extra | An ASGI reference server over one operator-managed `Memory`. Bearer credentials identify the principal and its grants. |
| `typescript/` | Independent TypeScript client for hosted Neo4j Agent Memory Service. |

Portable Cypher and shared scope binding keep the backends aligned. The selected database is the workspace boundary. A workspace property carries metadata. Schema version 2 records only its version and embedding settings on the schema record. Verify the store with `setup()` before use. Earlier version 2 drafts require a rebuild.

## Identity and access

By default each user has a partition, and an empty user selects shared memory. A conversation groups messages and traces. With `agents.enabled`, a conversation also represents a run. A user can work with an agent and a team. Each memory belongs to one space. New entities are shared across the workspace, explicit statements default to personal, and an agent fact drawn from one user stays bound to that user until corroborated or released. A reflection supported by one user’s evidence retains its binding to that user.

The application authenticates the principal and supplies read, write, share and forget grants. A write includes read. User reads can be limited to run text or numbers. A workspace reviewer can inspect runs across users without a grant to their personal statements. A session must match the store origin. A restored copy inherits that origin. Use it for recovery and keep only one live store for each origin. A workbench target id selects the agent being managed while the session principal remains the actor.

A public identifier survives edits. Each revision records its parents and provenance. Concurrent heads share a conflict id. Search returns the searchable head, context exposes the conflict as metadata, and lookup returns the visible heads. A later revision naming every head resolves the conflict.

## Data flow

Explicit ingests validate ownership and batch contents, optionally embed text, then write through the store. The primary entities, statements and reasoning records carry stable identities and graph provenance where available. `remember()` stores messages. Opt-in write stages use `flush()` to derive facts, entities, relationships, summaries and judgments.

A scoped flush limits message processing and retention to the selection. With agents enabled, graph analyses still cover workspace entities and agent statements across spaces. A stage writes each completed unit together with its cursor. Configured call, input-token or time ceilings stop admission at work boundaries, and the caller can resume deferred work with the same scope. The public `engine` functions expose direct stage runs, cursor reset, scoped analyses and forget job recovery. A flush takes an expiring lease on each pending conversation and stage and on each per-user analysis record. It defers work another caller holds, then releases its own claims on exit. A whole-user forget hides the user and waits for other workers’ live claims before erasing progress. The existing local write barrier discards results from a cancelled flush on the same `Memory`. See [ADR 0349](docs/adr/ADR/0349.md).

The workbench tracks agent criteria and ontology revisions, verdicts, run sets and review decisions. A trusted worker runs requested skill jobs. Reviewers publish skills to an agent or the workspace. Only published skills enter recall. Reassignment withdraws the old agent's copy of affected memory.

With agents enabled, a per-call `SpaceReader` applies space and conversation constraints to candidates, graph traversals, follow-up reads and evidence ids. A workspace review session can read across authorized conversations even when its session id differs from every run id. Reads combine eligible retrieval legs. `search()` exposes hits and leg reports, while `context()` assembles typed, sourced lines under a budget. Optional graph and learning features add stored data and context when selected.

Whole-user forget, and shared-partition forget with agents disabled, create a job that hides the partition through library reads, fences local admission and erases data in resumable batches. Conversation erasure and message deletion remain transactional. Erase individual team items by identifier. Erasing an entire team or mixing a whole-user request with a team is refused. Shared memories and individual skill versions are rechecked against surviving evidence.

Recovery from an older graph snapshot can use a current store or a newer graph snapshot of the same origin to apply subsequent tombstones, withdrawals and whole-user erasures. A withdrawn publication can return only when the restored publication is provably newer. An earlier backup may still contain deleted messages or conversations. Coordinate other writers and manage external copies separately.

## Publication and withdrawal

With curation enabled, the scorer counts distinct source agents, users and conversations. Its default threshold sends eligible claims to review. A promotion keeps the identifier and changes the space and revision. Equivalent statements become hidden members of a workspace fact. A team decision moves only the selected memory. Publishing from a team to the workspace is an attributed human decision.

The private proposal preserves the previous binding. A demotion reverses one step and leaves a withdrawal. Redaction can empty prior revisions, so a demotion cannot recover the original text. Removing the curated item erases the entire group. See [ADR 0350](docs/adr/ADR/0350.md).

## Local copies and delivery

The server selects a slice using the authenticated agent’s grants. Each refresh checks the originating store, agent, selection, schema, embedding settings, expiry and deletion records before replacing cached data in bounded transactions. A durable marker blocks ordinary reads and writes during an unfinished refresh. Journal delivery remains available, and applying the same or a newer valid file restarts the refresh. Offline authorization cannot grant access on the server. Local reads also exclude rejected children of otherwise accessible runs.

With the outbox enabled, one local transaction writes the graph changes, ownership metadata and an ordered journal entry. The client verifies the remote identity before sending a batch. The server rechecks the agent and current grants at delivery and records a receipt in the write transaction. A client may retry an interrupted delivery without replacing later content. The cache retains failures for explicit handling. See [ADR 0352](docs/adr/ADR/0352.md) and [ADR 0354](docs/adr/ADR/0354.md).

## Milestones

| Milestone | Branch status |
|---|---|
| [W0 Foundations](https://github.com/neo4j-labs/agent-memory/milestone/1) | Implemented. Scoped processing, ceilings and timeouts, bounded erasure, replay and search behavior, and the regression gate are on this branch. |
| [W1 Workbench core](https://github.com/neo4j-labs/agent-memory/milestone/2) | Implemented. Spaces, sessions, identity, erasure and workbench operations landed in [#468](https://github.com/neo4j-labs/agent-memory/pull/468), [#469](https://github.com/neo4j-labs/agent-memory/pull/469), [#470](https://github.com/neo4j-labs/agent-memory/pull/470) and [#471](https://github.com/neo4j-labs/agent-memory/pull/471). |
| [W2 Curation](https://github.com/neo4j-labs/agent-memory/milestone/3) | Implemented. Scored proposals, team and workspace publication, withdrawal and removal. |
| [W3 Local sync](https://github.com/neo4j-labs/agent-memory/milestone/4) | Implemented. Scoped refresh, offline delivery, HTTP transports, the reference server and migration to schema version 2. |
