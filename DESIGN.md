# Agent Memory 1.0 design

The `v1.0-graphrag-gds` branch contains the unreleased Python rewrite. The rewrite includes workbench memory, curation and local sync. See the [README](README.md) for current API examples and the [ADR vault](docs/adr/README.md) for why this design was chosen.

## Boundaries

See the [README architecture diagram](README.md#architecture) for the path from callers through `Memory` to the two stores. The table adds the session boundary and remote interfaces.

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

Portable Cypher and shared scope binding keep the backends aligned ([ADR 0002](docs/adr/ADR/0002.md)). Schema version 2 is final. The [schema changelog](src/neo4j_agent_memory/schema/CHANGELOG.md) records changes. Verify the store with `setup()` before use. Earlier version 2 drafts require a rebuild ([ADR 0355](docs/adr/ADR/0355.md)).

## Spaces and levels

Use one database per workspace. The store selects that database and `workspace_id` carries metadata only. With agents off, each user has a partition and `Scope("")` selects the separate shared partition. With `agents.enabled`, a call may read several spaces. The first colon separates the kind from the literal id. Each memory has one space key ([ADR 0286](docs/adr/ADR/0286.md)).

| Level | Space key | Contents with agents enabled |
|---|---|---|
| Personal | `user:<id>` | Conversations, messages, traces, personal statements and existing personal entities. A conversation is also a run. |
| Agent | `agent:<id>` | Domain facts, decisions, observations, reflections and agent skills. Bare `agent:` identifies Unassigned for runs with no agent. |
| Team | `team:<id>` | A team's explicit facts, preferences and decisions, and items promoted to the team. |
| Workspace | `org:` | New entities and relationships, curated memory, direct workspace statements and skills published to the workspace. The key has no suffix. `org:<value>` is invalid. |

An agent can learn across users. A user-bound agent item requires read access to the agent space and at least run content access for that user. A second user's corroboration in the same agent or a reviewer's release can lift the binding on a fact or decision. Reflections supported by one user remain bound to that user.

Reassigning runs moves only memories supported entirely by those runs and records a withdrawal from the previous agent. The library recalculates bindings in both agents. A single supporting user binds a fact or decision even after a release in the previous agent. Cross-agent `RESTATES` links preserve provenance without counting as corroboration. A moved draft stays unpublished ([ADR 0465](docs/adr/ADR/0465.md)).

## Program scopes and session grants

A program passing a `Scope` directly is the trusted application holding the store. Its reads still use the selected spaces, and each operation checks which scopes it accepts. `Scope.agent(id)` gives a wide view of that agent with run numbers. `Scope.workspace()` gives a workbench view across users' runs, excluding personal statements.

For delegated calls the application authenticates the principal and supplies the session grants. The library checks that the origin matches at binding and enforces grants on each call. A target agent id selects what the principal manages. It never replaces the actor. See [scope and isolation](docs/modules/ROOT/pages/explanation/scope-and-isolation.adoc), [ADR 0285](docs/adr/ADR/0285.md) and [ADR 0287](docs/adr/ADR/0287.md).

User, agent and team ids are literal. They may contain colons but cannot contain `*`. Only grants accept the patterns `user:*`, `agent:*` and `team:*`. Each covers its entire kind, including Unassigned for `agent:*` ([ADR 0464](docs/adr/ADR/0464.md)).

| Permission | Effect |
|---|---|
| `read` | Retrieve content. Only user-space reads may specify `part`. `runs` covers run content including messages, traces and verdicts. `numbers` omits run text. Neither permits reading personal statements. |
| `write` | Write in the space. Includes full `read` there. |
| `share` | Make sharing or review decisions. Implies no other permission. |
| `forget` | Authorize erasure. Implies no other permission. The caller must also be able to read the target. |

The [grant functions](src/neo4j_agent_memory/spaces.py) return tuples that the application can combine. No ready-made set grants all four permissions on an agent space.

| Set | Grants | Intended caller |
|---|---|---|
| `grants_org_read()` | Read `org:`. | Reader of shared workspace memory |
| `grants_user(user, team=None)` | Write and forget on the user, read `org:` and optionally the team. | One user |
| `grants_user_agent(user, agent, team=None)` | `grants_user` plus write on the named agent. | Agent serving one user |
| `grants_agent_wide(agent, team=None)` | Read the named agent, `org:` and optionally the team. Read `numbers` on `user:*`. | Agent inspecting its runs across users |
| `grants_workspace()` | Read `runs` on `user:*`. Read `agent:*`, `team:*` and `org:`. Share on all four. Forget on `agent:*` and `team:*`. | Workbench member |
| `grant_admin()` | Write `org:`. | Administrator making direct workspace writes |
| `grants_workspace_admin()` | `grants_workspace` plus write and forget on `org:`. | Workbench administrator |
| `grants_team_writer(team)` | Write the named team. | Team contributor, often combined with user grants |

Direct workspace statements require `curation.direct_writes` and, for sessions, `write` on `org:`. They bypass review and redaction.

An explicit team write requires an end user and a team. A session needs write access to the named team. Without user write access it can store a team statement without creating a personal run. The private `forUserId` records whom the write served for erasure. Team grants control visibility ([ADR 0460](docs/adr/ADR/0460.md)).

With agents enabled, a session needs `read` and `share` on `org:` to merge workspace entities or undo a merge, even when `curation.direct_writes` is off. A trusted program can merge with a user scope. The shared `Scope("")` needs that switch and wide scopes cannot perform the direct merge. With agents off, a session needs `write` on the selected partition ([ADR 0462](docs/adr/ADR/0462.md)).

## Identifiers and revisions

A restored copy inherits the store's origin. Use it for recovery and keep only one live store for each origin. The origin and public identifier name a memory across edits. Each revision records its parents and provenance. Concurrent statement heads share a conflict id. Search considers the searchable head, context exposes the conflict as metadata and lookup returns every visible head. A revision naming every head resolves the conflict ([ADR 0288](docs/adr/ADR/0288.md), [ADR 0300](docs/adr/ADR/0300.md)).

## Data flow

Explicit ingests validate ownership and batch contents, optionally embed text, then write through the store. The primary entities, statements and reasoning records carry stable identities and graph provenance where available. `remember()` stores messages. Opt-in write stages use `flush()` to derive facts, entities, relationships, summaries and judgments.

A scoped flush limits message processing and retention to the selection. With agents enabled, graph analyses still cover workspace entities and agent statements across spaces. A stage writes each completed unit together with its cursor. Configured call, input-token or time ceilings stop admission at work boundaries, and the caller can resume deferred work with the same scope. The public `engine` functions expose direct stage runs, cursor reset, scoped analyses and forget job recovery. A flush takes an expiring lease on each pending conversation and stage and on each analysis record for a user or space. It defers work another caller holds, then releases its own claims on exit. A whole-user forget hides the user and waits for other workers’ live claims before erasing progress. The existing local write barrier discards results from a cancelled flush on the same `Memory`. See [ADR 0231](docs/adr/ADR/0231.md) and [ADR 0349](docs/adr/ADR/0349.md).

The workbench tracks agent criteria and ontology revisions, verdicts, run sets and review decisions. A trusted worker runs requested skill jobs. Only published skills enter recall ([ADR 0451](docs/adr/ADR/0451.md)).

With agents enabled, a per-call `SpaceReader` applies space and conversation constraints to candidates, graph traversals, follow-up reads and evidence ids. A workspace review session can read across authorized conversations even when its session id differs from every run id. Reads combine eligible retrieval legs. `search()` exposes hits and leg reports, while `context()` assembles typed, sourced lines under a budget. Optional graph and learning features add stored data and context when selected.

## Who may erase

These rules apply to the online store with agents enabled. Session checks apply to the grants supplied by the application, including combinations beyond the ready-made sets.

| Erasure | Authority and extent |
|---|---|
| Whole user, `forget(Scope(user_id))` | Only the program holding the store, with no conversation, agent or team selected. Session `forget()` always names a conversation. |
| One conversation or message | A program selects the user's conversation. A session needs `forget` and `read` covering run content on `user:<id>` for `forget()`, `short_term.clear_session()` or `short_term.delete_message()`. Full read or `runs` suffices for the read. `numbers` alone cannot authorize it. |
| One memory or revision, `forget_memory` | The identifier must be visible to the scope or session. A session also needs `forget` on its actual space. Among the sets above, the two user sets qualify on their user, both workbench sets on agents and teams, and only `grants_workspace_admin` on `org:`. |
| Curated removal, `curation.remove` | A program uses `Scope.workspace()`. A session needs `read` and `forget` on each item's current `team:<id>` or `org:` before the batch can run. Removing the item includes its merged members and all revisions. Forgetting its entire identifier also removes the group. |
| Workspace `wipe` | A program uses `Scope.workspace()`. A session needs `read` and `forget` on `org:`. Only `grants_workspace_admin` supplies both as a ready-made set. |

A wipe deletes nodes bearing any library-owned label and their incident relationships in batches. It preserves the schema, origin, model evidence, erasure records, tombstones and withdrawals. It keeps agents, criteria and ontologies by default. A node bearing only foreign labels survives ([ADR 0450](docs/adr/ADR/0450.md)).

A program may also erase an agent's private memory with `Scope.agent(id)`. There is no whole-team forget. With agents off, `forget(Scope(""))` erases the shared partition. By default whole-partition jobs hide the partition, fence local writes and resume in batches. Conversation and message deletion run transactionally ([ADR 0236](docs/adr/ADR/0236.md)).

### What follows the source

Erasing a user, conversation or message follows the evidence into agent, team and workspace spaces without a separate `forget` grant there. The library checks each shared item, publication, merged member and skill version against its own remaining evidence. The library removes an unsupported publication and surviving members return to their original audiences. A retained statement that loses evidence also loses earlier revisions that could contain erased text. Surviving content can still quote the forgotten source ([ADR 0449](docs/adr/ADR/0449.md), [ADR 0468](docs/adr/ADR/0468.md)).

Whole-user erasure also removes explicit team statements for that user, even after corroboration or promotion. The library tracks workspace entity descriptions by agent and served user. Erasure removes affected contributions, reselects the surviving description and restores each relationship property from its last surviving writer. A conversation can have explicit contributions even without messages. Deleting a single message leaves those explicit contributions intact. Older contributions without a served user survive unless recorded evidence links them to the erasure ([ADR 0460](docs/adr/ADR/0460.md), [ADR 0457](docs/adr/ADR/0457.md)).

Recovery from an older graph snapshot can use a current store or a newer graph snapshot of the same origin to apply subsequent tombstones, withdrawals and whole-user erasures. A withdrawn publication can return only when the restored publication is provably newer. An earlier backup may still contain deleted messages or conversations. Coordinate other writers and manage external copies separately ([ADR 0289](docs/adr/ADR/0289.md)).

## Publication and withdrawal

With curation enabled, the scorer counts distinct source agents, users and conversations. Its default threshold sends eligible claims to review. A promotion keeps the identifier and changes the space and revision. Equivalent statements become hidden members of a workspace fact. A team decision moves only the selected memory. Publishing from a team to the workspace is an attributed human decision.

The private proposal preserves the previous binding. A demotion reverses one step and leaves a withdrawal. Redaction can empty prior revisions, so a demotion cannot recover the original text. Removing the curated item erases the entire group. See [ADR 0350](docs/adr/ADR/0350.md).

Skills follow a separate publication path. A session needs `read` on the current space and `share` on the destination to publish. Inspecting draft text additionally requires a `user:*` read covering runs. A trusted program publishes with `Scope.workspace()`. Require a person to review each draft in the application. The library accepts other principal kinds and does not verify that anyone reviewed the text.

## Local copies and delivery

The server selects a slice using the authenticated agent’s grants ([ADR 0352](docs/adr/ADR/0352.md)). Each refresh checks the originating store, agent, selection, schema, embedding settings, expiry and deletion records before replacing cached data in bounded transactions. A durable marker blocks ordinary reads and writes during an unfinished refresh. Journal delivery remains available, and applying the same or a newer valid file restarts the refresh. Offline authorization cannot grant access on the server. Local reads also exclude rejected children of otherwise accessible runs.

With the outbox enabled, one local transaction writes the graph changes, ownership metadata and an ordered journal entry. The client verifies the remote identity before sending a batch. The server rechecks the agent and current grants at delivery and records a receipt in the write transaction. A client may retry an interrupted delivery without replacing later content. The cache retains failures for explicit handling. See [ADR 0453](docs/adr/ADR/0453.md) and [ADR 0354](docs/adr/ADR/0354.md).

## Departures from the Open Memory Protocol draft

The workbench adopts selected concepts from the [runtime proposal at revision 2c4791f](https://github.com/The-AI-Disclosures-Project/Open-Memory-Protocol/blob/2c4791f06c1e93a1016ca0e038c874875357fe43/RUNTIME.md) ([ADR 0284](docs/adr/ADR/0284.md)). These differences matter when reasoning about who can see or erase content.

| Draft section | Library behavior | Safeguard | Explanation |
|---|---|---|---|
| §1.2 | The store keeps `session_id` as the conversation id. | The application vouches for the user. The library checks ownership and grants independently of the id. | [Session identity](docs/modules/ROOT/pages/explanation/scope-and-isolation.adoc) |
| §5.1 | An agent can learn across users. | A binding limits access to a user's agent items. Agent read alone cannot reveal them. | [Levels](docs/modules/ROOT/pages/explanation/scope-and-isolation.adoc) |
| §3.4 | Creating an implicit space confers no rights. | The application grants permissions explicitly. | [Agent spaces](docs/modules/ROOT/pages/explanation/memory-model.adoc) |
| §4.4 | Erasure follows content across spaces even where the caller lacks `forget`. | The library checks authority on the target, follows provenance and preserves independent support. | [Shared erasure](docs/modules/ROOT/pages/explanation/forgetting-and-retention.adoc#shared-erasure) |
| §§5.1–5.3 | Heads belong to the memory across spaces. | The store retains concurrent heads under one conflict id until a revision names them all. | [Revision history](docs/modules/ROOT/pages/explanation/changing-facts.adoc) |
| §5.1 and §5.2 rule 3 | Promotion moves the memory and may widen access beyond its narrowest source. | Privacy checks apply. Automatic promotion needs independent corroboration. Other promotions require approval. | [Curation](docs/modules/ROOT/pages/explanation/curated-memory.adoc) |
| §5.2 rule 3 | Extracted entities and relationships, corroborated facts and multi-user summaries can reach wider audiences than their inputs. | Separate databases isolate workspace graphs. Corroboration or review releases agent facts. Summaries stay with the agent and single-user summaries stay bound. | [Derived memory](docs/modules/ROOT/pages/explanation/memory-model.adoc) |
| §§5.1–5.3 | A skill has one current published version across spaces. | Only published skills enter recall. Withdrawing a workspace publication records its departure and returns it to its agent. | [Skill publication](docs/modules/ROOT/pages/explanation/memory-model.adoc#skill-publication) |
| §5.2 rule 3 | Publishing a skill distilled from several users' runs can reach agent or workspace readers who cannot read every source. | Require human review in the application. The library checks current-space read and destination share for a session, or `Scope.workspace()` for a program. | [Processing runs](docs/modules/ROOT/pages/explanation/write-and-read-paths.adoc) and [publication](docs/modules/ROOT/pages/explanation/memory-model.adoc#skill-publication) |

## Milestones

[GitHub milestones](https://github.com/neo4j-labs/agent-memory/milestones) track progress and [ADR 0222](docs/adr/ADR/0222.md) explains the sequence.
