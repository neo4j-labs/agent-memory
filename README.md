# neo4j-agent-memory (1.0 development)

Graph-native memory for AI agents, on Neo4j or on embedded Relate. An agent stores conversations, entities, facts, preferences, reasoning traces and decisions in a property graph, and reads them back as search hits or as a block of context sized to a token budget. It works with no model at all; an embedder adds vector search, and an LLM adds processing stages that turn raw messages into statements, entities and summaries. Models come from [neo4j-graphrag](https://github.com/neo4j/neo4j-graphrag-python).

**Coming from 0.8?** Python 1.0 is a rewrite under the same package name (`neo4j-agent-memory`) and import name (`neo4j_agent_memory`). An unpinned `pip install neo4j-agent-memory` selects the latest compatible stable release on PyPI. To try this rewrite, install from a checkout as shown below. See [Migrate from 0.8](docs/modules/ROOT/pages/how-to/migrate-from-0-8.adoc) and [how 0.8, the hosted service and 1.0 relate](docs/modules/ROOT/pages/explanation/hosted-service-and-0-8.adoc).

**Python 1.0 is unreleased.** The workbench lets you review agent runs, curate shared memory and sync local stores for offline work. The deterministic core runs on both engines and is tested against the [agent memory compliance kit](https://github.com/neo4j-labs/agent-memory-tck). The workbench, model-driven processing, extra context sections, retention and graph analytics are opt-in. Schema version 2 no longer carries a draft number.

The Python library offers asynchronous and synchronous APIs, memory tools, neo4j-graphrag integrations and separate LangChain and Pydantic AI adapters. The [TypeScript client](typescript/) targets the hosted Neo4j Agent Memory Service (NAMS) and has its own release cycle.

## Install

Use Python 3.11 to 3.14. Install this unreleased version from a checkout of the branch (`git clone --branch v1.0-graphrag-gds https://github.com/neo4j-labs/agent-memory.git`).

```bash
uv sync --extra relate        # or: pip install -e ".[relate]"
```

| Dependency | Why |
|---|---|
| `neo4j-graphrag` (>=1.24, <2), required | The model interfaces (`Embedder`, `LLMInterfaceV2`), ontology types and the `GraphRAG` integration. It brings the `neo4j` driver, numpy and scipy. |
| `graphdatascience` (>=2.4, <3), required | Declared for the Graph Data Science (GDS) features; it brings pandas and pyarrow. The core calls GDS through the store's own connection and does not import this client. |
| `relate-db` (>=1.2), the `relate` extra | Embedded Relate. On PyPI with prebuilt wheels for macOS, Linux (x86_64, aarch64) and Windows; this repository's `uv.lock` pins 1.2.0. |
| `httpx` (>=0.28, <1), the `nams` extra | The asynchronous HTTP client and sync transport. |
| `starlette` (>=0.47, <2) and `uvicorn` (>=0.30, <1), the `server` extra | A reference sync server for one workspace. |
| A model provider, optional | Whatever neo4j-graphrag's provider classes need, through its own extras, for example `pip install "neo4j-graphrag[openai]"`. |

Each store imports its engine when it is created. You can read `neo4j_agent_memory.__version__` or use `from neo4j_agent_memory import __version__` to get the installed distribution version without loading either engine or the optional HTTP packages. The wheel includes the `py.typed` marker so type checkers can use the library's annotations.

For hosted REST calls install the `nams` extra and import `MemoryClient` from `neo4j_agent_memory`. See the [optional HTTP client](docs/modules/ROOT/pages/how-to/connect-hosted-service.adoc).
For an agent synchronizing a local cache, `neo4j_agent_memory.nams.NamsRemote` implements
`neo4j_agent_memory.remote.MemoryRemote` over HTTP. The [reference sync server](docs/modules/ROOT/pages/how-to/run-reference-server.adoc)
accepts only identification, full slice export and ordered journal replay over a single store.
Keep bearer tokens behind TLS. Run `memory.flush()` yourself.

## Quickstart

This runs with no server, no model and no network. Embedded Relate is a graph database that runs inside the Python process and keeps its data in one file. The program stores two messages, finds them with `search`, whose hits each name the *legs* (the index searches, fulltext or vector) that found them, and assembles them with `context`.

<!-- readme-test -->
```python
import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    await memory.setup()  # creates the schema in an empty store, or checks an existing one

    chat = Scope(user_id="alice", conversation_id="trip-planning")
    await memory.remember(chat, [
        {"role": "user", "content": "I'm planning a trip to Lisbon in May. My budget is $6,200."},
        {"role": "assistant", "content": "Noted: Lisbon in May, with a budget of $6,200."},
    ])

    result = await memory.search("Lisbon budget", Scope("alice"), kinds=["message"])
    for hit in result.hits:  # best match first
        print(hit.legs, hit.item.content)
    # ('fulltext',) Noted: Lisbon in May, with a budget of $6,200.
    # ('fulltext',) I'm planning a trip to Lisbon in May. My budget is $6,200.
    print(result.skipped())  # the vector leg: skipped, no embedder is configured

    context = await memory.context("What is my budget for Lisbon?", Scope("alice"), token_budget=500)
    print(context.text)
    # [2026-12-03] user: I'm planning a trip to Lisbon in May. My budget is $6,200.
    #
    # [2026-12-03] assistant: Noted: Lisbon in May, with a budget of $6,200.

    await memory.close()


asyncio.run(main())
```

The same program on Neo4j 2026.x changes only the store: `Memory(Neo4jStore.connect("bolt://localhost:7687", auth=("neo4j", "<password>"), database="neo4j"))`, with `Neo4jStore` from `neo4j_agent_memory.stores`. That store creates its driver, and `memory.close()` closes it; `Neo4jStore(driver, database="neo4j")` takes an `AsyncDriver` you own instead and leaves closing it to you. Plain Neo4j is enough for everything that is on by default; the GDS plugin is needed only for the analytics features. `setup()` sizes the vector indexes from `embedding.dimensions` (1536 unless configured), so choose the embedding model before the first `setup()` on a store: a later mismatch raises `EmbeddingMismatchError` and changes nothing.

## Concepts

### Memory and the store

`Memory(store, embedder=None, config=None, read_only=False, *, llm=None, calls=None, clock=None)` is the one object a caller uses. It holds no global connection: it is given a store, which is the only thing that touches a database, and optionally an embedder, an LLM and a configuration.

Use `async with Memory(store) as memory:` to close the store when the block ends, even if it raises. Call `await memory.setup()` inside the block. For a Relate file shared across notebook cells, [close the previous memory before reopening the file](docs/modules/ROOT/pages/how-to/use-relate.adoc).

| Store | Backend | Notes |
|---|---|---|
| `RelateStore(path, *, read_only=False)`, or `await RelateStore.open(path, *, read_only=False)` from async code | Embedded Relate, one file | No server and no network. A writable open holds the file alone: another open, read-only or not, fails with `storage locked`; several read-only opens can be held together. No GDS, so the GDS features are unavailable. |
| `Neo4jStore.connect(uri, auth, database="neo4j", *, read_only=False)`, or `Neo4jStore(driver, database)` | Neo4j 2026.x or Aura, over Bolt | GDS is optional. The suites run against Neo4j 2026.10.2 in a container; Aura is not part of them. |

Both run the same Cypher (a portable subset with no APOC) against the same schema, version 2 (see `reference/schema-changelog.adoc`), which starts from the schema of the Neo4j Agent Memory Service (NAMS) and adds to it. Running the core inside NAMS as an engine service is planned. The operations on `Memory` are `async`, except for the `session()` factory. `neo4j_agent_memory.sync.SyncMemory` wraps a `Memory` for synchronous code.

### Scope

Pass a `Scope(user_id, conversation_id=None, workspace_id=None, agent_id=None, team_id=None)` to each operation, or bind the caller and conversation with `memory.session(SessionContext(...))`.

- User, agent and team ids cannot contain `*`. Colons, spaces and non-Latin text are allowed. Use the [named grant sets](docs/modules/ROOT/partials/grant-sets.adoc) to build grants from ids.
- With the default configuration, each user has a partition. `Scope("")` selects the shared partition.
- A `conversation_id` selects a conversation for messages, runs and traces. Message search and `list_traces` stay in that conversation. Facts, preferences and entities can span conversations. With agents off, trace search and recall span conversations too. With agents on, the selected conversation limits trace retrieval unless a wide grant allows run text across users.
- The store's database isolates workspaces. The `workspace_id` property is metadata.

Set `agents.enabled` to `True` to work across spaces. A user scope can then name an agent and a team. Statements default to personal. Use `level="agent"` for a fact or decision bound to the user, or `level="team"` for a fact, preference or decision shared with the team. A team write requires an end user and a team. New entities are shared across the workspace. Existing personal entities remain personal.

With agents on, `Scope("")` reads only the workspace's shared memory. `Scope.agent("a")` reads across the agent's runs with numbers-only access to user data. `Scope.workspace()` can read run text across users but does not grant access to personal statements. A user-bound agent session cannot read agent records, success criteria or assigned ontology revisions with its ordinary grants.

With agents enabled, set `distill.prompt` to `distill-v3` when using distillation. The worker keeps statements about the speaker personal. A domain fact that two users corroborate becomes readable by that agent’s other users. Shared entity descriptions retain one contribution per agent. Set `agents.max_items_per_day` to limit agent statements and contributions per agent per UTC day.

With `agents.enabled` and `curation.enabled`, `flush()` compares agent memories across runs. Inspect `memory.review.pending(Scope.workspace(), kind="promotion")` and pass the proposal id to `review.decide` with `"promote"` or `"reject"`. Approval requires read access to all supporting items. When `wordings_differ` is true, choose a member id with `wording=` or edit the sentence with `text=` and identify the editor through the session or `by=`. The default threshold of 1.01 keeps every promotion under human review. Promotion widens access to the item's content. A domain fact can still contain personal details. Configure `curation.redact` to process text before publication and skill drafts before storage. Direct workspace writes require a separate switch, `curation.direct_writes`, and a session needs `write` on `org:`. They bypass review and redaction.

Request draft skills with `memory.skills.distill(Scope.agent("a"))` and run the job with `engine.run_stage(memory, "skills", Scope.agent("a"), [job.id])`. Check `memory.skills.job` for progress. A workspace reviewer can inspect the draft with `memory.skills.get` and `memory.skills.list`, then call `publish` with an `agent` or `workspace` audience. Only published skills appear in `memory.skills.recall`. `check_drift` checks later tool results. `unpublish` stops recall. The [skill guide](docs/modules/ROOT/pages/how-to/distill-skills.adoc) describes the grants and selection rules. `learn()` requires agents to be disabled.

### Sessions

An application can bind the user and conversation once with `session = memory.session(context)`.
Build a `SessionContext(session_id, user_id, agent_id, origin, principal, grants=(), team_id=None, consent=None)` in your application.
The `origin` names the store. The `Principal(id, kind)` identifies the human, agent or system acting for the user.
Each `Grant(space, permission, part=None)` records a permission supplied by your application.
For example, with `context.session_id` set to the conversation id, `await session.remember(messages)` stores messages there and `await session.forget()` erases that conversation only.
The same context works with `SyncMemory.session()`, memory tools and both framework adapters.
Authenticate the caller and choose grants in your application. The library checks the store origin when binding the session and enforces permissions on each operation. A session supplies the scope and reviewer identity. It rejects overrides such as `scope` and `by`. Where a workbench method accepts `agent_id`, that argument selects the target of the operation. The actor stays bound to the session.

The following example registers an agent from a trusted program, then records a run as that agent serving Alice.

<!-- readme-test -->
```python
import asyncio

from neo4j_agent_memory import Memory, MemoryConfig, Principal, Scope, SessionContext
from neo4j_agent_memory.spaces import grants_user_agent
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    config = MemoryConfig().with_values({"agents.enabled": True})
    memory = Memory(await RelateStore.open("memory.rl"), config=config)
    try:
        await memory.setup()
        await memory.agents.create(Scope.workspace(), "travel", name="Travel")
        session = memory.session(SessionContext(
            session_id="trip", user_id="alice", agent_id="travel", origin=memory.origin,
            principal=Principal("travel", "agent"), grants=grants_user_agent("alice", "travel"),
        ))
        await session.runs.start(task="Plan a trip")
        await session.remember([{"id": "trip-1", "role": "user", "content": "Let's go to Lisbon."}])
        run = await session.runs.complete(success=True)
        assert (run.id, run.user_id, run.agent_id) == ("trip", "alice", "travel")
        assert run.success and run.message_count == 1
    finally:
        await memory.close()


asyncio.run(main())
```

Use the [session grant sets](docs/modules/ROOT/partials/grant-sets.adoc) as starting points. A write includes read. Sharing and forgetting are separate permissions. For example, a team read grant lets Alice see team statements. A team write also needs `team_id` on the session and write permission on that team.

### Three tiers

| Tier | Give `Memory` | What it adds |
|---|---|---|
| No models | nothing | Storage of everything a caller writes explicitly; fulltext search; a context of message excerpts. No API key, no network. |
| An embedder | `embedder=`: any neo4j-graphrag `Embedder`, with `embedding.dimensions` set to its vector size and `embedding.model` to its name, which the store records | Embeddings on every write; a vector leg in `search` and `context`; vector matching in `reasoning.get_similar_traces` and `recall_traces` beside their keyword search. |
| An LLM | `llm=`: any neo4j-graphrag LLM with structured output, or a mapping from model names to LLMs | The write stages that `flush()` runs, and `learn()`, once they are switched on. |

### The write path and the read path

`remember()` stores messages and never calls an LLM; with an embedder it embeds them. Processing is a separate, resumable step run by `flush(scope=None)`, made of *write stages*: each stage (distill, extract, resolve, reconcile, summarize, outcome) reads the messages it has not yet processed and writes what it derives, such as statements, entities or summaries. `flush()` runs every enabled stage, records their progress in the graph and returns when nothing is pending, a ceiling stops the call, or a peer holds the remaining work. Calling it again resumes from the recorded progress. A user scope selects that user’s conversations and retention. A conversation scope processes only that existing conversation and reports deferred analyses. With agents off, graph analyses are per user and `Scope("")` selects shared memory. With agents on, graph analyses cover workspace entities and agent statements. An omitted or `None` scope processes the whole store. With the default configuration every stage is off and `flush()` returns an empty `FlushResult` at once.

With agents enabled, `flush()` also runs [requested skill jobs](docs/modules/ROOT/pages/how-to/distill-skills.adoc) between the message stages and analyses. A scope naming an agent selects its jobs. A user or shared scope without an agent selects none. An unscoped flush selects all jobs. The wide scopes `Scope.agent(id)` and `Scope.workspace()` process only jobs, for the selected agent or for all agents respectively. The worker claims each pending job once, including when racing `engine.run_stage()`. Without a usable model, a flush leaves jobs pending and reports their count in the `skills` stage notes.

`search()` runs a fulltext leg and, with an embedder, a vector leg for each kind asked for, merges the legs rank by rank, and reports every leg that could not run. `context()` uses the same legs, assembles what they find into named sections within a token budget, and renders them as text. Neither calls a model beyond embedding the query.

```mermaid
flowchart LR
    W1["remember()"] -->|messages| G[("Graph store")]
    W2["flush()"] -->|"enabled stages only"| G
    G --> L["Legs per kind: fulltext, vector"]
    L --> S["search(): hits and leg reports"]
    L --> C["context(): sections within a token budget"]
```

### Kinds of memory

| Kind | Stored as | Written by | Read by |
|---|---|---|---|
| Short-term: conversations and messages | `Conversation`, `Message` | `remember`, `short_term.add_message(s)` | `search`, `context`, `short_term.get_conversation` |
| Long-term: entities and their relationships | `Entity`, a typed relationship or `RELATED_TO` | `long_term.add_entity`, `add_relationship`; the extract stage | `search(kinds=["entity"])`, `long_term.get_related_entities` |
| Long-term: facts and preferences | `Statement:Fact`, `Statement:Preference` | `long_term.add_fact`, `add_preference`; the distill stage | `search(kinds=["fact", "preference"])`; the Statements and Instructions sections of `context` |
| Reasoning: traces, steps and tool calls | `ReasoningTrace`, `AgentStep`, `ToolCall`, `Tool` | `reasoning.*`, the `traced` decorator, the trace tools | `reasoning.list_traces`, `get_similar_traces`, `recall_traces`; the Traces section |
| Reasoning: decisions | `Statement:Decision` | `reasoning.record_decision`; the distill stage | `reasoning.get_precedents` |
| Procedural: skills and policy rules | `Skill`, `SkillVersion`, `SkillStep`, `SkillComponent`, `Statement:Rule` | `learn` | `recall_procedures` |
| Workbench skills | `DistillationRun`, `Skill`, `SkillVersion` | `skills.distill`, the skills stage and `skills.publish` | `skills.list`, `skills.get`, `skills.recall`, the Skills section of `context` and `memory_context` |
| Summaries | `Observation`, `Reflection`, `Community` | the summarize and communities stages | the Outline and Communities sections |

The default configuration stores explicit writes. Enable processing, optional context sections and the workbench as needed.

### What is on by default

| On by default | Off by default, each behind its own value |
|---|---|
| Storing messages, entities, relationships, facts, preferences, traces and decisions as the caller writes them | The write stages: `distill.enabled`, `extract.enabled`, `resolve.enabled`, `reconcile.enabled`, `summarize.enabled`, `outcome.enabled` |
| Fulltext search, and vector search when an embedder is given (`search.fulltext`, `search.vector`) | `learn.enabled`: skills distilled from traces |
| `context()` with one section, `excerpts`: the top 20 messages of the search, oldest first | The other context sections: `context.instructions`, `skills` (on with agents), `statements`, `entities`, `timeline`, `traces`, `contradictions`, `outline`, `communities`, `paths`, `guidance` |
| `forget`, `delete_message`, read-only mode, schema setup and checks | Graph legs and steps, most of them needing GDS: `context.pagerank_leg`, `context.spread_leg`, `communities.enabled`, `salience.enabled`, `structural.enabled`, `path_embeddings.enabled`, `link_prediction.enabled`, `betweenness.enabled` |
| | Workbench spaces, runs, workspace review, ontologies and skill jobs require `agents.enabled`. |
| | Publication review uses `curation.enabled`. Direct workspace writes require `curation.direct_writes`. Both require `agents.enabled`. |
| | Embedded caches use `local.enabled` with `agents.enabled`. Sending offline writes also requires `outbox.enabled`. |
| | Retention, which demotes and archives old or covered memory without deleting it: `retention.enabled` |

The values on the right are built and tested with fake models; none is on in `MemoryConfig`'s defaults. One class runs a stage whatever these values say: `MemoryEntityResolver` (under "With neo4j-graphrag").

## Architecture

```mermaid
flowchart TB
    callers["Callers: agent frameworks, adapters, compliance kit"]
    facade["Memory: the verbs, and the short_term, long_term, reasoning and retention namespaces"]
    stages["Stages: the write stages run by flush(), and search legs, fusion and context assembly"]
    models["Models: a neo4j-graphrag Embedder and LLM, both optional"]
    analytics["Analytics: GDS calls through the store's connection, Neo4j only, optional"]
    store["Store: the GraphStore protocol, with Neo4jStore and RelateStore"]
    callers --> facade --> stages
    stages --> models
    stages --> analytics
    stages --> store
    analytics --> store
```

Each layer depends only on the ones below it. The store protocol is four methods (`read`, `write`, `write_batch`, `close`); both shipped stores also declare `read_only` and `fulltext_limits()`. A store that does not declare `read_only` is writable. Whole-user `forget()` uses bounded, resumable jobs by default. For a custom store that only supports transactional deletion, set `forget.batch_nodes` to `None`. One without `fulltext_limits()` gets the default limit of 1,024 terms and 1,024 distinct terms on every index.

## Data model

The diagram shows the main node labels and relationships in schema version 2. The default configuration can write the solid lines and plain nodes. Dashed nodes and dotted links require optional features.

```mermaid
flowchart LR
    Conversation -->|HAS_MESSAGE| Message
    Message -.->|MENTIONS| Entity
    Entity -->|"typed relation or RELATED_TO"| Entity
    Statement["Statement: Fact, Preference, Decision, Rule"] -->|ABOUT| Entity
    Statement -.->|EXTRACTED_FROM| Message
    Statement -.->|SUPERSEDED_BY| Statement
    Conversation -->|HAS_TRACE| ReasoningTrace
    ReasoningTrace -->|HAS_STEP| AgentStep
    AgentStep -->|USED_TOOL| ToolCall
    ToolCall -->|INSTANCE_OF| Tool
    Conversation -.->|HAS_OBSERVATION| Observation
    Skill -.->|HAS_VERSION| SkillVersion
    SkillVersion -.->|DISTILLED_FROM| ReasoningTrace
    classDef optional stroke-dasharray: 5 5
    class Observation,Skill,SkillVersion optional
```

With the default configuration, `ABOUT` is written only by `reasoning.record_decision(entities=...)`; `add_fact` and `add_preference` write none, and the write stages add more. The write stages also add `EXTRACTED_FROM` and `MENTIONS`, and reconciliation the `SUPERSEDED_BY` and `CONTRADICTS` links between statements. Property names in the store are camelCase (NAMS's), Python names snake_case. The executable schema is `src/neo4j_agent_memory/schema/v2.py`, declared as a difference from version 1's `v1.py`: a uniqueness constraint on the key of every label the library writes, and the indexes that remove a scan. Its history is `src/neo4j_agent_memory/schema/CHANGELOG.md`.

## API

Everything here is exported from `neo4j_agent_memory` unless a module is named.

### Verbs

| Call | Returns | What it does |
|---|---|---|
| `setup()` | `SchemaStatus` | Creates the current schema (version 2) in an empty store, or verifies one. On a writable store it also records an unrecorded embedding model and creates constraints for additional types in `long_term.allowed_relations`. Raises `UpgradeRequiredError` (a store at another version or draft, or one NAMS provisioned), `EmbeddingMismatchError`, `SchemaError` (a stored user, agent or team id containing `*`, a missing node key or a missing or failed schema object) or `ReadOnlyError` (a read-only `Memory` over an empty store). |
| `reset()` | `None` | Drops the library's schema and deletes its data, including workbench records, to [start over with new embedding settings](docs/modules/ROOT/pages/how-to/choose-embedding-dimensions.adoc#reset). Keeps the store origin, model evidence, erasure records, tombstones and withdrawals. Requires exclusive application access. Sessions cannot reset the store. |
| `session(context)` | `neo4j_agent_memory.session.MemorySession` | Bind the scoped operations to a `SessionContext`. The factory is synchronous. |
| `remember(scope, messages)` | `list[Message]` | Stores messages in the scope's conversation, creating it on first use. Each is a mapping with `role` (`user`, `assistant`, `system` or `tool`) and `content`, and optionally `metadata`, `created_at` (timezone-aware), `id`, `after_step_id` and `token_count`. |
| `flush(scope=None)` | `FlushResult` | Runs enabled write stages in the selected user, conversation or shared scope until drained or deferred by a ceiling or another worker’s lease. `None` selects the whole store. A conversation scope only reports per-user after-pass analyses. With agents enabled, also runs pending skill jobs as described above. Raises `ProcessingError`, carrying the result, after doing what it can. |
| `search(query, scope, *, kinds=("message", "fact", "preference", "entity"), k=10, threshold=None)` | `SearchResult` | Hits per kind, each with the legs that found it and their scores. `"trace"` is also a kind. |
| `lookup(scope, identifier, *, rev=None, origin=None)` | `list[LookupResult]` | Reads each visible head or one held revision. Missing, forgotten and unreadable memories all raise `NotFoundError`. |
| `context(query, scope, token_budget=None)` | `Context` | The memory relevant to `query`, in named sections, rendered as `text`, within `token_budget` estimated tokens. |
| `learn(scope)` | `FlushResult` | With agents off, distils skills from completed traces when `learn.enabled` is on. Pass a scope without a conversation. A session needs write access to its user’s space and learns across that user’s conversations. With agents on, this raises `ConfigError` even when learning is disabled. Use `skills.distill` instead. |
| `recall_procedures(task, scope, k=3, char_budget=None)` | `Context` | The learned skills and policy rules that fit `task`. |
| `recall_traces(task, scope, k=3, char_budget=None)` | `Context` | The user's past runs most similar to `task`, successful ones first. An embedder adds vector matching to keyword search. |
| `forget_memory(scope, identifier, *, reason, rev=None, by=None)` | `None` | Forgets a memory or a single revision. The store retains a content-free tombstone. |
| `forget(scope, *, reason="user_request", by=None)` | `None` | Deletes a conversation in one transaction. Forgetting a whole user runs as a bounded, resumable job by default. With agents enabled, a program can also erase an agent's private memory with `Scope.agent(id)`. |
| `counts(scope)` | `Counts` | Counts library nodes excluding `PipelineMeta`, relationships between library nodes and library indexes. Requires agents and a workspace scope or a session with `share` on `org:`. |
| `wipe(scope, *, keep_workbench=True)` | `int` | Deletes nodes with any [library label](docs/modules/ROOT/pages/reference/graph-schema.adoc#labels) and their relationships in batches. Returns the number of nodes removed. Requires agents and a workspace scope or a session with both `read` and `forget` on `org:`. Keeps agents, criteria and ontologies by default. |
| `close()` | `None` | Closes the store. |

After `setup()`, `memory.origin` identifies the store. Facts, preferences, decisions and entities expose a public `identifier` alongside their original `id`, and a `rev` for the current content. An edit keeps the identifier and changes the revision.

Each `LookupResult` contains the memory in `item`, its revision and parents, and the writer in `provenance`. Explicit writes can supply `by` from a program. A session uses its own principal. Search returns the searchable head when two edits conflict. Use `lookup` to see all visible heads and their common conflict id. With agents on, `ContextLine.conflict_id` carries that id as metadata without adding the alternate text to the prompt.

A deletion reason is one of `user_request`, `legal`, `retention_expiry` and `error`. A user's erasure also removes memories supported only by that user in other spaces. Memories still supported by others can retain text from the deleted sources. The store keeps deletion records, including the local space key and the user id on a whole-user erasure.

The package also exports `setup(store, config)` and `migrate(store, config)` as functions; `migrate` moves a store forward to the current schema version, a version 1 store and a store NAMS provisioned included, and is never run implicitly. Existing version 2 stores without the review or erasure indexes need an explicit `migrate(store, config)` to fill in review item ids or proposal support links and add the missing indexes. Stop writers, take a native backup and retry with the same configuration if interrupted. Earlier version 2 drafts require rebuilding the store. Migration checks for duplicate node and relationship keys before writing, including keys it would derive. Pass `convert_judgements=True` to `migrate` to create verdicts from stored conversation judgements. Shared records become workspace memory without curation. Every write through a `Memory` into a store with no schema record, or one at another schema version or draft, is refused before anything is written. Identifier lookup, graph snapshots, slice export and slice import also require a current store. Other reads can still run. A search needs its indexes.

### Individual stages, analyses and forget jobs

Import `neo4j_agent_memory.engine` explicitly for these coroutine functions. Each takes a writable `Memory`.

| Call | Returns | What it does |
|---|---|---|
| `run_stage(memory, stage, scope, message_ids)` | `StageReport` | Runs a message stage over explicit messages in one conversation without moving a cursor. The outcome stage cannot run this way. For `"skills"`, pass the agent scope and the distillation job ids. For `"curation"`, pass the scope to reconsider with no message ids. |
| `reset_stage(memory, stage, scope)` | `int` | Deletes the named stage's cursors in a conversation, user or shared scope, and returns how many were deleted. |
| `run_analysis(memory, step, scope)` | `StageReport` | Runs one enabled analysis with the same scope and currentness rules as `flush()`. Pass a scope without a conversation. With agents on, graph analyses cover workspace entities and agent statements. |
| `reclaim(memory)` | `int` | Finishes every pending whole-user forget job and returns how many it finished. |

The [flush guide](docs/modules/ROOT/pages/how-to/flush.adoc) shows the stage functions; the [forget guide](docs/modules/ROOT/pages/how-to/forget-and-delete.adoc) explains pending jobs and reclamation.

### Namespaces

The namespaces use the compliance kit's method names. The signatures below give the main parameters; the docstrings in `src/neo4j_agent_memory/memory.py` give the rest.

`memory.short_term`: conversations and messages.

- `add_message(scope, role, content, *, metadata, created_at, message_id, session_id, after_step_id, token_count)`, `add_messages(scope, messages, *, session_id)`
- `get_conversation(scope, *, limit=None)`, `list_sessions(scope, *, limit=100)`
- `search_messages(scope, query, *, limit=10, threshold=None)`
- `delete_message(scope, message_id, *, reason="user_request", by=None)`, `clear_session(scope)`

`memory.long_term`: entities, relationships, facts and preferences in the spaces accessible to the caller.

- `add_entity(scope, name, entity_type, *, description)`, `get_entity(scope, entity_id)`, `get_entity_by_name(scope, name)`, `search_entities(scope, query, *, limit=10)`
- `add_relationship(scope, source_id, target_id, relationship_type, *, properties)`, `get_related_entities(scope, entity_id, *, relationship_type, depth=1)`, `merge_duplicate_entities(scope, source_id, target_id, *, canonical_name)`
- `add_fact(scope, subject, predicate, obj, *, statement_id, level=None)`, `search_facts(scope, query, *, limit=10)`
- `add_preference(scope, category, preference, *, context, statement_id, level=None)`, `search_preferences(scope, query, *, category, limit=10)`

`memory.reasoning`: traces and decisions.

- `start_trace(scope, task, *, session_id, trace_id, started_at)`, `add_step(scope, trace_id, *, thought, action, observation, step_id, created_at, influenced)`, `record_tool_call(scope, step_id, tool_name, arguments, *, result, status="success", duration_ms, error, tool_call_id, created_at)`, `complete_trace(scope, trace_id, *, outcome, success, completed_at)`
- `get_trace_with_steps(scope, trace_id)`, `list_traces(scope, *, limit=100)`, `get_tool_stats(scope, tool_name=None)`, `get_similar_traces(scope, task, *, limit=5, success_only=True)`
- `record_decision(scope, *, chosen, alternatives, reason, text, outcome, based_on, entities, rules, precedent, trace_id, decision_id, level=None)`, `set_decision_outcome(scope, decision_id, outcome)`, `get_precedents(scope, situation, *, k=5)`

The ids and times a caller may supply (`trace_id`, `step_id`, `tool_call_id`, `statement_id`, `started_at`, `created_at`, `completed_at`) default to `None`, meaning the library makes them. An id the scope already holds with the same values returns the stored record and writes nothing; with other values it raises `IdConflictError`; one another user holds raises `ScopeError`. An id is text of at most 1,024 characters. `status` takes a `ToolCallStatus` or its string value. `get_tool_stats` and `list_traces` narrow to the scope's conversation when it names one.

`memory.retention`: the audit and undo of retention, which deletes nothing.

- `archived(scope, *, states=("archived", "demoted"), kinds=("message", "statement", "observation"), limit=100)`, `reinstate(scope, ids)`, `release(scope, ids)`, `clear(scope)`

A relationship type on `long_term.allowed_relations` (by default NAMS's eight: `WORKS_AT`, `FOUNDED_BY`, `LIVES_IN`, `LOCATED_IN`, `MEMBER_OF`, `SUBSIDIARY_OF`, `PARTICIPATED_IN`, `KNOWS`) is written as that type; any other is written as `RELATED_TO` with the name in `predicate`.

### Workbench namespaces

Set `agents.enabled` to use the workbench. With agents off, only personal entity-pair review is available here. Use `await memory.review.pending(Scope("alice"))` and `await memory.review.decide(Scope("alice"), item.id, "confirm")` or `"reject"`. Both entities must belong to Alice. A session needs full user read access to list pairs and user write permission to decide.
A program can pass a scope directly. For sessions the same methods use the bound identity and grants and omit the scope argument.

| Namespace | Methods | Access |
|---|---|---|
| `memory.agents` | `create`, `update`, `get`, `list`, `criteria`, `delete` | Workspace share permission manages agents. Reading a record or criteria requires an agent read and a wide user read. Retirement reserves the id and returns runs to Unassigned. |
| `memory.runs` | `start`, `complete`, `get`, `list`, `assign` | A user records a run in one conversation. The workspace can reassign runs. Agent-wide listings omit user text. |
| `memory.runs` | `stats`, `daily`, `markers`, `add_marker`, `tool_usage`, `tool_gaps`, `unmet_criteria`, `step_vocabulary`, `similar`, `observations` | A wide agent reader gets numbers, tool names and criteria. Reading actions, run text or observations requires access to the runs' text. |
| `memory.verdicts` | `record`, `request_judge`, `list`, `effective`, `state` | A human verdict requires share permission on the run's user space. Enable `outcome.runs` for `flush()` to process requested judgements. |
| `memory.run_sets` | `create`, `list`, `get`, `compare`, `export` | Freeze ids from one agent. A comparison uses the current surviving runs. JSON Lines export requires text access to every member. |
| `memory.review` | `pending`, `history`, `counts`, `decide`, `decide_many`, `unmerge`, `release`, `remove_by_agent` | [Review entity pairs](docs/modules/ROOT/pages/how-to/review-entity-pairs.adoc) with `read` and `share` on `org:`. Releasing a bound statement also requires access to that statement. |
| `memory.curation` | `promote`, `demote`, `remove`, `demote_by_agent` | [Manage shared memory](docs/modules/ROOT/pages/how-to/curate-organizational-memory.adoc) with `curation.enabled`. Pass internal item ids. |
| `memory.ontologies` | `list`, `get`, `revisions`, `create`, `revise`, `assign`, `set_default` | Workspace reviewers can [manage ontologies](docs/modules/ROOT/pages/how-to/ontologies-per-agent.adoc). Agent-wide readers see assigned revisions. |
| `memory.skills` | `distill`, `job`, `list`, `get`, `check_drift`, `recall`, `publish`, `unpublish` | [Distill and review skills](docs/modules/ROOT/pages/how-to/distill-skills.adoc). Requests require a usable structured-output model and an active agent or the Unassigned bucket. Both jobs and `learn()` require a successful trace per family. Set `learn.judged_outcomes=True` to count a current judged success when the caller left the outcome unset. Publication requires read access to the current space and share permission on the destination. Withdrawal requires both on the current space. |

### Offline work

An application can [pull a slice and push offline work](docs/modules/ROOT/pages/how-to/pull-and-push.adoc) with a separate embedded Relate store. The [local store guide](docs/modules/ROOT/pages/explanation/local-stores-and-sync.adoc) explains what a slice includes and how refresh and expiry affect it.
Enable `agents.enabled` on both stores. On the cache, also set `local.enabled` and, before writing anything you want to send, `outbox.enabled`.
The server can use either backend. A local store has a separate origin. Keep the database and slice files on protected storage because they can contain personal text.

| Call | What it does |
|---|---|
| `memory.slices.export(agent_id, principal=..., grants=..., users=..., path=...)` | Export for an authenticated agent. Supply its current grants and a matching agent principal. |
| `session.slices.export(users=..., path=...)` | Write the authenticated agent's selection. Grants bound the selection, including pinned records. |
| `cache.slices.apply(path)` | Validate and replace a cache from a file. This does not send local operations. |
| `cache.outbox.pending()` | List pending operations in sequence order without sending them. The entries include local arguments that may contain personal data. |
| `cache.outbox.push(remote)` | Deliver pending operations in sequence. Check the response for rejections and blocked work. |
| `cache.slices.pull(remote, users=...)` | Deliver pending operations when journalling is enabled, then request and apply a fresh selection. |
| `cache.outbox.rejected()`, `retry(ids)`, `discard(ids)` | Inspect failed operations, queue them again or discard them locally. These ids identify journal entries. |

The file carries a SHA-256 checksum over its records. Use a trusted channel to authenticate its source.
An export naming users requires a writable `Memory` and a writable store that implements or delegates `write_guarded`. Unnamed exports remain available on read-only and four-method stores.
Upgrade all writers together. An erasure admitted during selection or staging makes export raise `VisibilityError` without replacing the destination. During publication, whole-user erasure raises `ConflictError` before admission. Retry after publication or [recovery](docs/modules/ROOT/pages/how-to/pull-and-push.adoc#recover-publication).
Local sessions are limited to their slice. The server checks grants again on replay.
Local entity creation is journalled when the outbox is on. Whole-user erasure requires an online store.
Expiry purges personal nodes. The journal can still contain unsent personal data.
A lost response is safe to retry. After the seven-day default lifetime expires, the cache refuses ordinary operations until refreshed. Both `pending()` and `rejected()` raise `LocalStoreError` during that time.
Use [the file example](docs/modules/ROOT/examples/local-stores/refresh.py) or [the in-process delivery example](docs/modules/ROOT/examples/local-stores/deliver.py) to try the workflow without an HTTP service.
The optional [hosted client](docs/modules/ROOT/pages/how-to/connect-hosted-service.adoc) and [reference server](docs/modules/ROOT/pages/how-to/run-reference-server.adoc) use the `nams` and `server` extras respectively. The reference server exposes only sync routes. The hosted client supports conversations and the available `MemoryAPI` operations. Unsupported routes raise `NotImplementedError`.

### Results

All results are frozen dataclasses.

| Type | Returned by | Main fields |
|---|---|---|
| `Counts` | `counts` | Nodes, relationships, indexes and totals by label |
| `SliceInfo` from `neo4j_agent_memory.slices` | `slices.export` on a server or session, `slices.apply`, `slices.pull` | Origin, selected spaces and users, lifetime, record counts, withdrawn ids and any preceding push report |
| `PushReport` from `neo4j_agent_memory.outbox` | `outbox.push` | Counts of applied, duplicate, rejected and blocked operations, plus the failed entries |
| `JournalEntry` from `neo4j_agent_memory.outbox` | `outbox.pending`, `outbox.rejected`, `PushReport.failures` | Operation id, sequence, scope, arguments, timestamp, state and rejection reason |
| `LookupResult`, `Provenance` | `lookup` | Memory, origin, revision, parents, conflict and writer |
| `ReviewItem`, `ReleaseResult` | `review` | Entity match or promotion proposal and decision, or released and skipped ids |
| `Ontology`, `OntologyRevision` | `ontologies` | Schema, revision number and author |
| `DistillJob`, `SkillInfo` | `skills` | Job status or skill version, space, coverage, drift and visible steps |
| `Run`, `RunSummary`, `TranscriptItem`, `Page` | `runs` | Conversation id and agent, start and completion, transcript, counts, stage states, verdict and continuation cursor |
| `Agent`, `CriteriaRevision` | `agents` | Status, criteria history and expected tools |
| `CriterionResult`, `Verdict` | `verdicts` | Source, value, score, rationale and criterion results |
| `AgentStats`, `DayPoint`, `Marker`, `ToolUsage`, `ToolGap`, `UnmetCriterion`, `RunObservation` | `runs` | Counts, rates, events and observations |
| `RunSet`, `RunSetMetrics`, `RunSetComparison` | `run_sets` | Surviving members, numbers for each side and changes |
| `Message`, `Conversation` | `remember`, `short_term` | `id`, `role`, `content`, `created_at`, `metadata`; a conversation's `messages` and `message_count` |
| `Entity`, `Relationship`, `Fact`, `Preference` | `long_term` | `Entity.aliases` and `merged_into`; `Relationship.type`, `predicate` and `name` |
| `Trace`, `Step`, `ToolCall`, `ToolStats`, `Decision` | `reasoning` | a trace's `steps`, a step's `tool_calls`, a tool call's `status` (a `ToolCallStatus` value: `pending`, `success`, `failure`, `error`, `timeout` or `cancelled`), a decision's `chosen` and `alternatives` |
| `SearchResult`, `Hit`, `LegReport` | `search`, the `search_*` methods, `reasoning.get_precedents` | `hits` (each with `kind`, `id`, `item`, `scores` and `legs`), `legs`, `skipped()`, `crowded()`; each leg report's `status`, `reason`, and the flags `crowded` (a keyword leg that may have missed matches because other rows filled its page) and `cut` (its query was cut at the term limit), which are for the application and are kept out of the memory tools, the adapters and `context()` text |
| `Context`, `ContextSection`, `ContextLine` | `context`, `recall_*` | `text`, `sections`, `tokens`, `sources`, `section(name)`; each line's `text`, `kind` and `sources`, the ids of the stored items behind it |
| `FlushResult`, `StageReport` | `flush`, `learn` | `stages`, `complete`, `deferred`, `held`, `stage(name)`, each report's `windows`, `model_calls`, `written` and `failed`, and `elapsed_seconds` on both results |
| `Retained` | `retention.archived` | an item's retention `state`, `reason` and `policy` |
| `SchemaStatus` | `setup`, `migrate` | `version`, `action` (`created`, `verified`, ...), the embedding model and dimension recorded in the store |

`FlushResult.elapsed_seconds` measures the whole flush. `StageReport.elapsed_seconds` sums the time spent in that stage across passes. Direct `run_stage` and `run_analysis` reports also include durations. Untimed work, including `learn()`, has `None`. Equality ignores both fields.

The [flush guide](docs/modules/ROOT/pages/how-to/flush.adoc) lists the fields on `neo4j_agent_memory.write` records. Each completed stage and call logs at `INFO`. Each recorded failure logs at `WARNING` with its stage and error type. Records at all levels exclude user and conversation IDs, raw errors, stored text, prompts, replies and hook data.

### Errors

Store, schema, configuration and processing errors are `AgentMemoryError`s. A call with an invalid argument (an unknown role, a missing `conversation_id`, a bad `limit`) raises a plain `ValueError` or `TypeError`. Errors from the Neo4j driver or relate-db reach the caller unchanged. Every error class is exported.

| Error | Raised when |
|---|---|
| `ConfigError` (also a `ValueError`) | A configuration value is invalid or unknown, a required hook is missing, or a stage cannot run with the models given. |
| `StaleError` (a `ConflictError`) | An item, revision or its evidence changed. Catch this first, refresh the data and retry only if the action still applies. |
| `ConflictError` (also a `ValueError`) | Stored state prevents the operation, for example an agent was deleted. Whole-user erasure blocked by slice publication can be retried after publication or recovery. |
| `HookError` (also a `ValueError`) | Check `hook` for the configuration name. Fix the redaction function so it returns text. The error omits the hook's exception and data. |
| `VisibilityError` | The operation requires another permission or a different scope. A failed grant check sets `permission`. `space` gives an already known key or pattern, a safe kind, or `None`. Both fields default to `None`. An unreadable id gives the same result as a missing id. |
| `QuotaError` | An agent exceeds its configured daily limit. |
| `LocalStoreError` | A slice fails validation, a refresh is unfinished, the local cache has expired or a local operation is outside its scope. |
| `RemoteError` | An HTTP request fails or the remote service returns an invalid response. Check `status` for the HTTP status code when available. |
| `ScopeError` | A write targets something that belongs to another scope, such as a conversation id another user has. |
| `IdConflictError` (a `ScopeError`) | A caller-supplied id the scope already holds is given again with other values. Nothing is written. |
| `NotFoundError` (also a `LookupError`) | A call refers to a trace, step, entity or decision that does not exist in the scope. |
| `ReadOnlyError` | A write or a processing stage is attempted through a `Memory` opened with `read_only=True`, or through a store opened read-only. |
| `ProcessingError` | `flush()` or `learn()` did what it could and some work failed; `error.result` is the `FlushResult`. |
| `SchemaError`, `UpgradeRequiredError`, `EmbeddingMismatchError` | The store's schema, its version or draft, or its embedding model or dimension is not the one configured; `UpgradeRequiredError` also refuses a write into a store at another version or draft. |
| `EmbeddingLengthError` | An embedding does not have the configured number of dimensions. Neither engine refuses one, so the core does. |
| `StoreError` | The store is closed or unusable, for example a `RelateStore` whose connection could not be returned to autocommit after a batch, which refuses every later call until it is opened again. If the batch committed, the error has `committed=True` and the write must not be sent again. |
| `SnapshotError` | A snapshot or restore (`neo4j_agent_memory.snapshot`) cannot be made or applied. |
| `AnalyticsUnavailableError` | A job needs Graph Data Science and the store's database does not have it. |

### Configuration

`MemoryConfig` holds every switch and tuning value, grouped into sections, one frozen dataclass each: `embedding`, `search`, `long_term`, `context`, `forget`, `flush`, the write stages (`distill`, `extract`, `resolve`, `reconcile`, `summarize`, `outcome`), `agents`, `runs`, `skills`, `curation`, `slices`, `local`, `outbox`, `communities`, `learn`, `procedures`, the analytics sections (`analytics`, `salience`, `structural`, `path_embeddings`, `link_prediction`, `betweenness`) and `retention`. Each section's class is exported (`EmbeddingConfig`, `ContextConfig`, `DistillConfig` and so on), except `ForgetConfig` and `OutcomeConfig`, which are in `neo4j_agent_memory.config`. Every value has a dotted name, which `with_values` and `to_dict` use. An unknown name or an invalid value raises `ConfigError`.

<!-- readme-test -->
```python
from neo4j_agent_memory import EmbeddingConfig, MemoryConfig

config = MemoryConfig(embedding=EmbeddingConfig(model="text-embedding-3-small", dimensions=1536))
config = config.with_values({"distill.enabled": True, "context.statements": True})

assert config.distill.enabled
assert config.to_dict()["context.statements"] is True  # every value under its dotted name
```

Multiple workers can flush the same store. A flush leases each pending conversation per stage and each analysis per user. `FlushResult.held` lists the skipped `(stage, conversation_id)` or `(step, user_or_space)` pairs. `flush.lease_seconds` defaults to 300. Keep clocks aligned and allow enough time for a pass, including model retries. A crashed worker’s claims expire. Whole-user erasure waits for that user’s live claims from other workers. Skill jobs use a separate one-time claim. Coordinate `learn()`, other direct `engine` calls and other writers separately.

The comments in `src/neo4j_agent_memory/config.py` describe each value. In the `forget` section, `forget.batch_nodes` defaults to 10,000 and caps the nodes of one label deleted by one execution of a whole-user forget statement; the [forget guide](docs/modules/ROOT/pages/how-to/forget-and-delete.adoc) explains the bounded job. `flush.max_model_calls`, `flush.max_input_tokens` and `flush.deadline_seconds` default to `None`, leaving a flush's fresh chat calls, input tokens and elapsed time unbounded; the flush checks ceilings before starting further work. An admitted round or batch can pass a ceiling. While `result.deferred` is true, call `flush()` again with the same scope. Wait between calls when `result.held` lists work another worker holds. `flush.call_timeout_seconds` and `embedding.timeout_seconds` also default to `None`, leaving each stage chat call and embedding call to the model client's own timeout. The [flush guide](docs/modules/ROOT/pages/how-to/flush.adoc) covers scoped processing and deferred results, and [timeouts and limits](docs/modules/ROOT/pages/how-to/timeouts-and-limits.adoc) covers all five ceilings and timeouts.

## Usage

### Explicit memory through the namespaces

<!-- readme-test -->
```python
import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    await memory.setup()
    alice = Scope("alice")                                  # user-level
    chat = Scope("alice", conversation_id="trip-planning")  # one conversation

    await memory.short_term.add_message(chat, "user", "Book me something near the river.")
    conversation = await memory.short_term.get_conversation(chat)
    print([m.content for m in conversation.messages])

    acme = await memory.long_term.add_entity(alice, "Acme Corp", "organization", description="Alice's employer")
    bob = await memory.long_term.add_entity(alice, "Bob Smith", "person")
    await memory.long_term.add_relationship(alice, bob.id, acme.id, "WORKS_AT")
    print([e.name for e in await memory.long_term.get_related_entities(alice, bob.id)])  # ['Acme Corp']

    await memory.long_term.add_fact(chat, "Alice", "PREFERS_AIRLINE", "TAP Air Portugal")
    await memory.long_term.add_preference(alice, "travel", "Prefers window seats")
    result = await memory.search("airline window seats", alice, kinds=["fact", "preference"])
    print([(hit.kind, hit.item.text if hit.kind == "fact" else hit.item.preference) for hit in result.hits])

    await memory.forget(chat)   # the conversation, its messages and the fact stored in it
    await memory.forget(alice)  # everything else of the user, entities included
    await memory.close()


asyncio.run(main())
```

### Adding an embedder and an LLM

Any neo4j-graphrag embedder works, including `OpenAIEmbeddings`, `SentenceTransformerEmbeddings` and `OllamaEmbeddings`.
Most write stages need structured output. In neo4j-graphrag 1.24, `OpenAILLM`, `AnthropicLLM` and `VertexAILLM` report support for it. `OllamaLLM` does not.
See [model outputs and scripted models](docs/modules/ROOT/pages/reference/model-outputs.adoc) for each stage’s reply fields and validation rules.
For tests and examples without keys, [use `ScriptedEmbedder`, `scripted_embedding` and `ScriptedLLM`](docs/modules/ROOT/pages/how-to/test-with-relate.adoc) from `neo4j_agent_memory.testing`.

The provider classes read their credentials as their SDKs do (for OpenAI, `OPENAI_API_KEY`). The lines after the configuration run inside an async function, as in the quickstart.

```python
from neo4j_graphrag.embeddings import OpenAIEmbeddings
from neo4j_graphrag.llm import OpenAILLM

from neo4j_agent_memory import EmbeddingConfig, Memory, MemoryConfig, Scope
from neo4j_agent_memory.stores import RelateStore

config = MemoryConfig(embedding=EmbeddingConfig(model="text-embedding-3-small", dimensions=1536)).with_values({
    "distill.enabled": True,       # turn user turns into facts, preferences, instructions and decisions
    "context.statements": True,    # show the statements that match the query
    "context.instructions": True,  # always show standing instructions and preferences
})
memory = Memory(
    await RelateStore.open("./memory.rl"),
    embedder=OpenAIEmbeddings(model="text-embedding-3-small"),
    config=config,
    llm=OpenAILLM(model_name="gpt-4.1-mini"),
)
await memory.setup()

chat = Scope("alice", conversation_id="trip-planning")
await memory.remember(chat, [{"role": "user", "content": "My budget for Lisbon is now $6,200."}])
result = await memory.flush()             # one model call per window of user turns
print(result.stage("distill").written)    # for example {'facts': 1}
context = await memory.context("What is my budget?", Scope("alice"), token_budget=2000)
print([section.name for section in context.sections])  # ['statements', 'excerpts']
```

`llm` may also be a mapping from model names to LLMs, each stage choosing its model through `<stage>.model`, so that extraction can run on a cheaper model than distillation.

### Recording what an agent did

The `reasoning` namespace records a run step by step. `neo4j_agent_memory.tracing` does it with decorators: each call of a `traced` function becomes one trace, and each call of a `tool`-wrapped function made during it becomes one step with one tool call. Arguments and results are stored as JSON; `tool(record_arguments=False, record_result=False)` keeps them out. A failure to record is logged as a warning and the function's result goes through unchanged, unless `strict=True`.

<!-- readme-test -->
```python
import asyncio

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore
from neo4j_agent_memory.tracing import tool, traced


async def main() -> None:
    memory = Memory(await RelateStore.open("./memory.rl"))
    await memory.setup()
    chat = Scope("alice", conversation_id="trip-planning")
    # By hand
    trace = await memory.reasoning.start_trace(chat, "Find a hotel in Lisbon under $200 a night")
    step = await memory.reasoning.add_step(chat, trace.id, thought="Search near the river", action="hotel_search")
    await memory.reasoning.record_tool_call(chat, step.id, "hotel_search", {"city": "Lisbon", "max_price": 200},
                                            result=["Hotel A", "Hotel B"], duration_ms=120)
    await memory.reasoning.complete_trace(chat, trace.id, outcome="Booked Hotel B", success=True)
    await memory.reasoning.record_decision(chat, chosen="Hotel B", alternatives=["Hotel A"],
                                           reason="closest to the river", trace_id=trace.id)

    # With decorators
    @tool
    async def get_weather(city: str) -> dict:
        return {"city": city, "summary": "sunny"}

    @traced(memory, scope=chat)
    async def answer(question: str) -> str:
        weather = await get_weather("Lisbon")
        return f"It is {weather['summary']} in Lisbon."

    await answer("What is the weather in Lisbon?")
    print([(t.task, t.outcome) for t in await memory.reasoning.list_traces(chat)])
    print(await memory.reasoning.get_tool_stats(chat))  # calls per tool: hotel_search, get_weather
    await memory.close()


asyncio.run(main())
```

`scope` may also be a function of the decorated function's arguments that returns a `Scope`. For a plain (not `async`) function, pass a `SyncMemory`.

### Synchronous code and memory tools

`SyncMemory` runs one event loop on a daemon thread and exposes every verb and namespace method synchronously, with the same parameters and results. Closing it, or leaving its `with` block, closes the memory.

`neo4j_agent_memory.tools` defines eight framework-neutral tools: `memory_remember`, `memory_search`, `memory_context` and `memory_recall_traces` by default (`MEMORY_TOOLS`; `default_tools(memory)`, the list the tool builders and both adapters use when given none, leaves out the last over a memory with no embedder, and an explicitly included trace tool can still return fulltext matches and report the skipped vector leg), and four trace tools on request (`memory_start_trace`, `memory_add_step`, `memory_record_tool_call`, `memory_complete_trace`). Each is a name, a description and a JSON Schema (`TOOL_SPECS`). The results of `memory_search` and `memory_recall_traces` always carry `unavailable`, the legs that could not run, empty when every leg ran. The caller binds the scope; no tool argument names a user or a conversation. A model's mistake comes back as `{"error": "..."}`.

<!-- readme-test -->
```python
from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore
from neo4j_agent_memory.sync import SyncMemory
from neo4j_agent_memory.tools import call_tool_sync, memory_tools

with SyncMemory(Memory(RelateStore("./memory.rl"))) as memory:
    memory.setup()
    chat = Scope("alice", conversation_id="trip-planning")
    memory.remember(chat, [{"role": "user", "content": "My budget for Lisbon is $6,200."}])
    print(memory.context("What is my budget?", Scope("alice")).text)

    print(call_tool_sync(memory, chat, "memory_remember", {"note": "Alice is vegetarian."}))
    print(call_tool_sync(memory, chat, "memory_search", {"query": "vegetarian", "limit": 3}))
    print(call_tool_sync(memory, chat, "memory_search", {"query": "x", "user_id": "bob"}))  # {'error': ...}

    tools = memory_tools(memory, chat)  # neo4j-graphrag Tool objects
    print([t.get_name() for t in tools], tools[2].execute(question="What does Alice eat?"))
```

With `agents.enabled`, `context()` and the default `memory_context` tool include the [Skills section](docs/modules/ROOT/pages/how-to/context-sections.adoc) after instructions and before traces. They use the same ranking and readable spaces as `recall_procedures()`. Only published skills can appear, even for reviewers. The defaults allow three lines (`context.skills_max`) and 20% of the token budget (`context.skills_share`). The tool also limits each Skills line to `TOOL_TEXT_CHARS` characters.

By default `context.skills=None` follows `agents.enabled`. Set `context.skills=False` to skip these reads or `True` to include procedures with agents off. This works independently of `learn.enabled`. The library leaves `procedures.recall` as a hint for application code.

`call_tool` is the same over an async `Memory`. Reads run over the scope's user by default (`read="user"`), or within its conversation (`read="conversation"`).

### With neo4j-graphrag

`neo4j_agent_memory.graphrag` presents memory through neo4j-graphrag's extension points. Importing it loads neo4j-graphrag's base classes, and with them `neo4j`, numpy and pandas.

| Class | neo4j-graphrag base | What it does |
|---|---|---|
| `MemoryMessageHistory(memory, scope, *, window=None)` | `MessageHistory` | A conversation, for `GraphRAG.search(message_history=...)`. `clear()` forgets the conversation. |
| `MemoryContextRetriever(memory, scope, *, token_budget=None)` | `Retriever` | One result item per line of `context()`. |
| `MemorySearchRetriever(memory, scope, *, kinds=None, top_k=10)` | `Retriever` | One result item per `search()` hit. |
| `MemoryKGWriter(memory, scope)` | `KGWriter` | Writes a KG-builder pipeline's graph as one user's explicit entities and relationships. |
| `MemoryEntityResolver(memory, scope)` | `EntityResolver` | Runs the core's entity resolution over one user's entities, and writes the merges it decides. |

The writer and the resolver need a `Scope` with no conversation and the core's `Memory` (or a `SyncMemory` over one). **`MemoryEntityResolver` runs the resolve stage whether `resolve.enabled` is on or off**: constructing and running it is the choice to resolve. It uses the `resolve.*` settings and writes merges to the store. The default thresholds have not been validated against real model output.

The history and the retrievers take a synchronous memory:

```python
from neo4j_graphrag.generation import GraphRAG
from neo4j_graphrag.llm import OpenAILLM

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.graphrag import MemoryContextRetriever, MemoryMessageHistory
from neo4j_agent_memory.stores import RelateStore
from neo4j_agent_memory.sync import SyncMemory

memory = SyncMemory(Memory(RelateStore("./memory.rl")))
memory.setup()
chat = Scope("alice", conversation_id="trip-planning")

rag = GraphRAG(retriever=MemoryContextRetriever(memory, Scope("alice")), llm=OpenAILLM(model_name="gpt-4.1-mini"))
result = rag.search(query_text="What is my budget?", message_history=MemoryMessageHistory(memory, chat))
print(result.answer)
memory.close()
```

With `message_history`, `GraphRAG` first makes one extra call of its LLM to summarise the history. It does not store the question or the answer.

### Framework adapters

Two adapters live in `integrations/`, each its own distribution (version 0.1.0.dev0, not published) with its own README, tests and lock file. Install one from the checkout together with the core:

```bash
pip install -e ".[relate]" -e integrations/pydantic-ai    # or -e integrations/langchain
```

For a `Scope`, each calls a memory through the protocol in `neo4j_agent_memory.api` (`MemoryAPI`, or `SyncMemoryAPI` for synchronous callers), so it also works over another implementation of it; the core must still be installed for its tool definitions. Passing a `SessionContext` instead requires a memory that also supplies `session()`. In the fragments below, `memory` and `scope` are as in the samples above.

Pydantic AI, the reference adapter (`integrations/pydantic-ai/README.md`): one capability gives a run the memory context, the memory tools, storage of its new messages and a trace of its tool calls. It takes an async `Memory`.

```python
from pydantic_ai import Agent
from neo4j_agent_memory_pydantic_ai import MemoryCapability, load_history

agent = Agent("openai:gpt-5.1", capabilities=[MemoryCapability(memory, scope)])
result = await agent.run("What is my budget?", message_history=await load_history(memory, scope))
```

LangChain (`integrations/langchain/README.md`): a chat message history, a retriever and the memory tools, over a `SyncMemory`.

```python
from neo4j_agent_memory_langchain import MemoryChatMessageHistory, MemoryRetriever, memory_tools

history = MemoryChatMessageHistory(memory, Scope("alice", conversation_id="trip-planning"))
retriever = MemoryRetriever(memory=memory, scope=Scope("alice"))
tools = memory_tools(memory, Scope("alice", conversation_id="trip-planning"))
```

### Read-only mode and forgetting

`Memory(..., read_only=True)` refuses every write and every processing stage in code, before anything reaches the store; reads work as usual. Its `setup()` verifies and writes nothing, and on an empty store raises `ReadOnlyError`. For the store itself to refuse writes, including Cypher you send through it, open it read-only: `RelateStore(path, read_only=True)` uses relate-db's read-only open, which never creates or writes the file, and `Neo4jStore.connect(..., read_only=True)` runs its sessions in read access mode, which binds that store object, not the credentials. A `Memory` over a store opened read-only is read-only.

<!-- readme-test -->
```python
from neo4j_agent_memory import Memory, ReadOnlyError, Scope
from neo4j_agent_memory.stores import RelateStore
from neo4j_agent_memory.sync import SyncMemory

with SyncMemory(Memory(RelateStore("./memory.rl"))) as writer:
    writer.setup()
    writer.remember(Scope("alice", conversation_id="c1"), [{"role": "user", "content": "I live in Porto."}])

with SyncMemory(Memory(RelateStore("./memory.rl"), read_only=True)) as reader:  # after the writer closed the file
    reader.setup()
    print(reader.context("Where do I live?", Scope("alice")).text)
    try:
        reader.forget(Scope("alice"))
    except ReadOnlyError as error:
        print("refused:", error)
```

`forget(Scope(user, conversation))` deletes the conversation and its derived records transactionally. A session's `forget()` selects just its conversation. `short_term.delete_message` deletes one message and what depends solely on it. Text copied into other records may remain.

`forget(Scope(user))` hides the user's memory, then erases it in batches. Coordinate other writers and use `engine.reclaim(memory)` to resume interrupted jobs. With agents enabled, omit both `agent_id` and `team_id` when forgetting a user. Whole-team forget is unavailable. Use `forget_memory(Scope(user, team_id=team), identifier, reason="user_request")` to erase an individual team item. A session needs both read and forget permission on that team.

Erasure rechecks support for shared data, including each skill version independently. A version supported only by the erased user loses its content even when another version survives. A wipe keeps store identity, schema and erasure records even with `keep_workbench=False`. See [forget and delete](docs/modules/ROOT/pages/how-to/forget-and-delete.adoc) for what can remain.

When recovering an older graph snapshot, supply the current store or a newer graph snapshot of the same origin as `forgotten` to `restore_graph`. A backup alone cannot know about later erasures. Single-message and conversation deletions leave no individual tombstone. See [snapshot recovery](docs/modules/ROOT/pages/how-to/snapshot-restore.adoc) before restoring.

## Where to read more

| Document | What it holds |
|---|---|
| `docs/modules/` (built from `docs/`; how to build and write it: `docs/README.md`) | The public developer documentation of 1.0, an Antora site organised as tutorials, how-to guides, reference and explanation, with live Cypher blocks over a sample graph. Read the [GitHub Pages preview](https://neo4j-labs.github.io/agent-memory/). |
| [Architecture](DESIGN.md) | The current rewrite design and its boundaries. |
| [Architecture decisions](docs/adr/README.md) | Numbered records and the Relate vault workflow. |
| [Conformance](conformance/README.md) | How to run the compliance kit against the core. |
| [Example notebooks](examples/README.md) | Jupyter notebooks that show 1.0 at work, from an empty store to the result; CI runs them on stand-in models. |
| [One agent's memory](examples/01-one-agent-relate.ipynb) | The first notebook: one support agent's memory on embedded Relate, from its messages to facts that change, runs, a skill and context at several budgets. |

## Related documentation

- The TypeScript tutorials, how-to guides and API reference are in the documentation on the `main` branch.
- The hosted service's documentation (its REST API, MCP server and authentication pages) is on `main` too.
- For runnable Python examples, see [the documentation examples](docs/modules/ROOT/examples/).

## Development

```bash
make install   # uv sync --extra relate --extra tck --extra nams --extra server
make test      # embedded Relate only; the Neo4j half skips
```

Use the `w0_exit` marker to check that results match the recordings with optional features switched off. The selection also tests fulltext search crowding, replay safety for repeated writes and query plans for scoped statements.

```bash
NAM_TEST_NEO4J_URI=bolt://127.0.0.1:1 uv run pytest -m w0_exit      # Relate half
NAM_TEST_NEO4J_URI=bolt://localhost:7687 NAM_TEST_NEO4J_PASSWORD=... NAM_TEST_REQUIRE_NEO4J=1 uv run pytest -m w0_exit   # both engines; wipes that database
```

Passing means the Relate run passes and the second run passes both engine halves with nothing skipped on Neo4j.

`make help` lists the supported development targets. `make test-library`, `make test-tck`, `make test-langchain`, `make test-pydantic-ai` and `make test-examples` run the corresponding suites through the CI runner below. `make docs` builds the documentation site, and the `ts-*` targets delegate to the TypeScript client's own npm scripts. Run the [static checks](#continuous-integration) directly with the CI script.

Without `NAM_TEST_NEO4J_URI`, plain pytest runs the embedded Relate cases and skips the Neo4j cases before creating a driver. The reason is `NAM_TEST_NEO4J_URI is not set`. Set `NAM_TEST_REQUIRE_NEO4J=1` to fail on a missing URI or an unreachable server. Authentication errors always fail.

**The tests wipe the selected Neo4j database before every test.** Set `NAM_TEST_NEO4J_URI` and `NAM_TEST_NEO4J_PASSWORD` only for a disposable Neo4j 2026.x database with GDS. `NAM_TEST_NEO4J_USER` and `NAM_TEST_NEO4J_DATABASE` both default to `neo4j`.

`tests/test_readme_examples.py` runs the Python blocks of this README marked `<!-- readme-test -->` on embedded Relate.

## Continuous integration

GitHub Actions runs the workflows in `.github/workflows/`. CI is advisory. The Python suites use stub keys and closed local model endpoints.

| When | What runs |
|---|---|
| Pull request opened, updated or reopened into `main` or `v1.0-graphrag-gds` | `ci.yml` runs the library on embedded Relate with Python 3.11 to 3.14, and the samples of this page from the built wheel on macOS and Windows. Only 3.13 splits it across two shards and runs the compliance kit, LangChain and Pydantic AI adapters, example notebooks, `Python / static checks` and `docs / site` in separate jobs. |
| A pull request into either branch labelled `ci:neo4j` | `ci-neo4j.yml` adds three Python 3.13 library shards, each with its own Neo4j 2026.10.2 service with GDS. A fourth service runs the compliance kit, adapters and example notebooks in sequence. All four jobs set `NAM_TEST_REQUIRE_NEO4J=1`. Adding the label starts a run. |
| A pull request into either branch labelled `ci:scale` | `scale.yml` runs the full workload on Relate and a dedicated Neo4j service with GDS. Adding the label starts a run. |
| Push to `main` or `v1.0-graphrag-gds` | `ci.yml` and `ci-neo4j.yml` run on 3.13. Pushes to `v1.0-graphrag-gds` also run `scale.yml`. A newer push to `v1.0-graphrag-gds` cancels the previous push run of each of the two CI workflows. |
| Nightly at 03:23 UTC, once registered | `nightly.yml` runs all three workflows and the 3.11 and 3.14 Relate library jobs if `main` has had a commit in the last 24 hours. Otherwise only the activity check runs. |
| Manual dispatch, once registered | All three workflows run regardless of activity. Select `pythons` to add 3.11 and 3.14. |

To opt a pull request into the Neo4j half, add the label: `gh pr edit <number> --add-label ci:neo4j`. It then runs on each later push too, until the label is removed. A pull request into any branch other than `main` or `v1.0-graphrag-gds` runs no Python CI.

Each library shard publishes its JUnit report with per-test timings. Each engine’s library coverage job checks that the reports together contain exactly one result for every collected test. It then combines Python 3.13 line and branch coverage for `src/neo4j_agent_memory`, shows both percentages in the Actions summary and publishes `coverage.xml` in `coverage-relate` or `coverage-neo4j`. The Neo4j job exercises both engines. Coverage measures the pytest process and excludes child interpreters launched by documentation examples and two-process tests.

Local coverage is off by default. Run `NAM_COVERAGE=1 UV_PYTHON=3.13 .github/scripts/run_suite.sh library relate` to write `coverage.xml` locally.

Scheduling and manual dispatch require `nightly.yml` on the default branch. [Maintainer rollout](CONTRIBUTING.md#continuous-integration) includes selecting required checks, deciding when to register the workflow and recording a manual run. The nightly version job and input stay in place pending that decision.

A job fails on any failed or erroring test, when no test passed, and when a test skips without a listed allowance. Each allowance in `.github/scripts/run_suite.sh` names a skip reason, which must match in full, and the tests it may cover. The Neo4j skip of a Relate run is allowed only on tests of the Neo4j half. For the library, the two framework adapters and the notebook suite, every test of the Relate half must pass, and with Neo4j every test of both halves must pass. The one exception is a library test that relies on Python 3.12's `isinstance` behaviour, which may skip below Python 3.12. A small pytest plugin, `.github/scripts/nam_ci_backends.py`, records which half each test belongs to. The compliance kit has no halves: there, every test must pass. `.github/scripts/check_junit.py` makes the check from pytest's JUnit output. `test_check_junit.py` checks it on made-up results before every suite.

The `Python / static checks` job runs mypy on `src/neo4j_agent_memory`, runs Ruff on `src/` and `tests/`, and builds a wheel to verify that `neo4j_agent_memory/py.typed` is present and empty. The script installs the pinned development tools and all library extras from `uv.lock`. Each exception in `pyproject.toml` names the module or file and explains why the rule is relaxed there. Run the job locally from the repository root.

```bash
UV_PYTHON=3.13 .github/scripts/check_static.sh
```

Run the test suites one at a time with `run_suite.sh`. It builds each project's environment from its `uv.lock` with `uv sync --locked`.

```bash
UV_PYTHON=3.13 .github/scripts/run_suite.sh library relate   # or tck, langchain, pydantic-ai, examples
```

Run `make test-examples` for the [notebook suite](examples/README.md#running-them-as-tests). The `examples` dependency group supplies the runner in `tests/test_examples.py`, which the library suite excludes. Each notebook runs in a fresh kernel per declared engine, without inherited model keys or reader database settings. Python socket connections are limited to loopback. The Neo4j cases require a direct Bolt connection to the suite’s disposable loopback database, which the tests wipe first.

CI checks for a single `models` cell in model-backed stories, rejects private imports and attributes and requires tagged `graph-view` cells for Cypher reads. It runs structural assertions with scripted models, checks a single final `USAGE` line and looks for local paths and execution timings. Model-free notebooks omit the models cell and report zeros. Maintainers [record outputs separately](examples/README.md#recording-output). CI never compares model wording.

The job `docs / site` (in `ci.yml`, so it also runs on pushes to `main` and `v1.0-graphrag-gds` and from `nightly.yml`) installs the library with `uv sync --locked --extra relate` and the documentation's pinned Node packages with `npm ci`, builds the site with Antora, failing on any warning or broken cross-reference, prints the SHA-256 of the UI bundle it used, checks the built pages in headless Chrome (the runner's own), and uploads the site as the artifact `docs-site`. The UI bundle is Neo4j's unversioned "latest", so a new bundle from Neo4j can change or break this job with no change in this repository; the printed hash shows when it changed. The documentation's Python examples and its generated reference are checked by the library suite (`tests/test_docs_examples.py`, `tests/test_docs_site.py`), except the example groups that import a framework adapter (`requires` in their `group.toml`): the library suite skips those, with an allowance for each adapter's exact skip reason, and the LangChain and Pydantic AI jobs, in both workflows, run `tests/test_docs_examples.py` a second time in the adapter's own environment, after the adapter's tests, with a check of their own: every documentation group whose `requires` names the job's adapter must have a passing case (`check_junit.py --require-pass`, one pattern per group, which `tests/test_docs_examples.py --required-passes <module>` prints), the job fails when no group names its adapter, and the only skip allowed is the other adapter's. The documentation's conformance-kit example imports the kit, so the library suite needs the `tck` extra, which `run_suite.sh` syncs. The same build locally, from `docs/`:

```bash
npm ci && npm run build && npm run test:browser   # needs uv and Google Chrome; docs/README.md has the details
```

`relate` mode points `NAM_TEST_NEO4J_URI` at a closed port, so no database is touched. `neo4j` mode needs `NAM_TEST_NEO4J_URI` and `NAM_TEST_NEO4J_PASSWORD` to name a disposable Neo4j database with GDS. Never run two suites against one database at the same time.

### Scale workload

The library suite runs a smoke test on each selected backend. Use the scale script from the repository root to reproduce it or run the full workload. The script seeds a fresh workspace with stand-in models, checks the inventory and agent totals, times 21 operations and wipes the workspace last.

```bash
uv run --locked --extra relate python scripts/scale_run.py --engine relate --size smoke --output smoke.json
uv run --locked --extra relate python scripts/scale_run.py --engine relate --size full --output scale-relate.json
```

**The Neo4j run deletes all data and schema objects in the selected test database before seeding.** Use only an exclusive disposable Neo4j 2026.x instance with GDS. Set `NAM_TEST_NEO4J_URI` and `NAM_TEST_NEO4J_PASSWORD` as described [above](#development), then run the same command with `--engine neo4j` and a separate output path. Both engines apply their exported file to an empty local Relate store.

Full runs fail if any operation exceeds its [time budget](scripts/scale_budgets.toml) or peak Python memory during export reaches twice the file size. The JSON includes every operation's time, statements and rows returned by reads. Seeding time is separate. The `scale-relate` and `scale-neo4j` artifacts include these results even on a budget miss.

Add `ci:scale` to opt a pull request into full runs. The smoke test ignores the timing and memory budgets. Maintainers manage the label, decide whether to require these checks and review the initial limits against the first full CI measurements on both engines.
