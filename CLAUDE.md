# CLAUDE.md

Guidance for Claude Code in this repository. `AGENTS.md` contains the shared agent rules, including how to find and record decisions in the Relate ADR vault. See [DESIGN.md](DESIGN.md) for the architecture and [README.md](README.md) for the API.

## What this branch contains

The root Python package is the **unreleased 1.0 rewrite** of neo4j-agent-memory. It stores conversations, long-term facts and entities, preferences, reasoning traces and decisions in Neo4j 2026.x or embedded Relate. `Memory` is the async facade, `SyncMemory` its synchronous wrapper, and `MemoryConfig` holds the feature switches. Optional embedders and LLMs come from neo4j-graphrag; the deterministic core needs neither.

The 0.8 `MemoryClient` and `MemorySettings` API, its extraction/ontology stack, MCP server, CLI and the 0.8 root `examples/` applications have been replaced; the root `examples/` folder now holds Jupyter notebooks for 1.0. Do not use examples or instructions for those names when changing this branch.

The independent TypeScript NAMS client still lives in `typescript/`; it is not a TypeScript binding for this Python implementation.

## Commands

```bash
make help
make install                 # Python 3.13, root environment with relate + tck
make test                    # all root tests, embedded Relate only
# Use pytest -m w0_exit to check recordings with features switched off,
# fulltext search crowding, replay safety and query plans.
make test-library            # CI runner: library relate
make test-tck                # CI runner: compliance kit relate
make test-langchain          # CI runner: adapter + adapter-backed docs examples
make test-pydantic-ai        # CI runner: adapter + adapter-backed docs examples
make docs                    # pinned npm install + Antora site build
make docs-browser            # site build + headless-Chrome checks
make ts-test                 # TypeScript unit + integration tests
make ts-lint
make ts-build
```

For a focused Python check:

```bash
NAM_TEST_NEO4J_URI=bolt://127.0.0.1:1 uv run pytest -q tests/test_memory.py
```

For the exact CI invocation, use `.github/scripts/run_suite.sh <library|tck|langchain|pydantic-ai> <relate|neo4j>` through the corresponding Make target for Relate. Neo4j mode needs a disposable Neo4j 2026.x server with GDS and explicit `NAM_TEST_NEO4J_URI` / `NAM_TEST_NEO4J_PASSWORD`; the tests wipe its data and schema. Do not run concurrent suites against one database.

## Python architecture

```text
Memory / SyncMemory / framework tools and adapters
  -> short_term, long_term, reasoning and retention namespaces
  -> write stages, search legs, fusion and context assembly
  -> optional neo4j-graphrag Embedder / LLM and optional GDS analytics
  -> GraphStore protocol
  -> Neo4jStore or RelateStore
```

Important modules:

| Module | Responsibility |
|---|---|
| `src/neo4j_agent_memory/memory.py` | Public async facade and namespaces |
| `src/neo4j_agent_memory/config.py` | Frozen configuration dataclasses and dotted-name updates |
| `src/neo4j_agent_memory/api.py` | Protocols used by framework adapters |
| `src/neo4j_agent_memory/stores/` | Neo4j and embedded Relate implementations |
| `src/neo4j_agent_memory/_scope_filter.py` | Binding and validation of scope-filtered Cypher |
| `src/neo4j_agent_memory/_quote.py` | Safe rendering of stored text in model-facing output |
| `src/neo4j_agent_memory/schema/v2.py` | Current schema draft |
| `src/neo4j_agent_memory/sync.py` | Synchronous facade |
| `src/neo4j_agent_memory/tools.py` | Framework-neutral memory tools |
| `src/neo4j_agent_memory/graphrag.py` | neo4j-graphrag extension classes |

Every operation takes a `Scope`. `user_id` is the isolation partition; `conversation_id` scopes conversational writes and message reads; `workspace_id` is stored metadata rather than a database-isolation mechanism; `namespace` is reserved and must be `None`.

`remember()` stores messages without calling an LLM. `flush(scope=None)` runs enabled write stages in the selected scope and resumes from their cursors. Configured ceilings defer additional work. Whole-user `forget()` hides the partition while the default batched job erases it. `search()` fuses fulltext and, when configured, vector legs. `context()` assembles enabled sections within a token budget. Processing stages, extra context sections, procedural memory, retention and graph analytics are off by default.

## Change rules

1. Keep Neo4j and Relate behavior aligned and use their common Cypher subset. Run query-plan checks for store/query changes.
2. Preserve default-off behavior and byte-stable recordings unless the task explicitly changes them.
3. Preserve public names, result types, error behavior and connection ownership documented in `README.md`.
4. Update the schema draft and its changelog together for schema work.
5. Use scripted test models; no test may require a paid model or real API key.
6. Add focused tests for both engines where behavior is store-level. Run the affected adapter suite for adapter changes.
7. Do not add lint, type-check, example or publishing targets for tools and directories this branch does not contain.

## Documentation

Read `docs/README.md` before editing the site. Pages use Antora and Diátaxis. Code blocks must include maintained example files; Python output is recorded, Cypher runs against the sample graph at build time, and generated API/configuration/schema/search reference files come from their generators. Every public page includes the unreleased-1.0 notice.

The principal checks are:

```bash
NAM_TEST_NEO4J_URI=bolt://127.0.0.1:1 uv run pytest -q \
  tests/test_readme_examples.py tests/test_docs_examples.py tests/test_docs_site.py \
  tests/test_docs_api_reference.py tests/test_docs_schema_reference.py
make docs
```

Adapter-backed documentation groups run in `make test-langchain` or `make test-pydantic-ai`, not in the root environment.

## TypeScript subtree

Use Node 22.23.4 or later and the scripts in `typescript/package.json`. The client talks to hosted NAMS, has independent unit/integration/e2e/TCK suites, examples and release tags. Root `make ts-*` commands only delegate to that subtree. Do not apply Python 1.0 API names or schema assumptions to it.

## CI

Python Relate suites and the docs site run for pull requests and pushes targeting `main` and `v1.0-graphrag-gds`. The Neo4j workflow runs on those pushes, but a pull request must carry `ci:neo4j` to opt in. The nightly workflow calls both. CI treats unexpected skips, no-pass suites and missing backend halves as failures; use `.github/scripts/run_suite.sh` locally rather than treating pytest's exit code alone as the CI result.
