# AGENTS.md

Guidance for coding agents working in this repository. Source code and tests are authoritative; design notes and generated prose are not.

## Repository status

This branch contains the unreleased **neo4j-agent-memory 1.0** Python rewrite. Its public entry point is `Memory`, configured by `MemoryConfig` and backed by `Neo4jStore` or embedded `RelateStore`.

Keep the 0.8 `MemoryClient` / `MemorySettings` API, bundled Python integrations, extraction and ontology stack, and example applications retired. Do not restore 0.8 names or use the old instructions for 1.0.

CI runs the 1.0 Jupyter notebooks in the root [`examples/`](examples/README.md) folder ([#525](https://github.com/neo4j-labs/agent-memory/issues/525)). Plans for 1.0 include a new MCP server built on sessions and memory tools ([#543](https://github.com/neo4j-labs/agent-memory/issues/543)) and a new command-line tool ([#544](https://github.com/neo4j-labs/agent-memory/issues/544)). Leave the 0.8 server and CLI retired.

The 1.0 release will omit the hosted service’s HTTP-only `MemoryClient` and the `nams` extra. [#545](https://github.com/neo4j-labs/agent-memory/issues/545) covers their removal and the boundary with the HTTP sync transport. Until then, do not extend the hosted client. Keep `nams` and `server` imports lazy and test requests with mock transports or an in-process ASGI application.

The library supports workbench memory, curation of shared items and offline work with local stores that sync with a server. Read `README.md` for the current API, `DESIGN.md` for the architecture, and `docs/README.md` before changing the public site.

## Layout

| Path | Contents |
|---|---|
| `src/neo4j_agent_memory/` | Python 1.0 library |
| `tests/` | Library, documentation and README tests |
| `integrations/langchain/`, `integrations/pydantic-ai/` | Separate adapter distributions, each with its own tests and `uv.lock` |
| `conformance/` | Agent-memory compliance-kit adapter and configuration |
| `docs/` | Antora documentation source, executable examples and site tooling |
| `docs/adr/` | Architecture decision records stored as a Relate Markdown vault |
| `typescript/` | Existing TypeScript client for the hosted Neo4j Agent Memory Service (NAMS), developed and released independently |
| `.github/scripts/run_suite.sh` | Canonical CI test runner |

The Python and TypeScript packages share no build environment. Do not describe the TypeScript client as a client of the Python 1.0 `Memory` API.

## Setup and validation

Use Python 3.13 (`.python-version`) and [uv](https://docs.astral.sh/uv/):

```bash
make install                 # uv sync --extra relate --extra tck --extra nams --extra server
make test                    # whole Python suite on embedded Relate
make test-library            # library suite through the CI runner
make test-tck                # compliance kit through the CI runner
make test-langchain          # LangChain adapter and its documentation examples
make test-pydantic-ai        # Pydantic AI adapter and its documentation examples
make test-examples           # example notebooks on embedded Relate with stand-in models
```

`make help` lists every supported target, including documentation and TypeScript commands. Prefer the narrowest test that proves a change. For example:

```bash
NAM_TEST_NEO4J_URI=bolt://127.0.0.1:1 uv run pytest -q tests/test_memory.py
NAM_TEST_NEO4J_URI=bolt://127.0.0.1:1 uv run pytest -q tests/test_readme_examples.py
```

Without `NAM_TEST_NEO4J_URI`, pytest skips the Neo4j cases before creating a driver. With `NAM_TEST_REQUIRE_NEO4J=1`, a missing URI or unreachable server fails the test.

For Neo4j runs, set `NAM_TEST_NEO4J_URI`, `NAM_TEST_NEO4J_USER`, `NAM_TEST_NEO4J_PASSWORD` and optionally `NAM_TEST_NEO4J_DATABASE`. **Tests wipe the selected database before every test.** Use only a disposable Neo4j 2026.x database with GDS, and never run two suites against it concurrently. `run_suite.sh <suite> neo4j` requires the URI and password and sets `NAM_TEST_REQUIRE_NEO4J=1`.

## Engineering invariants

- **Two engines, one behavior.** Neo4j and Relate execute the same portable Cypher. Scope-filtered statements go through `src/neo4j_agent_memory/_scope_filter.py`; query changes must satisfy `tests/test_query_plans.py` and `tests/plan_allowlist.toml`.
- **Off means unchanged.** Optional processing, context, procedural-memory, retention and analytics behavior is disabled in `MemoryConfig` by default. With a switch off, preserve existing results and the recordings in `tests/test_off_means_unchanged*.py` unless the requested change explicitly alters them.
- **Workbench isolation.** With `agents.enabled`, use the call-specific space filters for reads, including source ids, graph traversals and results fetched by id. Test direct scopes and equivalent sessions, including callers without permission. Keep the default user and shared partitions working with agents off.
- **Public surface.** `Memory`, its namespaces, result types and configuration are described in `README.md`. Do not invent aliases or restore 0.8 names.
- **Schema.** The executable version 2 schema is `src/neo4j_agent_memory/schema/v2.py`. Record schema changes in `src/neo4j_agent_memory/schema/CHANGELOG.md`.
- **Stored text is data.** Quote memory-derived text inserted into prompts or context with `src/neo4j_agent_memory/_quote.py`. Tests use the existing scripted models and must not make paid model calls.
- **Errors and resources.** Preserve the documented error types and ownership rules: a store closes only the driver it created, and `Memory.close()` closes its store.

## Architecture decisions

Read the relevant [ADRs](docs/adr/README.md) before changing a public contract, storage or isolation rule, schema, backend behavior, or cross-cutting design. Source and tests establish current behavior. Check an ADR's availability before using it as a statement about the current branch.

Use the tracked Markdown as the vault's source. Query it read-only from the repository root:

```bash
relate query --database docs/adr --snapshot-format markdown --read-only \
  --param 'id="0236"' 'MATCH (a:ADR {name: $id}) RETURN a.title, a.status, a.body'
```

Until Part 2 of [#508](https://github.com/neo4j-labs/agent-memory/issues/508) merges, ask on that issue for a free four-digit ID. IDs 0365–0438 are reserved for Part 2. Preserve original catalog IDs and leave historical gaps reserved. Create `docs/adr/ADR/<id>.md` with the required metadata, context, decision, consequences, and evidence links. Record alternatives when they explain a trade-off. Add `REFINES`, `SUPERSEDES`, or `DEPENDS_ON` links to existing records when applicable. Keep each ID stable. Update `availability` as work lands.

Agents and other contributors who are not maintainers write new ADRs with `status: proposed`. Only a maintainer can accept or reject an ADR. A maintainer records acceptance or rejection in their own commit or an explicit PR review. Contributors may apply that written instruction in the same PR if they quote and link the decision in the ADR’s evidence. Omit `decided` and `decided_by` on proposals. For decisions, include both fields and a nonempty `## Reason` as shown in the [vault guide](docs/adr/README.md#decisions).

You can discuss and implement a proposal unless the issue requires a ruling first. Changes to public contracts, isolation, erasure, the schema or dependencies require explicit maintainer acceptance of the ADR before merge. The ADR and implementation can share a PR.

Keep the earlier decision in force until a maintainer accepts its replacement. Only then change the earlier ADR’s status line to `superseded`. Keep its ID and historical body. For a partial replacement, name the rule that changed and preserve the rest.

Edit the Markdown directly and verify it with a read-only query. Keep Relate's generated index, log, locks, and database state out of Git. Routine implementation details do not require an ADR.

## Open questions in issues

- **The suggestion stands.** Apply the suggestion and name it in the PR. A maintainer may overrule it in review.
- **Propose in the pull request.** Mark your answer as proposed and describe the alternatives in the PR for a maintainer to review.
- **Ask a maintainer before building.** For questions about who can read or erase data or what a public call means, ask on the issue and wait for a maintainer’s written reply there before building. Quote the reply in the PR.

<!-- OPENWIKI:START -->

## OpenWiki

The generated `openwiki/` evidence index is optional just-in-time context. Treat source code and tests as authoritative and use the narrowest quiet validation that proves the change. Preserve complete failure output. Update the source or docs and let the scheduled workflow regenerate OpenWiki.

<!-- OPENWIKI:END -->

## Documentation

The site is Antora, organized with Diátaxis. Every code block is an include from `docs/modules/ROOT/examples/`; Python examples and their recorded output are tested, Cypher examples run during the site build, and generated reference partials must be regenerated from their tools. Public pages state that 1.0 is unreleased and contain no internal planning history. Follow all rules in `docs/README.md`.

Useful checks:

```bash
NAM_TEST_NEO4J_URI=bolt://127.0.0.1:1 uv run pytest -q \
  tests/test_docs_examples.py tests/test_docs_site.py \
  tests/test_docs_api_reference.py tests/test_docs_schema_reference.py
make docs
make docs-browser             # also requires Google Chrome
```

## TypeScript

The TypeScript client will move to its own repository ([#546](https://github.com/neo4j-labs/agent-memory/issues/546)). Until then, work in `typescript/` with Node 22.23.4 or later. Its `package.json` is the source of truth for scripts. From the root, use `make ts-install`, `make ts-test`, `make ts-lint`, `make ts-build` and the other `ts-*` targets listed by `make help`. TypeScript publishing and workflows are independent of the Python 1.0 release.

## Continuous integration

`ci.yml` runs all Relate suites and the documentation build for pull requests and pushes targeting `main` or `v1.0-graphrag-gds`. `ci-neo4j.yml` runs on those pushes and on pull requests carrying `ci:neo4j`; without that label its Neo4j job remains skipped. `nightly.yml` reuses both workflows. Do not weaken the JUnit skip/failure checks in `.github/scripts/check_junit.py` to make a suite pass.
