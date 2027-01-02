# Contributing to Neo4j Agent Memory

This is a Neo4j Labs project. For general questions and support, use the [Neo4j Community Forum](https://community.neo4j.com).

The root Python package on this branch is the **unreleased 1.0 rewrite**. Read [README.md](README.md) for its API and current limitations.

Keep the 0.8 `MemoryClient` / `MemorySettings` API, bundled Python integrations, extraction and ontology stack, and example applications retired. Do not restore 0.8 names or use the old instructions for 1.0.

CI runs the 1.0 Jupyter notebooks in the root [`examples/`](examples/README.md) folder ([#525](https://github.com/neo4j-labs/agent-memory/issues/525)). Plans for 1.0 include a new MCP server built on sessions and memory tools ([#543](https://github.com/neo4j-labs/agent-memory/issues/543)) and a new command-line tool ([#544](https://github.com/neo4j-labs/agent-memory/issues/544)). Leave the 0.8 server and CLI retired.

The 1.0 release will omit the hosted service’s HTTP-only `MemoryClient` and the `nams` extra. [#545](https://github.com/neo4j-labs/agent-memory/issues/545) covers their removal and the boundary with the HTTP sync transport. Until then, do not extend the hosted client. Keep `nams` and `server` imports lazy and test requests with mock transports or an in-process ASGI application.

The TypeScript client will move to its own repository ([#546](https://github.com/neo4j-labs/agent-memory/issues/546)). Until then, the independent NAMS client lives in [`typescript/`](typescript/).

## Development setup

Install [uv](https://docs.astral.sh/uv/) and Python 3.13. Node 22 or later is needed for the documentation site; Node 22.23.4 or later is needed for the TypeScript client. The browser documentation check also needs Google Chrome.

```bash
git clone --branch v1.0-graphrag-gds https://github.com/neo4j-labs/agent-memory.git
cd agent-memory
make install
make test
```

`make install` runs `uv sync --extra relate --extra tck --extra nams --extra server`, including the development dependency group. `make test` runs the root suite on embedded Relate with Neo4j pointed at a closed port, so it needs no database or API key.

Run `make help` for every supported target. `make test-examples` runs the example notebooks. The Makefile currently has no Python lint, type-check, example-application or publishing targets.

## Test suites

Use the same runner as CI for a complete suite:

```bash
make test-library
make test-tck
make test-langchain
make test-pydantic-ai
make test-examples
```

These targets select Python 3.13 and run `.github/scripts/run_suite.sh <suite> relate`. The runner syncs from the relevant lock file, checks expected skips and backend coverage, and rejects a suite with no passing tests. The adapter targets also run the documentation examples that require that adapter.

For focused development, run only the affected tests:

```bash
NAM_TEST_NEO4J_URI=bolt://127.0.0.1:1 uv run pytest -q tests/test_memory.py
NAM_TEST_NEO4J_URI=bolt://127.0.0.1:1 uv run pytest -q tests/test_readme_examples.py
```

The hostile suite in `tests/test_hostile_*.py` and `tests/test_w1_isolation.py` checks access across users, agents, teams and sync clients on both engines. Add cases there for every new read or write path. Show what an authorized caller can see, check that other callers get no private text or source IDs, and compare store dumps before and after each refused call.

### Neo4j tests

Without `NAM_TEST_NEO4J_URI`, pytest runs the Relate cases and skips the Neo4j cases before creating a driver. Set `NAM_TEST_REQUIRE_NEO4J=1` to fail on a missing URI or an unreachable server. Authentication errors always fail.

To run both halves, set these variables for a disposable **Neo4j 2026.x database with Graph Data Science**.

```bash
export NAM_TEST_NEO4J_URI=bolt://127.0.0.1:7687
export NAM_TEST_NEO4J_USER=neo4j
export NAM_TEST_NEO4J_PASSWORD=<throwaway-password>
export NAM_TEST_NEO4J_DATABASE=neo4j
```

**The tests wipe data, constraints and indexes before every test.** Never point them at a database containing data you need, and never run two suites against one database concurrently. The CI runner `.github/scripts/run_suite.sh <suite> neo4j` requires the URI and password and sets `NAM_TEST_REQUIRE_NEO4J=1`.

Tests use scripted models and closed local model endpoints. Do not add a test that requires a paid model, a real provider key or a hosted workspace.

### Regression tests

The `w0_exit` marker selects tests that compare results with recordings when optional features are switched off. It also covers fulltext search crowding, replay safety for repeated writes and query plans for scoped statements.

Run `NAM_TEST_NEO4J_URI=bolt://127.0.0.1:1 uv run pytest -q -m w0_exit` on Relate. For both engines, use the disposable Neo4j setup above and set `NAM_TEST_REQUIRE_NEO4J=1`.

## Python contribution rules

- Keep Neo4j and Relate behavior aligned. Use their common Cypher subset and route scope-filtered statements through `src/neo4j_agent_memory/_scope_filter.py`.
- Use `_rewrite` for canned Cypher substitutions. An edit that breaks a rewrite fails at import or on first use, before the statement runs.
- Run `tests/test_query_plans.py` when changing store queries and keep `tests/plan_allowlist.toml` current only where a plan legitimately changes.
- Optional behavior is off by default. Preserve existing results and the `tests/test_off_means_unchanged*.py` recordings when its switch is off.
- Preserve the public `Memory` API, result types, errors and resource-ownership rules documented in `README.md`.
- Put schema changes in `src/neo4j_agent_memory/schema/v2.py` and record them in `src/neo4j_agent_memory/schema/CHANGELOG.md`.
- Quote stored text inserted into prompts or context with `src/neo4j_agent_memory/_quote.py`.
- Add focused tests for the behavior changed, on both engines for store-level behavior.

The LangChain and Pydantic AI adapters are separate distributions with their own `pyproject.toml`, `uv.lock` and tests. They depend on the core through the protocols in `neo4j_agent_memory.api`; do not make them depend on a concrete store.

## Example notebooks

Run `make test-examples` for embedded Relate. For both engines, run `.github/scripts/run_suite.sh examples neo4j` with a direct Bolt URI on loopback and an exclusive disposable Neo4j database with GDS. The suite wipes it before each Neo4j case. Each notebook gets a fresh kernel with no inherited provider keys or reader database settings. Python socket connections are limited to loopback.

Follow [Adding a notebook](examples/README.md#adding-a-notebook). Name the engines in metadata, use public calls, tag Cypher reads `graph-view` and assert on structure. Keep provider key reads, testing imports and model construction in one `models` cell copied from `00-smoke.ipynb`. Use the scripted stand-ins for tests. Close every resource and print one final `USAGE` line. A model-free story omits the models cell and reports zeros.

[Record outputs separately](examples/README.md#recording-output). A maintainer handles real model runs with their own key. Remove execution timings, inspect all saved outputs for sensitive details and rerun the tests before committing.

## Architecture decisions

Use [DESIGN.md](DESIGN.md) for the current architecture and the [ADR vault](docs/adr/README.md) for the reasoning behind it. Include a numbered ADR when a change introduces or revises a lasting design decision. The vault guide covers metadata, relationship links and read-only Relate queries.

Agents and other contributors who are not maintainers write new ADRs with `status: proposed`. Only a maintainer can accept or reject an ADR. A maintainer records acceptance or rejection in their own commit or an explicit PR review. Contributors may apply that written instruction in the same PR if they quote and link the decision in the ADR’s evidence. [#508](https://github.com/neo4j-labs/agent-memory/issues/508) covers the fields for the decision date and who decided.

You can discuss and implement a proposal unless the issue requires a ruling first. Changes to public contracts, isolation, erasure, the schema or dependencies require explicit maintainer acceptance of the ADR before merge. The ADR and implementation can share a PR.

Keep the earlier decision in force until a maintainer accepts its replacement. Only then mark the earlier ADR `superseded`. For a partial replacement, name the rule that changed and preserve the rest.

## Open questions in issues

- **The suggestion stands.** Apply the suggestion and name it in the PR. A maintainer may overrule it in review.
- **Propose in the pull request.** Mark your answer as proposed and describe the alternatives in the PR for a maintainer to review.
- **Ask a maintainer before building.** For questions about who can read or erase data or what a public call means, ask on the issue and wait for a maintainer’s written reply there before building. Quote the reply in the PR.

## Documentation

Read [`docs/README.md`](docs/README.md) before editing the site. It defines the Antora layout, Diátaxis page types, example recording, generated-reference tools and publication constraints.

In brief:

1. Every code block includes a maintained file from `docs/modules/ROOT/examples/`.
2. Python examples run in tests, and displayed output comes from recorded `.out` files.
3. Live Cypher examples run against the sample graph during the site build.
4. Generated API, configuration, schema and search/context reference partials must be regenerated, not hand-edited.
5. Every public page states that 1.0 is unreleased and avoids internal planning history.

Run the affected documentation tests and build:

```bash
NAM_TEST_NEO4J_URI=bolt://127.0.0.1:1 uv run pytest -q \
  tests/test_readme_examples.py tests/test_docs_examples.py tests/test_docs_site.py \
  tests/test_docs_api_reference.py tests/test_docs_schema_reference.py
make docs
make docs-browser  # optional locally; requires Google Chrome
```

Adapter-backed examples are checked by `make test-langchain` and `make test-pydantic-ai`. Neo4j-backed examples run in the Neo4j CI job or locally against a disposable server.

## TypeScript contributions

The TypeScript client under `typescript/` is a client of hosted NAMS, not of the Python 1.0 `Memory` API. Its `package.json` is the source of truth for scripts.

```bash
make ts-install
make ts-test
make ts-test-unit
make ts-test-integration
make ts-lint
make ts-build
make ts-pack
```

The TypeScript e2e, TCK and publish workflows remain independent of the Python suites. This branch has no root TypeDoc target: the client's generated API reference belongs to its documentation workflow on `main`.

TypeScript releases use the existing `typescript-v*` tags for `@neo4j-labs/agent-memory` and `nams-ai-provider-v*` tags for `@neo4j-labs/nams-ai-provider`. Only authorized maintainers should create release tags. Follow the package-specific changelogs and version checks; do not infer that a source-version change has been published.

Python 1.0 has no release or publish workflow on this branch. Do not add one as part of a feature change.

## Continuous integration

| Trigger | Python and documentation behavior |
|---|---|
| Pull request opened, updated or reopened against `main` or `v1.0-graphrag-gds` | `ci.yml` runs the Relate library suite on Python 3.11, 3.12 and 3.14 independently of the two 3.13 library shards, and installs the built wheel on macOS and Windows to run the README samples. The kit, adapters, notebooks and documentation build use 3.13. |
| Same pull request with `ci:neo4j` | `ci-neo4j.yml` also runs all suites with Python 3.13 and Neo4j 2026.10.2 with GDS. Adding a label while `ci:neo4j` is present triggers a run. |
| Push to `main` or `v1.0-graphrag-gds` | Both workflows on Python 3.13 |
| Scheduled `nightly.yml` at 03:23 UTC, once registered | Both workflows and the Python 3.11 and 3.14 Relate library jobs when `main` has a commit in the last 24 hours. Only the activity check runs otherwise. |
| Manual `nightly.yml` dispatch, once registered | Both workflows regardless of activity. Enable `pythons` to add 3.11 and 3.14. |

Add the Neo4j label with `gh pr edit <number> --add-label ci:neo4j`. It remains effective on later pushes until removed. Pull requests targeting other branches do not run these two workflows.

CI is advisory, but an unexpected skip or missing backend half is a failure. Run the relevant Make targets locally and report the result in your pull request, especially for a cross-cutting change that does not exercise every suite.

Only the Python 3.13 library shards set `NAM_COVERAGE=1`. After checking each collected test has one JUnit result, Actions combines the shards per workflow and publishes `coverage.xml` as `coverage-relate` or `coverage-neo4j`. See each job summary for line and branch percentages. Coverage excludes subprocesses and has no threshold or external upload. Use `NAM_COVERAGE=1 UV_PYTHON=3.13 .github/scripts/run_suite.sh library relate` to measure locally.

Maintainers handle the rollout after merge.

1. Confirm the check names on a pull request into `v1.0-graphrag-gds`. Make the two Relate library shards, both Python compatibility jobs, the compliance kit, both adapters and `docs / site` required in branch settings. Decide whether to require the aggregate and notebook jobs too. Keep Neo4j optional while it depends on a label.
2. Record a scheduling plan on [#521](https://github.com/neo4j-labs/agent-memory/issues/521). GitHub needs `nightly.yml` on the default branch for scheduling and manual dispatch. Keep its version job and `pythons` input until the plan addresses both together. Once registered, dispatch it and link the run on the issue.

## Pull requests

1. Branch from `v1.0-graphrag-gds` for 1.0 work and open the pull request against that branch.
2. Keep the change scoped and update documentation with the behavior it describes.
3. Run the narrow affected checks, then the relevant complete suite targets.
4. Describe user-facing effects, schema effects and any validation that could not run.
5. Do not include generated build output, credentials, local database files or unrelated formatting changes.

### Direct Relate transfer tests

The Neo4j job installs the standalone Relate 1.6.0 Linux CLI and checks its SHA-256 against the digest pinned from the signed [release manifest](https://github.com/relatedb/relate/releases/tag/v1.6.0). When updating the pin, verify the new manifest using the [Relate release signing instructions](https://relatedb.ai/docs/get-started/install/).

To exercise both transfer scenarios locally, put `relate` on `PATH` and expose the Query API of the **same disposable database** as the Bolt fixture. The HTTP endpoint defaults to `http://127.0.0.1:7474`. Set `NAM_TEST_NEO4J_HTTP_URI` for another loopback port. The tests compare the two store origins before running the documented command. They cover idempotent state transfer and a real slice pull followed by offline writes. Without the standalone executable these two tests are not collected locally.
