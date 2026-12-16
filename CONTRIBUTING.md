# Contributing to Neo4j Agent Memory

This is a Neo4j Labs project. For general questions and support, use the [Neo4j Community Forum](https://community.neo4j.com).

The root Python package on this branch is the **unreleased 1.0 rewrite**. Read [README.md](README.md) for its API and current limitations. The 0.8 `MemoryClient` API, the 0.8 root example applications, MCP server and CLI are not part of this branch; the root [`examples/`](examples/README.md) folder holds Jupyter notebooks for 1.0. The independent TypeScript NAMS client remains in [`typescript/`](typescript/).

## Development setup

Install [uv](https://docs.astral.sh/uv/) and Python 3.13. Node 22 or later is needed for the documentation site; Node 22.23.4 or later is needed for the TypeScript client. The browser documentation check also needs Google Chrome.

```bash
git clone --branch v1.0-graphrag-gds https://github.com/neo4j-labs/agent-memory.git
cd agent-memory
make install
make test
```

`make install` runs `uv sync --extra relate --extra tck --extra nams --extra server`, including the development dependency group. `make test` runs the root suite on embedded Relate with Neo4j pointed at a closed port, so it needs no database or API key.

Run `make help` for every supported target. The Makefile deliberately has no lint, mypy, example-application or package-publishing targets: this branch does not configure those 0.8 tools or contain those applications. `make test-examples` runs the example notebooks (below).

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

Store-level tests are parameterized over embedded Relate and Neo4j. To run the Neo4j half, use a disposable **Neo4j 2026.x database with Graph Data Science** and set:

```bash
export NAM_TEST_NEO4J_URI=bolt://127.0.0.1:7687
export NAM_TEST_NEO4J_USER=neo4j
export NAM_TEST_NEO4J_PASSWORD=<throwaway-password>
export NAM_TEST_NEO4J_DATABASE=neo4j
```

**The tests wipe data, constraints and indexes before every test.** Never point them at a database containing data you need, and never run two suites against one database concurrently. Use `.github/scripts/run_suite.sh <suite> neo4j` for the full CI behavior; it sets `NAM_TEST_REQUIRE_NEO4J=1`, so an unreachable server fails rather than skips.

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

The notebooks in [`examples/`](examples/README.md) show 1.0 at work and double as tests: `make test-examples` runs each one top to bottom in a fresh kernel on the stand-in models of `neo4j_agent_memory.testing`, with no key, as the `relate / examples` CI job does. `examples/README.md` says how to run them with a key or on Neo4j.

To add one, follow "Adding a notebook" in `examples/README.md`: one models cell, tagged `models`, copied from `00-smoke.ipynb`; the engines in the notebook's metadata; checks on structure, never on a model's wording; and a last cell that closes every memory and prints the `USAGE` line. Commit it with the outputs of a run with a model, after checking that they show no local path, user name or secret and removing the cells' execution timings; `tests/test_examples.py` checks the committed outputs for local paths.

## Architecture decisions

Use [DESIGN.md](DESIGN.md) for the current architecture and the [ADR vault](docs/adr/README.md) for the reasoning behind it. Include a numbered ADR when a change introduces or revises a lasting design decision. The vault guide covers metadata, relationship links and read-only Relate queries.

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
| Pull request targeting `main` or `v1.0-graphrag-gds` | `ci.yml`: library, compliance-kit and adapter suites on Relate, plus the documentation build |
| Same pull request with `ci:neo4j` | `ci-neo4j.yml` also runs all suites against Neo4j 2026.10.2 with GDS |
| Push to `main` or `v1.0-graphrag-gds` | Both workflows |
| Nightly or manual `nightly.yml` | Both workflows, with optional Python 3.11 and 3.14 Relate coverage |

Add the Neo4j label with `gh pr edit <number> --add-label ci:neo4j`. It remains effective on later pushes until removed. Pull requests targeting other branches do not run these two workflows.

CI is advisory, but an unexpected skip or missing backend half is a failure. Run the relevant Make targets locally and report the result in your pull request, especially for a cross-cutting change that does not exercise every suite.

## Pull requests

1. Branch from `v1.0-graphrag-gds` for 1.0 work and open the pull request against that branch.
2. Keep the change scoped and update documentation with the behavior it describes.
3. Run the narrow affected checks, then the relevant complete suite targets.
4. Describe user-facing effects, schema effects and any validation that could not run.
5. Do not include generated build output, credentials, local database files or unrelated formatting changes.

### Direct Relate transfer tests

The Neo4j job installs the standalone Relate 1.6.0 Linux CLI and checks its SHA-256 against the digest pinned from the signed [release manifest](https://github.com/relatedb/relate/releases/tag/v1.6.0). When updating the pin, verify the new manifest using the [Relate release signing instructions](https://relatedb.ai/docs/get-started/install/).

To exercise both transfer scenarios locally, put `relate` on `PATH` and expose the Query API of the **same disposable database** as the Bolt fixture. The HTTP endpoint defaults to `http://127.0.0.1:7474`. Set `NAM_TEST_NEO4J_HTTP_URI` for another loopback port. The tests compare the two store origins before running the documented command. They cover idempotent state transfer and a real slice pull followed by offline writes. Without the standalone executable these two tests are not collected locally.
