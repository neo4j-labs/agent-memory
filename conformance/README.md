# Compliance kit runs

The compliance kit ([neo4j-labs/agent-memory-tck](https://github.com/neo4j-labs/agent-memory-tck), pinned to a commit in `pyproject.toml` under `[tool.uv.sources]`) is installed by the `tck` extra. These commands run the kit's own Bronze, Silver and Gold tests, unmodified, against `neo4j_agent_memory.tck_adapter.MemoryAdapter`. No LLM is configured. Platinum (hosted-service operations) is deselected.

Run from the repository root. Install once:

```bash
uv sync --extra relate --extra tck
```

## Embedded Relate (no Neo4j server, no network)

```bash
uv run --extra relate --extra tck python -m pytest -c conformance/pytest.ini --nam-backend=relate
```

For the same Relate invocation and skip checks as CI, run `make test-tck` from the repository root.

The store is a fresh file in pytest's temporary directory. The summary line reports whether `neo4j`, `graphdatascience` or `neo4j_graphrag.llm` were imported during the run, and the run fails if any was.

## Neo4j 2026.x

```bash
uv run --extra relate --extra tck python -m pytest -c conformance/pytest.ini --nam-backend=neo4j
```

The server is read from `NAM_TEST_NEO4J_URI`, `NAM_TEST_NEO4J_USER`, `NAM_TEST_NEO4J_PASSWORD` and `NAM_TEST_NEO4J_DATABASE`, with defaults for a local test container (`bolt://127.0.0.1:17687`, user `neo4j`, database `neo4j`). The password comes from `NAM_TEST_NEO4J_PASSWORD`; its default, `not-a-real-password`, is a placeholder that no database accepts. **The database is wiped, schema included, at the start of the run**, because the kit needs a store sized for 1536 dimensions. Point it only at a database dedicated to tests. For the CI invocation, run `.github/scripts/run_suite.sh tck neo4j` from the repository root.

## Options

- `--nam-embedder=mock` (default) uses the kit's deterministic `MockEmbedder` (1536 dimensions) so the vector legs run; `--nam-embedder=none` runs with no embedder, fulltext only. Without an embedder, `get_similar_traces` searches the fulltext index on `ReasoningTrace.task` and its vector leg reports itself skipped.
- Add `--json-report --json-report-file=results.json` for the kit's report format (`uv run tck results.json ...`).

## Why `python -m pytest` and `--noconftest`

The kit's `tck/tests/v1/conftest.py` wires its own reference adapter, and pytest prefers a conftest fixture over a plugin's. `pytest.ini` therefore disables conftest files and loads `conformance/tck_plugin.py`, which provides the same fixtures the kit's `tck/tests/conftest.py` defines (`adapter`, the clean-up before each test, `session_id`, `mock_embedder`). `python -m` puts the repository root on `sys.path` so the plugin can be loaded with `-p conformance.tck_plugin`.
