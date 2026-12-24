# Example notebooks

> neo4j-agent-memory 1.0 is unreleased. These notebooks run against the `v1.0-graphrag-gds` branch.

Jupyter notebooks that show the 1.0 library at work, each telling one story from an empty store to the
result. They double as tests: CI runs every one of them top to bottom on deterministic stand-in models,
so a notebook that stops working fails the build.

| Notebook | What it shows | Engines |
|---|---|---|
| [`00-smoke.ipynb`](00-smoke.ipynb) | The template: the models cell, a memory, `remember`, `flush`, `context` and the closing cell | Relate, Neo4j |
| [`01-one-agent-relate.ipynb`](01-one-agent-relate.ipynb) | One agent's memory on embedded Relate | Relate |
| [`02-one-agent-neo4j-gds.ipynb`](02-one-agent-neo4j-gds.ipynb) | The same agent on Neo4j with Graph Data Science | Neo4j |
| [`03-organisational-memory.ipynb`](03-organisational-memory.ipynb) | Neo4j (or an embedded Relate file) as the organisation's memory for three agents that each keep their own on Relate | Relate, Neo4j |
| [`05-evaluate-and-improve.ipynb`](05-evaluate-and-improve.ipynb) | Judge two frozen samples of returns, inspect tool gaps and publish a skill from the successful traces | Relate, Neo4j |

Where a notebook includes saved output, it comes from a run with a real model. Your own run may differ.
Run notebook 05 with the stand-ins to see the stage reports without a key.

## Install

From the repository root, with [uv](https://docs.astral.sh/uv/) and Python 3.13:

```bash
uv sync --group examples --extra relate --extra nams --extra server
```

The `examples` dependency group adds the kernel, the notebook runner, the OpenAI provider classes of
neo4j-graphrag and `neo4j-viz`. Open the notebooks with any Jupyter front end on that environment, for
example `uv run --group examples --with jupyterlab jupyter lab`, or VS Code with the environment's
interpreter. Start the front end from the repository root or from `examples/`: a notebook imports its
helpers from `examples/support/`, which must be on the kernel's path (the notebook's own folder is).

## Without a model key

With `OPENAI_API_KEY` unset, each notebook's models cell builds the deterministic stand-ins from
`neo4j_agent_memory.testing`: `ScriptedEmbedder`, a bag-of-words embedder, and `ScriptedLLM`, which
answers each write stage from rules over the prompt. They need no key, no network and no server, and
give the same result on every run.

What a real model would infer, the stand-in is *taught* in the models cell: the entity names extraction
should find, the relations between them, and the *slots*, values that hold one value at a time (a plan, a
budget), read from a message by a pattern. Results that depend on that teaching (which entities appear,
which statement supersedes another) come from the teaching, not from reading the text. The rules
themselves are in the module's docstring.

## With a model key

Set `OPENAI_API_KEY` before starting the kernel and the same models cell builds:

- `OpenAILLM(model_name=...)`, with the model named by `NAM_EXAMPLES_CHAT_MODEL` (default `gpt-6-luna`);
- `OpenAIEmbeddings(model="text-embedding-3-small")`, with 1536 dimensions.

To use another provider, change only that cell. Every model call goes through a `ModelCaller` with a
cache on disk, in `NAM_EXAMPLES_CACHE` or by default `examples/.cache` (git-ignored), so running an
unchanged cell again makes no new call. The last cell of each notebook prints one line, `USAGE` followed by
the chat and embedding requests and tokens of the run and the calls the cache answered. Run a notebook
again with the same cache and the cache answers the calls it has seen: the requests fall and
`cached_requests` rises. A notebook never
prints a key, a password or the model's name from the environment.

## With Neo4j

Set `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD` and `NEO4J_DATABASE` for an **empty, disposable
Neo4j 2026.x database with Graph Data Science**. The username and database default to `neo4j`.
Notebook 02 requires Neo4j. With `NEO4J_URI` unset, 00, 03 and 05 use embedded Relate.

Give 02, 03 and 05 exclusive access to their database. On a fresh database, `setup()` creates the schema.
For each run of 05, use a fresh database. It stops if the memory is already initialized.
Notebooks 02 and 03 default to `RESET_MEMORY = False` and stop before seeding an existing memory.

**To discard a previous run of 02 or 03**, close the previous notebook's connections and stop any other clients.
Set `RESET_MEMORY = True` in the setup cell only for this rerun on the initialized, writable example
database. `Memory.reset()` deletes data across all users, including workbench records, nodes with a
library label (even if they also carry other labels) and their incident relationships. It drops the
library's indexes and constraints. It keeps the store origin, model evidence, erasure records,
tombstones and withdrawals. The following `setup()` uses the selected model and dimensions.

You can repeat 03 this way even after forgetting Alice. Run it from the top with the real clock and
the fresh Relate files the notebook creates. Earlier deletion records can still appear in a new slice.
Never reset a local sync cache.

## Running them as tests

`tests/test_examples.py` runs every notebook here top to bottom in a fresh kernel, from a temporary copy
of this folder, on each engine its metadata names. It removes `OPENAI_API_KEY` (which every models
cell tests) and the `NEO4J_*` and `NAM_EXAMPLES_*` variables from the kernel's environment, so the
notebooks always run on the stand-ins, and it fails when a cell raises (the log shows
the cell and its traceback), when the last cell does not print the `USAGE` line, or when an output holds a
local path. It never compares outputs with the committed ones. From the repository root:

```bash
make test-examples                                   # every notebook on embedded Relate, as CI runs them
NAM_TEST_NEO4J_URI=bolt://127.0.0.1:1 uv run --group examples --extra relate --extra nams --extra server \
  pytest -p no:cacheprovider tests/test_examples.py -k relate-00   # one notebook on one engine
```

A case's id is the engine and the notebook's number (`relate-00`, `neo4j-02`), not its file name: CI
counts a case whose id contains `neo4j` as a Neo4j case.

The Neo4j cases run only when `NAM_TEST_NEO4J_URI` names a database that may be wiped (the test wipes it
first, as the library's tests do) and set the notebook's `NEO4J_*` variables from it:

```bash
NAM_TEST_NEO4J_URI=bolt://127.0.0.1:7687 NAM_TEST_NEO4J_PASSWORD=<throwaway> \
  .github/scripts/run_suite.sh examples neo4j
```

CI runs the Relate cases in `ci.yml` (job `relate / examples`) and both in `ci-neo4j.yml`. No CI step has
a model key.

## Adding a notebook

- Number it in reading order and add its row to the table above.
- The first markdown cell gives the title, says that 1.0 is unreleased, what the notebook shows, the
  engines it runs on, and what it imports from `support`.
- The first code cell is the models cell, tagged `models`: copy `00-smoke.ipynb`'s and add the teaching
  the story needs. It is the only cell that builds a model or imports `neo4j_agent_memory.testing`.
  It defines `embedder`, `embedding` (the `EmbeddingConfig`), `llm` and `calls` (the `ModelCaller`).
- Name the engines in the notebook's metadata, `{"agent_memory": {"engines": ["relate"]}}` (`relate`,
  `neo4j` or both). The test runs the notebook once per engine named; a `neo4j` case runs only when the
  suite has a database it may wipe, and skips otherwise. A notebook on Neo4j reads only `NEO4J_URI`,
  `NEO4J_USERNAME`, `NEO4J_PASSWORD` and `NEO4J_DATABASE`, which the test sets.
- Every `Memory` the notebook opens, however many (a central one and several local ones, or two over
  one store), takes the same `calls=calls` and an `embedder` that matches the same `embedding`, so one
  ledger counts the whole run.
- Open stores in a `tempfile.TemporaryDirectory()`. The last code cell closes every memory the notebook
  opened, removes the folder and calls `print_usage(calls, embedding)` once, and prints nothing else:
  copy `00-smoke.ipynb`'s.
- Raw Cypher goes only in a cell tagged `graph-view`, whose point is to show the stored graph. It reads
  with the store's read call, `rows = await memory.store.read(cypher, params)` (`params` a dict, `{}`
  when there is none; on Neo4j it runs in a read transaction), and prints with `show_rows(rows)` from
  `support`. Stored properties are camelCase. Every other cell uses the library's public calls.
- Call the library from the notebook's own cells. `support/` holds only what a reader need not read: the
  story's data under `support/stories/`, printing helpers (`show_flush`, `show_rows`), the cache and the
  usage line.
- Check structure, never a model's wording: a count is at least one, a section is present, a refused call
  raised the expected error.
- Print no absolute path, user or host name, secret, model name from the environment or elapsed time.
- Commit it with the outputs of a run with a model, with the cells' execution timings removed.

The test checks the engines in the metadata, the `USAGE` line and that no output shows a local path.
The other rules above are conventions that no test checks yet: one `models` cell, no import of
`neo4j_agent_memory.testing` outside it, no private attribute of the library, raw Cypher only in
`graph-view` cells, one `ModelCaller` for every memory, and connections only to the stores the notebook
opens.
