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
| [`04-erasure-and-audit.ipynb`](04-erasure-and-audit.ipynb) | Audit a deletion across four levels of memory, an offline copy and an old backup | Relate, Neo4j |
| [`05-evaluate-and-improve.ipynb`](05-evaluate-and-improve.ipynb) | Judge kettle returns, review and publish a skill, then compare two frozen run sets | Relate, Neo4j |

Notebooks 04 and 05 have no saved output. Leave `OPENAI_API_KEY` unset for reproducible results.
Other model-backed notebooks show the output of a run with a real model. Your own run will differ wherever
a model's wording appears. Model-free notebooks run without a provider and report zero model use.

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

With `OPENAI_API_KEY` unset, a notebook's models cell builds the deterministic stand-ins from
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

To use another provider, change only that cell. The stand-ins cache calls in memory. With a real
provider, every model call goes through a `ModelCaller` with a cache on disk in `NAM_EXAMPLES_CACHE`
or by default `examples/.cache` (git-ignored). Repeating a cached request avoids a new call.
The last cell of each notebook prints one line, `USAGE` followed by
the chat and embedding requests and tokens of the run and the calls the cache answered. Run a notebook
again with the same cache and the cache answers the calls it has seen: the requests fall and
`cached_requests` rises. A notebook never
prints a key, a password or the model's name from the environment.

## With Neo4j

Set `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD` and `NEO4J_DATABASE` for an **empty, disposable
Neo4j 2026.x database with Graph Data Science**. The username and database default to `neo4j`.
Notebook 02 requires Neo4j. With `NEO4J_URI` unset, 00, 03, 04 and 05 use embedded Relate.

Notebook 04 deletes example data and keeps the remaining graph on Neo4j. Use a fresh, empty database
with exclusive access for every run. The notebook refuses a nonempty database, including one with
erasure records left by a reset. It removes its temporary files at the end.

Notebook 05 leaves its runs and published skill on Neo4j. Use a fresh, empty database with
exclusive access for every run. It refuses to seed an existing memory and removes its temporary
export when it closes. The example scripts the improvement in the second batch of returns.

Give 02 and 03 exclusive access to their database. On a fresh database, `setup()` creates the schema.
Both notebooks default to `RESET_MEMORY = False` and stop before seeding an existing memory.

**To discard a previous run**, close the previous notebook's connections and stop any other clients.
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
of this folder, on each engine its metadata names. It starts kernels without inherited provider keys,
database settings or a reader's profile. A Python audit hook restricts socket connections and name
lookups to loopback, including IPv4 and IPv6. This allows an in-process server for sync. Run only
trusted notebooks. The hook cannot isolate arbitrary native code or subprocesses.

Each cell has a 600-second timeout. A failing cell shows its source and traceback. The test checks
the final `USAGE` line and inspects fresh and saved outputs for local paths and execution timings.
It never compares output text with the saved run. Run these commands from the repository root.

```bash
make test-examples                                   # every notebook on embedded Relate, as CI runs them
NAM_TEST_NEO4J_URI=bolt://127.0.0.1:1 uv run --group examples --extra relate --extra nams --extra server \
  pytest -p no:cacheprovider tests/test_examples.py -k relate-00   # one notebook on one engine
```

Each case ID combines the engine and the notebook number (`relate-00`, `neo4j-02`). CI uses the
engine in the ID to check that the required cases ran.

For Neo4j tests, give the suite exclusive use of a **disposable Neo4j 2026.x database with GDS**.
Use a direct Bolt URI on loopback. The runner rejects other targets before probing the server.
**The suite wipes this database before every Neo4j case**, regardless of `RESET_MEMORY`. It passes only
the selected test connection to the kernel as the four `NEO4J_*` variables. Export the disposable
database's password as `NAM_TEST_NEO4J_PASSWORD` before running this command.

```bash
NAM_TEST_NEO4J_URI=bolt://127.0.0.1:7687 .github/scripts/run_suite.sh examples neo4j
```

CI runs the Relate cases in `ci.yml` (job `relate / examples`) and both in `ci-neo4j.yml`. CI uses
no real model key.

## Adding a notebook

- Number it in reading order and add its row to the table above.
- The first markdown cell gives the title, says that 1.0 is unreleased, what the notebook shows, the
  engines it runs on, and what it imports from `support`.
- For a model-backed story, copy the first code cell of `00-smoke.ipynb`, tagged `models`. Keep all
  provider key reads, provider and `neo4j_agent_memory.testing` imports and model construction there.
  Add the teaching the story needs. Define `embedder`, `embedding` (the `EmbeddingConfig`), `llm`
  and `calls` (the `ModelCaller`). Show each stage's model calls after flushing or learning.
- For a model-free story, omit the provider, models cell and ledger. In the last cell, after cleanup,
  run `import json` and `from support import USAGE_KEYS`. End with
  `print("USAGE " + json.dumps(dict.fromkeys(USAGE_KEYS, 0)))`.
- Name the engines in the notebook's metadata, `{"agent_memory": {"engines": ["relate"]}}` (`relate`,
  `neo4j` or both). The default is Relate. An absent or unreachable target skips the Neo4j cases
  unless `NAM_TEST_REQUIRE_NEO4J=1` makes them fail. A notebook on Neo4j reads only `NEO4J_URI`,
  `NEO4J_USERNAME`, `NEO4J_PASSWORD` and `NEO4J_DATABASE`, which the test sets.
- Open local stores in a `tempfile.TemporaryDirectory()`. Close every memory, stop any servers,
  close caller-owned drivers and remove the folder before printing the only `USAGE` line.
- For a model-backed notebook, pass the same `calls=calls` and matching `embedder` and `embedding`
  to each memory so one ledger counts the whole run. Call `print_usage(calls, embedding)` once
  and print nothing else in the last code cell.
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

CI checks Python source before execution. It reports the notebook and cell for duplicate `models`
tags, model imports, construction or key reads outside that cell, private imports or attributes,
and raw Cypher outside a `graph-view` cell. Use a tagged read for graph views. The checks recognize
the usual import, constructor, key and query forms. Review shared ledger use, cleanup, teaching
and assertions when adding a story.

## Recording output

Run `make test-examples` first and test each Neo4j case against a disposable target as above.
CI never records outputs. For a model-backed story, a maintainer runs a separate session with
their own provider key. Start a fresh kernel, use an empty store, run all cells in order and
save the notebook. Keep reset off. For a model-free story, record the same way without a key.

Remove execution timing metadata. Review the diff, including HTML and widget output, for paths,
credentials, hostnames and identifying details. Keep the cache private and out of Git. Run
`make test-examples` once more to check the saved notebook before committing it.
