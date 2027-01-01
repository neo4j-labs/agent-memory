# Example notebooks

> neo4j-agent-memory 1.0 is unreleased. These notebooks run against the `v1.0-graphrag-gds` branch.

Jupyter notebooks that show the 1.0 library at work, each telling one story from an empty store to the
result. They double as tests: CI runs every one of them top to bottom with deterministic stand-ins or no model,
so a notebook that stops working fails the build.

| Notebook | What it shows | Engines |
|---|---|---|
| [`00-smoke.ipynb`](00-smoke.ipynb) | The template: the models cell, a memory, `remember`, `flush`, `context` and the closing cell | Relate, Neo4j |
| [`01-one-agent-relate.ipynb`](01-one-agent-relate.ipynb) | One agent's memory on embedded Relate | Relate |
| [`02-one-agent-neo4j-gds.ipynb`](02-one-agent-neo4j-gds.ipynb) | The same agent on Neo4j with Graph Data Science | Neo4j |
| [`03-organisational-memory.ipynb`](03-organisational-memory.ipynb) | Neo4j (or an embedded Relate file) as the organisation's memory for three agents that each keep their own on Relate | Relate, Neo4j |
| [`04-erasure-and-audit.ipynb`](04-erasure-and-audit.ipynb) | Audit a deletion across four levels of memory, an offline copy and an old backup | Relate, Neo4j |
| [`05-evaluate-and-improve.ipynb`](05-evaluate-and-improve.ipynb) | Judge kettle returns, review and publish a skill, then compare two frozen run sets | Relate, Neo4j |
| [`06-hostile-client.ipynb`](06-hostile-client.ipynb) | Check session grants, a refused HTTP refresh and offline erasure, with separate evidence from the regression suite | Relate, Neo4j |

Leave `OPENAI_API_KEY` unset for reproducible results. The [smoke notebook](https://github.com/neo4j-labs/agent-memory/pull/553)
retains an earlier real-model recording. [Notebooks 01–03](https://github.com/neo4j-labs/agent-memory/pull/554)
retain real-model outputs including cached responses. A fresh run may differ. Notebooks 04–06
have no saved output. Model-free notebooks run without a provider and report zero model use.

## Install

From the repository root, with [uv](https://docs.astral.sh/uv/) and Python 3.13:

```bash
uv sync --locked --group examples --extra relate --extra sync --extra server
```

Notebook 03 uses `HttpRemote` from the `sync` extra. Each agent passes a loopback endpoint and
its own token. The notebook also hosts the reference server, so it needs the `server` extra.
For separate processes, see [Sync a local store over HTTP](../docs/modules/ROOT/pages/how-to/sync-over-http.adoc).

The `examples` dependency group adds the kernel, the notebook runner, the OpenAI provider classes of
neo4j-graphrag and `neo4j-viz`. Open the notebooks with VS Code using the environment's interpreter
or launch JupyterLab from the repository root. Run each notebook in its own folder so the kernel
can import the helpers in `examples/support/`.

```bash
uv run --locked --group examples --extra relate --extra sync --extra server --with jupyterlab jupyter lab
```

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

If you set `OPENAI_API_KEY` before starting the kernel, running a model-backed notebook sends
example data to OpenAI and can incur charges. The cell tagged `models` builds `OpenAIEmbeddings`
with `text-embedding-3-small` (1536 dimensions). For chat, it builds `OpenAILLM` with
`NAM_EXAMPLES_CHAT_MODEL` (default `gpt-6-luna`). Notebook 03 uses only embeddings and leaves
`llm = None`.

Every memory shares one `ModelCaller` per run. The stand-ins cache calls in memory. For a real
provider, `model_caller()` uses a `FileCache` in the ignored `examples/.cache/` directory.
`NAM_EXAMPLES_CACHE` can point to a different private directory outside the checkout. Keep
all caches private. Identical requests can hit the cache even within the first run.

In 01–05, the table before the final cell groups the ledger by stage. It separates requests,
cache hits and failed requests. Earlier `show_flush` reports include cache hits in model calls.
The last cell prints one `USAGE` line with requests and tokens by kind (chat or embedding)
and total cache hits. Token counts may be estimates. The ledger cannot tell whether a failed
request incurred a charge.

## With Neo4j

Set `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD` and `NEO4J_DATABASE` for an **empty, disposable
Neo4j 2026.x database with Graph Data Science**. The username and database default to `neo4j`.
Notebook 02 requires Neo4j. With `NEO4J_URI` unset, 00 and 03–06 use embedded Relate.

Notebook 04 deletes example data and keeps the remaining graph on Neo4j. Use a fresh, empty database
with exclusive access for every run. The notebook refuses a nonempty database, including one with
erasure records left by a reset. It removes its temporary files at the end.

Notebook 05 leaves its runs and published skill on Neo4j. Use a fresh, empty database with
exclusive access for every run. It refuses to seed an existing memory and removes its temporary
export when it closes. The example scripts the improvement in the second batch of returns.

Notebook 06 runs without a model. It starts a loopback server with temporary tokens and
removes its Relate files on cleanup. It refuses a nonempty database and leaves the sample on
Neo4j. Give it a fresh, empty, exclusive database for every run. Report any authorization
regression [privately](../SECURITY.md).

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
NAM_TEST_NEO4J_URI=bolt://127.0.0.1:1 uv run --locked --group examples --extra relate --extra sync --extra server \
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
  to each memory so one ledger counts the whole run. Use `show_stage_usage(calls)` after the last
  model call, as in 01–05. Call `print_usage(calls, embedding)` once in the last code cell and
  print nothing else there.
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

## Maintainer checks with real models

Only a maintainer runs the provider checks for [#532](https://github.com/neo4j-labs/agent-memory/issues/532)
with their own credentials. Builders, reviewers and CI use stand-ins or no model.

1. Run `make test-examples` and the [Neo4j test command](#running-them-as-tests) with a separate
   disposable database. Note the checkout revision with `git rev-parse HEAD` and the installed
   library version with `uv pip show neo4j-agent-memory`. Copy only the version number.
2. Set the provider key in the environment before launching Jupyter. Never put a key in a cell
   or repository file. To switch providers, edit only the `models` cell. Keep `calls = model_caller()`
   and set `EmbeddingConfig` to the embedder's model name and vector length. Use a distinct chat
   model name and a neo4j-graphrag class with structured output for 01, 02, 04 and 05. For 05,
   keep `scripted = False` on the provider path. For 03, switch only the embedder.
3. For each notebook, start a fresh kernel with **empty stores**. Relate uses new temporary files.
   For [Neo4j](#with-neo4j), use an exclusive, empty disposable database for each run. Leave
   `RESET_MEMORY` off. Reusing an old vector index can raise `EmbeddingMismatchError`. Start with
   a new private cache directory for a fresh provider check. A warm cache can replay prior replies.
4. Clear old cell output in your private copy and run all cells in order. Note the stage counts
   and final `USAGE` line. If a cell fails, record the counts available so far and mark missing
   counts unavailable. Close resources and start over with a fresh kernel and store for a retry.

Copy this table once per notebook into the issue after reviewing and sanitizing the report.
Report **06 as not applicable** because its story uses no model, has no swap cell and reports
zero usage. Describe unexpected results in words even if every cell passed. Give the exception
type and a sanitized message without request bodies, replies, account details, paths or hosts.

| Field | Report |
|---|---|
| Notebook and Git revision | |
| Run date | |
| Provider | |
| Chat and embedding model names | |
| neo4j-agent-memory version | |
| Stage counts and final `USAGE` counts | |
| Failing cell and sanitized error | |
| Symptoms and any cells where the narrative no longer fits | |

Keep raw logs, caches, standalone replies and unreviewed notebooks private. For a regression,
hand-reduce the failing structure with invented text. A maintainer must read the synthetic fixture
in pull request review before it lands. Exercise the fix with scripted models on both engines.
For provider schema checks, stub the client.

## Last maintainer run

The [maintainer reports](https://github.com/neo4j-labs/agent-memory/issues/532#issuecomment-8289232640)
for the last real-model run used OpenAI as the reference provider. Stage counts are requests, cache hits
and failed requests. These runs exercised each notebook's `models` cell only. The provider tabs in the
documentation are still checked only with stubbed clients, and no other provider run is recorded.

| Notebook | Date | Provider | Chat and embedding models | Stage counts | Final `USAGE` counts |
|---|---|---|---|---|---|
| 01 | 2027-01-01 | OpenAI | gpt-6-luna; text-embedding-3-small (1536) | distill 20/0/0, extract 22/0/0, ingest 26/4/0, learn 2/0/0, reconcile 3/0/0, resolve 13/4/0, search 8/12/0, skills 3/0/0, summarize 6/0/0 | chat 14 requests (16455 in, 9040 out); embedding 89 requests (1783 tokens); 20 cache hits |
| 02 | 2027-01-01 | OpenAI | gpt-6-luna; text-embedding-3-small (1536) | community_summaries 7/0/0, distill 35/32/0, extract 61/1/0, ingest 62/0/0, learn 4/0/0, path_embeddings 75/0/0, reconcile 9/0/0, resolve 24/24/0, search 2/1/0, summarize 16/0/0 | chat 42 requests (43797 in, 19417 out); embedding 253 requests (4863 tokens); 58 cache hits |
| 03 | 2027-01-01 | OpenAI (embeddings only) | no chat model; text-embedding-3-small (1536) | ingest 37/15/0, search 5/3/0 | chat 0 requests; embedding 42 requests (341 tokens); 18 cache hits |
| 04 | 2027-01-01 | OpenAI | gpt-6-luna; text-embedding-3-small (1536) | distill 5/2/0, extract 8/0/0, ingest 15/1/0, search 1/3/0, summarize 8/4/0 | chat 10 requests (9457 in, 1232 out); embedding 27 requests (255 tokens); 10 cache hits |
| 05 | 2027-01-01 | OpenAI | gpt-6-luna; text-embedding-3-small (1536) | ingest 32/4/0, outcome 12/0/0, search 1/5/0, skills 3/0/0, summarize 24/0/0 | chat 25 requests (12637 in, 5333 out); embedding 47 requests (688 tokens); 9 cache hits |

Notebook 06 is [not applicable](https://github.com/neo4j-labs/agent-memory/issues/532#issuecomment-7813470862):
it has no model or swap cell and prints zero usage.

## Recording output

The [maintainer decision](https://github.com/neo4j-labs/agent-memory/issues/532#issuecomment-7813470862)
allows a maintainer to publish an optional, reviewed demonstration notebook. A report alone
is enough. The same review applies to replacements and to results served from a cache.

Follow the [maintainer checks](#maintainer-checks-with-real-models), omitting provider setup
for a model-free story. Review all saved output and the entire diff, including text, HTML,
widgets and metadata. Remove execution timings, credentials, identifying information, local
paths, hostnames and unintended content. Run `make test-examples` and the disposable Neo4j
checks again before committing the sanitized notebook. CI never records output.
