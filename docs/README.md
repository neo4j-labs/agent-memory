# Writing the developer documentation

This folder holds **the public developer documentation** of neo4j-agent-memory 1.0: an Antora component, `antora.yml` and `modules/ROOT/`, with its build (`antora-playbook.yml`, `package.json`, `extensions/`, `ui/`, `tools/`). This guide is about it.

This guide is for people and agents writing the site. The [ADR vault](adr/README.md) records the [Antora](adr/ADR/0163.md), [executable examples](adr/ADR/0169.md), and [generated reference](adr/ADR/0170.md) decisions. The vault and this guide live outside Antora's component content.

## Build and read the site

You need Node 22 or later, [uv](https://docs.astral.sh/uv/), and, for the browser check, Google Chrome.

```bash
cd docs
npm ci                   # the pinned packages, from package-lock.json
npm run build            # sample graph, browser bundle, then the site; fails on any Antora warning
npm run serve            # http://127.0.0.1:8051/  (live Cypher blocks need HTTP, not file://)
npm run test:browser     # checks the built pages in headless Chrome, on a free port (DOCS_CHECK_ENGINE=firefox or webkit for the others)
```

The browser check serves the built site on a free port of its own, so several checkouts can run it at once; set `DOCS_CHECK_PORT` to fix the port. Port 8051 is the preview server's (`npm run serve`).

`npm run build` runs three steps, which can be run alone:

1. `npm run sample-graph`: runs the trip-planning example with the library on embedded Relate and writes the sample graph to `build/generated/sample-graph.cypher` (`tools/export_sample_graph.py`; it uses the repository's Python environment through `uv run --locked --project .. --extra relate`). The export is reproducible: a clock that starts at a fixed instant and moves on one second at each read, and the library's random ids replaced by stable ones (see "The sample graph" below).
2. `npm run build:component`: bundles the graph components' browser code into `build/live-cypher/` (`ui/build.mjs`), with `NOTICES.txt`, the licence of every package whose code is in the bundles (see "Licence notices" below).
3. `npm run build:site`: Antora, with `--log-failure-level=warn`, into `build/site/`.

The `docs / site` CI job uploads the site as the `docs-site` artifact. Pushes to `v1.0-graphrag-gds` also build, check, and publish the [GitHub Pages preview](https://neo4j-labs.github.io/agent-memory/) through `.github/workflows/docs-preview.yml`. The maintainers decide when and where to publish the production site.

Antora reads the content through git, from the checkout the playbook is in (`url: ..`, `branches: HEAD`). From a linked worktree or a plain clone it reads the working tree, so uncommitted and untracked pages are built too. The UI bundle is Neo4j's (`ui-bundle-latest.zip`, unversioned); Antora caches it, and `npx antora --fetch antora-playbook.yml` fetches it again. A new bundle can change or break the build with no change here; CI prints the SHA-256 of the one each run used.

### What the pages load from elsewhere

The playbook turns off what the UI bundle's page attributes can turn off: its tag manager (`page-disabletracking`) and its feedback widget, which posts to an amazonaws.com endpoint (`page-disablefeedback`). `extensions/canonical-url.js` gives each page a canonical link based on `site.url`. The playbook defaults to the local server address, and the preview workflow sets Antora's `URL` environment variable to the GitHub Pages address. What cannot be turned off, so every page still loads it: the bundle's search script and styles from neo4j.com, fonts from Google Fonts (fonts.googleapis.com, fonts.gstatic.com) and neo4j.com, a logo from dist.neo4j.com, a favicon from neo4j.com, an `og:url` on neo4j.com, and, after a reader consents to marketing cookies, a pixel on static.neo4j.com. `ui/test/browser-check.mjs` fails when a page contacts any host but these. The live Cypher blocks contact none.

## Where things go

| What | Where |
|---|---|
| Pages | `modules/ROOT/pages/`, in `tutorials/`, `how-to/`, `reference/`, `explanation/` |
| Navigation | `modules/ROOT/nav.adoc`. Every page is in it; a page is added to it in the change that writes the page |
| Example files (every code block) | `modules/ROOT/examples/<group>/` |
| Partials | `modules/ROOT/partials/`; generated ones in `partials/generated/`, never edited by hand |
| Images | `modules/ROOT/images/` |
| Generated reference: the generator, and the hand-written notes it reads | configuration: `tools/generate_config_reference.py`, `tools/configuration_notes.toml`; API: `tools/generate_api_reference.py`, `tools/api_reference_notes.toml`; search legs and context sections: `tools/generate_search_context_reference.py`, `tools/search_context_notes.toml`; graph schema: `tools/generate_schema_reference.py`, `tools/graph_schema_notes.toml`; stage outputs: `tools/generate_model_outputs.py` |
| Files published with the site for readers or programs to download | `modules/ROOT/attachments/` (today `graph-schema.json`, written by the schema generator; link it with `xref:attachment$graph-schema.json[]`) |
| Step-through files and the tool that records them | `examples/<group>/*.cypher`, `tools/record_steps.py` |
| Where 1.0 is installed from (the repository address and branch, the package source, the placeholder for a checkout) | the attributes `repository-url`, `repository-branch`, `package-source` and `checkout-dir` in `antora.yml`, and nowhere else |

The Jupyter notebooks in the repository's root `examples/` folder follow [their own CI and recording rules](../examples/README.md). They run separately from the site with scripted models or no models and loopback-only Python connections. A page may point to one by its path in a checkout, saying what it needs and whether it empties the database it connects to.

## The rules that keep the pages true

1. **Every code block is an include of an example file.** No code or output is typed into a page. `tests/test_docs_site.py` fails on a delimited block (`----`, `....`) that holds anything but `include::example$...[]` lines; on any passthrough (`++++`) or quote (`____`) block; on a literal (indented) paragraph; on a `[source]`, `[listing]` or `[literal]` line with no delimited block after it; on a call in inline code in a table cell; on an include of a file other than `.py`, `.cypher`, `.out` or `.sh`; on a `.out` that is not under the include of its own script; and on any block macro but `include`, `image`, the four graph components (`live-cypher`, `memory-explorer`, `schema-diagram`, `step-through`) and the `if` directives. Include a whole file with `[tags=**]` when it has tag lines, so they do not show; include part of one with `[tags=name]` and `# tag::name[]` / `# end::name[]` comments in the file.
2. **Python examples run, and their output is recorded, not typed.** Every `.py` under `examples/` is listed in a group's `group.toml`, and `tests/test_docs_examples.py` treats it according to its kind, in a fresh interpreter, in a temporary directory, in the order the group gives; files of one group share the directory, as a reader following the page would. When `name.out` sits beside `name.py`, the output must equal it (dates and UUIDs are normalised). Pages show output only by including the `.out` file. What "run" means for each kind, which the home page states for readers in the same terms:
   - *Relate-backed scripts* (most) run on embedded Relate in the library suite, on every pull request.
   - *Neo4j-backed scripts* (`backend = "neo4j"`) run against a Neo4j server with Graph Data Science only in the CI job that has one; elsewhere, including the pull-request job, they are skipped.
   - *Model-backed scripts* run with scripted stand-ins in place of the embedder and the LLM, never a real model; their output starts with a line saying so, and pages show it as it is.
   - *Adapter-backed scripts* (`requires`), which import a framework adapter the library's environment does not install, run in that adapter's CI job, in the adapter's own environment; the library suite skips them.
   - *Provider files* (the OpenAI and Ollama tabs) are not run: each is constructed against neo4j-graphrag with the client packages replaced by stubs, which checks its imports and the arguments neo4j-graphrag accepts, nothing a real client or model would answer.
   - *Helper modules* (`helpers`) are compiled, not run on their own; the scripts that import them run.
3. **Cypher examples run when the site is built.** A live block records its result on the sample graph at build time; a query that fails there is an error, which fails the build.
4. **Every shell snippet runs in CI or has a reason for exclusion.** Put each `.sh` in its group’s ordered `run` list or give it a nonempty reason in `not_run`. The suite fails on unclassified files, duplicates and missing files. See [Add a shell snippet](#add-a-shell-snippet).
5. **Reference is generated from the code** where the code can say it, with hand-written descriptions in the page or a notes file; prose goes around a partial, never inside it, and a test fails when a committed partial differs from what its generator writes. Run a generator after changing the code it reads or its notes, and commit what it writes.
   - *Configuration* (`tools/generate_config_reference.py`, `tools/configuration_notes.toml`, `partials/generated/configuration-values.adoc`): names, defaults, the first check on each value. Any further rule on what a value accepts is written in the notes, with `inside` and `outside` examples that the tests build against the library; the tests also fail when the code refuses a value its first check accepts with no rule stated (`tests/test_docs_site.py`).
   - *API* (`tools/generate_api_reference.py`, `tools/api_reference_notes.toml`, `partials/generated/api-<page>.adoc`, one per API page including scope, sessions and sync): every name, signature, default, type, field, the error hierarchy, each tool's schema and the errors each call's source raises. The notes describe every public object, parameter, field and raised error, keyed by qualified name; a missing note, or a note on something the code lacks, stops the generator (`tests/test_docs_api_reference.py`). Each object has a tag in the partial, so a page places prose and examples between them. `generate_api_reference.py` is the entry point; `api_inventory.py` finds the public objects, `api_render.py` writes the pages and `api_exceptions.py` follows the source for raised errors. The generator runs each grant builder with the ids in its note's `example` table and links session methods to their original signatures. The `[MemorySession.calls]` notes group methods by feature settings. Install the `sync` and `server` extras to generate the `HttpRemote` and `create_app` entries.
   - *Search legs and context sections* (`tools/generate_search_context_reference.py`, `tools/search_context_notes.toml`, `partials/generated/search-legs.adoc` and `context-sections.adoc`): the kinds `search()` accepts and the indexes each leg queries, the legs `context()` fuses with their weights, the sections in the order they render, and the defaults of the values named. The notes say what each leg searches and needs and what each section holds; a leg, section or `search.*`/`context.*` value the notes miss or claim twice stops the generator (`tests/test_docs_search_context_reference.py`).
   - *Model outputs* (`tools/generate_model_outputs.py`, `partials/generated/model-outputs.adoc`) lists the fields of the Pydantic schemas. Update the page for validators that JSON Schema cannot express. `tests/test_docs_model_outputs.py` checks the stage calls and the installed provider flags. The API generator supplies the signatures of the shipped stand-ins.
   - *Graph schema* (`tools/generate_schema_reference.py`, `tools/graph_schema_notes.toml`, `partials/generated/graph-schema.adoc` and `attachments/graph-schema.json`): labels, relationship types with the labels at their ends, properties, indexes and constraints, from the schema module and the library's queries. The notes give each label, type and property its description, type and when it is present, mark with `default = true` what the default configuration writes, and give each engine's index settings. `tests/test_docs_schema_reference.py` compares it with stores the library writes on Relate, and, in the Neo4j job, with what `setup()` creates on Neo4j. The JSON is the one description of the schema the site has: the schema diagrams draw it.

   What the generators do not check, so a review must: the words of every note (a condition such as "raised when ...", what a section holds, what a value does) are compared with nothing but the code's names; the API generator follows the errors a call raises through calls that resolve to a function of the package, including `raise error` of a caught or constructed exception, but not through `getattr`, the store, the embedder, the LLM or an exception collected by `asyncio.gather`; the schema generator reads the queries statically, so a property set from a map built in Python (`SET n += $props`) is checked only when a test workload writes it, and what the Graph Data Science steps write is checked against the code only, never a store; the search and context generator finds the legs through `context._fuse` and every `LegReport(...)` call, and the sections through the tuple `context.assemble` renders, so one added another way is missed; the configuration generator's "further rule" detector matches only refusals whose message starts with the value's dotted name. What the pages say about the merge order of `search()` and the token estimate is tested (`tests/test_docs_search_context_reference.py`), and the numbers they state in prose are attributes from `partials/generated/search-context-numbers.adoc`, which a test keeps from being typed.
6. **Document what the code does today, and say on every page that 1.0 is unreleased** (`include::partial$unreleased.adoc[]` after the title; a test checks it). Check a statement against the code, not against a design document or a decision record. Where behaviour is a known weakness, say so plainly on the affected page in a note:

   ```asciidoc
   [NOTE]
   .Known limit
   ====
   What happens today, under which conditions, and what the reader can do about it.
   ====
   ```

   A known limit that more than one page states is written once, as a partial in `partials/known-limits/<name>.adoc` holding the whole note, and each page includes it (`include::partial$known-limits/search-crowding.adoc[]`); a page-specific sentence goes after the include as ordinary prose. Change or remove the note in the same change that fixes the behaviour: one file for every page.

   A page that uses a name the package does not export, from a module whose status is not decided yet (today `neo4j_agent_memory.sync`, `neo4j_agent_memory.tracing` and `neo4j_agent_memory.graphrag`), includes `partial$module-path.adoc` where it does, which says that the name is reached by its module path and may change before 1.0. `neo4j_agent_memory.snapshot`, `neo4j_agent_memory.model_calls` and `neo4j_agent_memory.engine` are public modules, and every error class is exported (ADR 0224): pages using them do not include it.
7. **Public pages carry no internal history**: no ADR numbers, queue rows, phases, branch names, benchmark run ids or decision letters. Define a term where it first appears. Plain, direct English for a developer who has never seen this repository.

### Update the measured costs

Use both successful full reports from the same scale workflow run. In `modules/ROOT/partials/generated/scale-run.json`, put each complete JSON report under its engine name (`relate` or `neo4j`). From the repository root, render the saved data and commit both files together.

```bash
out=docs/modules/ROOT/partials/generated
uv run --locked --extra relate python scripts/scale_run.py --render "$out/scale-run.json" --output "$out/scale-run.adoc"
```

`tests/test_docs_scale_run.py` checks the table against the saved reports without timing the workload again.

## Page types (Diátaxis)

Each page is one type. Do not mix them; link instead.

**Tutorial** (`tutorials/`): teaches by doing. The reader follows numbered steps and gets a result guaranteed to work; every step shows what they should see. Minimal explanation, no choices, no digressions; link to explanation pages for the why.

```asciidoc
= <What the reader builds>
:description: <one sentence>

include::partial$unreleased.adoc[]

In this tutorial you <build what>. <What they need, how long it takes.>

== Before you start
== Step 1: <action>
<Save this as X:> [include] <Run it:> [include] <You see:> [include the .out]
<One or two sentences on what just happened.>
== What you built
== Next steps
```

**How-to guide** (`how-to/`): solves one task for a reader who knows the basics. Title "Verb the object". Goal first, then the steps or queries, then the conditions and pitfalls. No teaching of basics.

```asciidoc
= <Do the task>
:description: <one sentence>

include::partial$unreleased.adoc[]

<When you need this, in one or two sentences.>
== <Step or variant>
== <Pitfalls / Known limits>
== Related
```

**Reference** (`reference/`): describes, to be consulted. Complete, consistent, neutral, structured like the code. Generated where possible; prose only to say how to read it and how to use the thing described.

**Explanation** (`explanation/`): discusses and gives reasons: why it is this way, what the alternatives would cost, how parts relate. No steps, no exhaustive lists.

## Add a tested Python example

An example group is a folder `modules/ROOT/examples/<group>/`, usually named after the page. Its scripts share one directory when they run, in the order its `group.toml` gives, as a reader running them one after the other would.

1. Write the file in the group's folder. It must run from an empty directory (or after the earlier scripts of its group), with no model and, unless the group is Neo4j-backed, no server: on embedded Relate.
2. List the Python file or its shell wrapper in the group's `group.toml`, in the order a reader runs it. The suite fails on a `.py` that no group owns. This group starts with a shell wrapper and then runs two Python scripts.

   ```toml
   # How tests/test_docs_examples.py runs this group: the scripts, in the order a reader runs them.
   run = ["run-remember.sh", "search.py", "context.py"]
   ```

3. Record its output: `uv run python tests/test_docs_examples.py --record <group>` (from the repository root; with no group named it records every group). Review the `.out` diff like code.
4. Include the file and its `.out` in the page.
5. Run `NAM_TEST_NEO4J_URI=bolt://127.0.0.1:1 uv run pytest -q tests/test_docs_examples.py tests/test_docs_site.py`, in an environment synced with `uv sync --extra relate --extra tck --extra nams --extra server` (the examples use the compliance kit, HTTP client and in-process test server).

These are the only keys the runner accepts in `group.toml`.

| Key | Meaning |
|---|---|
| `run` | Python and shell steps in reader order |
| `server` | A server command in `run` that stays alive during later steps |
| `tck_only` | Shell steps in `run` that only the `relate / tck` job runs |
| `not_run` | Excluded shell files and a reason for each |
| `backend` | `"relate"` (default) or `"neo4j"` |
| `models`, `stand_in` | Provider files and the scripted replacement for a model-backed group |
| `helpers` | Modules the scripts import from their folder, compiled separately |
| `uses` | Files from another group that the reader keeps beside these scripts |
| `requires` | Modules needed by a framework adapter example |

The `server` command must listen with `--host 127.0.0.1` and a `--port` number. The runner replaces that number with 0, waits for Uvicorn's `running on` log line and exports the port it names to later steps as `DOCS_SERVER_PORT`. A client script reads that variable and falls back to the port in the server command.

`uses` is how a group starts from the sample store without a copy or a link of `trip_planning.py` (links break on Windows checkouts): with `uses = ["trip-planning/trip_planning.py"]` the tests copy that file into the run directory before the group's scripts run, where they can import it (`from trip_planning import build`), and `run` may name `trip_planning.py` to run it there first, as the reader does. Its output belongs to its own group: it is not compared or recorded here. The page tells the reader to create the store as `how-to/query-with-cypher.adoc` describes.

A script that reads standard input gets the contents of `name.in` beside it, when that file exists, as if the reader had typed them; with none it reads an empty input. The groups `add-embedder/` (model-backed) and `connect-neo4j/` (Neo4j-backed) are working examples of the two kinds below.

## Add a shell snippet

Save the commands as `name.sh` beside the other examples of the page and include that file in a shell block. List it once in `run`, at the point the reader executes it. A group can consist entirely of shell steps. The first memory tutorial starts by creating a folder.

```toml
run = ["make-folder.sh", "run-remember.sh", "run-search.sh", "run-context.sh"]
```

A wrapper containing just `python remember.py` owns `remember.py`. List the wrapper alone. The runner executes it once per case, compares its output with `remember.out` and updates that same recording under `--record`. An input file beside the wrapper takes precedence over `remember.in`. A separate `pytest` command, such as `test-with-relate/run-tests.sh`, also runs and must succeed. Only Python output is recorded.

Each foreground snippet runs with `sh -e` and a five-minute timeout. The runner substitutes the attributes from `docs/antora.yml`, using the repository root for `{checkout-dir}`. A group has a temporary home and working directory. A `cd` sets the directory for the next step. Python and shell steps share the group's files, scripted models and backend settings. Put standard input in `name.in` and use synthetic values only. Each step starts a new process, so keep commands that depend on a shell variable in one snippet.

For the reference server, name the long-running command in `server` as well. This starts the server at its position in `run`, after `tokens.sh` reads `tokens.in` and writes `tokens.toml`.

```toml
run = ["tokens.sh", "start.sh"]
server = "start.sh"
```

The runner asks the loopback server to bind a free port, makes an authenticated request to `/v1/meta` and checks the agent ID. It stops the process when the group ends, including after a timeout or failure.

The two commands that run the full conformance kit, `conformance-kit/run-relate.sh` and `report.sh`, are listed in its `tck_only` and run in the `relate / tck` job. The runner stages the checkout's `conformance/` in the temporary directory so reports do not overwrite local files. The job requires the documentation test to pass. The library suite accepts its exact skip reason only for that test. Run it locally with `.github/scripts/run_suite.sh tck relate`.

For a command that needs external services or a network install, give the file a specific reason under `[not_run]` at the end of the group's manifest. An excluded file cannot also be in `run`.

```toml
run = ["run-check.sh"]

[not_run]
"clone.sh" = "Clones the checkout from GitHub over the network."
```

## Add a model-backed example

An example that needs an embedder or an LLM is shown with two tabs, OpenAI and a local model through Ollama. The reader saves the tab of their choice as `models.py` and runs the main script, which imports from it; CI runs the same main script with scripted stand-ins, and the page shows the recorded output, which says it came from stand-ins.

1. Write one provider file per tab in the group's folder, `models_openai.py` and `models_ollama.py`. Each builds the models with neo4j-graphrag's own classes, as a reader would, and defines the same names. The convention: `EMBEDDING`, an `EmbeddingConfig` naming the embedding model and its dimensions; `embedder`; `llm`. Define only the names the example uses. The docstring says what the tab needs (the client package, the key or the running server, the model to pull) and says to save the file as `models.py`.
2. Write the main script so that it imports from `models` (`from models import EMBEDDING, embedder`) and contains nothing for the tests: it is exactly what the reader runs. Never commit a `models.py` under `examples/`; the suite fails on one.
3. List both in `group.toml`:

   ```toml
   run = ["search.py"]
   models = ["models_openai.py", "models_ollama.py"]
   # stand_in = "chat_agent"   # only if the default stand-ins cannot answer what the example asks
   ```

4. Record and test as above. The `.out` of every script that imports `models` begins with this line, and no other `.out` may:

   ```text
   [Recorded with scripted stand-ins for the models, not OpenAI or Ollama: real models print different results.]
   ```

5. In the page, show the provider files in the two tabs (see "Tabs" below), say to save one as `models.py`, then include the main script and its `.out` as usual.

What the tests do with a model-backed group:

- **Each provider file is constructed** in a fresh interpreter (`tests/docs_models/check.py`) against the installed neo4j-graphrag, with the client packages `openai` and `ollama` replaced by stubs that accept anything. This checks that its imports exist, that neo4j-graphrag's own constructor accepts the arguments given (a missing required `model`, a misspelt keyword it does not pass on), and what each name is: an embedder, an LLM (and whether it supports structured output) or another value of some type. It cannot check the arguments neo4j-graphrag passes on to the client (`base_url`, `host`, `api_key`), the model names, that a key or a server exists, the length of the vectors, or anything a real model would answer.
- **The stand-in must match**: the stand-in module (`tests/docs_models/default.py`, or `tests/docs_models/<stand_in>.py`) must define the provider files' names with the same kinds: an embedder for an embedder, an LLM for an LLM, an `EmbeddingConfig` for an `EmbeddingConfig`.
- **The group runs once per provider file**, each time with a `models.py` in the run directory that imports the stand-in's names and gives the stand-in LLM the provider's `supports_structured_output`. A provider the library refuses therefore fails here as it would for the reader: in neo4j-graphrag 1.24, `OllamaLLM` does not support structured output, and every write stage that asks for it (distill, reconcile, resolve, summarize and others) refuses it with a `ConfigError`. Both runs must print what the `.out` records.

The documentation stand-ins (`tests/docs_models/__init__.py`) reuse `neo4j_agent_memory.testing` with a stricter reply table. They are deterministic and need no key, network or server. `ScriptedEmbedder` is a bag of words hashed into 256 dimensions, so texts sharing words are near each other; `ScriptedLLM` answers by the name of the output model a stage asks for, from a table of reply functions (by default only `Distilled`, the distill stage, answered by `distilled_items`: from each message, by word rules, a fact ("The user said: ..."), a preference, an instruction or a decision, so that every kind the stage can write appears where a real model would write it), and fails on any other, naming it. `tests/test_docs_examples.py` also checks that a script printing search hits reads only fields that every kind of item its search can return has, or tests `hit.kind` first. Both subclass neo4j-graphrag's interfaces, so the library takes the same path as with the provider classes: in particular the embedder has only `embed_query`, like `OpenAIEmbeddings`. When an example needs other replies, add `tests/docs_models/<group>.py` defining the same names (its docstring shows how) and set `stand_in` in `group.toml`.

**Known limit to state on every page that shows an OpenAI embedder:** `OpenAIEmbeddings` (and `AzureOpenAIEmbeddings`) does not override neo4j-graphrag's `async_embed_query`, so the library's call runs the HTTP request inside the event loop, one text at a time, and blocks every other task while it waits. The examples still show `OpenAIEmbeddings` as a reader would write it.

Tabs, with the Neo4j UI's tabbed-example blocks, as on `install.adoc`:

```asciidoc
[.tabbed-example]
====
[.include-with-OpenAI]
======
[source,python]
----
include::example$add-embedder/models_openai.py[]
----
======
[.include-with-Ollama]
======
[source,python]
----
include::example$add-embedder/models_ollama.py[]
----
======
====
```

Without the UI bundle's script, the two blocks show one after the other.

## Add a Neo4j-backed example

An example that needs a Neo4j server (connecting to Neo4j or Aura, moving from Relate to Neo4j, the Graph Data Science legs and steps) reads the connection from the environment variables a reader sets, the names Aura's credentials file uses:

| Variable | Meaning |
|---|---|
| `NEO4J_URI` | `neo4j://...`, `neo4j+s://...` or `bolt://...` |
| `NEO4J_USERNAME`, `NEO4J_PASSWORD` | the credentials |
| `NEO4J_DATABASE` | the database; read with `os.environ.get("NEO4J_DATABASE", "neo4j")` |

1. Write the script with `Neo4jStore.connect(os.environ["NEO4J_URI"], (os.environ["NEO4J_USERNAME"], os.environ["NEO4J_PASSWORD"]), database=os.environ.get("NEO4J_DATABASE", "neo4j"))`, as `connect-neo4j/connect.py` does. Nothing in it is for the tests.
2. Mark the group in its `group.toml`; every script of the group then runs against Neo4j:

   ```toml
   run = ["connect.py"]
   backend = "neo4j"
   ```

3. Record against a database that may be wiped (never one holding anything you want):

   ```bash
   NAM_TEST_NEO4J_URI=bolt://127.0.0.1:7687 NAM_TEST_NEO4J_PASSWORD=... \
     uv run python tests/test_docs_examples.py --record <group>
   ```

   Without `NAM_TEST_NEO4J_URI` set, `--record` leaves Neo4j-backed groups as they are and says so.

How the tests run it: `test_neo4j_example_group_runs_and_prints_what_the_pages_show` sets the four variables from the suite's own `NAM_TEST_NEO4J_URI`, `_USER`, `_PASSWORD` and `_DATABASE` (`tests/conftest.py`), wipes that database (data, constraints and indexes) before each group, and skips or fails exactly as every Neo4j test of the library suite does. So on the Relate-only run (`NAM_TEST_NEO4J_URI=bolt://127.0.0.1:1`, the pull-request CI) it skips, with the skip CI accepts for the Neo4j half; in the Neo4j CI job (Neo4j 2026.10 with Graph Data Science, `NAM_TEST_REQUIRE_NEO4J=1`) it runs, and fails if the server cannot be reached. Relate-backed groups never see the `NEO4J_*` variables. A group can be both Neo4j-backed and model-backed.

## Add an example that uses a framework adapter

The framework adapters (`integrations/pydantic-ai`, `integrations/langchain`) are separate packages with their own `pyproject.toml` and `uv.lock`, which the repository's root environment does not install. A group whose scripts import one names the modules it needs in `requires`, top-level module names only:

```toml
run = ["agent.py", "history.py"]
models = ["models_openai.py", "models_ollama.py"]
stand_in = "pydantic_ai_agent"
requires = ["neo4j_agent_memory_pydantic_ai"]
```

Where any of them cannot be imported, every case of the group is skipped with one reason, whichever module is missing: `needs <the modules of requires, joined by ", ">, which this environment cannot import`. Where they all can, the group runs and its output is compared like any other. Such a group runs on embedded Relate only (`requires` with `backend = "neo4j"` is an error).

Where it runs: the library suite, locally and in CI, skips it; `.github/scripts/run_suite.sh` accepts that skip in the library job by its exact text, for `neo4j_agent_memory_pydantic_ai` and `neo4j_agent_memory_langchain` alone. Each adapter's CI job (`relate / pydantic-ai`, `relate / langchain`, and the same suites in the Neo4j workflow) runs the adapter's own tests, then `tests/test_docs_examples.py::test_example_group_with_requires_runs_and_prints_what_the_pages_show` a second time in the adapter's environment, with its own result check: each group whose `requires` names the adapter's module (`neo4j_agent_memory_langchain`, `neo4j_agent_memory_pydantic_ai`) must have a passing case, the job fails when there is no such group, and the only skip accepted is the other adapter's. A group needing a module neither job installs, or both adapters at once, fails CI until the jobs are taught to run it. Give `requires` only to a group that imports an adapter: a group that needs none but claims one is skipped by the library suite and runs only in an adapter's job.

Record and run it in the adapter's environment, from the repository root (`uv sync` in the adapter's folder makes it; `--locked` leaves its lock as it is):

```bash
uv run --project integrations/pydantic-ai --locked python tests/test_docs_examples.py --record <group>
NAM_TEST_NEO4J_URI=bolt://127.0.0.1:1 uv run --project integrations/pydantic-ai --locked python -m pytest -q \
  -p no:cacheprovider tests/test_docs_examples.py::test_example_group_with_requires_runs_and_prints_what_the_pages_show
```

Or run what CI runs: `.github/scripts/run_suite.sh pydantic-ai relate`. In the root environment, `--record` leaves the group as it is and says so.

Models: a framework example takes its model from `models.py` as other model-backed examples do, with the provider tabs and the scripted-output line, but the model is the framework's own: a Pydantic AI model string (`model = "openai:gpt-4.1-mini"`) or a LangChain chat model (`ChatOpenAI(...)`). The stand-ins are the frameworks' test doubles: `tests/docs_models/pydantic_ai_agent.py` (Pydantic AI's `FunctionModel`) and `tests/docs_models/langchain_chat.py` (LangChain's `GenericFakeChatModel`), each answering by fixed rules on the prompt's words, which their docstrings give. The provider files are checked less than neo4j-graphrag's (`tests/docs_models/check.py`): no test environment has the frameworks' provider packages, so for Pydantic AI the check is that the installed Pydantic AI knows the provider the string names, and for LangChain that the file runs with `langchain_openai` and `langchain_ollama` stubbed with only the classes `ChatOpenAI` and `ChatOllama`, so a class name is checked but no argument is. Pages state this with `partial$not-run/framework-models.adoc`.

## Add a live Cypher block

1. Write the query in `modules/ROOT/examples/cypher/<name>.cypher`. It must succeed on the sample graph; give it an `ORDER BY` so the recorded result is stable.
2. In the page, on a line of its own:

   ```asciidoc
   live-cypher::example$cypher/<name>.cypher[]
   ```

3. `npm run build`. The block shows the query and the result recorded at build time; in a browser with JavaScript it becomes an editor that runs Cypher on the sample graph in the page, with a table and, for results holding nodes or relationships, a graph.

How it works: `extensions/live-cypher/index.js` (the Antora extension and the block macro), `ui/src/` (the browser side: `live-cypher.js` the page script, `engine-worker.js` the engine in a Web Worker, `graph-nvl.js` the graph view, `result.js` the formatting shared with the build). The browser runs the engine in a Web Worker and terminates it after 10 seconds to bound a statement, since the browser build of Relate has no statement timeout. Every block on a page shares one engine; "Reset sample graph" reloads it. The graph view is the only module that uses NVL: another renderer can replace it by exporting the same `createGraphView(container, graph, { onSelect })`.

The sample graph is what `examples/trip-planning/trip_planning.py` writes; change the example to change the graph, and check the pages whose recorded results change.

## The graph components

Four block macros put the graph on a page. Each one's static content, recorded at build time with the same engine the browser uses (Relate compiled to WebAssembly, run in Node), is what a reader without JavaScript sees; the page script enhances it. A query or step that fails on the sample graph is a build error. Every block on a page shares one engine and one copy of the sample graph, which "Reset sample graph" reloads. How they work: `extensions/live-cypher/` (the macros, `schema.js`, `steps.js`) and `ui/src/` (one page script per macro).

| Macro | What the reader gets | How a writer uses it |
|---|---|---|
| `live-cypher::example$cypher/<name>.cypher[]` | the query and its recorded result; with JavaScript, an editor, a table and a graph view | see "Add a live Cypher block" above |
| `memory-explorer::[]` | the whole sample graph drawn, a legend of kinds, a view per user, a property panel, and a Cypher editor whose results are highlighted | once per page (the Playground). A code block on the same page with the role `explorer-query` (`[source,cypher,role=explorer-query]` over an include of a `.cypher` file) gets a "Run in the explorer" button; its query must run on the sample graph |
| `schema-diagram::[]` | the labels and relationship types as tables; with JavaScript, a diagram and a property panel | draws the generated schema reference (`attachments/graph-schema.json`): by default what the library writes with its default configuration; `show=written` draws everything it writes, with the features that are off by default; `labels="Conversation,Message"` keeps only those labels and the types between them. Never-written labels are never drawn |
| `step-through::example$<group>/<file>.cypher[]` | numbered steps and what each added to the graph; with JavaScript, Next and Previous draw each step's nodes and relationships appearing | a `.cypher` file of steps, each started by a marker line `// step <script>.py: <caption>` (or `// step: <caption>` for hand-written statements). When markers name scripts, the statements under them are recorded, not written: `uv run python docs/tools/record_steps.py <file>` (from the repository root) runs the scripts the markers name, in order, in one directory on embedded Relate, and writes under each marker what that script left in the store. Name the scripts in the order of the group's `group.toml`; a test checks both that and that the file is what the scripts write now. Add `graph=sample` to start from the sample graph instead of an empty one. The recorder does not support a step that deletes or changes a relationship |

The browser check (`ui/test/browser-check.mjs`) loads every built page, runs every live block and compares it with its recording, and exercises each component; extend it when you add a kind of block.

### Licence notices

`npm run build:component` writes `build/live-cypher/NOTICES.txt`, published with the site, holding the licence of every package whose code is in the browser bundles, and fails when one is missing. A package's own licence file is used; for a package that ships none, the build uses the standard text of the licence its `package.json` declares (MIT or Apache-2.0) only when that is unambiguous, and otherwise needs a reviewed text in `ui/licences/<name>@<version>.txt` that says where the text comes from. Never write a licence text from memory: copy it from the package's author, record the source in the file, and list it for the project owner. Today one package needs this: `node-pid-controller@1.0.1` (a dependency of NVL), published declaring "BSD" with no text; its file carries the MIT text from its author's later relicensing of the repository, and says so.

## The sample graph

The trip-planning assistant's memory of two users, written with the library's own methods and no model (`trip_planning.py`): Alice, planning a trip to Lisbon with her partner Bob, and Bob, booking a day trip to Sintra. The two memories are separate, so the same person or place is a different node in each. The export (`tools/export_sample_graph.py`) is reproducible: a clock that starts at 2026-04-09 12:00 UTC and moves on one second at each read, so `createdAt` and `saidAt` follow the order of the writes, and stable ids. The messages carry their own times, 2 to 8 April.

| User | Conversations | What else |
|---|---|---|
| `alice` | `trip-planning` (6 messages), `restaurants` (3) | 7 entities and 6 relationships among them (one stored as `RELATED_TO`, `predicate: "travels_to"`); 4 facts, among them her budget said twice, $6,200 in `trip-planning` and later $7,000 in `restaurants`, both current (nothing marks the first replaced: that takes the reconciliation write stage and an LLM); 3 preferences; a successful trace (2 steps, 2 tool calls) and the decision it led to |
| `bob` | `day-trip` (4 messages) | 4 entities and 2 relationships; 1 fact; 1 preference ("Prefers aisle seats", where Alice prefers window seats); a failed trace (1 step, its tool call with status `error`) and the decision taken after it |
| shared, `Scope("")` | none | 1 fact, with no `userId`; only a read with `Scope("")` sees it |

52 nodes and 37 relationships:

| Nodes | Count | | Relationships | Count |
|---|---|---|---|---|
| `Message` | 13 | | `HAS_MESSAGE` (conversation to message) | 13 |
| `Entity` | 11 | | `HAS_STEP` (trace to step, and conversation to step) | 6 |
| `Statement:Fact` | 6 | | `LOCATED_IN` | 4 |
| `Statement:Preference` | 4 | | `USED_TOOL` (step to tool call) | 3 |
| `Conversation` | 3 | | `INSTANCE_OF` (tool call to tool) | 3 |
| `AgentStep` | 3 | | `HAS_TRACE` (conversation to trace) | 2 |
| `ToolCall` | 3 | | `ABOUT` (decision to entity) | 2 |
| `Tool` (shared by all users) | 3 | | `KNOWS` | 2 |
| `ReasoningTrace` | 2 | | `SUBSIDIARY_OF` | 1 |
| `Statement:Decision` | 2 | | `RELATED_TO` | 1 |
| `PipelineMeta` (the schema and store records) | 2 | | | |

What the graph does not hold, because the library cannot write it without a model or by default: embeddings, summaries, communities, distilled or extracted items, `SUPERSEDED_BY` links. The sample graph uses the default configuration with agents disabled. Examples using agents, teams or wide scopes create their own stores with `agents.enabled` set to `True`. Alice's 9 messages, 7 entities and 6 relationships are checked by `tests/test_docs_site.py` and `ui/test/browser-check.mjs`: keep them, or change those checks with the graph.

## Before a pull request

```bash
uv sync --extra relate --extra tck --extra nams --extra server   # the conformance-kit example imports the kit, which the `tck` extra installs
NAM_TEST_NEO4J_URI=bolt://127.0.0.1:1 uv run pytest -q tests/test_docs_examples.py tests/test_docs_site.py \
  tests/test_docs_api_reference.py tests/test_docs_schema_reference.py
cd docs && npm run build && npm run test:browser
```

The conformance commands run separately with `.github/scripts/run_suite.sh tck relate`. The Neo4j-backed examples and the schema page's comparison with Neo4j skip on that run; they run in the CI job that has a Neo4j server, or locally against a database that may be wiped (see "Add a Neo4j-backed example"). The examples that use a framework adapter skip there too; run them in the adapter's environment (see "Add an example that uses a framework adapter").
