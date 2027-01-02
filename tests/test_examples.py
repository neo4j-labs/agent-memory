"""The notebooks in examples/ run top to bottom on the stand-in models (examples/README.md).

Each notebook runs in a fresh kernel, from a temporary copy of examples/, once for each engine its
metadata names (`{"agent_memory": {"engines": [...]}}`, default `["relate"]`). Every model key is
removed from the kernel's environment, so model-backed notebooks use the stand-ins of
`neo4j_agent_memory.testing`. Model-free notebooks have no models cell and report zero usage. A Neo4j
case runs only against the suite's database (`NAM_TEST_NEO4J_*`, which tests wipe), never one a
reader's own `NEO4J_URI` names: it wipes that database first, then hands it to the notebook as
`NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD` and `NEO4J_DATABASE`.

Source checks keep models in one cell, calls public and graph reads tagged. Python connections
are restricted to loopback in the kernel. A case fails when a cell raises, when the last code cell
does not print exactly one `USAGE` line, or when an output shows a local path. Outputs are never
compared with the committed ones.

Run with the `examples` dependency group (`make test-examples`); without it the module skips.
"""

from __future__ import annotations

import ast
import asyncio
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlsplit

import pytest

nbformat = pytest.importorskip(
    "nbformat", reason="the notebooks need the examples dependency group: uv sync --group examples")
from nbclient import NotebookClient  # noqa: E402
from nbclient.exceptions import CellExecutionError, CellTimeoutError  # noqa: E402

from conftest import NEO4J_AUTH, NEO4J_DATABASE, open_neo4j  # noqa: E402
from support import notebook_network  # noqa: E402
from support.neo4j_target import neo4j_uri  # noqa: E402
from support.missing_target import missing_target  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
ENGINES = ("relate", "neo4j")
CELL_TIMEOUT = 600  # seconds, per cell
NUMBERED = re.compile(r"^(\d\d)-[^/]+\.ipynb$")
LOCAL_PATH = re.compile(r"(/Users/|/home/|/private/|/var/folders/|/tmp/|[A-Za-z]:\\)")
USAGE_KEYS = ("chat_requests", "chat_input_tokens", "chat_output_tokens", "embedding_requests",
              "embedding_input_tokens", "embedding_output_tokens", "cached_requests")
MODEL_IMPORTS = ("neo4j_agent_memory.testing", "neo4j_graphrag.llm", "neo4j_graphrag.embeddings", "openai")
MODEL_CALLS = ("LLM", "Embedder", "Embeddings", "OpenAI", "EmbeddingConfig", "scripted_embedding",
               "ModelCaller", "model_caller")
MODEL_KEY = re.compile(r"(?:\w+_)?API_KEY|AZURE_OPENAI_AD_TOKEN|NAM_EXAMPLES_CHAT_MODEL")
# Look at Python string literals (including adjacent strings and f-string parts), never Markdown
# or Python comments. Store calls also catch a query supplied as a variable.
CYPHER = re.compile(
    r"^\s*(?:(?://[^\n]*\n|/\*.*?\*/)\s*)*"
    r"(?:(?:OPTIONAL\s+)?(?:MATCH|MERGE|CREATE)\s*(?:\(|\w+\s*=)|CALL\s*(?:[({]|\w+[.(])|"
    r"(?:WITH|UNWIND)\b.*?\b(?:AS|MATCH|RETURN|CALL)\b|RETURN\s+\S|LOAD\s+CSV\b|"
    r"(?:SHOW|CREATE|DROP)\s+(?:INDEX|CONSTRAINT|DATABASE|PROCEDURE)|CYPHER\s+\d|"
    r"(?:EXPLAIN|PROFILE)\s+(?:MATCH|CALL|RETURN|UNWIND)\b|(?:DETACH\s+)?DELETE\s+\w+\s*$)", re.I | re.S)
WRITE_CLAUSE = re.compile(
    r"(?:^|\s)(?:(?:CREATE|MERGE)\s*\(|(?:CREATE|DROP)\s+(?:INDEX|CONSTRAINT)|(?:DELETE|SET|REMOVE)\s+\w+)", re.I)


def has_models(cell: Any) -> bool:
    return "models" in cell.metadata.get("tags", ())


def check_cells(nb: Any, name: str) -> None:
    """Check notebook source before opening a store, even for engines this job will skip."""
    code = [(i, c) for i, c in enumerate(nb.cells, 1) if c.cell_type == "code"]
    tagged = [i for i, cell in code if has_models(cell)]
    if len(tagged) > 1:
        raise AssertionError(f"{name}, cell {tagged[1]}: second models cell (first is cell {tagged[0]})")
    aliases = set()
    for index, cell in code:
        where = f"{name}, cell {index}"
        models = has_models(cell)
        view = "graph-view" in cell.metadata.get("tags", ())
        for node in ast.walk(ast.parse(cell.source, filename=where)):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                prefix = f"{node.module}." if isinstance(node, ast.ImportFrom) and node.module else ""
                for alias in node.names:
                    path = prefix + alias.name
                    assert not any(part.startswith("_") for part in path.split(".")), f"{where}: private import {path}"
                    if any(path == mod or path.startswith(mod + ".") for mod in MODEL_IMPORTS):
                        assert models, f"{where}: {path} requires the models cell"
                    if alias.asname and alias.name.endswith(MODEL_CALLS):
                        aliases.add(alias.asname)
            elif isinstance(node, ast.Attribute) and node.attr.startswith("_"):
                # Notebooks 00 and 03 identify the engine with type(store).__name__.
                assert (node.attr == "__name__" and isinstance(node.value, ast.Call)
                        and isinstance(node.value.func, ast.Name) and node.value.func.id == "type"), (
                    f"{where}: private attribute {node.attr}")
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                if MODEL_KEY.fullmatch(node.value):
                    assert models, f"{where}: provider settings require the models cell"
                if CYPHER.match(node.value):
                    assert view, f"{where}: raw Cypher requires a graph-view cell"
                    assert not WRITE_CLAUSE.search(node.value), f"{where}: graph-view queries must be read-only"
            elif isinstance(node, ast.Call):
                func = node.func
                called = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
                if called.endswith(MODEL_CALLS) or called in aliases:
                    assert models, f"{where}: constructing {called} requires the models cell"
                if called == "Memory" and not tagged:
                    for arg in node.keywords:
                        if arg.arg in ("llm", "embedder"):
                            assert isinstance(arg.value, ast.Constant) and arg.value.value is None, (
                                f"{where}: Memory with {arg.arg} requires a models cell")
                if isinstance(func, ast.Attribute) and called in ("read", "write"):
                    receiver = func.value
                    if (isinstance(receiver, ast.Name) and receiver.id == "store"
                            or isinstance(receiver, ast.Attribute) and receiver.attr == "store"):
                        assert view and called == "read", f"{where}: use store.read only in a graph-view cell"


def engines(nb: Any, name: str = "the notebook") -> list[str]:
    """The engines a notebook's metadata names, `["relate"]` when it names none."""
    named = nb.metadata.get("agent_memory", {}).get("engines", ["relate"])
    if not isinstance(named, list) or not named or any(engine not in ENGINES for engine in named):
        raise ValueError(f"{name}: metadata agent_memory.engines must list some of {ENGINES}, got {named!r}")
    return list(named)


def notebooks() -> list[Path]:
    return sorted(EXAMPLES.glob("*.ipynb"))


def number(path: Path) -> str:
    """The two digits a notebook's file name starts with (`02` for `02-one-agent-neo4j-gds.ipynb`)."""
    match = NUMBERED.match(path.name)
    if not match:
        raise ValueError(f"{path.name}: a notebook's file name starts with two digits and a hyphen")
    return match[1]


def cases() -> list[Any]:
    """One case per notebook and engine, with the id `<engine>-<number>`. The id leaves out the rest
    of the file name: CI tells a Neo4j case from a Relate one by the word `neo4j` in its id
    (`.github/scripts/nam_ci_backends.py`), so a name such as `02-one-agent-neo4j-gds` must not
    put a Relate case in the Neo4j half."""
    out = []
    for path in notebooks():
        for engine in engines(nbformat.read(path, as_version=4), path.name):
            out.append(pytest.param(engine, path, id=f"{engine}-{number(path)}"))
    return out


def execute(nb: Any, folder: Path, *, database: dict[str, str] | None = None) -> None:
    """Run in a fresh kernel with no inherited provider credentials, database settings or profile."""
    env = {key: os.environ[key] for key in ("PATH", "SYSTEMROOT", "LANG", "TMPDIR") if key in os.environ}
    env.update(HOME=str(folder), NAM_EXAMPLES_CACHE=str(folder / ".cache"))
    if database:
        env.update(database)

    # Run the guard in the kernel, not in pytest. A startup failure must fail the notebook.
    guard = Path(notebook_network.__file__)
    nb.cells.insert(0, nbformat.v4.new_code_cell(
        f"import runpy\nrunpy.run_path({str(guard)!r}, run_name='__main__')\ndel runpy"))
    try:
        with pytest.MonkeyPatch.context() as patch:
            # Select ipykernel from this environment, ignoring the user's kernel search paths.
            patch.delenv("JUPYTER_PATH", raising=False)
            patch.setenv("JUPYTER_DATA_DIR", str(folder / "jupyter"))
            NotebookClient(nb, timeout=CELL_TIMEOUT, kernel_name="python3", record_timing=False,
                           force_raise_errors=True, skip_cells_with_tag="",
                           resources={"metadata": {"path": str(folder)}}).execute(env=env)
    finally:
        nb.cells.pop(0)


def output_texts(nb: Any) -> Iterator[tuple[int, str]]:
    """One-based cell number and text of each stream, rendered output or traceback."""
    for index, cell in enumerate(nb.cells, 1):
        for output in cell.get("outputs", ()):
            if output.get("output_type") == "stream":
                yield index, str(output.get("text", ""))
            for kind in ("text/plain", "text/html", "text/markdown", "image/svg+xml"):
                data = output.get("data", {}).get(kind)
                if data is not None:
                    yield index, data if isinstance(data, str) else "".join(data)
            if output.get("traceback"):
                yield index, "\n".join(output["traceback"])


def usage_line(nb: Any, name: str = "the notebook") -> dict[str, int]:
    """The counts the last code cell prints: exactly one line, `USAGE` and a JSON object of
    non-negative integers under USAGE_KEYS, and nothing else."""
    code = [cell for cell in nb.cells if cell.cell_type == "code"]
    assert code, f"{name} has no code cell"
    for cell in code[:-1]:
        text = "".join(o.get("text", "") for o in cell.outputs if o.output_type == "stream")
        assert not any(line.startswith("USAGE ") for line in text.splitlines()), f"{name}: earlier USAGE line"
    outputs = code[-1].get("outputs", [])
    texts = [o.get("text", "") for o in outputs if o.get("output_type") == "stream" and o.get("name") == "stdout"]
    assert len(outputs) == len(texts), f"{name}: the last code cell must print only its USAGE line"
    lines = "".join(texts).splitlines()
    assert len(lines) == 1 and lines[0].startswith("USAGE "), f"{name}: the last code cell must print one USAGE line, got {lines!r}"
    try:
        counts = json.loads(lines[0][len("USAGE "):])
    except ValueError:
        raise AssertionError(f"{name}: the USAGE line is not JSON: {lines[0]!r}") from None
    assert isinstance(counts, dict) and sorted(counts) == sorted(USAGE_KEYS), f"{name}: the USAGE keys are {USAGE_KEYS}"
    assert all(type(v) is int and v >= 0 for v in counts.values()), f"{name}: USAGE counts must be integers >= 0"
    if not any(has_models(cell) for cell in code):
        assert not any(counts.values()), f"{name}: a model-free notebook must report zero counts"
    return counts


def check_outputs(nb: Any, name: str, tmp_path: Path | None = None) -> None:
    """Check both committed and freshly executed outputs without comparing model text."""
    paths = [str(Path.home()), str(ROOT)]
    if tmp_path:
        paths.extend([str(tmp_path), str(tmp_path.resolve())])
    leaks = {i for i, text in output_texts(nb) if LOCAL_PATH.search(text) or any(p in text for p in paths)}
    assert not leaks, f"{name}: outputs show a local path in cells {sorted(leaks)}"
    timed = [i for i, cell in enumerate(nb.cells, 1) if "execution" in cell.metadata]
    assert not timed, f"{name}: cells {timed} keep their execution timings"


def check_refusal_references(nb: Any) -> None:
    """Keep notebook 06 tied to #506 without running its adversarial inputs in the kernel."""
    files = [*ROOT.glob("tests/test_hostile_*.py"), ROOT / "tests/test_slices_hostile.py"]
    suite = {
        f"tests/{path.name}::{test.name}": test
        for path in files for test in ast.parse(path.read_text()).body
        if isinstance(test, ast.AsyncFunctionDef) and test.name.startswith("test_")
    }
    runs = evidence = 0
    for cell in nb.cells:
        if cell.cell_type != "markdown":
            continue
        if "### Run ·" in cell.source:
            reference, = re.findall(r"`(tests/[^\n`]+)`", cell.source)
            assert reference in suite, reference
            runs += 1
        if "### Suite evidence ·" in cell.source:
            claims = [line for line in cell.source.splitlines() if line.startswith("- ")]
            assert claims, "Missing regression evidence"
            for claim in claims:
                outcome, reference = re.findall(r"`([^`]+)`", claim)
                assert reference in suite, reference
                answers = set()
                for call in ast.walk(suite[reference]):
                    if not isinstance(call, ast.Call):
                        continue
                    name = ast.unparse(call.func)
                    if name == "pytest.raises":
                        answers.add(ast.unparse(call.args[0]))
                    elif name == "refused":
                        answers.add(ast.unparse(call.args[1]))
                    elif name == "Ack" and len(call.args) == 3:
                        answers.add(" / ".join(ast.literal_eval(arg) for arg in call.args[1:]))
                assert outcome in answers, claim
                evidence += 1
    assert runs and evidence


async def reset_neo4j_for_notebook() -> dict[str, str]:
    """Check the direct connection before the suite probes or wipes the disposable database."""
    uri = neo4j_uri()
    target = urlsplit(uri)
    if target.scheme not in ("bolt", "bolt+s", "bolt+ssc") or not notebook_network.is_loopback(target.hostname):
        pytest.fail("NAM_TEST_NEO4J_URI must name a direct Bolt loopback target for notebook tests")
    store = await open_neo4j()
    await store.close()
    return {"NEO4J_URI": uri, "NEO4J_USERNAME": NEO4J_AUTH[0], "NEO4J_PASSWORD": NEO4J_AUTH[1],
            "NEO4J_DATABASE": NEO4J_DATABASE}


@pytest.mark.parametrize(("engine", "path"), cases())
def test_notebook_runs_top_to_bottom(engine: str, path: Path, tmp_path: Path) -> None:
    nb = nbformat.read(path, as_version=4)
    check_cells(nb, path.name)
    database = asyncio.run(reset_neo4j_for_notebook()) if engine == "neo4j" else None
    folder = tmp_path / "examples"
    shutil.copytree(EXAMPLES, folder, ignore=shutil.ignore_patterns(".cache", ".ipynb_checkpoints", "__pycache__", "*.ipynb"))
    for cell in nb.cells:
        if cell.cell_type == "code":
            cell.outputs, cell.execution_count = [], None
    try:
        execute(nb, folder, database=database)
    except (CellExecutionError, CellTimeoutError) as error:
        pytest.fail(f"{path.name} on {engine}: a cell failed\n{error}", pytrace=False)
    usage_line(nb, path.name)
    check_outputs(nb, f"{path.name} on {engine}", tmp_path)


def test_refusal_references() -> None:
    check_refusal_references(nbformat.read(EXAMPLES / "06-hostile-client.ipynb", as_version=4))


async def test_notebook_needs_a_target(missing_target):
    with missing_target:
        await reset_neo4j_for_notebook()


async def test_non_loopback_database_refused_before_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    from neo4j import GraphDatabase

    def unexpected_driver(*args, **kwargs):
        pytest.fail("must check loopback before creating a driver")

    monkeypatch.setattr(GraphDatabase, "driver", unexpected_driver)
    for uri in ("bolt://192.0.2.1", "bolt://[2001:db8::1]", "bolt://example.invalid", "neo4j://127.0.0.1"):
        monkeypatch.setenv("NAM_TEST_NEO4J_URI", uri)
        with pytest.raises(pytest.fail.Exception, match="direct Bolt loopback target"):
            await reset_neo4j_for_notebook()


def _cell(source: str, *tags: str) -> Any:
    return nbformat.v4.new_code_cell(source, metadata={"tags": list(tags)})


def test_models_cell_rules() -> None:
    models = _cell("from neo4j_agent_memory.testing import ScriptedLLM as Model\nllm = Model()", "models")
    for outside in (_cell("llm = Model()"), _cell("llm = ScriptedLLM()"), _cell("llm = provider.OpenAILLM()"),
                    _cell("embedding = scripted_embedding()"), _cell("embedder = OpenAIEmbeddings()"),
                    _cell("embedding = EmbeddingConfig()"), _cell("import neo4j_agent_memory.testing as stub"),
                    _cell("from neo4j_agent_memory import testing"), _cell("import openai"),
                    _cell("from neo4j_agent_memory.testing import ScriptedLLM"), _cell("os.getenv('OPENAI_API_KEY')"),
                    _cell("os.environ['AZURE_OPENAI_API_KEY']"), _cell("os.environ.get('ANTHROPIC_API_KEY')"),
                    _cell("llm = Model()", "models")):
        with pytest.raises(AssertionError, match=r"sample.ipynb, cell 2: .*models cell"):
            check_cells(nbformat.v4.new_notebook(cells=[models, outside]), "sample.ipynb")

    for source in (models.source, "Memory(store, embedder=embedder)", "OpenAILLM()"):
        with pytest.raises(AssertionError, match=r"sample.ipynb, cell 1: .*models cell"):
            check_cells(nbformat.v4.new_notebook(cells=[_cell(source)]), "sample.ipynb")


def test_public_calls_and_graph_views() -> None:
    read = "rows = await memory.store.read('MATCH (n) RETURN n', {})"
    nb = nbformat.v4.new_notebook(cells=[
        nbformat.v4.new_markdown_cell("MATCH (n) RETURN n"),
        _cell("print(type(store).__name__)\nawait memory.setup()  # memory._private\nprint('Show the team')"),
        _cell(read + "\nawait memory.store.read('MATCH (n) RETURN n.set', {})", "graph-view")])
    check_cells(nb, "sample.ipynb")
    for bad in (_cell("import neo4j_agent_memory._queries"), _cell("from neo4j_agent_memory import _queries"),
                _cell("from neo4j_agent_memory._queries import X"), _cell("memory._store"), _cell("memory.__dict__"),
                _cell("type(memory)._private"), _cell(read), _cell("await store.read(query, {})"),
                _cell("q = '  optional match(n) return n'"), _cell("q = f'CALL db.labels() YIELD label RETURN {x}'"),
                _cell("await memory.store.write(query, {})", "graph-view"),
                _cell("await store.read('MATCH (n) DETACH DELETE n', {})", "graph-view")):
        nb.cells[2] = bad
        with pytest.raises(AssertionError, match=r"sample.ipynb, cell 3: .*(private|graph-view)"):
            check_cells(nb, "sample.ipynb")


def test_model_free_kernel_has_no_inherited_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hidden = ("OPENAI_API_KEY", "AZURE_OPENAI_API_KEY", "ANTHROPIC_API_KEY", "AWS_SECRET_ACCESS_KEY",
              "NEO4J_URI", "NEO4J_PASSWORD", "NAM_TEST_NEO4J_URI", "NAM_TEST_NEO4J_PASSWORD", "NAM_EXAMPLES_CHAT_MODEL")
    for key in hidden:
        monkeypatch.setenv(key, "inherited")
    counts = dict.fromkeys(USAGE_KEYS, 0)
    nb = nbformat.v4.new_notebook(cells=[_cell("import os, asyncio\nawait asyncio.sleep(0)\nprint(sorted(os.environ))"),
                                         _cell(f"print('USAGE {json.dumps(counts)}')")])
    check_cells(nb, "free.ipynb")
    execute(nb, tmp_path)
    assert not any(key in nb.cells[0].outputs[0].text for key in hidden)
    assert usage_line(nb) == counts
    nb.cells[-1].outputs = [_stdout("USAGE " + json.dumps(counts | {"cached_requests": 1}))]
    with pytest.raises(AssertionError, match="zero"):
        usage_line(nb)


def test_kernel_allows_only_loopback(tmp_path: Path) -> None:
    # Closed sockets ensure that a broken guard still cannot contact the test addresses.
    nb = nbformat.v4.new_notebook(cells=[_cell("""
import socket
for family, local, external in [(socket.AF_INET, "127.0.0.1", "192.0.2.1"),
                                 (socket.AF_INET6, "::1", "2001:db8::1")]:
    with socket.socket(family) as listener:
        listener.bind((local, 0))
        listener.listen()
        with socket.create_connection(listener.getsockname()[:2], timeout=2):
            listener.accept()[0].close()
    for connect in (listener.connect, listener.connect_ex):
        try:
            connect((external, 80))
        except PermissionError as error:
            assert "loopback" in str(error)
        else:
            raise AssertionError("external connection was not blocked")
"""), _cell("socket.getaddrinfo('example.invalid', 80, flags=socket.AI_NUMERICHOST)")])
    with pytest.raises(CellExecutionError, match="loopback, got 'example.invalid'"):
        execute(nb, tmp_path)


def test_cell_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(__name__ + ".CELL_TIMEOUT", 1)
    nb = nbformat.v4.new_notebook(cells=[_cell("import time\ntime.sleep(10)")])
    with pytest.raises(CellTimeoutError, match=r"time.sleep\(10\)"):
        execute(nb, tmp_path)


def test_a_failing_cell_fails_the_run(tmp_path: Path) -> None:
    nb = nbformat.v4.new_notebook(cells=[_cell("print(1)", "skip-execution"),
                                         _cell("raise ValueError('boom')", "raises-exception")])
    with pytest.raises(CellExecutionError, match="boom") as error:
        execute(nb, tmp_path)
    assert "raise ValueError('boom')" in str(error.value)
    assert "Traceback" in str(error.value)
    assert nb.cells[0].outputs[0]["text"] == "1\n"


def test_output_hygiene() -> None:
    for output in (_stdout("saved /Users/example/work"),
                   nbformat.v4.new_output("display_data", data={"text/html": "<p>/home/example</p>"}),
                   nbformat.v4.new_output("error", ename="Error", evalue="", traceback=["/tmp/work"])):
        with pytest.raises(AssertionError, match="local path"):
            check_outputs(_ran(output), "sample.ipynb")
    timed = _ran()
    timed.cells[0].metadata.execution = {"iopub.status.busy": "timestamp"}
    with pytest.raises(AssertionError, match="execution timings"):
        check_outputs(timed, "sample.ipynb")


def _ran(*outputs: Any) -> Any:
    return nbformat.v4.new_notebook(cells=[_cell("x = 1", "models"),
                                           nbformat.v4.new_code_cell("print_usage()", outputs=list(outputs))])


def _stdout(text: str) -> Any:
    return nbformat.v4.new_output("stream", name="stdout", text=text)


def test_stage_counts_and_usage_share_the_ledger(tmp_path: Path) -> None:
    shutil.copytree(EXAMPLES / "support", tmp_path / "support")
    nb = nbformat.v4.new_notebook(cells=[_cell("""
from neo4j_agent_memory.model_calls import FileCache, Usage
from neo4j_agent_memory.testing import scripted_embedding
from support import model_caller, print_usage, show_stage_usage

embedding = scripted_embedding()
calls = model_caller()
assert isinstance(calls.cache, FileCache)

async def reply():
    return "example"

for _ in range(2):
    await calls.call("chat", "demo", {}, reply, stage="distill", usage=lambda _: Usage(7, 3))
calls.ledger.record("distill", embedding.model, Usage(4, 0))
calls.ledger.record_failure("learn", "demo")
show_stage_usage(calls)
""", "models"), _cell("print_usage(calls, embedding)")])
    execute(nb, tmp_path)
    stages = "".join(o.text for o in nb.cells[0].outputs).splitlines()
    assert stages == ["stage | requests | cache hits | failed requests", "distill | 2 | 1 | 0", "learn | 0 | 0 | 1"]
    assert usage_line(nb) == {
        "chat_requests": 1, "chat_input_tokens": 7, "chat_output_tokens": 3,
        "embedding_requests": 1, "embedding_input_tokens": 4, "embedding_output_tokens": 0,
        "cached_requests": 1,
    }


def test_the_usage_line_is_checked() -> None:
    good = {key: 0 for key in USAGE_KEYS} | {"chat_requests": 3}
    assert usage_line(_ran(_stdout("USAGE " + json.dumps(good) + "\n"))) == good
    duplicate = _ran(_stdout("USAGE " + json.dumps(good)))
    duplicate.cells[0].outputs = [_stdout("USAGE " + json.dumps(good))]
    for bad in (duplicate, _ran(),
                _ran(_stdout("USAGE " + json.dumps(good) + "\nmore\n")),
                _ran(_stdout("usage " + json.dumps(good) + "\n")),
                _ran(_stdout("USAGE not json\n")),
                _ran(_stdout("USAGE " + json.dumps({k: v for k, v in good.items() if k != "cached_requests"}) + "\n")),
                _ran(_stdout("USAGE " + json.dumps(good | {"chat_requests": -1}) + "\n")),
                _ran(_stdout("USAGE " + json.dumps(good | {"chat_requests": 1.5}) + "\n")),
                _ran(_stdout("USAGE " + json.dumps(good | {"chat_requests": True}) + "\n")),
                _ran(_stdout("USAGE " + json.dumps(good) + "\n"), nbformat.v4.new_output("stream", name="stderr", text="x"))):
        with pytest.raises(AssertionError):
            usage_line(bad)


def test_unknown_engines_are_refused() -> None:
    nb = nbformat.v4.new_notebook()
    assert engines(nb) == ["relate"]
    nb.metadata["agent_memory"] = {"engines": ["relate", "neo4j"]}
    assert engines(nb) == ["relate", "neo4j"]
    for named in (["sqlite"], [], "relate"):
        nb.metadata["agent_memory"] = {"engines": named}
        with pytest.raises(ValueError, match="agent_memory.engines"):
            engines(nb, "x.ipynb")


def test_notebooks_are_numbered_once_each() -> None:
    numbers = [number(path) for path in notebooks()]
    assert len(numbers) == len(set(numbers)), f"two notebooks share a number: {numbers}"
    with pytest.raises(ValueError, match="two digits"):
        number(Path("smoke.ipynb"))


def test_committed_outputs_hold_no_local_path() -> None:
    assert notebooks(), "examples/ holds no notebook"
    for path in notebooks():
        nb = nbformat.read(path, as_version=4)
        engines(nb, path.name)
        check_outputs(nb, path.name)


def _plumbing() -> Any:
    import importlib.util

    spec = importlib.util.spec_from_file_location("examples_plumbing", EXAMPLES / "support" / "plumbing.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


async def _app(scope: Any, receive: Any, send: Any) -> None:
    await send({"type": "http.response.start", "status": 204, "headers": []})
    await send({"type": "http.response.body", "body": b""})


async def test_loopback_server_cleans_up_a_cancelled_start_and_keeps_a_caller_cancellation() -> None:
    server = _plumbing().LoopbackServer(_app)
    starting = asyncio.create_task(server.start())
    await asyncio.sleep(0)
    starting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await starting
    assert server.endpoint is None and server._task is None and server._socket is None

    await server.start()
    assert server.endpoint
    stopping = asyncio.create_task(server.stop())
    await asyncio.sleep(0)
    stopping.cancel()
    with pytest.raises(asyncio.CancelledError):
        await stopping
    await server.stop()  # a second stop is harmless
