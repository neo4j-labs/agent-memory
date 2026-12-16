"""The notebooks in examples/ run top to bottom on the stand-in models (examples/README.md).

Each notebook runs in a fresh kernel, from a temporary copy of examples/, once for each engine its
metadata names (`{"agent_memory": {"engines": [...]}}`, default `["relate"]`). Every model key is
removed from the kernel's environment, so a notebook's models cell always builds the stand-ins of
`neo4j_agent_memory.testing`, and the model-call cache goes in the test's temporary folder. A Neo4j
case runs only against the suite's database (`NAM_TEST_NEO4J_*`, which tests wipe), never one a
reader's own `NEO4J_URI` names: it wipes that database first, then hands it to the notebook as
`NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD` and `NEO4J_DATABASE`.

A case fails when a cell raises (with the cell's source and traceback), when the last code cell
does not print exactly one `USAGE` line, or when an output shows a local path. Outputs are never
compared with the committed ones, which come from a run with a real model.

Run with the `examples` dependency group (`make test-examples`); without it the module skips.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any, Iterator

import pytest

nbformat = pytest.importorskip(
    "nbformat", reason="the notebooks need the examples dependency group: uv sync --group examples")
from nbclient import NotebookClient  # noqa: E402
from nbclient.exceptions import CellExecutionError  # noqa: E402

from conftest import NEO4J_AUTH, NEO4J_DATABASE, open_neo4j  # noqa: E402
from support.missing_target import missing_target  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
ENGINES = ("relate", "neo4j")
CELL_TIMEOUT = 600  # seconds, per cell
NUMBERED = re.compile(r"^(\d\d)-[^/]+\.ipynb$")
LOCAL_PATH = re.compile(r"(/Users/|/home/|/private/|/var/folders/|/tmp/|[A-Za-z]:\\)")
USAGE_KEYS = ("chat_requests", "chat_input_tokens", "chat_output_tokens", "embedding_requests",
              "embedding_input_tokens", "embedding_output_tokens", "cached_requests")
# Kept out of every kernel: a key would send a notebook to its provider branch.
REMOVED = ("OPENAI_API_KEY", "AZURE_OPENAI_API_KEY", "JUPYTER_PATH")
REMOVED_PREFIXES = ("NEO4J_", "NAM_EXAMPLES_")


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


def execute(nb: Any, folder: Path) -> None:
    """Run every cell of `nb` in a fresh kernel whose working directory is `folder`, writing the
    outputs into `nb`; a cell that raises raises `CellExecutionError`."""
    NotebookClient(nb, timeout=CELL_TIMEOUT, kernel_name="python3", record_timing=False,
                   resources={"metadata": {"path": str(folder)}}).execute()


def output_texts(nb: Any) -> Iterator[tuple[int, str]]:
    """(cell index, text) of every stream, plain-text, HTML and traceback output."""
    for index, cell in enumerate(nb.cells):
        for output in cell.get("outputs", ()):
            if output.get("output_type") == "stream":
                yield index, str(output.get("text", ""))
            for kind in ("text/plain", "text/html"):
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
    return counts


async def reset_neo4j_for_notebook() -> None:
    """Wipe the test database and close its driver on the same event loop."""
    store = await open_neo4j()
    await store.close()


@pytest.mark.parametrize(("engine", "path"), cases())
def test_notebook_runs_top_to_bottom(engine: str, path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(os.environ):
        if name in REMOVED or name.startswith(REMOVED_PREFIXES):
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NAM_EXAMPLES_CACHE", str(tmp_path / "cache"))
    # The kernel is the environment's own (ipykernel installs it in sys.prefix), not one a user installed.
    monkeypatch.setenv("JUPYTER_DATA_DIR", str(tmp_path / "jupyter"))
    if engine == "neo4j":
        asyncio.run(reset_neo4j_for_notebook())
        monkeypatch.setenv("NEO4J_URI", os.environ["NAM_TEST_NEO4J_URI"])
        monkeypatch.setenv("NEO4J_USERNAME", NEO4J_AUTH[0])
        monkeypatch.setenv("NEO4J_PASSWORD", NEO4J_AUTH[1])
        monkeypatch.setenv("NEO4J_DATABASE", NEO4J_DATABASE)
    folder = tmp_path / "examples"
    shutil.copytree(EXAMPLES, folder, ignore=shutil.ignore_patterns(".cache", ".ipynb_checkpoints", "__pycache__", "*.ipynb"))
    nb = nbformat.read(path, as_version=4)
    for cell in nb.cells:
        if cell.cell_type == "code":
            cell.outputs, cell.execution_count = [], None
    try:
        execute(nb, folder)
    except CellExecutionError as error:
        pytest.fail(f"{path.name} on {engine}: a cell raised\n{error}", pytrace=False)
    usage_line(nb, path.name)
    shown = [str(tmp_path), str(tmp_path.resolve()), str(Path.home()), str(ROOT)]
    leaks = [(i, where) for i, text in output_texts(nb) for where in shown if where in text]
    assert not leaks, f"{path.name} on {engine}: outputs show a local path in cells {sorted({i for i, _ in leaks})}"


def test_notebook_needs_a_target(missing_target, tmp_path, monkeypatch):
    with missing_target:
        test_notebook_runs_top_to_bottom("neo4j", tmp_path / "unused.ipynb", tmp_path, monkeypatch)


def test_a_failing_cell_fails_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JUPYTER_DATA_DIR", str(tmp_path / "jupyter"))
    nb = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell("print(1)"),
                                         nbformat.v4.new_code_cell("raise ValueError('boom')")])
    with pytest.raises(CellExecutionError, match="boom"):
        execute(nb, tmp_path)
    assert nb.cells[0].outputs[0]["text"] == "1\n"


def _ran(*outputs: Any) -> Any:
    return nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell("x = 1"),
                                           nbformat.v4.new_code_cell("print_usage()", outputs=list(outputs))])


def _stdout(text: str) -> Any:
    return nbformat.v4.new_output("stream", name="stdout", text=text)


def test_the_usage_line_is_checked() -> None:
    good = {key: 0 for key in USAGE_KEYS} | {"chat_requests": 3}
    assert usage_line(_ran(_stdout("USAGE " + json.dumps(good) + "\n"))) == good
    for bad in (_ran(),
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
        found = sorted({i for i, text in output_texts(nb) if LOCAL_PATH.search(text)})
        assert not found, f"{path.name}: outputs of cells {found} show a local path"
        timed = [i for i, cell in enumerate(nb.cells) if "execution" in cell.get("metadata", {})]
        assert not timed, f"{path.name}: cells {timed} keep their execution timings"
