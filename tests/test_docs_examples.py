"""The documentation's runnable examples (docs/modules/ROOT/examples/).

Examples come in groups: one folder per group, holding a `group.toml` that says how the
group runs (docs/README.md, "Add a tested Python example"):

    run = ["start.sh", "run-remember.sh", "search.py"]  # the scripts, in the order a reader runs them
    server = "start.sh"                                 # optional: the server step in run
    tck_only = ["report.sh"]                            # optional: shell steps in run for the TCK job only
    not_run = {"clone.sh" = "Needs GitHub"}             # optional: give every excluded shell file a reason
    backend = "neo4j"                                   # optional: "relate" (the default) or "neo4j"
    models = ["models_openai.py", "models_ollama.py"]   # optional: the provider files, see below
    stand_in = "chat_agent"                             # optional: tests/docs_models/<name>.py
    helpers = ["tools.py"]                              # optional: modules the scripts import, not run
    uses = ["trip-planning/trip_planning.py"]           # optional: another group's files, kept beside these
    requires = ["neo4j_agent_memory_pydantic_ai"]       # optional: modules it imports that the library does not install

A shell step containing `python name.py` owns the script and its recording. Other shell steps
must exit successfully. The Relate TCK job runs the `tck_only` steps, and no other run does.
Every script is run in a fresh interpreter, in a temporary directory that the scripts of
its group share, as a reader following the page would. When `name.in` sits beside `name.py`,
it is the script's standard input, as if the reader typed it. A helper module (`helpers`) is
imported by the group's scripts from their folder and is compiled, never run. A file another
group owns that the reader keeps in the same folder (`uses`, by its path under the examples)
is copied into the run directory first, where the scripts can import it; `run` may name it to
run it there, and its output is that group's to record, not this one's. When `name.out` sits beside
`name.py`, the script's output must equal it: that file is the output the pages show,
included as it is, so a page never shows output the code does not print. Calendar dates
(YYYY-MM-DD) and UUIDs are normalised on both sides first. Every `.py` under the examples
must be a script or a provider file of a group, or the suite fails.

A group that imports a package the library's own environment does not install, such as a
framework adapter (integrations/), names the modules in `requires`. Where any of them cannot
be imported the group is skipped, always with the reason `requires_reason()` gives, the same
whichever module is missing; where they all can, it runs and is checked like any other. The
library suite skips these groups; each adapter's CI job runs them in the adapter's own
environment (.github/scripts/run_suite.sh), and a reader records them there:

    uv run --project integrations/pydantic-ai --locked python tests/test_docs_examples.py --record GROUP

Neo4j-backed groups (`backend = "neo4j"`) read the connection from the variables a reader
sets, `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD` and `NEO4J_DATABASE`. The tests set
them from `NAM_TEST_NEO4J_*` (tests/conftest.py), wipe that database first, and skip or
fail exactly as every other Neo4j test does: they skip when it is unreachable, and fail
then under `NAM_TEST_REQUIRE_NEO4J=1`. Relate-backed groups get none of the `NEO4J_*`
variables.

Model-backed groups (`models = [...]`) import their models from `models.py`, which a reader
saves from one of the page's provider tabs. The tests never call a model. Each provider
file is first constructed against the installed neo4j-graphrag with its client package
stubbed (tests/docs_models/check.py says what that does and does not check); then the group
runs once per provider file, with a `models.py` in the run directory that imports the same
names from a scripted stand-in module (tests/docs_models/). The stand-in copies the
provider's `supports_structured_output`, so a provider the library would refuse fails here
too. The output of a script that imports `models` is headed by the line `SCRIPTED`, which
its `.out` records, so a page shows plainly that it did not come from a real model.

To record the outputs again after changing an example (all groups, or the ones named):

    uv run python tests/test_docs_examples.py --record [GROUP ...]

Neo4j-backed groups are recorded only when NAM_TEST_NEO4J_URI is set, and that database is
wiped first.
"""

from __future__ import annotations

import ast
import asyncio
import http.client
import importlib.util
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import tomllib
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml

TESTS = Path(__file__).resolve().parent
EXAMPLES = TESTS.parent / "docs" / "modules" / "ROOT" / "examples"
GROUP_FILE = "group.toml"
STEP_TIMEOUT = 300
BACKENDS = ("relate", "neo4j")
NEO4J_VARIABLES = ("NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD", "NEO4J_DATABASE")
SCRIPTED = "[Recorded with scripted stand-ins for the models, not OpenAI or Ollama: real models print different results.]"

_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_UUID = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b")


@dataclass(frozen=True)
class Group:
    name: str
    folder: Path
    run: tuple[str, ...]
    backend: str = "relate"
    models: tuple[str, ...] = ()
    stand_in: str = "default"
    helpers: tuple[str, ...] = ()
    uses: tuple[str, ...] = ()
    requires: tuple[str, ...] = ()
    server: str | None = None
    tck_only: tuple[str, ...] = ()
    not_run: tuple[str, ...] = ()

    def missing(self) -> list[str]:
        """The modules of `requires` this interpreter cannot import."""
        return [name for name in self.requires if importlib.util.find_spec(name) is None]

    def used(self) -> set[str]:
        return {Path(path).name for path in self.uses}

    def script(self, step: str) -> str | None:
        """A Python step, or the script run by a one-command shell wrapper."""
        if not step.endswith(".sh"):
            return step
        source = (self.folder / step).read_text(encoding="utf-8").strip()
        match = re.fullmatch(r"python\s+([\w.-]+\.py)", source)
        return match[1] if match else None

    def scripts(self) -> tuple[str, ...]:
        return tuple(script for step in self.run if (script := self.script(step)))

    def files(self) -> set[str]:
        return {f"{self.name}/{name}" for name in (*self.scripts(), *self.models, *self.helpers) if name not in self.used()}


def load_group(path: Path) -> Group:
    with path.open("rb") as handle:
        data = tomllib.load(handle)
    unknown = set(data) - {"run", "backend", "models", "stand_in", "helpers", "uses", "requires", "server", "tck_only", "not_run"}
    if unknown:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)}")
    excluded = data.get("not_run", {})
    if not isinstance(excluded, dict) or any(not isinstance(r, str) or not r.strip() for r in excluded.values()):
        raise ValueError(f"{path}: `not_run` needs a nonempty reason for each shell file")
    group = Group(
        name=path.parent.name,
        folder=path.parent,
        run=tuple(data.get("run", ())),
        backend=data.get("backend", "relate"),
        models=tuple(data.get("models", ())),
        stand_in=data.get("stand_in", "default"),
        helpers=tuple(data.get("helpers", ())),
        uses=tuple(data.get("uses", ())),
        requires=tuple(data.get("requires", ())),
        server=data.get("server"),
        tck_only=tuple(data.get("tck_only", ())),
        not_run=tuple(excluded),
    )
    if not group.run and not group.not_run:
        raise ValueError(f"{path}: `run` lists no script")
    if group.backend not in BACKENDS:
        raise ValueError(f"{path}: backend must be one of {BACKENDS}, got {group.backend!r}")
    if "stand_in" in data and not group.models:
        raise ValueError(f"{path}: `stand_in` without `models`")
    if "requires" in data and (not isinstance(data["requires"], list) or not group.requires
                               or not all(isinstance(n, str) and n.isidentifier() for n in group.requires)):
        raise ValueError(f"{path}: `requires` must list top-level module names, got {data['requires']!r}")
    if group.requires and group.backend != "relate":
        raise ValueError(f"{path}: `requires` is for Relate-backed groups")
    shell = [name for name in group.run if name.endswith(".sh")]
    if "server" in data and group.server not in shell:
        raise ValueError(f"{path}: `server` must name a shell step in `run`, got {group.server!r}")
    if not set(group.tck_only) <= set(shell):
        raise ValueError(f"{path}: `tck_only` must name shell steps in `run`, got {list(group.tck_only)}")
    for name in (*shell, *group.not_run):
        if "/" in name or not name.endswith(".sh") or not (group.folder / name).is_file():
            raise ValueError(f"{path}: {name!r} is not a .sh file in {group.name}/")
    if len(set(shell) | set(group.not_run)) != len(shell) + len(group.not_run):
        raise ValueError(f"{path}: each shell file must occur exactly once in run or not_run")
    for used in group.uses:
        source = EXAMPLES / used
        if source.suffix != ".py" or source.parent == group.folder or source.parent.parent != EXAMPLES or not source.is_file():
            raise ValueError(f"{path}: uses {used!r}, which is not a file of another group under examples/")
        if (group.folder / source.name).exists():
            raise ValueError(f"{path}: uses {used!r} and has a file of that name in its own folder")
    owned = [*group.scripts(), *group.models, *group.helpers]
    if len(owned) != len(set(owned)):
        raise ValueError(f"{path}: a Python file is listed more than once, directly or through a wrapper")
    for name in owned:
        if name in group.used():
            continue
        if "/" in name or not name.endswith(".py") or not (group.folder / name).is_file():
            raise ValueError(f"{path}: {name!r} is not a .py file in {group.folder.name}/")
    if not (TESTS / "docs_models" / f"{group.stand_in}.py").is_file():
        raise ValueError(f"{path}: there is no stand-in module tests/docs_models/{group.stand_in}.py")
    return group


def load_groups(root: Path = EXAMPLES) -> dict[str, Group]:
    groups = {path.parent.name: load_group(path) for path in sorted(root.glob(f"*/{GROUP_FILE}"))}
    listed = {group.folder / step for group in groups.values()
              for step in (*group.run, *group.not_run) if step.endswith(".sh")}
    missing = sorted(set(root.rglob("*.sh")) - listed)
    if missing:
        raise ValueError(f"shell files in no group.toml: {missing}")
    return groups


GROUPS = load_groups()


def requires_reason(group: Group) -> str:
    """Why a group whose `requires` this interpreter cannot import is skipped: one wording,
    whichever of its modules is missing, which CI accepts by its exact text."""
    return f"needs {', '.join(group.requires)}, which this environment cannot import"


def case_ids(group: Group) -> list[tuple[str | None, str]]:
    """(provider file, test id) of each case of a group: one per provider file, or one."""
    if group.models:
        return [(model, f"{group.name}-{Path(model).stem}") for model in group.models]
    return [(None, group.name)]


def cases(backend: str, requires: bool = False) -> list:
    """One case per group of the backend, and per provider file of a model-backed group;
    the groups with `requires` (requires=True) or the others."""
    return [pytest.param(group.name, model, id=case_id)
            for group in GROUPS.values() if group.backend == backend and bool(group.requires) == requires
            for model, case_id in case_ids(group)]


REQUIRES_TEST = "test_example_group_with_requires_runs_and_prints_what_the_pages_show"


def required_passes(module: str) -> list[str]:
    """For each group whose `requires` names `module`, a regular expression matching the JUnit
    ids of its cases. An adapter's CI job (.github/scripts/run_suite.sh) requires one of each
    to pass, so the job is tied to the groups that need its adapter, not to any passing test."""
    scope = re.escape(f"tests.test_docs_examples::{REQUIRES_TEST}")
    return [scope + r"\[(?:" + "|".join(re.escape(case_id) for _, case_id in case_ids(group)) + r")\]"
            for group in GROUPS.values() if module in group.requires]


def normalise(text: str) -> str:
    return _UUID.sub("<uuid>", _DATE.sub("YYYY-MM-DD", text)).rstrip() + "\n"


def imports_models(script: Path) -> bool:
    """Whether the script imports the reader's `models.py`."""
    for node in ast.walk(ast.parse(script.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import) and any(alias.name == "models" for alias in node.names):
            return True
        if isinstance(node, ast.ImportFrom) and node.module == "models" and not node.level:
            return True
    return False


def _env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """The environment of every run: the caller's, without NEO4J_* and PYTHONPATH."""
    env = {k: v for k, v in os.environ.items() if k not in NEO4J_VARIABLES and k != "PYTHONPATH"}
    env.update(extra or {})
    return env


def check_provider(group: Group, model: str) -> dict:
    """What the provider file defines, beside what the stand-in defines under the same names."""
    done = subprocess.run(
        [sys.executable, str(TESTS / "docs_models" / "check.py"), str(group.folder / model), group.stand_in],
        capture_output=True, text=True, timeout=120, env=_env(),
    )
    assert done.returncode == 0, f"{group.name}/{model} does not construct:\n{done.stdout}\n{done.stderr}"
    described = json.loads(done.stdout)
    kinds = {
        side: {name: {k: v for k, v in what.items() if k != "structured_output"} for name, what in described[side].items()}
        for side in ("provider", "stand_in")
    }
    assert kinds["provider"] == kinds["stand_in"], (
        f"tests/docs_models/{group.stand_in}.py does not stand in for {group.name}/{model}: "
        f"the provider file defines {kinds['provider']}, the stand-in {kinds['stand_in']}"
    )
    return described["provider"]


def write_stand_in(group: Group, provider: dict, cwd: Path) -> None:
    """The run directory's `models.py`: the stand-in's names, each LLM's structured-output
    support copied from the provider it stands in for. No reader sees this file."""
    lines = [
        '"""Scripted stand-ins written by tests/test_docs_examples.py in place of a reader\'s models.py."""',
        "import sys",
        f"sys.path.insert(0, {str(TESTS)!r})",
        f"from docs_models.{group.stand_in} import {', '.join(sorted(provider))}",
    ]
    for name, what in sorted(provider.items()):
        if what["kind"] == "llm":
            lines.append(f"{name}.supports_structured_output = {what['structured_output']!r}")
    (cwd / "models.py").write_text("\n".join(lines) + "\n", encoding="utf-8")


def shell_source(path: Path) -> str:
    """Expand the page's Antora attributes, using our checkout for the reader's."""
    descriptor = yaml.safe_load((TESTS.parent / "docs/antora.yml").read_text(encoding="utf-8"))
    attributes = {**descriptor["asciidoc"]["attributes"], "checkout-dir": TESTS.parent}
    return re.sub(r"(?<!\$)\{([\w-]+)\}", lambda m: str(attributes[m[1]]), path.read_text(encoding="utf-8"))


def _ready(server: subprocess.Popen, log: Path, token: str) -> int:
    # Let the server bind port zero. Reading the assigned port avoids a find-free-then-bind race.
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and server.poll() is None:
        match = re.search(r"Uvicorn running on http://127\.0\.0\.1:(\d+)", log.read_text(encoding="utf-8"))
        if match:
            port = int(match[1])
            client = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                client.request("GET", "/v1/meta", headers={"Authorization": f"Bearer {token}"})
                response = client.getresponse()
                assert response.status == 200 and json.load(response)["agent_id"] == "desk"
                return port
            finally:
                client.close()
        time.sleep(0.05)
    raise AssertionError(f"reference server did not start:\n{log.read_text(encoding='utf-8')}")


@contextmanager
def reference_server(source: str, cwd: Path, env: dict[str, str], token: str):
    """Start the documented loopback command and own it until the last step finishes."""
    assert "--host 127.0.0.1" in source and "--port 8000" in source
    command = ["sh", "-e", "-c", "exec " + source.replace("--port 8000", "--port 0")]
    log = cwd / "server.log"
    with log.open("w") as out, subprocess.Popen(
        command, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
        start_new_session=True,
    ) as server:
        try:
            yield _ready(server, log, token)
            assert server.poll() is None, log.read_text(encoding="utf-8")
        finally:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()


def run(group: Group, step: str, cwd: Path, env: dict[str, str]) -> tuple[str, Path]:
    """Return stdout and the directory a reader's shell is in after this step."""
    path = group.folder / step
    typed = path.with_suffix(".in")
    script = group.script(step)
    if script and not typed.exists():
        typed = (group.folder / script).with_suffix(".in")
    if step.endswith(".sh"):
        # Keep pwd separate from the script's recorded stdout.
        pwd = cwd / ".shell-pwd"
        env = {**env, "DOCS_PWD": str(pwd)}
        command = ["sh", "-e", "-c", """trap 'pwd -P > "$DOCS_PWD"' EXIT\n""" + shell_source(path)]
    else:
        command = [sys.executable, step]
    with subprocess.Popen(command, cwd=cwd, env=env, text=True, start_new_session=True,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
        try:
            stdout, stderr = process.communicate(typed.read_text(encoding="utf-8") if typed.exists() else "",
                                                 timeout=STEP_TIMEOUT)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            raise
    assert process.returncode == 0, f"{group.name}/{step} failed:\n{stdout}\n{stderr}"
    if group.models and script and imports_models(cwd / script):
        stdout = SCRIPTED + "\n" + stdout
    if step.endswith(".sh"):
        cwd = Path(pwd.read_text(encoding="utf-8").rstrip("\n"))
        pwd.unlink()
    return stdout, cwd


def run_group(group: Group, model: str | None, cwd: Path, neo4j: dict[str, str] | None = None,
              *, tck: bool = False) -> dict[str, str]:
    """Run steps in reader order, staging Python files in the directory the reader uses."""
    root = cwd.resolve()
    home = cwd / "home"
    home.mkdir(exist_ok=True)
    env = _env({"HOME": str(home), "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
                **(neo4j or {})})
    if tck:
        # Reproduce the checkout layout without writing reports over a developer's files.
        shutil.copytree(TESTS.parent / "conformance", cwd / "conformance")
        env.update(UV_PROJECT=str(TESTS.parent), UV_NO_SYNC="1", UV_OFFLINE="1")
    provider = check_provider(group, model) if group.models else None
    scripts = [group.folder / name for name in (*group.scripts(), *group.helpers) if name not in group.used()]
    scripts.extend(EXAMPLES / used for used in group.uses)
    outputs = {}
    staged = set()
    with ExitStack() as stack:
        for step in group.run:
            if (step in group.tck_only) != tck:
                continue
            if cwd not in staged:
                assert cwd.resolve().is_relative_to(root), f"{group.name}: left the temporary directory"
                for path in scripts:
                    shutil.copyfile(path, cwd / path.name)
                if provider is not None:
                    write_stand_in(group, provider, cwd)
                staged.add(cwd)
            env["PYTHONPATH"] = str(cwd)
            if step == group.server:
                token = (group.folder / "tokens.in").read_text(encoding="utf-8").strip()
                port = stack.enter_context(reference_server(shell_source(group.folder / step), cwd, env, token))
                env["DESK_PORT"] = str(port)
                continue
            output, cwd = run(group, step, cwd, env)
            script = group.script(step)
            if script and script not in group.used():
                outputs[script] = output
    return outputs


def compare(group: Group, outputs: dict[str, str]) -> None:
    for script, output in outputs.items():
        recorded = (group.folder / script).with_suffix(".out")
        if recorded.exists():
            assert normalise(output) == normalise(recorded.read_text(encoding="utf-8")), (
                f"{group.name}/{script} no longer prints what {recorded.name} records; if the change is intended, "
                f"run `uv run python tests/test_docs_examples.py --record {group.name}`"
            )


def neo4j_variables() -> dict[str, str]:
    """The variables a reader sets for a Neo4j-backed example, from the test database's."""
    from conftest import NEO4J_AUTH, NEO4J_DATABASE, NEO4J_URI

    return {"NEO4J_URI": NEO4J_URI, "NEO4J_USERNAME": NEO4J_AUTH[0], "NEO4J_PASSWORD": NEO4J_AUTH[1],
            "NEO4J_DATABASE": NEO4J_DATABASE}


async def open_wiped_neo4j() -> dict[str, str]:
    """Wipe the test database (skipping or failing as every Neo4j test does); its variables."""
    from conftest import open_neo4j

    store = await open_neo4j()
    await store.close()
    return neo4j_variables()


# --- What the groups hold -------------------------------------------------------------------


def test_every_python_example_is_run_or_checked():
    """A new example file is in a group's `run` or `models`, or the suite says it is not."""
    listed = set().union(*(group.files() for group in GROUPS.values()))
    found = {path.relative_to(EXAMPLES).as_posix() for path in EXAMPLES.rglob("*.py")}
    assert found == listed, f"in no group.toml: {sorted(found - listed)}; listed but missing: {sorted(listed - found)}"


def test_package_names_imported_in_documentation_examples_are_exported():
    import neo4j_agent_memory as package

    imports = {
        alias.name
        for path in EXAMPLES.rglob("*.py")
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path)))
        if isinstance(node, ast.ImportFrom) and node.module == "neo4j_agent_memory"
        for alias in node.names
    }
    # engine is a public submodule. The optional HTTP client stays lazy on explicit import.
    exports = set(package.__all__)
    assert "Memory" in imports
    assert imports - {"engine", "MemoryClient"} <= exports


def test_helper_modules_compile_and_every_input_file_has_its_script():
    for group in GROUPS.values():
        for helper in group.helpers:
            path = group.folder / helper
            compile(path.read_text(encoding="utf-8"), str(path), "exec")
    for typed in EXAMPLES.rglob("*.in"):
        group = GROUPS.get(typed.parent.name)
        assert group and (typed.with_suffix(".py").name in group.scripts()
                          or typed.with_suffix(".sh").name in group.run), f"{typed} is the input of no script a group runs"


def test_no_example_folder_holds_a_models_file():
    """`models.py` is the reader's copy of a provider file; in the tests a stand-in takes its place."""
    assert not sorted(EXAMPLES.rglob("models.py"))


def test_every_recorded_output_has_its_script():
    for out in EXAMPLES.rglob("*.out"):
        assert out.with_suffix(".py").exists(), f"{out} records the output of no script"


def test_scripted_output_is_marked_and_no_other_output_is():
    """SCRIPTED heads every recorded output a stand-in model produced, and no other."""
    for group in GROUPS.values():
        for script in group.scripts():
            recorded = (group.folder / script).with_suffix(".out")
            if not recorded.exists():
                continue
            scripted = bool(group.models) and imports_models(group.folder / script)
            first = recorded.read_text(encoding="utf-8").splitlines()[:1]
            assert (first == [SCRIPTED]) == scripted, f"{group.name}/{recorded.name}: the first line must be " + (
                "the scripted-output line" if scripted else "the script's own output, not the scripted-output line"
            )


# The calls whose result holds hits, and the kinds of item each can return (None: `kinds=`, or
# `search.DEFAULT_KINDS` when the call gives none).
_HIT_CALLS = {"search": None, "search_messages": ("message",), "search_facts": ("fact",),
              "search_preferences": ("preference",), "search_entities": ("entity",),
              "get_similar_traces": ("trace",), "get_precedents": ("decision",)}


def _item_classes() -> dict[str, type]:
    from neo4j_agent_memory import models
    from neo4j_agent_memory import search as _search

    classes = {kind: spec.build.__self__ for kind, spec in _search.KINDS.items()}
    return {**classes, "decision": models.Decision}


def _hit_call_kinds(call: ast.AST) -> tuple[str, ...] | None:
    """The kinds of item a call like `await memory.search(...)` can return, or None if it is no such call."""
    if isinstance(call, ast.Await):
        call = call.value
    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr in _HIT_CALLS):
        return None
    fixed = _HIT_CALLS[call.func.attr]
    if fixed is not None:
        return fixed
    from neo4j_agent_memory import search as _search

    for keyword in call.keywords:
        if keyword.arg == "kinds":
            try:
                return tuple(ast.literal_eval(keyword.value))
            except ValueError:
                return tuple(_search.KINDS)  # not a literal: any kind
    return tuple(_search.DEFAULT_KINDS)


def _narrow(test: ast.AST, hit: str, kinds: set[str], in_body: bool) -> set[str] | None:
    """The kinds a branch of `if <hit>.kind == "x"` (or `!=`, `in`, `not in`) can see; None for any other test."""
    if not (isinstance(test, ast.Compare) and len(test.ops) == 1 and ast.unparse(test.left) == f"{hit}.kind"):
        return None
    try:
        value = ast.literal_eval(test.comparators[0])
    except ValueError:
        return None
    named = {value} if isinstance(value, str) else set(value)
    op = test.ops[0]
    if isinstance(op, (ast.NotEq, ast.NotIn)):
        in_body = not in_body
    elif not isinstance(op, (ast.Eq, ast.In)):
        return None
    return kinds & named if in_body else kinds - named


def unhandled_item_attributes(source: str) -> list[str]:
    """`hit.item.<name>` reads, in a loop over a search result's hits, that some kind of item the
    call can return does not have, unless the read sits under a test of `hit.kind` or an
    `isinstance`. Passing `hit.item` whole to a function is not checked."""
    tree = ast.parse(source)
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    results: dict[str, tuple[str, ...]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            kinds = _hit_call_kinds(node.value)
            if kinds is not None:
                results[node.targets[0].id] = kinds
    classes = _item_classes()
    problems = []
    for loop in ast.walk(tree):
        if not (isinstance(loop, ast.For) and isinstance(loop.target, ast.Name)
                and isinstance(loop.iter, ast.Attribute) and loop.iter.attr == "hits"):
            continue
        base = loop.iter.value
        kinds = results.get(base.id) if isinstance(base, ast.Name) else _hit_call_kinds(base)
        if not kinds:
            continue
        hit = loop.target.id
        for node in ast.walk(loop):
            if not (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Attribute)
                    and node.value.attr == "item" and isinstance(node.value.value, ast.Name)
                    and node.value.value.id == hit):
                continue
            possible, guarded, child, up = set(kinds), False, node, parents.get(node)
            while up is not None and up is not loop:
                if isinstance(up, (ast.If, ast.IfExp)) and child is not up.test:
                    narrowed = _narrow(up.test, hit, set(kinds), in_body=child is up.body if isinstance(up, ast.IfExp) else child in up.body)
                    if narrowed is None and ("isinstance(" in ast.unparse(up.test) or f"{hit}.kind" in ast.unparse(up.test)):
                        guarded = True  # a test this check cannot read: trust it
                    elif narrowed is not None:
                        possible &= narrowed
                child, up = up, parents.get(up)
            missing = [kind for kind in kinds if kind in possible and not hasattr(classes[kind], node.attr)]
            if missing and not guarded:
                problems.append(f"line {node.lineno}: {hit}.item.{node.attr}, which a {', '.join(missing)} hit lacks")
    return problems


def test_examples_handle_every_kind_of_item_their_searches_return():
    """A script that prints hits reads only what every kind of item its search can return has,
    or tests the kind first: a stand-in model may write fewer kinds than a real one."""
    problems = []
    for script in sorted(EXAMPLES.rglob("*.py")):
        for problem in unhandled_item_attributes(script.read_text(encoding="utf-8")):
            problems.append(f"{script.relative_to(EXAMPLES)} {problem}")
    assert not problems, "\n".join(problems)


def test_the_item_kind_check_catches_an_unhandled_kind():
    bad = ("async def f(memory, scope):\n"
           "    found = await memory.search('q', scope, kinds=['fact', 'preference'])\n"
           "    for hit in found.hits:\n        print(hit.item.text)\n")
    good = bad.replace("print(hit.item.text)",
                       "print(hit.item.preference if hit.kind == 'preference' else hit.item.text)")
    wrong_branch = bad.replace("print(hit.item.text)",
                               "print(hit.item.text if hit.kind != 'fact' else hit.item.text)")
    assert unhandled_item_attributes(bad) == ["line 4: hit.item.text, which a preference hit lacks"]
    assert unhandled_item_attributes(good) == []
    assert unhandled_item_attributes(wrong_branch) == ["line 4: hit.item.text, which a preference hit lacks"]


def test_the_scripted_distiller_writes_every_kind_of_item():
    """The default stand-in LLM gives each kind the distill stage can write, where a real model would."""
    from docs_models import distilled_items

    window = "\n".join(f"[{n}] TARGET 2026-04-02 (Thursday) user: {text}" for n, text in enumerate([
        "Our budget is $6,200.", "I always take a window seat.", "From now on answer in French.",
        "Let's book Casa do Rio."], start=1))
    assert {item["kind"] for item in distilled_items(window)} == {"fact", "preference", "instruction", "decision"}


def test_provider_files_are_not_scripts():
    for group in GROUPS.values():
        assert not set(group.scripts()) & set(group.models), group.name
        for model in group.models:
            assert not imports_models(group.folder / model), f"{group.name}/{model} imports models"


# --- Shell runner --------------------------------------------------------------------------


@pytest.mark.parametrize(("manifest", "problem"), [
    ('run = ["missing.sh"]', "not a .sh file"),
    ('run = ["run.sh", "run.sh"]', "exactly once"),
    ('run = ["run.sh"]\nnot_run = {"run.sh" = "offline"}', "exactly once"),
    ('not_run = {"run.sh" = "  "}', "nonempty reason"),
    ('not_run = {"missing.sh" = "offline"}', "not a .sh file"),
    ('run = ["run.sh"]\nserver = "other.sh"', "server"),
    ('run = ["run.sh"]\ntck_only = ["other.sh"]', "tck_only"),
    ('run = ["run.sh", "hello.py"]', "Python file is listed more than once"),
    ('run = ["hello.py"]', "shell files in no group"),
])
def test_shell_files_have_exactly_one_owner(tmp_path, manifest, problem):
    folder = tmp_path / "toy"
    folder.mkdir()
    (folder / "run.sh").write_text("python hello.py\n")
    (folder / "hello.py").touch()
    (folder / GROUP_FILE).write_text(manifest)
    with pytest.raises(ValueError, match=problem):
        load_groups(tmp_path)


def test_shell_only_folder_needs_a_manifest(tmp_path):
    folder = tmp_path / "toy"
    folder.mkdir()
    (folder / "install.sh").touch()
    with pytest.raises(ValueError, match="install.sh"):
        load_groups(tmp_path)
    (folder / GROUP_FILE).write_text('[not_run]\n"install.sh" = "Needs the network"\n')
    assert load_groups(tmp_path)["toy"].not_run == ("install.sh",)


def test_shell_follows_the_reader_and_records_a_wrapper_once(tmp_path):
    folder = tmp_path / "toy"
    folder.mkdir()
    (folder / GROUP_FILE).write_text('run = ["folder.sh", "setup.py", "run.sh"]\n')
    (folder / "folder.sh").write_text(
        'mkdir ~/tutorial\ncd ~/tutorial\n'
        'echo "{repository-url} {repository-branch} {checkout-dir} ${HOME}" > attributes\n'
    )
    (folder / "setup.py").write_text('open("called", "x").close()\n')
    (folder / "run.sh").write_text("python hello.py\n")
    (folder / "hello.py").write_text(
        'from pathlib import Path\nPath("called").unlink()\nprint(input(), "2026-04-02")\n'
    )
    (folder / "hello.in").write_text("hello\n")
    (folder / "hello.out").write_text("hello 2025-01-01\n")
    group = load_group(folder / GROUP_FILE)
    outputs = run_group(group, None, tmp_path)
    attrs = yaml.safe_load((TESTS.parent / "docs/antora.yml").read_text())["asciidoc"]["attributes"]
    home = tmp_path / "home"
    assert (home / "tutorial" / "attributes").read_text().strip() == (
        f"{attrs['repository-url']} {attrs['repository-branch']} {TESTS.parent} {home}"
    )
    assert outputs == {"setup.py": "", "hello.py": "hello 2026-04-02\n"}
    compare(group, outputs)
    (folder / "hello.out").write_text("wrong\n")
    with pytest.raises(AssertionError, match="no longer prints"):
        compare(group, outputs)


@pytest.mark.parametrize("after", ["success", "failure", "timeout"])
def test_shell_stops_the_server_even_on_error(tmp_path, monkeypatch, after):
    folder = tmp_path / "server"
    shutil.copytree(GROUPS["run-reference-server"].folder, folder)
    (folder / GROUP_FILE).write_text('run = ["tokens.sh", "start.sh", "after.sh"]\nserver = "start.sh"\n')
    (folder / "after.sh").write_text({"success": "true", "failure": "false\ntrue", "timeout": "sleep 60"}[after])
    group = load_group(folder / GROUP_FILE)
    ready = _ready
    servers = []

    def observe(server, log, token):
        port = ready(server, log, token)
        servers.append(server)
        if after == "timeout":
            monkeypatch.setattr(__name__ + ".STEP_TIMEOUT", 0.1)
        return port

    monkeypatch.setattr(__name__ + "._ready", observe)
    if after == "success":
        assert run_group(group, None, tmp_path) == {}
    elif after == "failure":
        with pytest.raises(AssertionError, match="after.sh failed"):
            run_group(group, None, tmp_path)
    else:
        with pytest.raises(subprocess.TimeoutExpired):
            run_group(group, None, tmp_path)
    assert len(servers) == 1 and servers[0].poll() is not None


# --- Running them ---------------------------------------------------------------------------


@pytest.mark.parametrize(("group", "model"), cases("relate"))
def test_example_group_runs_and_prints_what_the_pages_show(group, model, tmp_path):
    compare(GROUPS[group], run_group(GROUPS[group], model, tmp_path))


def test_conformance_kit_shell_snippets(tmp_path):
    """Only the Relate TCK job runs the full suite and generates its compliance report."""
    group = GROUPS["conformance-kit"]
    assert group.tck_only
    if os.environ.get("NAM_TEST_TCK_DOCS") != "1":
        pytest.skip("runs in the Relate TCK job")
    run_group(group, None, tmp_path, tck=True)
    for report in ("results.json", "compliance_report.json", "report.html"):
        assert (tmp_path / report).stat().st_size


def run_if_importable(group: Group, model: str | None, cwd: Path) -> None:
    """Skip with `requires_reason` when a module the group requires is missing; else run and compare."""
    if group.missing():
        pytest.skip(requires_reason(group))
    compare(group, run_group(group, model, cwd))


# The fallback keeps the library suite's test from becoming an empty parameter set (a skip CI
# does not accept) should no group have `requires`. It cannot satisfy an adapter's job: that job
# requires a pass of each group naming its module (required_passes), and fails when there is none.
@pytest.mark.parametrize(("group", "model"), cases("relate", requires=True) or [pytest.param(None, None, id="none")])
def test_example_group_with_requires_runs_and_prints_what_the_pages_show(group, model, tmp_path):
    """The groups that import a package the library does not install (`requires`): skipped
    here in the library suite, run by each adapter's CI job (.github/scripts/run_suite.sh)."""
    if group is not None:
        run_if_importable(GROUPS[group], model, tmp_path)


def _toy_group(folder: Path, requires: list[str]) -> Group:
    folder.mkdir()
    (folder / "hello.py").write_text("import json\nprint(json.dumps({'hello': 'Lisbon'}))\n", encoding="utf-8")
    (folder / "hello.out").write_text('{"hello": "Lisbon"}\n', encoding="utf-8")
    (folder / GROUP_FILE).write_text(f'run = ["hello.py"]\nrequires = {json.dumps(requires)}\n', encoding="utf-8")
    return load_group(folder / GROUP_FILE)


def test_a_group_whose_requirement_is_missing_skips_with_the_one_reason(tmp_path):
    group = _toy_group(tmp_path / "toy", ["json", "no_such_module_for_the_docs_tests"])
    assert group.missing() == ["no_such_module_for_the_docs_tests"]
    with pytest.raises(pytest.skip.Exception) as skipped:
        run_if_importable(group, None, tmp_path)
    assert skipped.value.msg == "needs json, no_such_module_for_the_docs_tests, which this environment cannot import"


def test_a_group_whose_requirements_are_present_runs_and_is_compared(tmp_path):
    group = _toy_group(tmp_path / "toy", ["json"])
    assert group.missing() == []
    run_if_importable(group, None, tmp_path)  # runs hello.py and compares it with hello.out
    (group.folder / "hello.out").write_text('{"hello": "Porto"}\n', encoding="utf-8")
    with pytest.raises(AssertionError, match="no longer prints"):
        run_if_importable(group, None, tmp_path)


def test_required_passes_name_each_group_that_needs_the_module_and_nothing_else():
    assert REQUIRES_TEST == test_example_group_with_requires_runs_and_prints_what_the_pages_show.__name__
    for module in ("neo4j_agent_memory_langchain", "neo4j_agent_memory_pydantic_ai"):
        own = [group for group in GROUPS.values() if module in group.requires]
        patterns = required_passes(module)
        assert own and len(patterns) == len(own)
        for group, pattern in zip(own, patterns):
            for _, case_id in case_ids(group):
                assert re.fullmatch(pattern, f"tests.test_docs_examples::{REQUIRES_TEST}[{case_id}]")
            assert not re.fullmatch(pattern, f"tests.test_docs_examples::{REQUIRES_TEST}[none]")
    assert required_passes("no_such_module_for_the_docs_tests") == []


@pytest.mark.parametrize("requires", [[], ["neo4j_agent_memory.api"], "json"])
def test_requires_names_top_level_modules(tmp_path, requires):
    with pytest.raises(ValueError, match="requires"):
        _toy_group(tmp_path / "toy", requires)


@pytest.fixture
async def neo4j_example_database():
    """The variables a Neo4j-backed example reads, naming the wiped test database. Skips and
    fails as every Neo4j test does (conftest.open_neo4j); the name puts the tests using it
    in the Neo4j half for CI (.github/scripts/nam_ci_backends.py)."""
    return await open_wiped_neo4j()


# The fallback keeps the test from becoming an empty parameter set, a skip CI does not accept.
@pytest.mark.parametrize(("group", "model"), cases("neo4j") or [pytest.param(None, None, id="none")])
def test_neo4j_example_group_runs_and_prints_what_the_pages_show(group, model, neo4j_example_database, tmp_path):
    if group is not None:
        compare(GROUPS[group], run_group(GROUPS[group], model, tmp_path, neo4j_example_database))


# --- Recording ------------------------------------------------------------------------------


def record(names: list[str]) -> None:
    """Write each script's output to its `.out` file, where one exists or the script prints.
    A model-backed group is recorded with the stand-in for its first provider file."""
    unknown = set(names) - set(GROUPS)
    if unknown:
        sys.exit(f"no such group: {', '.join(sorted(unknown))}")
    sys.path.insert(0, str(TESTS))  # for conftest
    for group in GROUPS.values():
        if names and group.name not in names:
            continue
        neo4j = None
        if group.missing():
            print(f"not recorded: {group.name} {requires_reason(group)}; record it with an interpreter that can, "
                  "such as the adapter's: uv run --project integrations/<adapter> --locked python "
                  f"tests/test_docs_examples.py --record {group.name}")
            continue
        if group.backend == "neo4j":
            if "NAM_TEST_NEO4J_URI" not in os.environ:
                print(f"not recorded: {group.name} needs Neo4j; set NAM_TEST_NEO4J_URI and NAM_TEST_NEO4J_PASSWORD "
                      "to a database that may be wiped")
                continue
            neo4j = asyncio.run(open_wiped_neo4j())
        with tempfile.TemporaryDirectory() as tmp:
            outputs = run_group(group, group.models[0] if group.models else None, Path(tmp), neo4j)
        for script, output in outputs.items():
            recorded = (group.folder / script).with_suffix(".out")
            if output.strip() and output.strip() != SCRIPTED:
                recorded.write_text(output.rstrip() + "\n", encoding="utf-8")
                print("recorded", recorded.relative_to(EXAMPLES))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--required-passes"] and len(sys.argv) == 3:
        print("\n".join(required_passes(sys.argv[2])))
    elif sys.argv[1:2] == ["--record"]:
        record(sys.argv[2:])
    else:
        sys.exit("usage: test_docs_examples.py --record [GROUP ...] | --required-passes MODULE")
