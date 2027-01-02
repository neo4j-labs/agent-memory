"""The harness of the documentation's runnable examples (docs/modules/ROOT/examples/), which
tests/test_docs_examples.py tests and records.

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
from collections.abc import Iterable
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, get_args

import yaml

TESTS = Path(__file__).resolve().parents[1]
EXAMPLES = TESTS.parent / "docs" / "modules" / "ROOT" / "examples"
GROUP_FILE = "group.toml"
STEP_TIMEOUT = 300
Backend = Literal["relate", "neo4j"]
NEO4J_VARIABLES = ("NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD", "NEO4J_DATABASE")
SCRIPTED = "[Recorded with scripted stand-ins for the models, not OpenAI or Ollama: real models print different results.]"

_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_UUID = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b")


@dataclass(frozen=True)
class Step:
    """One entry of `run`. `script` is the Python file it runs: itself, or the one a
    one-command shell wrapper names."""

    name: str
    kind: Literal["shell", "python"]
    script: str | None
    server: bool = False
    tck_only: bool = False


@dataclass(frozen=True)
class Group:
    name: str
    folder: Path
    run: tuple[Step, ...]
    backend: Backend = "relate"
    models: tuple[str, ...] = ()
    stand_in: str = "default"
    helpers: tuple[str, ...] = ()
    uses: tuple[str, ...] = ()
    requires: tuple[str, ...] = ()
    not_run: tuple[str, ...] = ()

    def missing(self) -> list[str]:
        """The modules of `requires` this interpreter cannot import."""
        return [name for name in self.requires if importlib.util.find_spec(name) is None]

    def used(self) -> set[str]:
        return {Path(path).name for path in self.uses}

    def reader_steps(self) -> tuple[Step, ...]:
        return tuple(step for step in self.run if not step.tck_only)

    def tck_steps(self) -> tuple[Step, ...]:
        return tuple(step for step in self.run if step.tck_only)

    def scripts(self) -> tuple[str, ...]:
        """The Python scripts in reader order, including those owned by shell wrappers."""
        return tuple(step.script for step in self.run if step.script)

    def staged(self) -> tuple[str, ...]:
        """The scripts and helpers of this group's own folder, without those it `uses`."""
        return tuple(name for name in (*self.scripts(), *self.helpers) if name not in self.used())

    def files(self) -> set[str]:
        return {f"{self.name}/{name}" for name in (*self.staged(), *self.models)}

    def validate(self) -> None:
        """The checks of one field against another, and against the files on disk."""
        path = self.folder / GROUP_FILE
        if not self.run and not self.not_run:
            raise ValueError(f"{path}: `run` lists no script")
        if self.requires and self.backend != "relate":
            raise ValueError(f"{path}: `requires` is for Relate-backed groups")
        shell = [step.name for step in self.run if step.kind == "shell"]
        for name in (*shell, *self.not_run):
            if "/" in name or not name.endswith(".sh") or not (self.folder / name).is_file():
                raise ValueError(f"{path}: {name!r} is not a .sh file in {self.name}/")
        if len(set(shell) | set(self.not_run)) != len(shell) + len(self.not_run):
            raise ValueError(f"{path}: each shell file must occur exactly once in run or not_run")
        for used in self.uses:
            source = EXAMPLES / used
            if source.suffix != ".py" or source.parent == self.folder or source.parent.parent != EXAMPLES or not source.is_file():
                raise ValueError(f"{path}: uses {used!r}, which is not a file of another group under examples/")
            if (self.folder / source.name).exists():
                raise ValueError(f"{path}: uses {used!r} and has a file of that name in its own folder")
        owned = [*self.scripts(), *self.models, *self.helpers]
        if len(owned) != len(set(owned)):
            raise ValueError(f"{path}: a Python file is listed more than once, directly or through a wrapper")
        for name in owned:
            if name in self.used():
                continue
            if "/" in name or not name.endswith(".py") or not (self.folder / name).is_file():
                raise ValueError(f"{path}: {name!r} is not a .py file in {self.folder.name}/")
        if not (TESTS / "docs_models" / f"{self.stand_in}.py").is_file():
            raise ValueError(f"{path}: there is no stand-in module tests/docs_models/{self.stand_in}.py")


def _step(folder: Path, name: str, server: str | None, tck_only: list[str]) -> Step:
    if not name.endswith(".sh"):
        return Step(name, "python", name)
    # A missing file is left for Group.validate to name.
    source = (folder / name).read_text(encoding="utf-8").strip() if (folder / name).is_file() else ""
    wrapped = re.fullmatch(r"python\s+([\w.-]+\.py)", source)
    return Step(name, "shell", wrapped[1] if wrapped else None, server=name == server, tck_only=name in tck_only)


def load_group(path: Path) -> Group:
    with path.open("rb") as handle:
        data = tomllib.load(handle)
    unknown = set(data) - {"run", "backend", "models", "stand_in", "helpers", "uses", "requires", "server", "tck_only", "not_run"}
    if unknown:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)}")
    excluded = data.get("not_run", {})
    if not isinstance(excluded, dict) or any(not isinstance(r, str) or not r.strip() for r in excluded.values()):
        raise ValueError(f"{path}: `not_run` needs a nonempty reason for each shell file")
    backend = data.get("backend", "relate")
    if backend not in get_args(Backend):
        raise ValueError(f"{path}: backend must be one of {get_args(Backend)}, got {backend!r}")
    if "stand_in" in data and not data.get("models"):
        raise ValueError(f"{path}: `stand_in` without `models`")
    requires = data.get("requires", [])
    if "requires" in data and (not isinstance(requires, list) or not requires
                               or not all(isinstance(n, str) and n.isidentifier() for n in requires)):
        raise ValueError(f"{path}: `requires` must list top-level module names, got {requires!r}")
    server, tck_only = data.get("server"), data.get("tck_only", [])
    steps = tuple(_step(path.parent, name, server, tck_only) for name in data.get("run", ()))
    shell = {step.name for step in steps if step.kind == "shell"}
    if server is not None and server not in shell:
        raise ValueError(f"{path}: `server` must name a shell step in `run`, got {server!r}")
    if not set(tck_only) <= shell:
        raise ValueError(f"{path}: `tck_only` must name shell steps in `run`, got {list(tck_only)}")
    group = Group(
        name=path.parent.name,
        folder=path.parent,
        run=steps,
        backend=backend,
        models=tuple(data.get("models", ())),
        stand_in=data.get("stand_in", "default"),
        helpers=tuple(data.get("helpers", ())),
        uses=tuple(data.get("uses", ())),
        requires=tuple(requires),
        not_run=tuple(excluded),
    )
    group.validate()
    return group


def load_groups(root: Path = EXAMPLES) -> dict[str, Group]:
    groups = {path.parent.name: load_group(path) for path in sorted(root.glob(f"*/{GROUP_FILE}"))}
    listed = {group.folder / name for group in groups.values()
              for name in (*(step.name for step in group.run if step.kind == "shell"), *group.not_run)}
    missing = sorted(set(root.rglob("*.sh")) - listed)
    if missing:
        raise ValueError(f"shell files in no group.toml: {missing}")
    return groups


GROUPS = load_groups()


def requires_reason(group: Group) -> str:
    """Why a group whose `requires` this interpreter cannot import is skipped: one wording,
    whichever of its modules is missing, which CI accepts by its exact text."""
    return f"needs {', '.join(group.requires)}, which this environment cannot import"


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
        '"""Scripted stand-ins written by tests/support/docs_examples.py in place of a reader\'s models.py."""',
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


def ready_port(server: subprocess.Popen, log: Path) -> int:
    # Let the server bind port zero. Reading the assigned port avoids a find-free-then-bind race.
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and server.poll() is None:
        match = re.search(r"Uvicorn running on http://127\.0\.0\.1:(\d+)", log.read_text(encoding="utf-8"))
        if match:
            return int(match[1])
        time.sleep(0.05)
    raise AssertionError(f"server did not start:\n{log.read_text(encoding='utf-8')}")


@contextmanager
def reference_server(source: str, cwd: Path, env: dict[str, str]):
    """Start the documented loopback command and own it until the last step finishes."""
    unbound, ports = re.subn(r"--port \d+", "--port 0", source)
    assert "--host 127.0.0.1" in source and ports == 1
    command = ["sh", "-e", "-c", "exec " + unbound]
    log = cwd / "server.log"
    with log.open("w") as out, subprocess.Popen(
        command, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
        start_new_session=True,
    ) as server:
        try:
            yield ready_port(server, log)
            assert server.poll() is None, log.read_text(encoding="utf-8")
        finally:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()


def run(group: Group, step: Step, cwd: Path, env: dict[str, str]) -> tuple[str, Path]:
    """Return stdout and the directory a reader's shell is in after this step."""
    path = group.folder / step.name
    typed = path.with_suffix(".in")
    if step.script and not typed.exists():
        typed = (group.folder / step.script).with_suffix(".in")
    if step.kind == "shell":
        # Keep pwd separate from the script's recorded stdout.
        pwd = cwd / ".shell-pwd"
        env = {**env, "DOCS_PWD": str(pwd)}
        command = ["sh", "-e", "-c", """trap 'pwd -P > "$DOCS_PWD"' EXIT\n""" + shell_source(path)]
    else:
        command = [sys.executable, step.name]
    with subprocess.Popen(command, cwd=cwd, env=env, text=True, start_new_session=True,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
        try:
            stdout, stderr = process.communicate(typed.read_text(encoding="utf-8") if typed.exists() else "",
                                                 timeout=STEP_TIMEOUT)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            raise
    assert process.returncode == 0, f"{group.name}/{step.name} failed:\n{stdout}\n{stderr}"
    if group.models and step.script and imports_models(cwd / step.script):
        stdout = SCRIPTED + "\n" + stdout
    if step.kind == "shell":
        cwd = Path(pwd.read_text(encoding="utf-8").rstrip("\n"))
        pwd.unlink()
    return stdout, cwd


def run_group(group: Group, model: str | None, cwd: Path, steps: Iterable[Step],
              env: dict[str, str] | None = None) -> dict[str, str]:
    """Run steps in reader order, staging Python files in the directory the reader uses.
    `env` is added to the environment of every step."""
    root = cwd.resolve()
    home = cwd / "home"
    home.mkdir(exist_ok=True)
    env = _env({"HOME": str(home), "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
                **(env or {})})
    provider = check_provider(group, model) if group.models else None
    scripts = [group.folder / name for name in group.staged()]
    scripts.extend(EXAMPLES / used for used in group.uses)
    outputs = {}
    staged = set()
    with ExitStack() as stack:
        for step in steps:
            if cwd not in staged:
                assert cwd.resolve().is_relative_to(root), f"{group.name}: left the temporary directory"
                for path in scripts:
                    shutil.copyfile(path, cwd / path.name)
                if provider is not None:
                    write_stand_in(group, provider, cwd)
                staged.add(cwd)
            env["PYTHONPATH"] = str(cwd)
            if step.server:
                port = stack.enter_context(reference_server(shell_source(group.folder / step.name), cwd, env))
                env["DOCS_SERVER_PORT"] = str(port)
                continue
            output, cwd = run(group, step, cwd, env)
            if step.script and step.script not in group.used():
                outputs[step.script] = output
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


def record(names: list[str]) -> None:
    """Write each script's output to its `.out` file, where one exists or the script prints.
    A model-backed group is recorded with the stand-in for its first provider file."""
    unknown = set(names) - set(GROUPS)
    if unknown:
        sys.exit(f"no such group: {', '.join(sorted(unknown))}")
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
            outputs = run_group(group, group.models[0] if group.models else None, Path(tmp),
                                group.reader_steps(), neo4j)
        for script, output in outputs.items():
            recorded = (group.folder / script).with_suffix(".out")
            if output.strip() and output.strip() != SCRIPTED:
                recorded.write_text(output.rstrip() + "\n", encoding="utf-8")
                print("recorded", recorded.relative_to(EXAMPLES))
