"""Verify editorial changes in order, retaining only the tested files.

Use a disposable candidate checkout in a job without write permissions or
credentials. Install docs and rendering dependencies per docs/MAINTAINING.md
before calling verify_changes. Pin updates are already installed.
"""

import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import tomllib
import xml.etree.ElementTree as ET
from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path

from scripts.docs_listings import (
    ExampleIncludes,
    check_python_syntax,
    code_blocks,
    expand_example_includes,
)

from .consumers import update_pins
from .docs_plan import ROOT, EditPlan, MissingPrerequisite
from .rollback import create_parents, register_restore

RUNNER = Path(__file__).with_name("_released.py").resolve()
DOC_TESTS = [
    "tests/docs/test_code_snippets.py",
    "tests/docs/test_docs_checker.py",
    "tests/docs/test_links.py",
    "tests/docs/test_nav_labels.py",
    "tests/docs/test_build_pipeline.py",
    "tests/docs/test_core_python_tutorials.py",
    "tests/docs/test_python_integration_contracts.py",
    "tests/examples/test_manifest_pins.py",
    "tests/examples/test_hello_memory_example.py",
    "tests/examples/test_claude_code_team_memory_example.py",
    "tests/examples/test_support_desk_agent_example.py::TestBackendStructure::test_pyproject_pins_the_library_with_the_extras_it_needs",
]


@contextmanager
def released_package(root: Path, version: str, wheel: Path):
    """Build a clean environment outside the checkout, installing the actual wheel."""
    root = root.resolve()
    if not wheel.is_file() or wheel.suffix != ".whl":
        raise ValueError("supply a released wheel")
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name).resolve()
        if tmp.is_relative_to(root):
            raise ValueError("verification directory must be outside checkout")
        venv = tmp / "venv"
        python = venv / "bin/python"
        subprocess.run(["uv", "venv", "--python", sys.executable, str(venv)], cwd=tmp, check=True)
        project = root / "pyproject.toml"
        extras = tomllib.loads(project.read_text())["project"].get("optional-dependencies", {})
        requirements = [str(wheel.resolve())]
        if extras:
            requirements = [
                f"{wheel.resolve()}[{','.join(extras)}]",
                "agent-framework-openai>=1.13,<2",
            ]
        subprocess.run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                str(python),
                "--no-sources",
                "--no-editable",
                "--group",
                f"{project}:dev",
                *requirements,
            ],
            cwd=tmp,
            check=True,
        )
        env = dict(
            os.environ,
            VIRTUAL_ENV=str(venv),
            PATH=f"{venv}/bin:{os.environ['PATH']}",
            UV_PROJECT_ENVIRONMENT=str(venv),
            UV_NO_SYNC="1",
            UV_NO_SOURCES="1",
            UV_NO_EDITABLE="1",
        )
        for key in ("PYTHONPATH", "PYTHONHOME", "PYTEST_ADDOPTS"):
            env.pop(key, None)
        yield ReleasedPackage(root, version, python, tmp, env)


def _pytest_report_status(report: Path) -> str:
    """Require a passing test and explicit placeholder evidence on each skipped case."""
    try:
        cases = ET.parse(report).findall(".//testcase")
    except FileNotFoundError:
        return "skipped"
    except ET.ParseError:
        return "failed"
    if any(case.find("failure") is not None or case.find("error") is not None for case in cases):
        return "failed"
    skipped = [case for case in cases if case.find("skipped") is not None]
    placeholder = "properties/property[@name='nam_skip_reason'][@value='snippet_placeholder']"
    if len(skipped) == len(cases) or any(case.find(placeholder) is None for case in skipped):
        return "skipped"
    return "passed"


class ReleasedPackage:
    def __init__(self, root, version, python, tmp, env):
        self.root, self.version, self.python, self.tmp, self.env = root, version, python, tmp, env

    def check(self, action, *args):
        command = [str(self.python), "-I", str(RUNNER), str(self.root), self.version, action, *args]
        cwd = self.tmp
        report = self.tmp / "report.xml"
        if action == "pytest":
            report.unlink(missing_ok=True)
            command += ["-q", f"--junitxml={report}"]
        if action == "docs":
            cwd = self.root
            command = ["make", "docs-lint"]
        try:
            result = subprocess.run(
                command, cwd=cwd, env=self.env, capture_output=True, text=True, timeout=1800
            )
        except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
            return {"check": action, "status": "unavailable", "detail": str(exc)}
        output = result.stdout + result.stderr
        status = "passed"
        if result.returncode == 91:
            status = "checkout-shadowed"
        elif action == "pytest" and result.returncode == 5:  # No tests collected
            status = "skipped"
        elif result.returncode:
            status = "failed"
            if action == "run" and re.search(r"(?m)^Skipped:", result.stderr):
                status = "skipped"
            elif "ModuleNotFoundError:" in output or "ConnectionRefusedError:" in output:
                status = "unavailable"
        elif action == "run" and re.search(r"(?im)^\s*skip(?:ped|ping)?\b", output):
            # Some examples report skipped sections and still exit successfully.
            status = "skipped"
        elif action == "pytest":
            status = _pytest_report_status(report)
        if status != "passed":
            print(output, file=sys.stderr)
        return {
            "check": " ".join([action, *args]),
            "status": status,
            "detail": output[:500] if status == "passed" else output[-1500:],
        }

    def gates(self):
        stale = update_pins(self.root, self.version, check=True)
        if stale:
            return [{"check": "pins", "status": "failed", "detail": ", ".join(stale)}]
        return [
            {"check": "pins", "status": "passed", "detail": self.version},
            self.check("pytest", *(str(self.root / p) for p in DOC_TESTS), "-m", "not integration"),
            self.check("docs"),
        ]


def _status(checks):
    return next((c["status"] for c in checks if c["status"] != "passed"), "passed")


def _runtime(package, edit, programs):
    checks = []
    for path in edit.paths:
        if path.endswith(".py"):
            program = package.root / path
            report = package.tmp / "executed.json"
            report.unlink(missing_ok=True)
            check = package.check("run", str(program))
            if check["status"] == "passed":
                positions = json.loads(report.read_text()) if report.is_file() else []
                if positions:
                    programs[program] = set(map(tuple, positions))
                else:
                    check.update(status="unavailable", detail=f"No execution evidence for {path}")
            checks.append(check)
    for test in edit.change.get("tests", []):
        if not re.fullmatch(r"tests/(docs|examples)/test_\w+\.py(?:::\w+)*", test):
            raise ValueError(f"invalid test selector: {test}")
        checks.append(package.check("pytest", str(package.root / test)))
    return checks


@dataclass(frozen=True)
class _Listing:
    """Moving a listing or shifting its source lines does not change what it displays."""

    raw: str
    code: str
    error: str
    line: int = field(compare=False)
    includes: ExampleIncludes = field(compare=False)


def _blocks(page, snapshot):
    def read(path):
        if path not in snapshot:
            return path.read_text(encoding="utf-8")
        text = snapshot[path]
        if text is None:
            raise FileNotFoundError(path)
        return text.replace("\r\n", "\n").replace("\r", "\n")

    if page in snapshot and snapshot[page] is None:
        return
    content = read(page)
    if page not in snapshot and "include::example$" not in content:
        return
    for line, _, language, raw in code_blocks(content, page):
        if language != "python":
            continue
        includes = ExampleIncludes()
        try:
            code = expand_example_includes(raw, page, includes=includes, read_source=read)
            error = ""
        except (OSError, ValueError) as exc:
            code, error = "", str(exc)
        yield _Listing(raw, code, error, line, includes)


def _changed_blocks(root, edits):
    """Walk back only edits to the page or its sources, counting duplicate listings."""
    files = {root / f.path: f.content for edit in edits for f in edit.files}
    pages = {p for p in files if p.suffix in {".md", ".adoc"}}
    if any(p.suffix == ".py" for p in files):
        pages.update((root / ROOT / "pages").rglob("*.adoc"))

    for page in sorted(pages):
        final = list(_blocks(page, files))
        inputs = {page}.union(*(block.includes.sources for block in final))
        if not final or inputs.isdisjoint(files):
            continue
        snapshot = files.copy()
        history = []
        for edit in reversed(edits):
            before = {root / f.path: f.original for f in edit.files if root / f.path in inputs}
            if before:
                snapshot.update(before)
                history.append((edit.change["id"], Counter(_blocks(page, snapshot))))

        baseline = history[-1][1]
        seen = Counter()
        for block in final:
            seen[block] += 1
            if seen[block] > baseline[block]:
                owner = next(key for key, previous in history if previous[block] < seen[block])
                yield owner, str(page.relative_to(root)), block


def _executed(stmt, executed):
    return any(
        (stmt.lineno, stmt.col_offset) <= pos < (stmt.end_lineno, stmt.end_col_offset)
        for pos in executed
    )


def _matches(statements, program, executed):
    """Require a consecutive match in one suite and execution of each statement."""
    for node in ast.walk(program):
        for _, suite in ast.iter_fields(node):
            if not isinstance(suite, list) or not suite or not isinstance(suite[0], ast.stmt):
                continue
            body = [ast.dump(stmt) for stmt in suite]
            for i in range(len(body) - len(statements) + 1):
                if body[i : i + len(statements)] != statements:
                    continue
                if all(
                    _executed(stmt, executed)
                    for match in suite[i : i + len(statements)]
                    for stmt in ast.walk(match)
                    if isinstance(stmt, ast.stmt)
                ):
                    return True
    return False


def _listing_failures(root, edits, programs):
    """Only programs which ran successfully may support a changed listing."""
    for owner, path, block in _changed_blocks(root, edits):
        try:
            if block.error:
                raise ValueError(block.error)
            includes = block.includes
            if missing := includes.sources - programs.keys():
                raise ValueError(f"example was not verified: {min(missing)}")
            for region in includes.regions:
                if region.lines is None:
                    continue
                # Identical statements elsewhere in this program are not evidence.
                selected = [
                    stmt
                    for stmt in ast.walk(ast.parse(region.source.read_text()))
                    if isinstance(stmt, ast.stmt) and stmt.lineno in region.lines
                ]
                if not selected or not all(
                    _executed(stmt, programs[region.source]) for stmt in selected
                ):
                    raise ValueError(
                        f"No execution evidence for {region.directive} in {region.source}"
                    )
            check_python_syntax(block.code, f"{path}:{block.line}")
            # A single whole program may have optional paths. Tagged excerpts
            # have already been checked at their actual positions in the source.
            if includes.regions and not includes.authored:
                if len(includes.regions) == 1 or all(r.lines is not None for r in includes.regions):
                    continue
            statements = [ast.dump(stmt) for stmt in ast.parse(block.code).body]
            if not statements or not any(
                _matches(statements, ast.parse(program.read_text()), programs[program])
                for program in includes.sources or programs
            ):
                raise ValueError("supply a runnable program for the changed Python block")
        except (OSError, SyntaxError, ValueError) as exc:
            yield (
                owner,
                {"check": path, "status": "unavailable", "detail": f"{path}:{block.line}: {exc}"},
            )


def _stage(package, change, row, plan, batch, programs):
    checks = row["checks"]
    try:
        edit = plan.resolve(change, env=package.env)
    except MissingPrerequisite as exc:
        checks.append({"check": "prerequisites", "status": "unavailable", "detail": str(exc)})
        return
    except (KeyError, TypeError, ValueError, AttributeError, OSError) as exc:
        checks.append({"check": "render", "status": "invalid", "detail": str(exc)})
        return
    row["paths"] = edit.paths
    if not edit.files:
        checks.append({"check": "diff", "status": "skipped", "detail": "no changes"})
    if _status(checks) != "passed":
        return

    with ExitStack() as rollback:
        for file in edit.files:
            path = package.root / file.path
            if file.original is None:
                create_parents(rollback, path)
            original = file.original.encode() if file.original is not None else None
            register_restore(rollback, path, original)
            path.write_bytes(file.content.encode())

        runs = {}
        checks.extend(_runtime(package, edit, runs))
        if _status(checks) != "passed":
            return
        checks.extend(
            check for _, check in _listing_failures(package.root, [edit], programs | runs)
        )
        if _status(checks) != "passed":
            return
        checks.extend(package.gates())
        if _status(checks) != "passed":
            return
        programs.update(runs)

        # Accept this edit provisionally. The batch can still unwind it in reverse order.
        batch.callback(rollback.pop_all().close)
        plan.accept(edit)


class _Batch(Enum):
    ACCEPT = auto()
    REJECT = auto()


def _final_pass(package, plan, results) -> _Batch | set[str]:
    """Return a batch decision or the nonempty set of edits to omit."""
    programs = {}
    for key, edit in plan.edits.items():
        results[key]["checks"].extend(_runtime(package, edit, programs))
    rejected = {key for key in plan.edits if _status(results[key]["checks"]) != "passed"}
    if rejected:
        return rejected

    for key, check in _listing_failures(package.root, plan.edits.values(), programs):
        results[key]["checks"].append(check)
        rejected.add(key)
    if rejected:
        return rejected

    gates = package.gates()
    for row in results.values():
        if _status(row["checks"]) == "passed":
            row["checks"].extend(gates)
    return _Batch.ACCEPT if _status(gates) == "passed" else _Batch.REJECT


def verify_changes(package: ReleasedPackage, changes: list[dict], context: dict) -> list[dict]:
    """Apply ordered atomic edits to a pinned candidate. A failed final gate excludes the diff."""
    pins = context["pins"]
    if not pins and not changes:
        return []
    probe = package.check("probe")
    results = {}
    if pins:
        results["pins"] = {
            "id": "pins",
            "group": "pins",
            "paths": list(pins),
            "checks": [probe],
        }
    survivors = changes
    while pins or survivors:
        # Keep the original inherited boundary even when an earlier edit drops out.
        plan = EditPlan(package.root, context, changes)
        programs = {}
        with ExitStack() as batch:
            for change in survivors:
                # Replace only retried rows, preserving proposal order and omission reasons.
                key = change["id"]
                row = {"id": key, "group": change["group"], "paths": [], "checks": [probe]}
                results[key] = row
                _stage(package, change, row, plan, batch, programs)
            if probe["status"] != "passed" or not (pins or plan.edits):
                break
            outcome = _final_pass(package, plan, results)
            if outcome is _Batch.ACCEPT:
                batch.pop_all()
                break
            if outcome is _Batch.REJECT:
                break

        # Back at the pinned baseline. Re-render only survivors in proposal order.
        survivors = [edit.change for key, edit in plan.edits.items() if key not in outcome]

    return [dict(row, status=_status(row["checks"])) for row in results.values()]
