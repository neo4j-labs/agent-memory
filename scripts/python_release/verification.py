"""Verify editorial changes in order, retaining only the tested files.

Use a disposable candidate checkout in a job without write permissions or
credentials. Install docs and rendering dependencies per docs/MAINTAINING.md
before calling verify_changes. The caller supplies paths returned by update_pins.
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
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path

from tests.docs.utils.extract_code import code_blocks, expand_example_includes

from .consumers import allowed_content, update_pins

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
        elif result.returncode:
            status = "failed"
            if action == "run" and re.search(r"(?m)^Skipped:", result.stderr):
                status = "skipped"
            elif "ModuleNotFoundError:" in output or "ConnectionRefusedError:" in output:
                status = "unavailable"
        elif action == "run" and re.search(r"(?im)^\s*skip(?:ped|ping)?\b", output):
            # Some examples report skipped sections and still exit successfully.
            status = "skipped"
        if action == "pytest" and result.returncode in (0, 5):
            cases = ET.parse(report).findall(".//testcase") if report.exists() else []
            skipped = [case for case in cases if case.find("skipped") is not None]
            if len(skipped) == len(cases) or any(
                "TestSnippetSyntax" not in case.get("classname", "")
                or case.find("skipped").get("message")
                != "Placeholder snippet with ellipsis - not runnable Python"
                for case in skipped
            ):
                status = "skipped"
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


def _runtime(package, change, original, programs):
    checks = []
    for path in original:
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
    for test in change.get("tests", []):
        if not re.fullmatch(r"tests/(docs|examples)/test_\w+\.py(?:::\w+)*", test):
            raise ValueError(f"invalid test selector: {test}")
        checks.append(package.check("pytest", str(package.root / test)))
    return checks


def _blocks(text, path):
    return Counter(
        code for _, _, language, code in code_blocks(text or "", Path(path)) if language == "python"
    )


def _changed_blocks(root, edits):
    """Compare each final page to its pinned baseline, retaining the introducing edit."""
    pages = defaultdict(list)
    for key, (_, original) in edits.items():
        for path, before in original.items():
            if path.endswith((".md", ".adoc")):
                pages[path].append((key, _blocks(before, path)))
    for path, history in pages.items():
        final = _blocks((root / path).read_text(), path)
        baseline = history[0][1]
        for block, count in (final - baseline).items():
            # Walk back to the edit that introduced each extra occurrence.
            for index in range(baseline[block], baseline[block] + count):
                owner = next(key for key, before in reversed(history) if before[block] <= index)
                yield owner, path, block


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
                    any(
                        (stmt.lineno, stmt.col_offset)
                        <= pos
                        < (stmt.end_lineno, stmt.end_col_offset)
                        for pos in executed
                    )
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
            sources = set()
            code = expand_example_includes(block, root / path, sources=sources)
            if missing := sources - programs.keys():
                raise ValueError(f"example was not verified: {min(missing)}")
            # A full Antora program is verified as a whole, including its optional paths.
            if len(sources) == 1 and code.rstrip() == next(iter(sources)).read_text().rstrip():
                continue
            statements = [ast.dump(stmt) for stmt in ast.parse(code).body]
            if not statements or not any(
                _matches(statements, ast.parse(program.read_text()), programs[program])
                for program in sources or programs
            ):
                raise ValueError("supply a runnable program for the changed Python block")
        except (OSError, SyntaxError, ValueError) as exc:
            yield owner, {"check": path, "status": "unavailable", "detail": str(exc)}


def _apply(root, files):
    for path, text in files.items():
        file = root / path
        if text is None:
            file.unlink(missing_ok=True)
        else:
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(text)


def _stage(package, change, row, accepted, render, *, programs=None):
    """Resolve one edit against its retained predecessors, including on replay."""
    root = package.root
    checks = row["checks"]
    missing = [d for d in change.get("depends_on", []) if d not in accepted]
    missing += [name for name in change.get("requires", []) if not package.env.get(name)]
    if missing:
        checks.append(
            {"check": "prerequisites", "status": "unavailable", "detail": ", ".join(missing)}
        )
        return
    try:
        files = render(change)
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        checks.append({"check": "render", "status": "invalid", "detail": str(exc)})
        return
    original = {}
    for path, text in files.items():
        file = root / path
        if not allowed_content(path) or file.resolve() != file or not isinstance(text, str):
            raise ValueError(f"invalid content: {path}")
        before = file.read_text() if file.exists() else None
        if text != before:
            original[path] = before
    row["paths"] = list(original)
    if not original:
        checks.append({"check": "diff", "status": "skipped", "detail": "no changes"})
    elif change["group"] == "new" and not any(
        path.endswith(".py") and old is None for path, old in original.items()
    ):
        checks.append({"check": "program", "status": "unavailable", "detail": "no new program"})
    elif _status(checks) == "passed":
        key = change["id"]
        try:
            _apply(root, {name: files[name] for name in original})
            if programs is not None:
                runs = {}
                checks.extend(_runtime(package, change, original, runs))
                if _status(checks) == "passed":
                    # Reject unsupported edits before they can displace later source excerpts.
                    staged = {key: (change, original)}
                    checks.extend(
                        check for _, check in _listing_failures(root, staged, programs | runs)
                    )
                if _status(checks) == "passed":
                    checks.extend(package.gates())
                if _status(checks) == "passed":
                    programs.update(runs)
            if _status(checks) == "passed":
                accepted[key] = (change, original)
        finally:
            if key not in accepted:
                _apply(root, original)


def verify_changes(package: ReleasedPackage, changes: list[dict], *, render, pins=()) -> list[dict]:
    """Apply ordered atomic edits to a candidate. A failed final gate excludes the diff.

    Each change contains id, group (existing/new), files (source excerpts),
    and optional depends_on (prior ids), requires (environment names), tests
    (relevant pytest node ids, including integration tests).
    render(change) resolves files against the current candidate as the writer does.
    Pin edits are already staged by update_pins. Commit only passed results.
    """
    if not pins and not changes:
        return []
    probe = package.check("probe")
    results = {}
    accepted = {}
    programs = {}
    if pins:
        results["pins"] = {
            "id": "pins",
            "group": "pins",
            "paths": list(pins),
            "checks": [probe],
            "status": probe["status"],
        }
    for change in changes:
        key = change["id"]
        if key == "pins" or key in results or change["group"] not in {"existing", "new"}:
            raise ValueError(f"invalid or duplicate change: {key}")
        row = {"id": key, "group": change["group"], "paths": [], "checks": [probe]}
        results[key] = row
        _stage(package, change, row, accepted, render, programs=programs)
        row["status"] = _status(row["checks"])

    while (pins or accepted) and probe["status"] == "passed":
        failed = False
        programs = {}
        for key, (change, original) in accepted.items():
            row = results[key]
            checks = _runtime(package, change, original, programs)
            row["checks"].extend(checks)
            row["status"] = _status(checks)
            failed |= row["status"] != "passed"
        if not failed:
            for key, check in _listing_failures(package.root, accepted, programs):
                results[key]["checks"].append(check)
                results[key]["status"] = check["status"]
                failed = True
        if not failed:
            gates = package.gates()
            for row in results.values():
                if row["status"] == "passed":
                    row["checks"].extend(gates)
                    row["status"] = _status(gates)
            if _status(gates) == "passed":
                break

        # Undo in reverse order to recover the pinned baseline, even for shared paths.
        for _, original in reversed(accepted.values()):
            _apply(package.root, original)
        if not failed:
            break  # Shared gate failure rejects the entire remaining diff.

        previous, accepted = accepted, {}
        for key, (change, _) in previous.items():
            row = results[key]
            if row["status"] == "passed":
                _stage(package, change, row, accepted, render)
                row["status"] = _status(row["checks"])
    return list(results.values())
