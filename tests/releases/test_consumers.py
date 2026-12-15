"""Exercise only disposable checkouts, an offline wheel and local fixtures."""

import importlib
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pytest

from scripts.python_release import docs_followup, verification
from scripts.python_release.consumers import (
    CONSUMER_VERSION_FILE,
    DOCKER,
    GOOGLE,
    allowed_content,
    update_pins,
)
from scripts.python_release.verification import released_package, verify_changes

ROOT = Path(__file__).parents[2]
AWS = GOOGLE.parent / "aws-financial-services-advisor"


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


@pytest.mark.parametrize(
    "prefix", ["Previously", "> Historical", "- Verified against", "In Python v0.7"]
)
def test_historical_install_commands(tmp_path, prefix):
    command = 'pip install --upgrade "neo4j-agent-memory[nams]==0.7.0"'
    history = f"{prefix} `{command}`\n"
    readme = tmp_path / "README.md"
    readme.write_text(history + command)
    guide = tmp_path / "docs/modules/ROOT/pages/setup.adoc"
    instructions = [
        "Install Python 0.7.0",
        "Use the published Python 0.7.0 package",
        "assert version('neo4j-agent-memory') == '0.7.0'",
        "SDK 0.7.0 import verified",
        'pip install --upgrade \\\n  "neo4j-agent-memory[nams]==0.7.0"',
    ]
    historical = "".join(f"{prefix} {line}\n" for line in instructions)
    historical = historical.replace("\n", "\r\n")
    current = "\n".join(instructions)
    write(guide, historical + current)

    update_pins(tmp_path, "0.9.1")
    assert readme.read_text() == history + command.replace("0.7.0", "0.9.1")
    assert guide.read_bytes() == (historical + current.replace("0.7.0", "0.9.1")).encode()
    assert not update_pins(tmp_path, "0.9.1")


@pytest.mark.parametrize(("version", "cap"), [("0.9.0", "0.10"), ("0.8.1", "0.9")])
def test_release_pins(tmp_path, monkeypatch, version, cap):
    monkeypatch.setenv("UV_OFFLINE", "1")
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)
    root = tmp_path / "checkout"
    header = '[project]\nname="neo4j-agent-memory"\nrequires-python=">=3.11"\n'
    write(root / "pyproject.toml", header + 'version="0.8.0"\n')
    write(root / "README.md", "pip install neo4j-agent-memory==0.8.0\n")
    example = root / "examples/demo/main.py"
    write(example, '# "neo4j-agent-memory[nams]>=0.8.0,<0.9"\n')
    guide = root / "docs/modules/ROOT/pages/tutorials/demo.adoc"
    history = (
        "Since Python 0.8.0. @neo4j-labs/agent-memory@0.8.0\nPreviously neo4j-agent-memory==0.7.0\n"
    )
    write(
        guide,
        history + "assert version('neo4j-agent-memory') == '0.8.0'\nSDK 0.8.0 import verified\n",
    )
    for path in (
        "README-pypi.md",
        "docs/build/site/index.html",
        "docs/modules/ROOT/attachments/api/typescript/index.html",
        "examples/demo/package.json",
    ):
        write(root / path, "neo4j-agent-memory==0.8.0")
    claude = "tests/examples/test_claude_code_team_memory_example.py"
    samples = "tests/examples/test_manifest_pins.py"
    test_sources = {
        path: (ROOT / path).read_bytes()
        for path in (
            "tests/docs/test_core_python_tutorials.py",
            "tests/examples/_manifests.py",
            claude,
            "tests/examples/test_support_desk_agent_example.py",
            samples,
        )
    }
    reformatted = test_sources[claude].replace(
        b"assert requirement.specifiers",
        b"assert (\n            requirement.specifiers\n        )",
    )
    assert reformatted != test_sources[claude]
    test_sources[claude] = reformatted
    for path, content in test_sources.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_bytes(content)

    # The nested sweep imports these files from its own checkout.
    for path in (
        CONSUMER_VERSION_FILE,
        "scripts/python_release/consumers.py",
        "scripts/python_release/evidence.py",
        "scripts/python_release/rollback.py",
    ):
        write(root / path, (ROOT / path).read_text())
    # Start from the fixture release even when the checkout already pins the target.
    update_pins(root, "0.8.0")
    for advisor in (AWS, GOOGLE):
        backend = root / advisor / "backend"
        write(
            backend / "pyproject.toml",
            """[project]
name="example"
version="0.8.0"
requires-python=">=3.11"
dependencies=["neo4j-agent-memory>=0.8.0,<0.9"]
[tool.uv.sources]
neo4j-agent-memory={path="../../../..",editable=true}
""",
        )
        subprocess.run(["uv", "lock"], cwd=backend, check=True)
    write(root / "pyproject.toml", header + f'version="{version}"\n')
    write(root / DOCKER, "other==0.8.0\nneo4j-agent-memory==0.8.0\n")
    write(
        root / GOOGLE / "Makefile",
        f"docker-requirements:\n\tprintf 'other==0.8.0\\nneo4j-agent-memory=={version}\\n# from export\\n' > backend/requirements-docker.txt\n",
    )

    before = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    stale = update_pins(root, version, check=True)
    assert {path: path.read_bytes() for path in root.rglob("*") if path.is_file()} == before
    assert set(stale) == {
        str(CONSUMER_VERSION_FILE),
        "README.md",
        "examples/demo/main.py",
        "docs/modules/ROOT/pages/tutorials/demo.adoc",
        str(DOCKER),
        *(
            str(advisor / "backend" / name)
            for advisor in (AWS, GOOGLE)
            for name in ("pyproject.toml", "uv.lock")
        ),
    }
    assert update_pins(root, version) == stale
    assert {path: (root / path).read_bytes() for path in test_sources} == test_sources
    assert (root / CONSUMER_VERSION_FILE).read_text() == f"{version}\n"
    assert (root / "pyproject.toml").read_text() == header + f'version="{version}"\n'
    assert (root / "README.md").read_text() == f"pip install neo4j-agent-memory=={version}\n"
    assert (
        guide.read_text()
        == history
        + f"assert version('neo4j-agent-memory') == '{version}'\nSDK {version} import verified\n"
    )
    assert f">={version},<{cap}" in example.read_text()
    for advisor in (AWS, GOOGLE):
        lock = (root / advisor / "backend/uv.lock").read_text()
        assert f'name = "neo4j-agent-memory"\nversion = "{version}"' in lock
        assert 'name = "example"\nversion = "0.8.0"' in lock
    assert (
        root / DOCKER
    ).read_text() == f"other==0.8.0\nneo4j-agent-memory=={version}\n# from export\n"
    assert not update_pins(root, version, check=True)
    assert not update_pins(root, version)
    for path in ("tests/__init__.py", "tests/examples/__init__.py"):
        write(root / path, "")
    manifest = root / "examples/nams-quickstart/requirements.txt"
    write(manifest, f"neo4j-agent-memory>={version},<{cap}")
    sweep = [sys.executable, "-m", "pytest", "-q", samples]
    nested_env = os.environ.copy()
    nested_env.pop("PYTHONPATH", None)
    subprocess.run(sweep, cwd=root, env=nested_env, check=True)
    write(manifest, f"neo4j-agent-memory>=0.8.0,<{cap}")
    rejected = subprocess.run(sweep, cwd=root, env=nested_env, capture_output=True, text=True)
    assert rejected.returncode == 1, rejected.stdout + rejected.stderr
    assert "examples/nams-quickstart/requirements.txt" in rejected.stdout
    assert f"below the current floor {version}" in rejected.stdout
    assert f"Bump the manifest to >={version},<{cap}" in rejected.stdout
    assert update_pins(root, version) == ["examples/nams-quickstart/requirements.txt"]
    write(example, "neo4j-agent-memory>=0.8.0,<0.9")
    assert update_pins(root, version, check=True) == ["examples/demo/main.py"]
    lock = AWS / "backend/uv.lock"
    (root / lock).unlink()
    assert str(lock) in update_pins(root, version, check=True)
    assert str(lock) in update_pins(root, version)
    assert not update_pins(root, version, check=True)


def test_google_export_follows_unchanged_lock(tmp_path, monkeypatch):
    manifest = DOCKER.with_name("pyproject.toml")
    lock = DOCKER.with_name("uv.lock")
    stale = 'dependencies = ["neo4j-agent-memory>=0.8.0,<0.9"]\n'
    current = 'dependencies = ["neo4j-agent-memory>=0.9.0,<0.10"]\n'
    locked = '[[package]]\nname = "neo4j-agent-memory"\nversion = "0.9.0"\n'
    export = b"neo4j-agent-memory==0.9.0\r\n"
    write(tmp_path / manifest, stale)
    write(tmp_path / lock, locked)
    (tmp_path / DOCKER).write_bytes(export)
    calls = []

    def regenerate(command, *, cwd, check):
        assert check
        assert (tmp_path / manifest).read_text() == current
        calls.append((command, cwd))
        if command == ["uv", "lock"]:
            (tmp_path / lock).write_text(locked)
        else:
            (tmp_path / DOCKER).write_bytes(export.replace(b"\r\n", b"\n"))

    monkeypatch.setattr(subprocess, "run", regenerate)
    assert update_pins(tmp_path, "0.9.0", check=True) == [str(manifest), str(DOCKER), str(lock)]
    assert calls == []
    assert (tmp_path / manifest).read_text() == stale
    assert (tmp_path / lock).read_bytes() == locked.encode()
    assert (tmp_path / DOCKER).read_bytes() == export

    assert update_pins(tmp_path, "0.9.0") == [str(manifest), str(DOCKER)]
    assert calls == [
        (["uv", "lock"], tmp_path / lock.parent),
        (["make", "docker-requirements"], tmp_path / GOOGLE),
    ]
    calls.clear()
    assert not update_pins(tmp_path, "0.9.0", check=True)
    assert not update_pins(tmp_path, "0.9.0")
    assert calls == []


@pytest.mark.parametrize("failure", ["write", "lock", "wrong-version", "export", "stale-export"])
def test_pin_rollback(tmp_path, monkeypatch, failure):
    readme = tmp_path / "README.md"
    readme.write_bytes(b"Local notes\r\npip install neo4j-agent-memory==0.8.0\r\n")
    write(tmp_path / "scratch.txt", "local edits")
    first = tmp_path / AWS / "backend/uv.lock"
    second = tmp_path / DOCKER.with_name("uv.lock")
    export = tmp_path / DOCKER
    for lock in (first, second):
        write(lock.with_name("pyproject.toml"), 'dependencies = ["neo4j-agent-memory==0.8.0"]\n')
    locked = '[[package]]\nname = "neo4j-agent-memory"\nversion = "0.9.0"\n'
    second.write_bytes(b"# local resolution\r\n" + locked.encode())
    if failure != "stale-export":
        export.write_bytes(b"# local export\r\nneo4j-agent-memory==0.8.0\r\n")

    def snapshot():
        return {p: p.read_bytes() if p.is_file() else None for p in tmp_path.rglob("*")}

    before = snapshot()
    calls = []

    def regenerate(command, *, cwd, check):
        assert check
        if command == ["uv", "lock"]:
            target = cwd / "uv.lock"
            calls.append(target)
            if target == second and failure == "lock":
                target.write_bytes(b"partial")
                raise subprocess.CalledProcessError(1, command)
            if target == second and failure == "wrong-version":
                target.write_text(locked.replace("0.9.0", "0.8.0"))
            else:
                target.write_text(locked)
        else:
            assert command == ["make", "docker-requirements"]
            calls.append(export)
            if failure == "export":
                export.write_bytes(b"partial")
                raise subprocess.CalledProcessError(1, command)
            version = "0.8.0" if failure == "stale-export" else "0.9.0"
            export.write_text(f"neo4j-agent-memory=={version}\n")

    monkeypatch.setattr(subprocess, "run", regenerate)
    stale = update_pins(tmp_path, "0.9.0", check=True)
    assert not calls and snapshot() == before
    if failure == "write":

        def fail_write(path, *args, **kwargs):
            path.write_bytes(b"partial")
            raise OSError("write failed")

        with monkeypatch.context() as patch:
            patch.setattr(Path, "write_text", fail_write)
            with pytest.raises(OSError, match="write failed"):
                update_pins(tmp_path, "0.9.0")
        assert not calls
    else:
        if failure in {"lock", "export"}:
            with pytest.raises(subprocess.CalledProcessError):
                update_pins(tmp_path, "0.9.0")
        else:
            message = "did not resolve" if failure == "wrong-version" else "stale export"
            with pytest.raises(ValueError, match=message):
                update_pins(tmp_path, "0.9.0")
        assert calls == (
            [first, second] if failure in {"lock", "wrong-version"} else [first, second, export]
        )

    assert snapshot() == before
    assert update_pins(tmp_path, "0.9.0", check=True) == stale
    failure = None
    calls.clear()
    assert update_pins(tmp_path, "0.9.0") == stale
    assert readme.read_bytes() == before[readme].replace(b"0.8.0", b"0.9.0")
    assert not update_pins(tmp_path, "0.9.0", check=True)
    assert not update_pins(tmp_path, "0.9.0")
    assert calls == [first, second, export]


def local_wheel(tmp_path):
    wheel = tmp_path / "neo4j_agent_memory-0.9.0-py3-none-any.whl"
    metadata = "neo4j_agent_memory-0.9.0.dist-info"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("neo4j_agent_memory/__init__.py", '__version__ = "0.9.0"\n')
        archive.writestr(
            f"{metadata}/METADATA",
            "Metadata-Version: 2.1\nName: neo4j-agent-memory\nVersion: 0.9.0\n",
        )
        archive.writestr(
            f"{metadata}/WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
        )
        archive.writestr(f"{metadata}/RECORD", "")
    return wheel


@pytest.fixture
def package(tmp_path, monkeypatch):
    root = tmp_path / "checkout"
    write(
        root / "pyproject.toml",
        '[project]\nname="suite"\nversion="0.9.0"\n[dependency-groups]\ndev=[]\n',
    )
    write(root / "Makefile", "docs-lint:\n\techo checked >> checks\n")
    write(
        root / "tests/docs/test_runtime.py",
        "import neo4j_agent_memory as sdk\ndef test_release(): assert sdk.__version__ == '0.9.0'\n",
    )
    write(
        root / "tests/docs/test_needs_service.py",
        'import pytest\ndef test_service(): pytest.skip("missing service")\n',
    )
    write(root / "src/neo4j_agent_memory/__init__.py", 'raise RuntimeError("imported checkout")')
    monkeypatch.setenv("PYTHONPATH", str(root / "src"))
    monkeypatch.setenv("UV_OFFLINE", "1")
    monkeypatch.setattr(verification, "DOC_TESTS", ["tests/docs/test_runtime.py"])
    with released_package(root, "0.9.0", local_wheel(tmp_path)) as pkg:
        # Supply only the test runner in this offline fixture, never the checkout's SDK.
        site = next(pkg.python.parents[1].glob("lib/python*/site-packages"))
        for name in ("pytest", "_pytest", "pluggy", "packaging", "pygments", "iniconfig"):
            (site / name).symlink_to(Path(importlib.import_module(name).__file__).parent)
        (site / "py.py").symlink_to(importlib.import_module("py").__file__)
        yield pkg


URL = "https://github.com/neo4j-labs/agent-memory/pull/33"


def edit(key, path, before, after, **options):
    return {
        "id": key,
        "summary": "Explain " + key,
        "group": "existing",
        "evidence": [URL],
        "files": [{"path": path, "before": before, "after": after}],
        **options,
    }


@pytest.fixture
def verify(package, monkeypatch):
    from tests.releases.docs_support import FEATURE, INDEX

    monkeypatch.chdir(package.root)
    write(package.root / "README.md", "existing")
    write(package.root / "examples/demo.py", "pass")
    write(package.root / docs_followup.NAV, "Start\n")
    write(package.root / INDEX, "Guides\n")

    def check(changes, pins=()):
        context = {
            "evidence": {"changes": [URL], "features": [{"text": FEATURE, "evidence": [URL]}]},
            "pins": {path: Path(path).read_bytes().decode() for path in pins},
            "inherited": [],
        }
        return verify_changes(package, changes, context)

    return check


def test_placeholder_skip_in_isolated_pytest_report(package):
    for path in (
        "scripts/docs_listings.py",
        "tests/__init__.py",
        "tests/docs/__init__.py",
        "tests/docs/utils/__init__.py",
        "tests/docs/utils/extract_code.py",
        "tests/docs/test_code_snippets.py",
    ):
        write(package.root / path, (ROOT / path).read_text())
    write(
        package.root / "docs/sample.adoc",
        "= Sample\n\n[source,python]\n----\nprint(1)\n----\n\n"
        "[source,python]\n----\nexample(key=1, ...)\n----\n",
    )
    syntax = str(package.root / "tests/docs/test_code_snippets.py::TestSnippetSyntax")
    assert package.check("pytest", syntax)["status"] == "passed"
    cases = ET.parse(package.tmp / "report.xml").findall(".//testcase")
    assert len(cases) == 2
    [placeholder] = [case for case in cases if case.find("skipped") is not None]
    signal = "properties/property[@name='nam_skip_reason']"
    assert [case for case in cases if case.find(signal) is not None] == [placeholder]
    assert placeholder.find(signal).get("value") == "snippet_placeholder"

    service = str(package.root / "tests/docs/test_needs_service.py")
    assert package.check("pytest", syntax, service)["status"] == "skipped"


PASSING_CASE = "<testcase/>"
PLACEHOLDER_CASE = (
    '<testcase classname="Renamed"><properties>'
    '<property name="nam_skip_reason" value="snippet_placeholder"/>'
    '</properties><skipped message="Example omits some arguments"/></testcase>'
)


@pytest.mark.parametrize(
    ("cases", "exit_code", "expected"),
    [
        pytest.param(PASSING_CASE + PLACEHOLDER_CASE, 0, "passed", id="renamed"),
        pytest.param(
            PASSING_CASE
            + '<testcase classname="TestSnippetSyntax" name="test_snippet_is_valid_python">'
            '<skipped message="Placeholder snippet with ellipsis - not runnable Python"/></testcase>',
            0,
            "skipped",
            id="unmarked",
        ),
        pytest.param(
            PASSING_CASE + PLACEHOLDER_CASE.replace("snippet_placeholder", "missing_service"),
            0,
            "skipped",
            id="wrong-value",
        ),
        pytest.param(None, 0, "skipped", id="missing"),
        pytest.param("", 0, "skipped", id="no-cases"),
        pytest.param("<testcase", 0, "failed", id="malformed"),
        pytest.param(PLACEHOLDER_CASE, 0, "skipped", id="all-skipped"),
        pytest.param(PASSING_CASE + "<testcase><failure/></testcase>", 0, "failed", id="failure"),
        pytest.param(PASSING_CASE + "<testcase><error/></testcase>", 0, "failed", id="error"),
        pytest.param(PASSING_CASE, 1, "failed", id="nonzero-exit"),
        pytest.param(PASSING_CASE, 5, "skipped", id="no-tests-exit"),
    ],
)
def test_pytest_report(tmp_path, monkeypatch, cases, exit_code, expected):
    package = verification.ReleasedPackage(tmp_path, "0.9.0", sys.executable, tmp_path, {})

    def run(command, **kwargs):
        if cases is not None:
            write(tmp_path / "report.xml", f"<testsuite>{cases}</testsuite>")
        return subprocess.CompletedProcess(command, exit_code, "", "")

    monkeypatch.setattr(subprocess, "run", run)
    assert package.check("pytest")["status"] == expected


def test_verification_runs_program_and_omits_failed_dependencies(package, verify):
    root = package.root
    program = "import neo4j_agent_memory as sdk\nassert sdk.__version__ == '0.9.0'\n"
    broken = edit("broken", "examples/demo.py", program, "raise ValueError('runtime only')")
    broken["files"].append({"path": "README.md", "before": "existing", "after": "bad"})
    rows = verify(
        [
            edit(
                "working",
                "examples/demo.py",
                "pass",
                program,
                tests=["tests/docs/test_runtime.py::test_release"],
            ),
            broken,
            edit("dependent", "README.md", "existing", "run bad.py", depends_on=["broken"]),
            edit("missing", "README.md", "existing", "setup", requires=["NO_SUCH_SERVICE_FIXTURE"]),
            edit(
                "skip", "README.md", "existing", "setup", tests=["tests/docs/test_needs_service.py"]
            ),
            edit("untested", "README.md", "existing", "```python\nraise RuntimeError()\n```"),
            edit("docs", "README.md", "existing", "run demo.py", depends_on=["working"]),
        ],
    )
    assert [row["status"] for row in rows] == [
        "passed",
        "failed",
        "unavailable",
        "unavailable",
        "skipped",
        "unavailable",
        "passed",
    ]
    assert (root / "examples/demo.py").read_text() == program
    assert (root / "README.md").read_text() == "run demo.py"
    assert [p.name for p in (root / "examples").iterdir()] == ["demo.py"]
    assert (root / "checks").read_text().splitlines() == ["checked"] * 3
    assert "site-packages" in rows[0]["checks"][0]["detail"]
    assert verify([]) == []
    assert (
        verify([edit("same", "README.md", "run demo.py", "run demo.py")])[0]["status"] == "skipped"
    )


def test_exit_zero_skipped_program_and_its_instructions_are_omitted(package, verify):
    rows = verify(
        [
            edit(
                "partial",
                "examples/demo.py",
                "pass",
                'print("Section 1 passed\\nSKIPPED — missing service")',
            ),
            edit("instructions", "README.md", "existing", "run demo.py", depends_on=["partial"]),
        ],
    )
    assert [row["status"] for row in rows] == ["skipped", "unavailable"]
    assert (package.root / "examples/demo.py").read_text() == "pass"
    assert (package.root / "README.md").read_text() == "existing"


def test_checkout_shadow_and_wrong_version(package, verify):
    write(package.root / "examples/neo4j_agent_memory/__init__.py", '__version__ = "0.9.0"\n')
    result = verify([edit("demo", "examples/demo.py", "pass", "import neo4j_agent_memory")])
    assert result[0]["status"] == "checkout-shadowed"
    package.version = "0.9.1"
    assert package.check("probe")["status"] == "failed"


@pytest.mark.parametrize("raises", [False, True], ids=["rejection", "exception"])
def test_staging_restores_original_bytes_and_removes_new_file(package, monkeypatch, raises, verify):
    from tests.releases.docs_support import new_lesson

    lesson = new_lesson("new")
    lesson["files"][0]["after"] = "print(1)"
    lesson["files"].append({"path": "README.md", "before": "existing\r\n", "after": "updated"})
    page = package.root / "README.md"
    program = package.root / docs_followup.ROOT / "examples/new.py"
    existing = package.root / "examples/empty"
    existing.mkdir()
    lesson["files"].append({"path": "examples/empty/deep/sub/tip.md", "before": "", "after": "tip"})
    unrelated = program.with_suffix(".log")
    original = b"existing\r\n"
    page.write_bytes(original)

    def gates():
        assert page.read_text() == "updated"
        assert program.is_file()
        assert (existing / "deep/sub/tip.md").is_file()
        unrelated.write_text("keep")
        if raises:
            raise RuntimeError("interrupted")
        return [{"check": "docs", "status": "failed", "detail": "broken link"}]

    monkeypatch.setattr(package, "gates", gates)
    if raises:
        with pytest.raises(RuntimeError, match="interrupted"):
            verify([lesson])
    else:
        assert verify([lesson])[0]["status"] == "failed"
    assert page.read_bytes() == original
    assert not program.exists()
    assert unrelated.read_text() == "keep"
    assert list(existing.iterdir()) == []


def test_directory_rollback_allows_independent_file(package, verify):
    from tests.releases.docs_support import new_lesson

    rejected = new_lesson("broken")
    rejected["files"][0]["after"] = "raise RuntimeError('broken')"
    rejected["files"].append({"path": "examples/guide.md/sub/tip.md", "before": "", "after": "tip"})
    kept = new_lesson("kept")
    kept["files"][0]["after"] = "print(1)"
    kept["files"].append({"path": "examples/guide.md", "before": "", "after": "guide"})

    rows = verify([rejected, kept])
    assert [row["status"] for row in rows] == ["failed", "passed"]
    assert (package.root / "examples/guide.md").read_text() == "guide"
    assert (package.root / docs_followup.ROOT / "examples/kept.py").read_text() == "print(1)"


def test_final_failure_rechecks_survivors_in_order(package, verify):
    from tests.releases.docs_support import INDEX, new_lesson

    root = package.root
    page = root / "README.md"
    write(page, "neo4j-agent-memory==0.8.0")
    pins = update_pins(root, package.version)
    # A fails only once C is present. B would pass a combined recheck with C,
    # but must also work at its own position after A has been removed.
    setup = 'from pathlib import Path\na = Path(__file__).with_name("a.py").exists()\n'
    programs = {
        "a": setup + 'assert not Path(__file__).with_name("c.py").exists(), "C present"',
        "b": setup + 'assert a or Path(__file__).with_name("c.py").exists(), "need A or C"',
        "c": setup + 'print("A present", a)',
    }
    changes = []
    for key, program in programs.items():
        lesson = new_lesson(key)
        lesson["files"][0]["after"] = program
        changes.append(lesson)
    changes[0]["files"].append({"path": "examples/obsolete/sub/a.md", "before": "", "after": "A"})
    dependent = new_lesson("d", depends_on=["b"])
    dependent["files"][0]["after"] = "print(4)"
    changes.append(dependent)
    rows = verify(changes, pins=pins)
    assert [(row["id"], row["status"]) for row in rows] == [
        ("pins", "passed"),
        ("a", "failed"),
        ("b", "failed"),
        ("c", "passed"),
        ("d", "unavailable"),
    ]
    _, a, b, c, d = rows
    assert "AssertionError: C present" in a["checks"][-1]["detail"]
    assert "AssertionError: need A or C" in b["checks"][-1]["detail"]
    assert [check["check"].split()[0] for check in b["checks"]] == ["probe", "run"]
    assert d["paths"] == []
    assert d["checks"][1:] == [{"check": "prerequisites", "status": "unavailable", "detail": "b"}]
    examples = docs_followup.ROOT + "examples/"
    assert c["paths"] == [
        examples + "c.py",
        docs_followup.ROOT + "pages/how-to/c.adoc",
        docs_followup.NAV,
        INDEX,
    ]
    assert [check["check"].split()[0] for check in c["checks"]] == [
        "probe",
        *(["run", "pins", "pytest", "docs"] * 2),
    ]
    assert all("A present False" in c["checks"][i]["detail"] for i in (1, 5))
    assert (root / "checks").read_text().splitlines() == ["checked"] * 6
    assert page.read_bytes() == b"neo4j-agent-memory==0.9.0"
    assert not (root / "examples/obsolete").exists()
    assert list((root / examples).iterdir()) == [root / examples / "c.py"]
    assert (root / examples / "c.py").read_text() == programs["c"]


def test_final_recheck_and_stale_pins(package, verify):
    write(package.root / "Makefile", "docs-lint:\n\ttest ! -f checked && touch checked\n")
    page = package.root / "README.md"
    write(page, "existing\npip install neo4j-agent-memory==0.8.0\n")
    pins = update_pins(package.root, package.version)
    assert pins == ["README.md"]
    baseline = page.read_bytes()
    assert baseline == f"existing\npip install neo4j-agent-memory=={package.version}\n".encode()
    result = verify([edit("doc", "README.md", "existing", "hello")], pins=pins)
    assert [row["status"] for row in result] == ["failed", "failed"]
    assert page.read_bytes() == baseline
    write(package.root / "README.md", "neo4j-agent-memory==0.8.0")
    assert verify([], pins=["README.md"])[0]["status"] == "failed"


def test_verified_pins_can_stand_alone(package, verify):
    write(package.root / "README.md", "neo4j-agent-memory==0.8.0")
    pins = update_pins(package.root, package.version)
    (row,) = verify([], pins=pins)
    assert row["paths"] == ["README.md"]
    assert row["status"] == "passed"
    assert [check["check"].split()[0] for check in row["checks"]] == [
        "probe",
        "pins",
        "pytest",
        "docs",
    ]


@pytest.mark.parametrize(
    "path",
    [
        "../README.md",
        "examples/../src/a.py",
        "docs/build/site/a.md",
        "README-pypi.md",
        "examples/a/package.json",
        "typescript/index.ts",
    ],
)
def test_disallowed_content(path):
    assert not allowed_content(path)
