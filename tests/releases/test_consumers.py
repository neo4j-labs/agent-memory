"""Exercise only disposable checkouts, an offline wheel and local fixtures."""

import importlib
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from scripts.python_release import verification
from scripts.python_release.consumers import DOCKER, GOOGLE, allowed_content, update_pins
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
    update_pins(tmp_path, "0.9.1")
    assert readme.read_text() == history + command.replace("0.7.0", "0.9.1")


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
    expectations = {
        "tests/docs/test_core_python_tutorials.py",
        "tests/examples/_manifests.py",
        "tests/examples/test_claude_code_team_memory_example.py",
        "tests/examples/test_support_desk_agent_example.py",
    }
    for path in expectations:
        write(root / path, (ROOT / path).read_text())
    # Start from the fixture release even when the checkout already pins the target.
    update_pins(root, "0.8.0")

    samples = "tests/examples/test_manifest_pins.py"
    original = (ROOT / samples).read_bytes()
    renamed = original.replace(b"test_rejects_a_stale_floor", b"test_rejects_an_old_pin")
    assert renamed != original
    (root / samples).write_bytes(renamed)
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

    stale = update_pins(root, version, check=True)
    assert set(stale) == {
        *expectations,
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
    assert "0.8.0" in example.read_text()
    assert (root / samples).read_bytes() == renamed
    assert update_pins(root, version) == stale
    assert (root / samples).read_bytes() == renamed
    assert (root / "README.md").read_text() == f"pip install neo4j-agent-memory=={version}\n"
    assert (
        guide.read_text()
        == history
        + f"assert version('neo4j-agent-memory') == '{version}'\nSDK {version} import verified\n"
    )
    assert f">={version},<{cap}" in example.read_text()
    helper = (root / "tests/examples/_manifests.py").read_text()
    assert f'MIN_EXAMPLE_PIN = "{version}"' in helper
    assert f'EXPECTED_CAP_HINT = "<{cap}"' in helper
    for advisor in (AWS, GOOGLE):
        lock = (root / advisor / "backend/uv.lock").read_text()
        assert f'name = "neo4j-agent-memory"\nversion = "{version}"' in lock
        assert 'name = "example"\nversion = "0.8.0"' in lock
    assert (
        root / DOCKER
    ).read_text() == f"other==0.8.0\nneo4j-agent-memory=={version}\n# from export\n"
    assert not update_pins(root, version)
    for path in ("tests/__init__.py", "tests/examples/__init__.py"):
        write(root / path, "")
    manifest = root / "examples/nams-quickstart/requirements.txt"
    write(manifest, f"neo4j-agent-memory>={version},<{cap}")
    sweep = [sys.executable, "-m", "pytest", "-q", samples]
    subprocess.run(sweep, cwd=root, check=True)
    write(manifest, f"neo4j-agent-memory>=0.8.0,<{cap}")
    rejected = subprocess.run(sweep, cwd=root, capture_output=True, text=True)
    assert rejected.returncode == 1, rejected.stdout + rejected.stderr
    assert "examples/nams-quickstart/requirements.txt" in rejected.stdout
    assert f"below the current floor {version}" in rejected.stdout
    assert update_pins(root, version) == ["examples/nams-quickstart/requirements.txt"]
    write(example, "neo4j-agent-memory>=0.8.0,<0.9")
    assert update_pins(root, version, check=True) == ["examples/demo/main.py"]
    lock = AWS / "backend/uv.lock"
    (root / lock).unlink()
    assert str(lock) in update_pins(root, version, check=True)
    assert str(lock) in update_pins(root, version)
    assert not update_pins(root, version, check=True)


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


def change(key, files, **kwargs):
    return {"id": key, "group": "existing", "files": files, **kwargs}


def test_verification_runs_program_and_omits_failed_dependencies(package):
    root = package.root
    write(root / "README.md", "existing\n")
    program = "import neo4j_agent_memory as sdk\nassert sdk.__version__ == '0.9.0'\n"
    rows = verify_changes(
        package,
        [
            change("working", {"examples/demo.py": program}, group="new"),
            change(
                "broken",
                {"examples/bad.py": "raise ValueError('runtime only')", "README.md": "bad"},
            ),
            change("dependent", {"examples/bad.md": "run bad.py"}, depends_on=["broken"]),
            change("missing", {"examples/needs.py": program}, requires=["NO_SUCH_SERVICE_FIXTURE"]),
            change(
                "skip", {"examples/skip.py": program}, tests=["tests/docs/test_needs_service.py"]
            ),
            change(
                "untested",
                {"examples/demo.md": "\x60\x60\x60python\nraise RuntimeError()\n\x60\x60\x60"},
            ),
            change("docs", {"README.md": "run demo.py"}, depends_on=["working"]),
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
    assert verify_changes(package, []) == []
    assert (
        verify_changes(package, [change("same", {"README.md": "run demo.py"})])[0]["status"]
        == "skipped"
    )


def test_exit_zero_skipped_program_and_its_instructions_are_omitted(package):
    rows = verify_changes(
        package,
        [
            change(
                "partial",
                {"examples/partial.py": 'print("Section 1 passed\\nSKIPPED — missing service")'},
                group="new",
            ),
            change("instructions", {"README.md": "run partial.py"}, depends_on=["partial"]),
        ],
    )
    assert [row["status"] for row in rows] == ["skipped", "unavailable"]
    assert not (package.root / "examples/partial.py").exists()
    assert not (package.root / "README.md").exists()


def test_checkout_shadow_and_wrong_version(package):
    write(package.root / "examples/neo4j_agent_memory/__init__.py", '__version__ = "0.9.0"\n')
    result = verify_changes(
        package, [change("demo", {"examples/demo.py": "import neo4j_agent_memory"})]
    )
    assert result[0]["status"] == "checkout-shadowed"
    package.version = "0.9.1"
    assert package.check("probe")["status"] == "failed"


def test_final_recheck_and_stale_pins(package):
    write(package.root / "Makefile", "docs-lint:\n\ttest ! -f checked && touch checked\n")
    result = verify_changes(package, [change("doc", {"README.md": "hello"})])
    assert result[0]["status"] == "failed"
    assert not (package.root / "README.md").exists()
    write(package.root / "README.md", "neo4j-agent-memory==0.8.0")
    assert verify_changes(package, [], pins=["README.md"])[0]["status"] == "failed"


def test_verified_pins_can_stand_alone(package):
    write(package.root / "README.md", "neo4j-agent-memory==0.8.0")
    pins = update_pins(package.root, package.version)
    (row,) = verify_changes(package, [], pins=pins)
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
