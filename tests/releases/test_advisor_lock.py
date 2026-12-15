"""Exercise the Google advisor's published and editable versions with offline uv."""

import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from scripts.python_release.check_advisor_lock import check_lock
from scripts.python_release.consumers import CONSUMER_VERSION_FILE, GOOGLE

ROOT = Path(__file__).resolve().parents[2]
BACKEND = GOOGLE / "backend"


@pytest.fixture
def advisor(tmp_path, monkeypatch):
    monkeypatch.setenv("UV_OFFLINE", "1")
    monkeypatch.setenv("UV_PYTHON", sys.executable)
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)
    backend = tmp_path / BACKEND
    backend.mkdir(parents=True)
    (backend / ".python-version").write_text(f"{sys.version_info.major}.{sys.version_info.minor}")
    (tmp_path / CONSUMER_VERSION_FILE).parent.mkdir(parents=True)
    (tmp_path / CONSUMER_VERSION_FILE).write_text("0.8.0\n")
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "neo4j-agent-memory"\nversion = "0.8.0"\nrequires-python = ">=3.11"\n'
    )
    (backend / "pyproject.toml").write_text(
        '[project]\nname = "advisor"\nversion = "1.0.0"\nrequires-python = ">=3.11"\n'
        'dependencies = ["neo4j-agent-memory>=0.8.0,<0.9"]\n'
        '[tool.uv.sources]\nneo4j-agent-memory = { path = "../../../..", editable = true }\n'
    )
    subprocess.run(["uv", "lock"], cwd=backend, check=True)
    return tmp_path


def test_release_bump_and_published_pin_refresh(advisor):
    check_lock(advisor)
    root = advisor / "pyproject.toml"
    backend = advisor / BACKEND
    lock = backend / "uv.lock"
    original = lock.read_bytes()
    candidate = root.read_text().replace("0.8.0", "0.9.0")
    root.write_text(candidate)
    check_lock(advisor)
    assert lock.read_bytes() == original and root.read_text() == candidate

    # Local development resolves the new version. Until the pins catch up,
    # committing that lock would silently change the published baseline.
    subprocess.run(["uv", "lock"], cwd=backend, check=True)
    assert lock.read_bytes() != original
    with pytest.raises(subprocess.CalledProcessError):
        check_lock(advisor)

    (advisor / CONSUMER_VERSION_FILE).write_text("0.9.0\n")
    manifest = backend / "pyproject.toml"
    manifest.write_text(manifest.read_text().replace(">=0.8.0,<0.9", ">=0.9.0,<0.10"))
    subprocess.run(["uv", "lock"], cwd=backend, check=True)
    check_lock(advisor)


@pytest.mark.parametrize("project", [Path("."), BACKEND])
def test_pending_release_does_not_hide_manifest_drift(advisor, project):
    root = advisor / "pyproject.toml"
    root.write_text(root.read_text().replace("0.8.0", "0.9.0"))
    manifest = advisor / project / "pyproject.toml"
    if project == BACKEND:
        manifest.write_text(manifest.read_text().replace(">=3.11", ">=3.10"))
    else:
        # An unresolved new SDK dependency must still fail during a version bump.
        manifest.write_text(manifest.read_text() + 'dependencies = ["new-unlocked-package==1"]\n')
    with pytest.raises(subprocess.CalledProcessError):
        check_lock(advisor)


def test_ci_checks_committed_docker_inputs_before_editable_sync():
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci-python.yml").read_text())
    steps = workflow["jobs"]["example-tests-quick"]["steps"]
    check = next(step for step in steps if "check_advisor_lock" in step.get("run", ""))
    export = next(step for step in steps if step.get("working-directory") == str(GOOGLE))
    sync = next(step for step in steps if step.get("working-directory") == str(BACKEND))
    assert steps.index(check) < steps.index(export) < steps.index(sync)
    assert "make docker-requirements" in export["run"]
    assert (
        "git diff --exit-code -- backend/requirements-docker.txt backend/uv.lock" in export["run"]
    )
    assert "uv sync" in sync["run"] and "uv run pytest" in sync["run"]
