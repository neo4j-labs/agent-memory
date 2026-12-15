"""No-publish rehearsal. Run with pytest -s to see the proposed release and follow-up."""

import json
import shutil
import socket
import subprocess
from fnmatch import fnmatchcase
from pathlib import Path

import pytest
import yaml

from scripts.python_release import candidate, editorial, github_release, merge_gate
from scripts.python_release import docs_followup as docs
from scripts.python_release.consumers import update_pins
from scripts.python_release.evidence import collect, git

from . import test_candidate, test_github_release, test_merge_gate, test_publish
from .test_candidate import commit, repository
from .test_distributions import get
from .test_github_release import GitHub
from .test_merge_gate import TAG, created
from .test_publish import FILES, REVIEW, attempt, index

candidate_history = test_candidate.history
remote = test_merge_gate.remote
publisher = test_publish.publisher
github = test_github_release.github
historical = test_github_release.historical

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def no_live_writes(monkeypatch):
    """Only local Git operations, package builds, installs and import probes may run."""
    start = subprocess.Popen

    def local(args, *rest, **kwargs):
        if args[0] == "git":
            assert not {"push", "fetch", "clone", "ls-remote"}.intersection(args)
        elif args[0] == "uv":
            assert args[1] in {"build", "venv"} or args[1:3] == ["pip", "install"]
        else:
            assert args[1:3] == ["-I", "-c"]
        return start(args, *rest, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", local)
    monkeypatch.setattr(socket.socket, "connect", lambda *_: pytest.fail("live service call"))


@pytest.fixture
def history(candidate_history, request):
    # Keep the scripted change range and previous tags, build the real package.
    if "publisher" not in request.fixturenames:
        return candidate_history
    shutil.copytree(
        ROOT / "src/neo4j_agent_memory",
        Path("src/neo4j_agent_memory"),
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    for path in ("LICENSE", "README.md", "README-pypi.md", "pyproject.toml", "uv.lock"):
        shutil.copy(ROOT / path, path)
    update_pins(Path.cwd(), "0.8.0")
    base = commit("Prepare packaging inputs", {})
    return collect(base, {"releases": {"0.8.0": [{}]}}, [])


@pytest.mark.parametrize("remote", ["typescript/unrelated.ts"], indirect=True)
def test_release_rehearsal(remote, publisher, monkeypatch, tmp_path):
    p = publisher
    notes = candidate.read(candidate.NOTES)
    preview = editorial.preview(json.loads(candidate.read(candidate.RECORD)), notes)
    assert notes.strip() in preview and "Fallback" not in preview
    print("\n## Simulated release PR\n", preview)
    print(f"Simulated merge, tag and successful exact Python CI: {TAG} at {remote.sha}")

    attempt(p, conclusion="success")
    record = json.loads((p.directory / "record.json").read_text())
    files = record["files"]
    print("Built and installed both distributions. SHA-256", json.dumps(files, indent=2))
    print("Simulated approval by maintainer and matching PyPI files")
    dist = p.directory / "dist"
    p.get.return_value = index(files)
    p.invoke("verify")
    server = GitHub()
    server.tags[TAG] = remote.sha
    monkeypatch.setattr(github_release, "_api", server)
    p.invoke("github")
    (release,) = server.releases
    assert release["body"] == notes and not release["draft"]
    assert {a["name"]: a["digest"][7:] for a in release["assets"]} == files
    print("Simulated GitHub Release with reviewed text and assets", release["assets"])

    server.writes.clear()
    p.inputs["mode"] = "github"
    assert p.invoke("prepare", "11") == {"original": "10", "previous": "10"}
    assert p.invoke("inspect", "11") == {"upload_run": "10"}
    p.invoke("verify", "11")
    p.invoke("github", "11")
    assert not server.writes and len(p.builds) == 1
    assert [j["name"] for jobs in p.jobs.values() for j in jobs] == ["Prepare", "Upload"]
    print("Retry skipped upload and preserved the GitHub Release")

    # Retry docs independently with the same approved build.
    p.inputs["mode"] = "docs"
    assert p.invoke("prepare", "12") == {"original": "10", "previous": "10"}
    assert p.invoke("inspect", "12") == {"upload_run": "10"}
    p.invoke("verify", "12")
    git("tag", TAG, remote.sha)
    monkeypatch.setenv("RELEASE_TAG", TAG)
    monkeypatch.setenv("RELEASE_RUN", record["run_id"])
    run = merge_gate.api("actions/runs/10/attempts/1")
    monkeypatch.setattr(docs, "api", lambda path: run if path == "actions/runs/10" else [])
    p.get.side_effect = [index(files), *((200, (dist / name).read_bytes()) for name in files)]
    directory = tmp_path / "followup"
    (directory / "publisher").mkdir(parents=True)
    (directory / "publisher/record.json").write_text(json.dumps(record))
    docs.prepare(directory)
    context = json.loads((directory / "context.json").read_text())
    assert list(context["pins"]) == ["README.md"]
    assert not update_pins(Path.cwd(), record["version"], check=True)
    print(f"Proposed draft {docs.branch(TAG)} → main (pin preview only)")
    print(git("diff", "--", "README.md"))
    preview, _ = docs.compose(
        context, None, {"pins": {"status": "passed", "checks": ["pin check only"]}}
    )
    assert "Version updates" in preview and "Document parser." in preview
    print(preview)


@pytest.mark.parametrize("draft", [None, {"invalid": True}])
def test_drafting_fallback(history, draft):
    record = candidate.prepare(history, draft)
    assert candidate.check(history["base_sha"]) == record
    assert "Fallback" in editorial.preview(record, candidate.read(candidate.NOTES))
    assert history["unreleased"] in candidate.read("CHANGELOG.md")


@pytest.mark.parametrize("remote", ["src/drift.py"], indirect=True)
def test_stale_pr(remote):
    with pytest.raises(ValueError, match="relevant main drift"):
        merge_gate.merge("inspect", remote.event, 17)
    assert not remote.writes


def test_incorrect_tag_and_missing_ci(remote):
    created(remote)
    remote.refs[0]["object"]["sha"] = remote.tip
    with pytest.raises(ValueError, match="conflicting"):
        merge_gate.validate(remote.inputs, 17)
    remote.refs[0]["object"]["sha"] = remote.sha
    remote.runs.clear()
    with pytest.raises(ValueError, match="successful Python CI"):
        merge_gate.validate(remote.inputs, 17)
    assert len(remote.writes) == 1


def test_rejected_approval(publisher):
    publisher.invoke("prepare")
    publisher.invoke("inspect")
    publisher.reviews["10"] = [dict(REVIEW, state="rejected")]
    with pytest.raises(ValueError, match="approval"):
        publisher.invoke("approve")
    assert len(publisher.artifacts) == 1


@pytest.mark.parametrize("observed", [(503, b""), index(dict(list(FILES.items())[:1]))])
def test_uncertain_or_partial(publisher, observed):
    attempt(publisher, conclusion="timed_out")
    publisher.get.return_value = observed
    with pytest.raises(ValueError, match="unknown|partial"):
        publisher.invoke("verify")
    publisher.invoke("prepare", "11")
    with pytest.raises(ValueError, match="unknown|partial"):
        publisher.invoke("inspect", "11")
    assert len(publisher.builds) == 1


def test_historical_preview(github, historical):
    print("\n## Simulated historical 0.8.0 draft preview (fixture files)")
    github_release.recover_080()
    assert not github.writes


def test_workflow_connections():
    flows = {
        name: yaml.safe_load((ROOT / f".github/workflows/{name}-python.yml").read_text())
        for name in ("prepare", "merge", "publish", "docs", "ci")
    }
    triggers = {name: workflow[True] for name, workflow in flows.items()}
    ci = triggers["ci"]
    assert "workflow_dispatch" in ci
    for event in ("push", "pull_request"):
        assert ci[event]["branches"] == ["main"]
        for path in (
            *(f".github/workflows/{name}-python.yml" for name in flows),
            ".agents/skills/python-release/SKILL.md",
            "scripts/python_release/publish.py",
            "tests/releases/test_rehearsal.py",
            *candidate.PATHS,
            "README.md",
            "examples/demo.py",
            "docs/modules/ROOT/nav.adoc",
        ):
            assert any(fnmatchcase(path, glob) for glob in ci[event]["paths"]), path
    assert "uv run pytest -q tests/releases" in str(flows["ci"]["jobs"]["release-tests"])
    assert list(triggers["prepare"]) == ["workflow_dispatch"]
    version = triggers["prepare"]["workflow_dispatch"]["inputs"]["version"]
    assert version["type"] == "string" and not version["required"]
    assert triggers["merge"] == {"pull_request": {"branches": ["main"], "types": ["closed"]}}
    merge = flows["merge"]["jobs"]
    assert merge["create"]["permissions"]["contents"] == "write"
    assert merge["dispatch"]["permissions"]["actions"] == "write"
    assert merge["dispatch"]["needs"] == ["inspect", "create"]
    assert list(triggers["publish"]) == ["workflow_dispatch"]
    inputs = triggers["publish"]["workflow_dispatch"]["inputs"]
    assert {k for k, v in inputs.items() if v.get("required")} == {
        "pr",
        "sha",
        "tag",
        "merge_run",
        "tag_attempt",
    }
    assert all(v["type"] == "string" for v in inputs.values() if v.get("required"))
    assert inputs["mode"]["default"] == "publish"
    assert inputs["mode"]["options"] == ["publish", "github", "docs"]
    jobs = flows["publish"]["jobs"]
    assert jobs["upload"]["permissions"]["id-token"] == "write"
    assert jobs["upload"]["environment"]["name"] == "pypi"
    for name, other in (("docs", "github-release"), ("github-release", "docs")):
        job = jobs[name]
        assert "verify" in job["needs"] and other not in job["needs"]
        assert "needs.verify.result == 'success'" in job["if"]
        assert "id-token" not in job["permissions"]
    call = jobs["docs"]
    assert call["uses"] == "./.github/workflows/docs-python.yml"
    assert list(triggers["docs"]) == ["workflow_call"]
    expected = triggers["docs"]["workflow_call"]["inputs"]
    assert expected.keys() == call["with"].keys() == {"tag", "run_id"}
    assert all(v["required"] and v["type"] == "string" for v in expected.values())
    assert flows["docs"]["jobs"]["prepare"]["steps"][0]["with"]["ref"] == "main"
    assert call["with"]["run_id"] == "${{ needs.prepare.outputs.original }}"
    assert call["permissions"] == {"actions": "read", "contents": "write", "pull-requests": "write"}
    assert jobs["github-release"]["permissions"]["contents"] == "write"
    assert call["with"]["tag"] == "${{ inputs.tag }}"
    for name, job in (("prepare", "prepare"), ("docs", "write")):
        writer = flows[name]["jobs"][job]
        assert writer["permissions"] == {"contents": "write", "pull-requests": "write"}
        assert "OPENAI_API_KEY" not in str(writer)
