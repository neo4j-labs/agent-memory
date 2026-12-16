"""Exercise the one-time 0.9.0 recovery with local Git and simulated GitHub jobs."""

import json
import sys
from pathlib import Path

import pytest
import yaml

from scripts.python_release import candidate, github_api
from scripts.python_release import merge_gate as gate
from scripts.python_release.evidence import git

from . import test_candidate, test_distributions, test_publish
from .test_candidate import commit
from .test_merge_gate import REPO, SUCCESS, TAG, merge_service, merged_history

repository = test_candidate.repository
history = test_candidate.history
get = test_distributions.get


@pytest.fixture
def recovery(monkeypatch, tmp_path, history, request):
    # Reuse the rehearsal's version, PR and build fixtures in a disposable history.
    original, _, head, digest, files = merged_history(history, "typescript/unrelated.ts")
    changes = {"scripts/python_release/github_api.py": "patched"}
    if extra := getattr(request, "param", None):
        changes[extra] = "drift"
    sha = commit("Merge workflow repair", changes)
    git("update-ref", "refs/remotes/origin/main", sha)
    state = merge_service(monkeypatch, tmp_path, sha, sha, head, digest, files)
    state.pr["merge_commit_sha"] = original
    state.run.update(event="workflow_dispatch", head_branch="main", head_sha=sha)
    state.repairs = [
        {
            "merged_at": "2026-12-15",
            "merge_commit_sha": sha,
            "head": {"repo": REPO, "ref": gate.REPAIR_BRANCH},
            "base": {"repo": REPO, "ref": "main"},
        }
    ]
    api = github_api.request

    def request_api(path, data=None):
        if path == f"commits/{sha}/pulls":
            return state.repairs
        return api(path, data)

    monkeypatch.setattr(github_api, "request", request_api)
    monkeypatch.setattr(gate, "RECOVERY_MERGE", original)
    monkeypatch.setattr(gate, "RECOVERY_PR", 12)
    monkeypatch.setattr(gate, "RECOVERY_TAG", TAG)
    monkeypatch.setenv("GITHUB_REF", "refs/heads/main")
    monkeypatch.setenv("GITHUB_REPOSITORY_ID", "17")
    event = tmp_path / "event"
    event.write_text(
        json.dumps(
            {
                "repository": {**REPO, "full_name": github_api.REPOSITORY},
                "inputs": {"recover": TAG},
            }
        )
    )
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event))

    def invoke(command):
        monkeypatch.setattr(sys, "argv", ["gate", command])
        gate.main()

    state.invoke = invoke
    return state


def test_manual_dispatch_workflow():
    workflow = yaml.safe_load(
        (
            Path(gate.__file__).resolve().parents[2] / ".github/workflows/merge-python.yml"
        ).read_text()
    )
    assert workflow[True]["workflow_dispatch"]["inputs"]["recover"]["required"]
    jobs = workflow["jobs"]
    assert "refs/heads/main" in jobs["inspect"]["if"]
    assert gate.RECOVERY_TAG in jobs["inspect"]["if"]
    assert "needs.inspect.outputs.sha" in jobs["create"]["name"]
    assert "needs.inspect.outputs.pr" in jobs["create"]["name"]
    for job in jobs.values():
        assert (
            job["steps"][0]["with"]["ref"]
            == "${{ github.event.pull_request.merge_commit_sha || github.sha }}"
        )


def test_recovery_through_approval(recovery, monkeypatch, tmp_path, get):
    r = recovery
    r.invoke("inspect")
    assert dict(line.split("=", 1) for line in (tmp_path / "output").read_text().splitlines()) == {
        "pr": "12",
        "sha": r.sha,
        "tag": TAG,
        "create": "true",
    }
    r.invoke("create")
    r.jobs.append({**SUCCESS, "name": f"Create {TAG} for PR 12 at {r.sha}"})
    r.invoke("dispatch")
    assert r.writes == [
        ("git/refs", {"ref": "refs/tags/" + TAG, "sha": r.sha}),
        ("actions/workflows/publish-python.yml/dispatches", {"ref": TAG, "inputs": r.inputs}),
    ]
    r.run["run_attempt"] = 2
    r.invoke("inspect")
    assert "create=false" in (tmp_path / "output").read_text()
    monkeypatch.setenv("GITHUB_REF", "refs/tags/" + TAG)
    assert gate.validate(r.inputs, 17)["sha"] == r.sha
    p = test_publish.publisher_harness(
        Path.cwd(), r, test_publish.simulated_build, tmp_path, monkeypatch, get
    )
    p.prepare("10")
    assert p.inspect("10")["upload"] == "true"
    assert "Recovery of [PR #12]" in p.summary.read_text()
    p.reviews["10"] = [test_publish.REVIEW]
    repair = r.repairs.pop()
    with pytest.raises(ValueError, match="merged recovery PR"):
        p.approve("10")
    r.repairs.append(repair)
    p.before_upload("10", p.approve("10"))
    assert p.builds[0]["sha"] == r.sha
    assert (p.bundle / "notes.md").read_bytes() == Path(candidate.NOTES).read_bytes()


@pytest.mark.parametrize(
    "recovery",
    [
        "src/new.py",
        "README.md",
        candidate.NOTES,
        candidate.RECORD,
        ".github/workflows/publish-python.yml",
    ],
    indirect=True,
)
def test_package_or_other_drift_stops_before_tag(recovery):
    with pytest.raises(ValueError, match="outside the reviewed"):
        recovery.invoke("create")
    assert not recovery.writes


def test_recovery_requires_main_original_pr_and_repair(recovery, monkeypatch):
    r = recovery
    with pytest.raises(ValueError, match="only the 0.9.0"):
        gate.recover("create", {"inputs": {"recover": "python-v1.0.0"}}, 17)
    with monkeypatch.context() as patch:
        patch.setenv("GITHUB_REF", "refs/heads/other")
        with pytest.raises(ValueError, match="on main"):
            r.invoke("create")
    for value, error in [(None, "API version"), ("a" * 40, "original release")]:
        with monkeypatch.context() as patch:
            patch.setitem(r.pr, "merge_commit_sha", value)
            with pytest.raises(ValueError, match=error):
                r.invoke("create")
    for key, value in [
        ("merged_at", None),
        ("merge_commit_sha", "b" * 40),
        ("head", {"repo": REPO, "ref": "other"}),
    ]:
        with monkeypatch.context() as patch:
            patch.setitem(r.repairs[0], key, value)
            with pytest.raises(ValueError, match="merged recovery PR"):
                r.invoke("create")
    r.files[-1]["sha"] = "c" * 40
    with pytest.raises(ValueError, match="merged files"):
        r.invoke("create")
    assert not r.writes


def test_no_tag_for_wrong_ci_run_or_unproven_tag(recovery, monkeypatch):
    r = recovery
    for key, value in [
        ("head_sha", gate.RECOVERY_MERGE),
        ("status", "queued"),
        ("conclusion", "failure"),
    ]:
        with monkeypatch.context() as patch:
            patch.setitem(r.runs[0], key, value)
            with pytest.raises(ValueError, match="passing Python CI"):
                r.invoke("create")
    for key, value in [
        ("head_branch", "other"),
        ("head_sha", gate.RECOVERY_MERGE),
        ("event", "pull_request"),
    ]:
        with monkeypatch.context() as patch:
            patch.setitem(r.run, key, value)
            with pytest.raises(ValueError, match="wrong merge workflow"):
                r.invoke("create")
    r.refs.append({"ref": "refs/tags/" + TAG, "object": {"type": "commit", "sha": r.sha}})
    with pytest.raises(ValueError, match="evidence"):
        r.invoke("create")
    r.refs[0]["object"]["sha"] = gate.RECOVERY_MERGE
    with pytest.raises(ValueError, match="conflicting"):
        r.invoke("create")
    assert not r.writes
