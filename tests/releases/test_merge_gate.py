"""Test the release merge gate using synthetic git history and in-memory GitHub responses."""

import copy
import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.python_release import candidate, github_api
from scripts.python_release import merge_gate as gate
from scripts.python_release.evidence import git

from . import test_candidate
from .test_candidate import commit, response

history = test_candidate.history
repository = test_candidate.repository

TAG = "python-v0.9.1"
REPO = {"id": 17}
RUN_REPO = {"repository": REPO, "head_repository": REPO}
SUCCESS = {"status": "completed", "conclusion": "success"}


def ci(sha, **overrides):
    return {
        **RUN_REPO,
        **SUCCESS,
        "path": ".github/workflows/ci-python.yml",
        "event": "push",
        "head_branch": "main",
        "head_sha": sha,
        "id": 99,
        "run_attempt": 2,
        "html_url": "https://example.org/runs/99",
        **overrides,
    }


def merged_history(evidence, intervening):
    git("switch", "-qc", "release/python")
    candidate.prepare(evidence, response(evidence), version=TAG[8:])
    head = commit("Prepare release", {})
    git("switch", "-q", "main")
    commit("Intervening change", {intervening: "changed"})
    git("merge", "--no-ff", "-qm", "Merge release", head)
    sha = git("rev-parse", "HEAD").strip()
    # Test an advanced main without ever checking out the new tip in the workflow.
    tip = commit("Later", {"src/new.py": "later"})
    git("update-ref", "refs/remotes/origin/main", tip)
    git("switch", "--detach", "-q", sha)
    digest = hashlib.sha256(Path(candidate.RECORD).read_bytes()).hexdigest()
    blobs = git("rev-parse", *(f"{head}:{p}" for p in candidate.PATHS)).splitlines()
    files = [{"filename": p, "sha": blob} for p, blob in zip(candidate.PATHS, blobs, strict=True)]
    return sha, tip, head, digest, files


def merge_service(monkeypatch, tmp_path, sha, tip, head, digest, files):
    pr = {
        "number": 12,
        "merged": True,
        "merge_commit_sha": sha,
        "commits": 1,
        "base": {"ref": "main", "repo": REPO},
        "head": {"ref": "release/python", "repo": REPO, "sha": head},
        "changed_files": len(candidate.PATHS),
        "body": f"<!-- python-release:{digest} -->\n",
    }
    state = SimpleNamespace(
        pr=pr,
        sha=sha,
        tip=tip,
        refs=[],
        jobs=[],
        runs=[ci(sha)],
        ci_totals={},
        writes=[],
        files=files,
        event={"number": 12, "action": "closed", "pull_request": copy.deepcopy(pr)},
        inputs={"pr": "12", "tag": TAG, "sha": sha, "merge_run": "42", "tag_attempt": "1"},
        run={
            **RUN_REPO,
            "id": 42,
            "run_attempt": 1,
            "head_sha": head,
            "event": "pull_request",
            "path": ".github/workflows/merge-python.yml",
        },
    )

    def fake(path, data=None):
        if data:
            state.writes.append((path, data))
            if path == "git/refs":
                assert not state.refs
                state.refs.append(
                    {"ref": data["ref"], "object": {"type": "commit", "sha": data["sha"]}}
                )
            if path == "actions/workflows/ci-python.yml/dispatches":
                state.runs.append(ci(sha, event="workflow_dispatch", head_branch=TAG))
                return {"workflow_run_id": 99}
            return {}
        prefix = f"actions/workflows/ci-python.yml/runs?head_sha={sha}&per_page=100&page="
        if path.startswith(prefix):
            page = int(path.removeprefix(prefix))
            return {
                "total_count": state.ci_totals.get(page, len(state.runs)),
                "workflow_runs": state.runs[(page - 1) * 100 : page * 100],
            }
        return {
            "pulls/12": pr,
            "pulls/12/files": state.files,
            "actions/runs/42": state.run,
            "actions/runs/42/attempts/1/jobs": {"jobs": state.jobs},
            "actions/runs/42/attempts/2/jobs": {"jobs": []},
            f"git/matching-refs/tags/{TAG}": state.refs,
        }[path]

    monkeypatch.setattr(github_api, "request", fake)
    monkeypatch.setattr(gate.time, "sleep", lambda _: None)
    monkeypatch.setenv("GITHUB_RUN_ID", "42")
    monkeypatch.setenv("GITHUB_REF", "refs/tags/" + TAG)
    monkeypatch.setenv("GITHUB_SHA", sha)
    monkeypatch.setenv("GITHUB_EVENT_NAME", "workflow_dispatch")
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "output"))
    return state


@pytest.fixture
def remote(monkeypatch, tmp_path, request):
    monkeypatch.setattr(gate, "reviewed", lambda *_: TAG)
    files = getattr(request, "param", [])
    return merge_service(monkeypatch, tmp_path, "1" * 40, "2" * 40, "3" * 40, "4" * 64, files)


@pytest.fixture
def reviewed_remote(monkeypatch, tmp_path, history, request):
    return merge_service(monkeypatch, tmp_path, *merged_history(history, request.param))


def created(state):
    gate.merge("create", state.event, 17)
    state.jobs.append({**SUCCESS, "name": f"Create {TAG} for PR 12 at {state.sha}"})


def test_tag_dispatch_and_publisher_recheck(remote):
    gate.merge("inspect", remote.event, 17)
    created(remote)
    gate.merge("dispatch", remote.event, 17)
    assert remote.writes == [
        ("git/refs", {"ref": "refs/tags/" + TAG, "sha": remote.sha}),
        ("actions/workflows/publish-python.yml/dispatches", {"ref": TAG, "inputs": remote.inputs}),
    ]
    verified = gate.validate(remote.inputs, 17)
    assert verified["version"] == "0.9.1"
    assert verified["ci"] == {"id": 99, "run_attempt": 2, "html_url": "https://example.org/runs/99"}
    remote.runs[0]["conclusion"] = "cancelled"
    with pytest.raises(ValueError, match="successful Python CI"):
        gate.validate(remote.inputs, 17)


def test_retry_after_interrupted_dispatch_requires_original_proof(remote, tmp_path):
    created(remote)
    remote.run["run_attempt"] = 2
    gate.merge("inspect", remote.event, 17)
    assert "create=false" in (tmp_path / "output").read_text()
    gate.merge("dispatch", remote.event, 17)
    assert remote.writes[-1][1]["inputs"] == remote.inputs
    assert len(remote.writes) == 2
    with pytest.raises(ValueError, match="unexpected merge operation"):
        gate.merge("create", remote.event, 17)
    remote.jobs.clear()
    with pytest.raises(ValueError, match="evidence"):
        gate.merge("inspect", remote.event, 17)
    with pytest.raises(ValueError, match="unproven"):
        gate.validate(remote.inputs, 17)


def test_manual_tag_and_wrong_sha(remote):
    target = {"type": "commit", "sha": remote.sha}
    remote.refs.append({"ref": "refs/tags/" + TAG, "object": target})
    with pytest.raises(ValueError, match="evidence"):
        gate.merge("create", remote.event, 17)
    target["sha"] = remote.tip
    with pytest.raises(ValueError, match="conflicting"):
        gate.merge("inspect", remote.event, 17)
    assert not remote.writes


def test_ordinary_events_do_nothing(monkeypatch):
    monkeypatch.setattr(github_api, "request", lambda *_: pytest.fail("unexpected API call"))
    base = {"ref": "main", "repo": REPO}
    head = {"ref": "release/python", "repo": REPO}
    for change in (
        {"merged": False},
        {"base": dict(base, ref="other")},
        {"head": dict(head, ref="anything")},
        {"head": dict(head, repo={"id": 18})},
        {"body": "Python release"},
    ):
        pr = {
            "merged": True,
            "base": base,
            "head": head,
            "body": "<!-- python-release:abc -->",
            **change,
        }
        gate.merge("inspect", {"action": "closed", "pull_request": pr}, 17)


@pytest.mark.parametrize("reviewed_remote", ["src/drift.py"], indirect=True)
def test_stale_review(reviewed_remote):
    with pytest.raises(ValueError, match="relevant main drift"):
        gate.merge("inspect", reviewed_remote.event, 17)
    assert not reviewed_remote.writes


@pytest.mark.parametrize("reviewed_remote", ["typescript/a.ts"], indirect=True)
def test_wrong_result_or_reviewed_content(reviewed_remote):
    gate.merge("inspect", reviewed_remote.event, 17)
    reviewed_remote.files[-1]["sha"] = "a" * 40
    with pytest.raises(ValueError, match="merged files"):
        gate.merge("inspect", reviewed_remote.event, 17)
    reviewed_remote.pr["body"] = "<!-- python-release:lookalike -->"
    with pytest.raises(ValueError, match="review its record"):
        gate.merge("inspect", reviewed_remote.event, 17)
    reviewed_remote.pr["merge_commit_sha"] = reviewed_remote.tip
    with pytest.raises(ValueError, match="merged into main"):
        gate.merge("inspect", reviewed_remote.event, 17)
    assert not reviewed_remote.writes


def test_fallback_only_for_missing_exact_ci(remote):
    created(remote)
    remote.runs = [
        ci(remote.tip, id=1),
        ci(remote.pr["head"]["sha"], id=2, event="pull_request"),
        ci(remote.sha, id=3, head_branch="other"),
        ci(remote.sha, id=4, path=".github/workflows/other.yml"),
        ci(remote.sha, id=5, head_repository={"id": 18}),
    ]
    gate.merge("dispatch", remote.event, 17)
    assert remote.writes[1] == ("actions/workflows/ci-python.yml/dispatches", {"ref": TAG})
    assert remote.writes[2][1]["inputs"] == remote.inputs
    assert gate.validate(remote.inputs, 17)["sha"] == remote.sha


@pytest.mark.parametrize(
    "totals, unrelated_ids",
    [
        pytest.param({1: 2}, [], id="truncated-success"),
        pytest.param({1: 0}, [], id="extra-result"),
        pytest.param({1: 102, 2: 102}, range(100, 200), id="truncated-last-page"),
        pytest.param({1: 102, 2: 101}, range(100, 200), id="changed-count"),
        pytest.param({}, [100, 100], id="duplicate-on-page"),
        pytest.param({}, [*range(100, 199), 100], id="duplicate-across-pages"),
        pytest.param({}, [None], id="invalid-id"),
        pytest.param({}, range(100, 1100), id="over-limit"),
    ],
)
def test_invalid_ci_pages_block_dispatch_and_validation(remote, totals, unrelated_ids):
    created(remote)
    remote.writes.clear()
    remote.ci_totals = totals
    remote.runs.extend(ci(remote.sha, id=i, event="pull_request") for i in unrelated_ids)
    with pytest.raises(ValueError, match="Python CI"):
        gate.merge("dispatch", remote.event, 17)
    with pytest.raises(ValueError, match="Python CI"):
        gate.validate(remote.inputs, 17)
    assert not remote.writes


def test_incomplete_ci_cannot_trigger_fallback(remote):
    remote.runs.clear()
    remote.ci_totals = {1: 1}
    with pytest.raises(ValueError, match="Python CI"):
        gate.wait_ci(17, TAG, remote.sha)
    assert not remote.writes


def test_complete_ci_pages_require_one_eligible_run(remote):
    remote.runs = [ci(remote.sha, id=i, event="pull_request") for i in range(100, 1100)]
    assert gate.ci_run(17, TAG, remote.sha) is None
    remote.runs[-1] = ci(remote.sha)
    assert gate.wait_ci(17, TAG, remote.sha) == remote.runs[-1]
    remote.runs[0] = ci(remote.sha, id=100)
    with pytest.raises(ValueError, match="ambiguous"):
        gate.wait_ci(17, TAG, remote.sha)
    assert not remote.writes


def test_failed_pending_ambiguous_ci_cannot_authorize(remote):
    for changes in ({"conclusion": "failure"}, {"conclusion": "cancelled"}, {"status": "queued"}):
        remote.runs = [ci(remote.sha, **changes)]
        with pytest.raises(ValueError, match="Python CI"):
            gate.wait_ci(17, TAG, remote.sha)
    remote.runs.append(ci(remote.sha, id=100))
    with pytest.raises(ValueError, match="ambiguous"):
        gate.wait_ci(17, TAG, remote.sha)
    assert not remote.writes


def test_dispatch_must_be_on_the_verified_tag_and_merge(remote, monkeypatch):
    created(remote)
    for key, value in (
        ("GITHUB_EVENT_NAME", "push"),
        ("GITHUB_REF", "refs/heads/main"),
        ("GITHUB_SHA", remote.tip),
    ):
        with monkeypatch.context() as patch:
            patch.setenv(key, value)
            with pytest.raises(ValueError, match="unproven"):
                gate.validate(remote.inputs, 17)
    remote.run["head_sha"] = remote.tip
    with pytest.raises(ValueError, match="wrong merge workflow"):
        gate.validate(remote.inputs, 17)
