"""Exercise publish-python.yml's job boundaries without publishing or calling live APIs."""

import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

from scripts.python_release import github_release
from scripts.python_release import publish as pub

from .test_distributions import ABSENT, get
from .test_distributions import index as pypi_index
from .test_github_release import NOTES, URL, GitHub
from .test_merge_gate import RUN_REPO, TAG, created, remote

FILES = {
    name: hashlib.sha256(name.encode()).hexdigest() for name in pub.distributions.filenames(TAG[8:])
}
REVIEW = {
    "state": "approved",
    "environments": [{"name": "pypi", "id": 99}],
    "user": {"type": "User", "login": "maintainer", "id": 8},
}


def index(files=FILES):
    return pypi_index(files, version=TAG[8:])


def test_workflow_boundaries():
    path = Path(__file__).parents[2] / pub.WORKFLOW
    workflow = yaml.safe_load(path.read_text())
    assert list(workflow[True]) == ["workflow_dispatch"]
    assert workflow["permissions"] == {}
    assert workflow["concurrency"] == {
        "group": "python-publish-${{ github.ref }}",
        "cancel-in-progress": False,
    }
    jobs = workflow["jobs"]
    for name, job in jobs.items():
        if name != "upload":
            assert "environment" not in job and "id-token" not in job["permissions"]
    upload = jobs["upload"]
    assert upload["permissions"] == {
        "actions": "read",
        "contents": "read",
        "pull-requests": "read",
        "id-token": "write",
    }
    assert upload["environment"]["name"] == "pypi"
    assert "checkout" not in str(upload) and "OPENAI" not in str(upload)
    assert (
        "github.run_attempt == '1'" in upload["if"] and "inputs.mode == 'publish'" in upload["if"]
    )
    assert upload["steps"][-1]["uses"] == "pypa/gh-action-pypi-publish@release/v1"
    assert upload["steps"][-1]["with"]["attestations"]
    assert (
        "!cancelled()" in jobs["verify"]["if"] and "needs.upload.result" not in jobs["verify"]["if"]
    )
    for job, other, excluded in (
        ("docs", "github-release", "github"),
        ("github-release", "docs", "docs"),
    ):
        assert "verify" in jobs[job]["needs"] and other not in jobs[job]["needs"]
        assert jobs[job]["if"] == (
            f"!cancelled() && needs.verify.result == 'success' && inputs.mode != '{excluded}'"
        )
    assert jobs["docs"]["with"]["run_id"] == "${{ needs.prepare.outputs.original }}"


@pytest.fixture
def publisher(tmp_path, monkeypatch, request):
    merge = request.getfixturevalue("remote")
    lookup = request.getfixturevalue("get")
    created(merge)
    if merge.files:
        # The rehearsal supplies a real candidate checkout and exercises the dispatch.
        pub.gate.merge("dispatch", merge.event, 17)
        assert merge.writes[-1] == (
            "actions/workflows/publish-python.yml/dispatches",
            {"ref": TAG, "inputs": merge.inputs},
        )
        monkeypatch.setattr(pub.distributions, "ROOT", Path.cwd())
    else:
        monkeypatch.chdir(tmp_path)
        Path(pub.candidate.NOTES).parent.mkdir(parents=True)
        Path(pub.candidate.NOTES).write_text("Approved notes")
        Path(pub.candidate.RECORD).write_text("prepared")
        merge.pr["body"] = f"<!-- python-release:{pub.candidate.digest('prepared')} -->"
    event = {"repository": {"id": 17, "full_name": pub.gate.REPOSITORY}, "inputs": merge.inputs}
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(tmp_path / "event"))
    monkeypatch.setenv("GITHUB_REPOSITORY_ID", "17")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary"))
    lookup.return_value = ABSENT
    state = SimpleNamespace(
        inputs=merge.inputs,
        get=lookup,
        builds=[],
        jobs={},
        artifacts={},
        reviews={},
        archives={},
        summary=tmp_path / "summary",
        output=tmp_path / "output",
        environment={
            "id": 99,
            "name": "pypi",
            "can_admins_bypass": False,
            "protection_rules": [
                {
                    "type": "required_reviewers",
                    "prevent_self_review": False,
                    "reviewers": [{"type": "User"}],
                }
            ],
            "deployment_branch_policy": {
                "protected_branches": False,
                "custom_branch_policies": True,
            },
        },
        policy={"type": "tag", "name": "python-v*"},
    )
    gate_api = pub.gate.api

    def api(path):
        if path == "environments/pypi":
            return state.environment
        if path == "environments/pypi/deployment-branch-policies":
            return {"total_count": 1, "branch_policies": [state.policy]}
        if path.startswith("actions/workflows/publish-python.yml/runs?"):
            runs = [
                {
                    "id": int(n),
                    "run_number": int(n),
                    "head_branch": TAG,
                    "event": "workflow_dispatch",
                }
                for n in state.jobs
            ]
            return {"workflow_runs": runs, "total_count": len(runs)}
        if path.startswith("actions/runs/") and not path.startswith("actions/runs/42"):
            _, _, number, tail = path.split("/", 3)
            if tail == "attempts/1":
                return dict(
                    RUN_REPO,
                    path=pub.WORKFLOW,
                    head_sha=merge.sha,
                    head_branch=TAG,
                    event="workflow_dispatch",
                    run_attempt=1,
                    id=int(number),
                )
            if tail == "attempts/1/jobs":
                return {"jobs": state.jobs[number]}
            if tail == "approvals":
                return state.reviews.get(number, [])
            if tail.startswith("artifacts?name="):
                values = state.artifacts.get((number, tail.split("=")[1]), [])
                return {"artifacts": values, "total_count": len(values)}
        return gate_api(path)

    monkeypatch.setattr(pub.gate, "api", api)
    monkeypatch.setattr(
        pub,
        "subprocess",
        SimpleNamespace(check_output=lambda args: state.archives[int(args[-1].split("/")[-2])]),
    )

    real_build = pub.distributions.build

    def build(dist, **identity):
        state.builds.append(identity)
        if merge.files:
            return real_build(dist, **identity)
        dist.mkdir(parents=True)
        for f in FILES:
            (dist / f).write_bytes(f.encode())
        return dict(identity, files=FILES)

    monkeypatch.setattr(pub.distributions, "build", build)

    def save(run, name, paths):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            for path in paths:
                archive.write(path, path.relative_to(state.directory))
        data = buffer.getvalue()
        item = {
            "name": name,
            "expired": False,
            "expires_at": "2099-01-01T00:00:00Z",
            "digest": "sha256:" + hashlib.sha256(data).hexdigest(),
            "id": len(state.archives) + 1,
        }
        state.artifacts[run, name] = [item]
        state.archives[item["id"]] = data
        return item

    def invoke(command, run="10"):
        state.jobs.setdefault(run, [])
        if command != "before-upload":
            state.directory = tmp_path / str(len(list(tmp_path.iterdir()))) / "release"
        monkeypatch.setenv("RUNNER_TEMP", str(state.directory.parent))
        monkeypatch.setenv("GITHUB_RUN_ID", run)
        (tmp_path / "event").write_text(json.dumps(event))
        state.output.write_text("")
        monkeypatch.setattr(sys, "argv", ["publish", command])
        pub.main()
        values = dict(line.split("=", 1) for line in state.output.read_text().splitlines())
        if command == "prepare":
            monkeypatch.setenv("ORIGINAL", values["original"])
            monkeypatch.setenv("UPLOAD_RUN", values["previous"])
            if "retain" in values:
                state.bundle = state.directory
                state.original = save(run, "python-release-" + TAG, state.directory.rglob("*"))
                state.jobs[run].append(
                    {
                        "name": "Prepare",
                        "steps": [{"name": "Retain release", "conclusion": "success"}],
                    }
                )
        elif command == "inspect":
            monkeypatch.setenv("UPLOAD_RUN", values["upload_run"])
            monkeypatch.setenv("SOURCE", values.get("source", ""))
        elif command == "approve":
            save(run, pub.RECEIPT, [state.directory / "receipt.json"])
        return values

    state.save = save
    state.invoke = invoke
    return state


def attempt(p, run="10", conclusion="failure"):
    p.invoke("prepare", run)
    assert p.invoke("inspect", run)["upload"] == "true"
    p.reviews[run] = [REVIEW]
    p.invoke("approve", run)
    p.invoke("before-upload", run)
    p.jobs[run].append(
        {
            "name": "Upload",
            "steps": [{"name": "Publish to PyPI", "started_at": "today", "conclusion": conclusion}],
        }
    )


def test_unsupported_dispatch_and_wrong_tag(publisher, monkeypatch):
    p = publisher
    p.inputs["mode"] = "invalid"
    with pytest.raises(ValueError, match="Unsupported"):
        p.invoke("prepare")
    p.inputs.pop("mode")
    monkeypatch.setenv("GITHUB_REF", "refs/heads/main")
    with pytest.raises(ValueError, match="Unsupported"):
        p.invoke("prepare")
    monkeypatch.setenv("GITHUB_REF", "refs/tags/" + TAG)
    p.inputs["tag_attempt"] = "3"
    with pytest.raises(ValueError, match="unproven"):
        p.invoke("prepare")
    assert not p.builds


def test_protections_rechecked_and_approval_mandatory(publisher, monkeypatch):
    p = publisher
    p.invoke("prepare")
    p.policy["type"] = "branch"
    with pytest.raises(ValueError, match="Require pypi"):
        p.invoke("inspect")
    p.policy["type"] = "tag"
    p.invoke("inspect")
    summary = p.summary.read_text()
    for item in (TAG, "Approved notes", "Python CI", p.inputs["sha"], *FILES, *FILES.values()):
        assert item in summary
    p.environment["can_admins_bypass"] = True
    with pytest.raises(ValueError, match="Require pypi"):
        p.invoke("approve")
    p.environment["can_admins_bypass"] = False
    for reviews in (
        [],
        [dict(REVIEW, state="rejected")],
        [REVIEW, REVIEW],
        [dict(REVIEW, environments=[])],
    ):
        p.reviews["10"] = reviews
        with pytest.raises(ValueError, match="approval"):
            p.invoke("approve")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "2")
    with pytest.raises(ValueError, match="new dispatch"):
        p.invoke("approve")
    monkeypatch.setenv("UPLOAD_RUN", "")
    with pytest.raises(ValueError, match="fresh approval"):
        p.invoke("inspect")
    assert not p.output.read_text()


def test_expired_or_changed_original(publisher):
    p = publisher
    p.invoke("prepare")
    p.original["expired"] = True
    with pytest.raises(ValueError, match="Expected available"):
        p.invoke("inspect")
    p.original["expired"] = False
    p.archives[1] += b"changed"
    with pytest.raises(ValueError, match="Expected artifact"):
        p.invoke("inspect")
    p.artifacts.clear()
    assert p.invoke("prepare", "11")["original"] == "10"
    with pytest.raises(ValueError, match="found 0"):
        p.invoke("inspect", "11")
    assert len(p.builds) == 1


def test_restore_rejects_mismatched_notes_digest(publisher, monkeypatch):
    build = pub.distributions.build

    def mismatched_build(dist, **identity):
        return dict(build(dist, **identity), notes_sha256="c" * 64)

    monkeypatch.setattr(pub.distributions, "build", mismatched_build)
    publisher.invoke("prepare")
    with pytest.raises(ValueError, match="in original run"):
        publisher.invoke("inspect")


def test_failed_upload_retry_requires_fresh_approval(publisher):
    p = publisher
    attempt(p)
    p.inputs["mode"] = "docs"
    p.invoke("prepare", "11")
    with pytest.raises(ValueError, match="absent"):
        p.invoke("inspect", "11")
    p.inputs["mode"] = "publish"
    p.invoke("prepare", "12")
    p.invoke("inspect", "12")
    with pytest.raises(ValueError, match="approval"):
        p.invoke("approve", "12")
    p.reviews["12"] = [REVIEW]
    p.invoke("approve", "12")
    p.get.return_value = index()
    with pytest.raises(ValueError, match="match"):
        p.invoke("before-upload", "12")
    assert len(p.builds) == 1


@pytest.mark.parametrize(
    "observed",
    [
        index(dict(list(FILES.items())[:1])),
        index(dict.fromkeys(FILES, "b" * 64)),
        index(dict(FILES, extra="c" * 64)),
        (500, b""),
    ],
)
def test_incomplete_or_uncertain_state_blocks_resume(publisher, observed):
    p = publisher
    attempt(p)
    p.get.return_value = observed
    with pytest.raises(ValueError, match="expected.*observed"):
        p.invoke("verify")
    p.invoke("prepare", "11")
    with pytest.raises(ValueError, match="expected.*observed"):
        p.invoke("inspect", "11")
    assert len(p.builds) == 1


def test_match_without_evidence_stops(publisher):
    p = publisher
    p.get.return_value = index()
    with pytest.raises(ValueError, match="Missing original"):
        p.invoke("prepare")
    assert not p.builds
    p.get.return_value = ABSENT
    attempt(p)
    p.get.return_value = index()
    p.reviews.clear()
    with pytest.raises(ValueError, match="approval"):
        p.invoke("verify")
    p.reviews["10"] = [REVIEW]
    p.jobs["10"][1]["steps"][0]["conclusion"] = "skipped"
    with pytest.raises(ValueError, match="approved upload step"):
        p.invoke("verify")


@pytest.mark.parametrize("command", ["verify", "github"])
def test_absent_files_cannot_request_upload_or_complete(publisher, monkeypatch, command):
    p = publisher
    attempt(p)
    monkeypatch.setattr(github_release, "finish", lambda *_: pytest.fail("premature write"))
    with pytest.raises(ValueError, match="unknown"):
        p.invoke(command)
    assert not p.output.read_text()


@pytest.mark.parametrize("mode", ["publish", "github", "docs"])
def test_completion_requires_original_receipt(publisher, monkeypatch, mode):
    p = publisher
    attempt(p, conclusion="success")
    p.inputs["mode"] = mode
    p.get.return_value = index()
    assert p.invoke("prepare", "11") == {"original": "10", "previous": "10"}
    monkeypatch.setattr(github_release, "finish", lambda *_: pytest.fail("premature write"))
    commands = ["inspect", "verify"]
    if mode != "docs":
        commands.append("github")

    receipt = p.artifacts.pop(("10", pub.RECEIPT))
    for command in commands:
        with pytest.raises(ValueError, match="Expected one python-approval"):
            p.invoke(command, "11")
        assert not p.output.read_text()

    p.artifacts["10", pub.RECEIPT] = receipt
    p.reviews["10"] = [dict(REVIEW, user=dict(REVIEW["user"], id=99))]
    for command in commands:
        with pytest.raises(ValueError, match="Expected approval receipt"):
            p.invoke(command, "11")
        assert not p.output.read_text()

    p.reviews["10"] = [REVIEW]
    assert p.invoke("inspect", "11") == {"upload_run": "10"}
    p.invoke("verify", "11")
    assert len(p.builds) == 1


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ("file", "Expected .*found"),
        ("record", "in original run"),
        ("notes", "Expected reviewed release"),
        ("blank", "Empty reviewed notes"),
        ("pypi", "expected.*observed"),
    ],
)
def test_github_rejects_changed_inputs(publisher, monkeypatch, change, error):
    p = publisher
    server = GitHub()
    monkeypatch.setattr(github_release, "_api", server)
    if change == "blank":
        Path(pub.candidate.NOTES).write_text("  \n")
    attempt(p, conclusion="success")
    p.get.return_value = index()
    if change in {"file", "record"}:
        p.directory = p.bundle
        if change == "file":
            (p.directory / "dist" / next(iter(FILES))).write_bytes(b"changed")
        else:
            path = p.directory / "record.json"
            path.write_text(json.dumps(dict(json.loads(path.read_text()), run_id="11")))
        p.save("10", p.original["name"], p.directory.rglob("*"))
    elif change == "notes":
        Path(pub.candidate.NOTES).write_text("Changed notes")
    elif change == "pypi":
        p.get.return_value = index(dict.fromkeys(FILES, "b" * 64))
    with pytest.raises(ValueError, match=error):
        p.invoke("github")
    assert not server.writes


def test_interrupted_upload_and_independent_completion(publisher, monkeypatch):
    p = publisher
    Path(pub.candidate.NOTES).write_bytes(NOTES.encode())
    attempt(p, conclusion="timed_out")
    p.get.return_value = index()
    p.invoke("verify")

    reconcile = Mock(wraps=pub.pypi.reconcile)
    monkeypatch.setattr(pub.pypi, "reconcile", reconcile)
    monkeypatch.setattr(github_release, "_api", Mock(side_effect=OSError("GitHub unavailable")))
    with pytest.raises(OSError, match="GitHub unavailable"):
        p.invoke("github")
    assert reconcile.call_count == 1

    server = GitHub()
    server.tags[TAG] = p.inputs["sha"]
    monkeypatch.setattr(github_release, "_api", server)
    for run, mode in (("11", "docs"), ("12", "github"), ("13", "publish")):
        p.inputs["mode"] = mode
        assert p.invoke("prepare", run) == {"original": "10", "previous": "10"}
        assert p.invoke("inspect", run) == {"upload_run": "10"}
        p.invoke("verify", run)
        if mode != "docs":
            reconcile.reset_mock()
            p.invoke("github", run)
            assert reconcile.call_count == 1
            assert reconcile.call_args.args[0]["run_id"] == "10"
            if run == "12":
                assert server.releases[0]["body"] == NOTES
                assert {
                    path.split("?name=")[1]: data
                    for _, path, data in server.writes
                    if "?name=" in path
                } == {name: name.encode() for name in FILES}
                server.writes.clear()
            else:
                assert not server.writes
    assert len(p.builds) == 1
    assert "attestations" in p.summary.read_text() and URL in p.summary.read_text()


def test_new_approval_preserves_build_after_upload_failure(publisher):
    p = publisher
    attempt(p)
    attempt(p, "11", "success")
    p.get.return_value = index()
    p.invoke("verify", "11")
    assert p.invoke("prepare", "12") == {"original": "10", "previous": "11"}
    assert p.invoke("inspect", "12") == {"upload_run": "11"}
    assert len(p.builds) == 1
    p.artifacts["11", pub.RECEIPT][0]["expired"] = True
    with pytest.raises(ValueError, match="Expected available python-approval"):
        p.invoke("verify", "12")
