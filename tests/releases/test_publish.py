"""Exercise publish-python.yml's job boundaries without publishing or calling live APIs."""

import hashlib
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

from scripts.python_release import github_api, github_release
from scripts.python_release import publish as pub

from . import test_distributions, test_merge_gate
from .test_distributions import ABSENT
from .test_distributions import index as pypi_index
from .test_github_release import NOTES, URL, GitHub
from .test_merge_gate import RUN_REPO, TAG, created

get = test_distributions.get
remote = test_merge_gate.remote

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


@pytest.fixture
def workflow():
    path = Path(__file__).parents[2] / pub.WORKFLOW
    return yaml.safe_load(path.read_text())


def test_workflow_boundaries(workflow):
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


def test_upload_import(workflow, tmp_path):
    steps = workflow["jobs"]["upload"]["steps"]
    commands = "\n".join(step.get("run", "") for step in steps)
    (modules,) = re.findall(r"^for module in (.+); do$", commands, re.MULTILINE)
    package = tmp_path / "scripts/python_release"
    package.mkdir(parents=True)
    for module in modules.split():
        shutil.copy(Path(pub.__file__).with_name(f"{module}.py"), package)

    probe = """
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
import scripts.python_release.publish as publish
assert Path(publish.__file__) == Path.cwd() / "scripts/python_release/publish.py"
"""
    subprocess.run([sys.executable, "-I", "-S", "-c", probe], cwd=tmp_path, check=True)


def simulated_build(dist, **identity):
    dist.mkdir(parents=True)
    for name in FILES:
        (dist / name).write_bytes(name.encode())
    return dict(identity, files=FILES)


@pytest.fixture
def simulated_publisher(tmp_path, monkeypatch, remote, get):
    checkout = tmp_path / "checkout"
    notes = checkout / pub.candidate.NOTES
    notes.parent.mkdir(parents=True)
    notes.write_text("Approved notes")
    (checkout / pub.candidate.RECORD).write_text("prepared")
    remote.pr["body"] = f"<!-- python-release:{pub.candidate.digest('prepared')} -->"
    created(remote)
    return publisher_harness(checkout, remote, simulated_build, tmp_path, monkeypatch, get)


def publisher_harness(checkout, merge, build, tmp_path, monkeypatch, lookup):
    monkeypatch.chdir(checkout)
    event = {"repository": {"id": 17, "full_name": github_api.REPOSITORY}, "inputs": merge.inputs}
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
        prepared={},
        inspected={},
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
    gate_api = github_api.request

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
                return {"jobs": state.jobs[number], "total_count": len(state.jobs[number])}
            if tail == "approvals":
                return state.reviews.get(number, [])
            if tail.startswith("artifacts?name="):
                values = state.artifacts.get((number, tail.split("=")[1]), [])
                return {"artifacts": values, "total_count": len(values)}
        return gate_api(path)

    monkeypatch.setattr(github_api, "request", api)
    monkeypatch.setattr(
        pub,
        "subprocess",
        SimpleNamespace(check_output=lambda args: state.archives[int(args[-1].split("/")[-2])]),
    )

    def recorded_build(dist, **identity):
        state.builds.append(identity)
        return build(dist, **identity)

    monkeypatch.setattr(pub.distributions, "build", recorded_build)

    def save(run, name, directory, paths):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            for path in paths:
                archive.write(path, path.relative_to(directory))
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

    def workspace(run, job):
        return Path(tempfile.mkdtemp(prefix=f"{run}-{job}-", dir=tmp_path)) / "release"

    def invoke(command, run, directory, **env):
        event_path = directory.parent / "event"
        event_path.write_text(json.dumps(event))
        state.output = directory.parent / "output"
        state.output.write_text("")
        with monkeypatch.context() as patch:
            patch.setenv("RUNNER_TEMP", str(directory.parent))
            patch.setenv("GITHUB_RUN_ID", run)
            patch.setenv("GITHUB_EVENT_PATH", str(event_path))
            patch.setenv("GITHUB_OUTPUT", str(state.output))
            for name, value in env.items():
                patch.setenv(name, value)
            patch.setattr(sys, "argv", ["publish", command])
            pub.main()
        return dict(line.split("=", 1) for line in state.output.read_text().splitlines())

    def prepare(run):
        state.jobs.setdefault(run, [])
        directory = workspace(run, "prepare")
        values = invoke("prepare", run, directory)
        if values.get("retain") == "true":
            state.bundle = directory
            state.original = save(run, "python-release-" + TAG, directory, directory.rglob("*"))
            state.jobs[run].append(
                {"name": "Prepare", "steps": [{"name": "Retain release", "conclusion": "success"}]}
            )
        state.prepared[run] = values
        return values

    def inspect(run):
        prepared = state.prepared[run]
        values = invoke(
            "inspect",
            run,
            workspace(run, "inspect"),
            ORIGINAL=prepared["original"],
            UPLOAD_RUN=prepared["previous"],
        )
        state.inspected[run] = values
        return values

    def approve(run):
        directory = workspace(run, "upload")
        invoke("approve", run, directory, SOURCE=state.inspected[run]["source"])
        save(run, pub.RECEIPT, directory, [directory / "receipt.json"])
        return directory

    def before_upload(run, directory):
        invoke("before-upload", run, directory)

    def complete(command, run):
        return invoke(
            command,
            run,
            workspace(run, command),
            ORIGINAL=state.prepared[run]["original"],
            UPLOAD_RUN=state.inspected[run]["upload_run"],
        )

    state.invoke = invoke
    state.save = save
    state.prepare = prepare
    state.inspect = inspect
    state.approve = approve
    state.before_upload = before_upload
    state.complete = complete
    return state


def attempt(p, run, conclusion="failure"):
    p.prepare(run)
    assert p.inspect(run)["upload"] == "true"
    p.reviews[run] = [REVIEW]
    directory = p.approve(run)
    p.before_upload(run, directory)
    p.jobs[run].append(
        {
            "name": "Upload",
            "steps": [{"name": "Publish to PyPI", "started_at": "today", "conclusion": conclusion}],
        }
    )


@pytest.mark.parametrize(
    "remote", [[], [{"filename": "pyproject.toml"}]], ids=["empty", "nonempty"], indirect=True
)
def test_fake_pr_files_do_not_change_simulated_build(simulated_publisher, remote):
    p = simulated_publisher
    p.prepare("10")
    assert len(p.builds) == 1
    assert {path.name: path.read_bytes() for path in (p.bundle / "dist").iterdir()} == {
        name: name.encode() for name in FILES
    }
    assert [path for path, _ in remote.writes] == ["git/refs"]


def test_before_upload_checks_original_bytes_in_approved_workspace(
    simulated_publisher, monkeypatch
):
    p = simulated_publisher
    p.prepare("10")
    shutil.rmtree(p.bundle)
    assert p.inspect("10")["upload"] == "true"
    p.reviews["10"] = [REVIEW]
    approved = p.approve("10")
    assert approved != p.bundle
    assert ("10", pub.RECEIPT) in p.artifacts

    verify_files = Mock(wraps=pub.distributions.verify_files)
    monkeypatch.setattr(pub.distributions, "verify_files", verify_files)
    p.before_upload("10", approved)
    dist, record = verify_files.call_args.args
    verify_files.assert_called_once()
    assert dist == approved / "dist"
    assert record["files"] == FILES
    assert {path.name: path.read_bytes() for path in dist.iterdir()} == {
        name: name.encode() for name in FILES
    }

    (dist / next(iter(FILES))).write_bytes(b"changed after approval")
    with pytest.raises(ValueError, match="Expected .*found"):
        p.before_upload("10", approved)
    assert [job["name"] for job in p.jobs["10"]] == ["Prepare"]


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("approve", ["approve"]),
        ("before-upload", ["verify_files", "reconcile", "require_state"]),
        ("prepare", ["validate", "prepare"]),
        ("inspect", ["validate", "reviewed_build", "inspect"]),
        ("verify", ["validate", "reviewed_build", "verify"]),
        ("github", ["validate", "reviewed_build", "verify", "finish"]),
    ],
)
def test_publisher_routing(simulated_publisher, monkeypatch, tmp_path, command, expected):
    p = simulated_publisher
    directory = tmp_path / "release"
    directory.mkdir()
    (directory / "record.json").write_text("{}")
    for name in ("SOURCE", "ORIGINAL", "UPLOAD_RUN"):
        monkeypatch.delenv(name, raising=False)
    env = {}
    if command == "approve":
        env = {"SOURCE": "{}"}
    elif "reviewed_build" in expected:
        env = {"ORIGINAL": "10", "UPLOAD_RUN": "11"}

    calls = Mock()
    for name in ("approve", "require_state", "prepare", "reviewed_build", "inspect", "verify"):
        monkeypatch.setattr(pub, name, getattr(calls, name))
    monkeypatch.setattr(pub.gate, "validate", calls.validate)
    monkeypatch.setattr(pub.distributions, "verify_files", calls.verify_files)
    monkeypatch.setattr(pub.pypi, "reconcile", calls.reconcile)
    monkeypatch.setattr(github_release, "finish", calls.finish)
    calls.reviewed_build.return_value = ({}, NOTES, {})
    calls.finish.return_value = URL

    with monkeypatch.context() as patch:
        patch.setenv("GITHUB_SHA", "0" * 40)
        with pytest.raises(ValueError, match="Unsupported publisher dispatch"):
            p.invoke(command, "11", directory, **env)
        assert not calls.mock_calls and not p.output.read_text() and not p.summary.exists()

    p.invoke(command, "11", directory, **env)
    assert [name for name, _, _ in calls.mock_calls] == expected


def test_unknown_command_has_no_side_effects(simulated_publisher, monkeypatch, tmp_path):
    p = simulated_publisher
    calls = Mock()
    monkeypatch.setattr(pub.gate, "validate", calls.validate)
    monkeypatch.setattr(github_api, "request", calls.api)
    monkeypatch.setattr(pub, "reviewed_build", calls.reviewed_build)
    monkeypatch.setattr(github_release, "finish", calls.finish)
    directory = tmp_path / "release"
    with pytest.raises(ValueError, match="Unsupported publisher command"):
        p.invoke("unknown", "10", directory)
    assert not calls.mock_calls and not p.get.called
    assert not directory.exists() and not p.output.read_text() and not p.summary.exists()


def test_unsupported_dispatch_and_wrong_tag(simulated_publisher, monkeypatch):
    p = simulated_publisher
    p.inputs["mode"] = "invalid"
    with pytest.raises(ValueError, match="Unsupported"):
        p.prepare("10")
    p.inputs.pop("mode")
    monkeypatch.setenv("GITHUB_REF", "refs/heads/main")
    with pytest.raises(ValueError, match="Unsupported"):
        p.prepare("10")
    monkeypatch.setenv("GITHUB_REF", "refs/tags/" + TAG)
    p.inputs["tag_attempt"] = "3"
    with pytest.raises(ValueError, match="unproven"):
        p.prepare("10")
    assert not p.builds


def test_protections_rechecked_and_approval_mandatory(simulated_publisher, monkeypatch):
    p = simulated_publisher
    p.prepare("10")
    p.policy["type"] = "branch"
    with pytest.raises(ValueError, match="Require pypi"):
        p.inspect("10")
    p.policy["type"] = "tag"
    p.inspect("10")
    summary = p.summary.read_text()
    for item in (TAG, "Approved notes", "Python CI", p.inputs["sha"], *FILES, *FILES.values()):
        assert item in summary
    p.environment["can_admins_bypass"] = True
    with pytest.raises(ValueError, match="Require pypi"):
        p.approve("10")
    p.environment["can_admins_bypass"] = False
    for reviews in (
        [],
        [dict(REVIEW, state="rejected")],
        [REVIEW, REVIEW],
        [dict(REVIEW, environments=[])],
    ):
        p.reviews["10"] = reviews
        with pytest.raises(ValueError, match="approval"):
            p.approve("10")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "2")
    with pytest.raises(ValueError, match="new dispatch"):
        p.approve("10")
    with pytest.raises(ValueError, match="fresh approval"):
        p.inspect("10")
    assert not p.output.read_text()


@pytest.mark.parametrize("job", ["Prepare", "Upload"])
@pytest.mark.parametrize(
    "change",
    ["missing-steps", "renamed", "duplicate-step", "duplicate-job", "missing-conclusion"],
)
def test_ambiguous_publisher_history(simulated_publisher, job, change):
    p = simulated_publisher
    if job == "Prepare":
        p.prepare("10")
    else:
        attempt(p, "10")
    p.prepare("11")
    jobs = p.jobs["10"]
    target = jobs[-1]
    assert target["name"] == job
    steps = target["steps"]
    if change == "missing-steps":
        del target["steps"]
    elif change == "renamed":
        steps[0]["name"] = "Renamed"
    elif change == "duplicate-step":
        steps.append(steps[0])
    elif change == "duplicate-job":
        jobs.append(target)
    else:
        del steps[0]["conclusion"]

    # Both a new dispatch and an inspection prepared before the change must stop.
    for operation, run in ((p.prepare, "12"), (p.inspect, "11")):
        with pytest.raises(ValueError, match=f"run 10.*{job}.*manual"):
            operation(run)
        assert not p.output.read_text()
        assert len(p.builds) == 1


@pytest.mark.parametrize(
    "response",
    [
        pytest.param({"jobs": [], "total_count": 1}, id="truncated"),
        pytest.param({"total_count": 1}, id="missing-list"),
        pytest.param({"jobs": [{}], "total_count": 1}, id="missing-name"),
    ],
)
def test_incomplete_publisher_jobs(simulated_publisher, monkeypatch, response):
    p = simulated_publisher
    p.prepare("10")
    p.prepare("11")
    api = github_api.request

    def incomplete_jobs(path):
        if path == "actions/runs/10/attempts/1/jobs":
            return response
        return api(path)

    monkeypatch.setattr(github_api, "request", incomplete_jobs)
    for operation, run in ((p.prepare, "12"), (p.inspect, "11")):
        with pytest.raises(ValueError, match="run 10.*job.*manual"):
            operation(run)
        assert not p.output.read_text()
        assert len(p.builds) == 1


def test_skipped_work_and_duplicate_originals(simulated_publisher):
    p = simulated_publisher
    p.jobs["8"] = [{"name": name, "conclusion": "skipped"} for name in ("Prepare", "Upload")]
    p.jobs["9"] = [
        {"name": "Prepare", "steps": [{"name": "Retain release", "conclusion": "skipped"}]},
        {"name": "Upload", "steps": [{"name": "Publish to PyPI", "conclusion": "skipped"}]},
    ]
    assert p.prepare("10") == {"original": "10", "previous": "", "retain": "true"}
    assert p.prepare("11") == {"original": "10", "previous": ""}
    p.jobs["11"] = p.jobs["10"]
    with pytest.raises(ValueError, match="one original run.*10 and 11"):
        p.prepare("12")
    assert len(p.builds) == 1
    assert not p.output.read_text()


@pytest.mark.parametrize("conclusion", [None, "failure"])
def test_unconfirmed_retention_blocks_rebuild(simulated_publisher, conclusion):
    p = simulated_publisher
    p.prepare("10")
    p.jobs["10"][0]["steps"][0]["conclusion"] = conclusion
    with pytest.raises(ValueError, match="run 10.*Retain release.*manual"):
        p.prepare("11")
    assert not p.output.read_text()
    assert len(p.builds) == 1


def test_started_upload_requires_receipt_even_without_final_outcome(simulated_publisher):
    p = simulated_publisher
    attempt(p, "10", conclusion=None)
    assert p.prepare("11") == {"original": "10", "previous": "10"}
    del p.artifacts["10", pub.RECEIPT]
    with pytest.raises(ValueError, match="Expected one python-approval"):
        p.inspect("11")
    assert not p.output.read_text()
    del p.jobs["10"][-1]["steps"][0]["started_at"]
    with pytest.raises(ValueError, match="run 10.*Publish to PyPI.*manual"):
        p.prepare("12")
    assert not p.output.read_text()


def test_expired_or_changed_original(simulated_publisher):
    p = simulated_publisher
    p.prepare("10")
    p.original["expired"] = True
    with pytest.raises(ValueError, match="Expected available"):
        p.inspect("10")
    p.original["expired"] = False
    p.archives[1] += b"changed"
    with pytest.raises(ValueError, match="Expected artifact"):
        p.inspect("10")
    p.artifacts.clear()
    assert p.prepare("11")["original"] == "10"
    with pytest.raises(ValueError, match="found 0"):
        p.inspect("11")
    assert len(p.builds) == 1


def test_restore_rejects_mismatched_notes_digest(simulated_publisher, monkeypatch):
    build = pub.distributions.build

    def mismatched_build(dist, **identity):
        return dict(build(dist, **identity), notes_sha256="c" * 64)

    monkeypatch.setattr(pub.distributions, "build", mismatched_build)
    simulated_publisher.prepare("10")
    with pytest.raises(ValueError, match="in original run"):
        simulated_publisher.inspect("10")


def test_failed_upload_retry_requires_fresh_approval(simulated_publisher):
    p = simulated_publisher
    attempt(p, "10")
    p.inputs["mode"] = "docs"
    p.prepare("11")
    with pytest.raises(ValueError, match="absent"):
        p.inspect("11")
    p.inputs["mode"] = "publish"
    p.prepare("12")
    p.inspect("12")
    with pytest.raises(ValueError, match="approval"):
        p.approve("12")
    p.reviews["12"] = [REVIEW]
    directory = p.approve("12")
    p.get.return_value = index()
    with pytest.raises(ValueError, match="match"):
        p.before_upload("12", directory)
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
def test_incomplete_or_uncertain_state_blocks_resume(simulated_publisher, observed):
    p = simulated_publisher
    attempt(p, "10")
    p.get.return_value = observed
    with pytest.raises(ValueError, match="expected.*observed"):
        p.complete("verify", "10")
    p.prepare("11")
    with pytest.raises(ValueError, match="expected.*observed"):
        p.inspect("11")
    assert len(p.builds) == 1


def test_match_without_evidence_stops(simulated_publisher):
    p = simulated_publisher
    p.get.return_value = index()
    with pytest.raises(ValueError, match="Missing original"):
        p.prepare("10")
    assert not p.builds
    p.get.return_value = ABSENT
    attempt(p, "10")
    p.get.return_value = index()
    p.reviews.clear()
    with pytest.raises(ValueError, match="approval"):
        p.complete("verify", "10")
    p.reviews["10"] = [REVIEW]
    p.jobs["10"][1]["steps"][0]["conclusion"] = "skipped"
    with pytest.raises(ValueError, match="approved upload step"):
        p.complete("verify", "10")


@pytest.mark.parametrize("command", ["verify", "github"])
def test_absent_files_cannot_request_upload_or_complete(simulated_publisher, monkeypatch, command):
    p = simulated_publisher
    attempt(p, "10")
    monkeypatch.setattr(github_release, "finish", lambda *_: pytest.fail("premature write"))
    with pytest.raises(ValueError, match="unknown"):
        p.complete(command, "10")
    assert not p.output.read_text()


@pytest.mark.parametrize("mode", ["publish", "github", "docs"])
def test_completion_requires_original_receipt(simulated_publisher, monkeypatch, mode):
    p = simulated_publisher
    attempt(p, "10", conclusion="success")
    p.inputs["mode"] = mode
    p.get.return_value = index()
    assert p.prepare("11") == {"original": "10", "previous": "10"}
    monkeypatch.setattr(github_release, "finish", lambda *_: pytest.fail("premature write"))
    assert p.inspect("11") == {"upload_run": "10"}
    commands = ["verify"]
    if mode != "docs":
        commands.append("github")

    receipt = p.artifacts.pop(("10", pub.RECEIPT))
    with pytest.raises(ValueError, match="Expected one python-approval"):
        p.inspect("11")
    for command in commands:
        with pytest.raises(ValueError, match="Expected one python-approval"):
            p.complete(command, "11")
        assert not p.output.read_text()

    p.artifacts["10", pub.RECEIPT] = receipt
    p.reviews["10"] = [dict(REVIEW, user=dict(REVIEW["user"], id=99))]
    with pytest.raises(ValueError, match="Expected approval receipt"):
        p.inspect("11")
    for command in commands:
        with pytest.raises(ValueError, match="Expected approval receipt"):
            p.complete(command, "11")
        assert not p.output.read_text()

    p.reviews["10"] = [REVIEW]
    assert p.inspect("11") == {"upload_run": "10"}
    p.complete("verify", "11")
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
def test_github_rejects_changed_inputs(simulated_publisher, monkeypatch, change, error):
    p = simulated_publisher
    server = GitHub()
    monkeypatch.setattr(github_release, "_api", server)
    if change == "blank":
        Path(pub.candidate.NOTES).write_text("  \n")
    attempt(p, "10", conclusion="success")
    p.get.return_value = index()
    if change in {"file", "record"}:
        if change == "file":
            (p.bundle / "dist" / next(iter(FILES))).write_bytes(b"changed")
        else:
            path = p.bundle / "record.json"
            path.write_text(json.dumps(dict(json.loads(path.read_text()), run_id="11")))
        p.save("10", p.original["name"], p.bundle, p.bundle.rglob("*"))
    elif change == "notes":
        Path(pub.candidate.NOTES).write_text("Changed notes")
    elif change == "pypi":
        p.get.return_value = index(dict.fromkeys(FILES, "b" * 64))
    with pytest.raises(ValueError, match=error):
        p.complete("github", "10")
    assert not server.writes


def test_interrupted_upload_and_independent_completion(simulated_publisher, monkeypatch):
    p = simulated_publisher
    Path(pub.candidate.NOTES).write_bytes(NOTES.encode())
    attempt(p, "10", conclusion="timed_out")
    p.get.return_value = index()
    p.complete("verify", "10")

    reconcile = Mock(wraps=pub.pypi.reconcile)
    monkeypatch.setattr(pub.pypi, "reconcile", reconcile)
    monkeypatch.setattr(github_release, "_api", Mock(side_effect=OSError("GitHub unavailable")))
    with pytest.raises(OSError, match="GitHub unavailable"):
        p.complete("github", "10")
    assert reconcile.call_count == 1

    server = GitHub()
    server.tags[TAG] = p.inputs["sha"]
    monkeypatch.setattr(github_release, "_api", server)
    for run, mode in (("11", "docs"), ("12", "github"), ("13", "publish")):
        p.inputs["mode"] = mode
        assert p.prepare(run) == {"original": "10", "previous": "10"}
        assert p.inspect(run) == {"upload_run": "10"}
        p.complete("verify", run)
        if mode != "docs":
            reconcile.reset_mock()
            p.complete("github", run)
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


def test_new_approval_preserves_build_after_upload_failure(simulated_publisher):
    p = simulated_publisher
    attempt(p, "10")
    attempt(p, "11", "success")
    p.get.return_value = index()
    p.complete("verify", "11")
    assert p.prepare("12") == {"original": "10", "previous": "11"}
    assert p.inspect("12") == {"upload_run": "11"}
    assert len(p.builds) == 1
    p.artifacts["11", pub.RECEIPT][0]["expired"] = True
    with pytest.raises(ValueError, match="Expected available python-approval"):
        p.complete("verify", "12")
