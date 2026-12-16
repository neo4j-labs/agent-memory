"""Retain a reviewed build once and reconcile each approved publication attempt."""

import hashlib
import io
import json
import os
import subprocess
import sys
import zipfile
from datetime import UTC, datetime
from pathlib import Path

from . import candidate, distributions, github_api, pypi
from . import merge_gate as gate
from .evidence import REPO

WORKFLOW = ".github/workflows/publish-python.yml"
RECEIPT = "python-approval"
CHECKS = "Reviewed version and notes, exact commit CI, packaged README and both clean installs"


def report(text):
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a") as out:
        print(text, file=out)


def output(**values):
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as out:
        for key, value in values.items():
            print(f"{key}={value}", file=out)


def protections():
    env = github_api.request("environments/pypi")
    rules = [r for r in env["protection_rules"] if r["type"] == "required_reviewers"]
    policies = github_api.request("environments/pypi/deployment-branch-policies")
    if (
        env["name"] != "pypi"
        or env.get("can_admins_bypass") is not False
        or len(rules) != 1
        or not rules[0]["reviewers"]
        or rules[0]["prevent_self_review"] is not False
        or env["deployment_branch_policy"]
        != {"protected_branches": False, "custom_branch_policies": True}
        or policies["total_count"] != 1
        or [(p["type"], p["name"]) for p in policies["branch_policies"]] != [("tag", "python-v*")]
    ):
        raise ValueError(
            "Require pypi review, merger eligible, no admin bypass and only python-v* tags"
        )
    return env["id"]


def receipt(run, source, environment):
    reviews = github_api.request(f"actions/runs/{run}/approvals")
    if len(reviews) != 1 or reviews[0]["state"] != "approved":
        raise ValueError(
            f"Expected one approval for run {run}, found {[r['state'] for r in reviews]}"
        )
    review = reviews[0]
    user = review["user"]
    if (
        [(e["name"], e["id"]) for e in review["environments"]] != [("pypi", environment)]
        or user["type"] != "User"
        or not user["id"]
        or not user["login"]
    ):
        raise ValueError(f"Expected a maintainer approval for pypi {environment} on {run}")
    return {
        "run": run,
        "attempt": 1,
        "source": source,
        "environment": environment,
        "state": "approved",
        "user": user["id"],
        "login": user["login"],
    }


def matches_publisher(run, release):
    return (
        run["path"] == WORKFLOW
        and run["event"] == "workflow_dispatch"
        and run["head_branch"] == release["tag"]
        and run["head_sha"] == release["sha"]
        and gate.same_repository(run, int(os.environ["GITHUB_REPOSITORY_ID"]))
    )


def jobs(run, release):
    path = f"actions/runs/{run}/attempts/1"
    attempt = github_api.request(path)
    if (
        str(attempt["id"]) != run
        or attempt["run_attempt"] != 1
        or not matches_publisher(attempt, release)
    ):
        raise ValueError(f"Expected original {WORKFLOW} dispatch at {release['tag']}, found {run}")
    result = github_api.request(path + "/jobs")
    items = result.get("jobs")
    if not isinstance(items, list) or result.get("total_count") != len(items):
        raise ValueError(f"Publisher run {run}: incomplete jobs list, review manually")
    if any(not isinstance(job, dict) or not job.get("name") for job in items):
        raise ValueError(f"Publisher run {run}: missing job name, review manually")
    return items


def step(run, jobs, name):
    """Return whether the release was retained or an upload was attempted."""
    title = {"Prepare": "Retain release", "Upload": "Publish to PyPI"}[name]
    context = f"Publisher run {run}: {name} / {title}"
    matches = [job for job in jobs if job["name"] == name]
    if len(matches) > 1:
        raise ValueError(f"{context}: duplicate jobs, review manually")
    if not matches or matches[0].get("conclusion") == "skipped":
        return False

    steps = matches[0].get("steps")
    if not isinstance(steps, list) or any(not isinstance(s, dict) for s in steps):
        raise ValueError(f"{context}: missing or invalid steps, review manually")
    expected = [s for s in steps if s.get("name") == title]
    if len(expected) != 1:
        raise ValueError(f"{context}: expected one step, found {len(expected)}, review manually")
    item = expected[0]
    if "conclusion" not in item:
        raise ValueError(f"{context}: missing conclusion, review manually")
    outcome = item["conclusion"]
    if outcome == "skipped":
        return False
    if name == "Prepare" and outcome != "success":
        raise ValueError(
            f"{context}: expected successful retention, found {outcome}, review manually"
        )
    if name == "Upload" and not item.get("started_at"):
        raise ValueError(f"{context}: missing upload start, review manually")
    # An interrupted upload may have started without a final conclusion. Require its receipt.
    return True


def history(release):
    # Job history survives artifact expiry. Never treat an expired build as a fresh release.
    runs = github_api.request(
        f"actions/workflows/publish-python.yml/runs?head_sha={release['sha']}&per_page=100"
    )
    if runs["total_count"] != len(runs["workflow_runs"]):
        raise ValueError("Incomplete publisher history, review manually")
    original = previous = ""
    for run in sorted(runs["workflow_runs"], key=lambda r: r["run_number"]):
        if run["head_branch"] != release["tag"] or run["event"] != "workflow_dispatch":
            continue
        number = str(run["id"])
        if number == os.environ["GITHUB_RUN_ID"] and os.environ["GITHUB_RUN_ATTEMPT"] == "1":
            continue
        prior = jobs(number, release)
        if step(number, prior, "Prepare"):
            if original:
                raise ValueError(f"Expected one original run, found {original} and {number}")
            original = number
        if step(number, prior, "Upload"):
            previous = number
    if previous and not original:
        raise ValueError(f"Missing original build for upload run {previous}")
    return original, previous


def artifact(run, name):
    result = github_api.request(f"actions/runs/{run}/artifacts?name={name}")
    if result["total_count"] != 1 or len(result["artifacts"]) != 1:
        raise ValueError(f"Expected one {name} in run {run}, found {result['total_count']}")
    item = result["artifacts"][0]
    if (
        item["name"] != name
        or item["expired"] is not False
        or datetime.fromisoformat(item["expires_at"]) <= datetime.now(UTC)
    ):
        raise ValueError(
            f"Expected available {name}, found {item['name']} expiring {item['expires_at']}"
        )
    data = subprocess.check_output(
        ["gh", "api", f"repos/{github_api.REPOSITORY}/actions/artifacts/{item['id']}/zip"]
    )
    digest = "sha256:" + hashlib.sha256(data).hexdigest()
    if digest != item["digest"]:
        raise ValueError(f"Expected artifact {item['digest']}, found {digest}")
    report(
        f"[{name}]({REPO}/actions/runs/{run}/artifacts/{item['id']}) "
        f"expires {item['expires_at']} · {digest}\n"
    )
    return item, zipfile.ZipFile(io.BytesIO(data))


def identity(release, run, notes):
    return {k: release[k] for k in ("version", "tag", "sha", "pr")} | {
        "run_id": run,
        "notes_sha256": hashlib.sha256(notes).hexdigest(),
    }


def evidence(release):
    return dict(
        release,
        repository=os.environ["GITHUB_REPOSITORY_ID"],
        workflow=WORKFLOW,
        attempt=1,
        project=distributions.PROJECT,
        checks=CHECKS,
        preparation=hashlib.sha256(Path(candidate.RECORD).read_bytes()).hexdigest(),
    )


def prepare(release, directory, mode):
    run, previous = history(release)
    if not run:
        if mode != "publish" or os.environ["GITHUB_RUN_ATTEMPT"] != "1":
            raise ValueError("Expected retained release evidence, found none")
        observed = pypi.lookup(release["version"])
        if observed is not None:
            raise ValueError(f"Missing original release record, observed PyPI files {observed}")
        run = os.environ["GITHUB_RUN_ID"]
        notes = Path(candidate.NOTES).read_bytes()
        record = distributions.build(directory / "dist", **identity(release, run, notes))
        (directory / "record.json").write_text(json.dumps(record, sort_keys=True))
        (directory / "notes.md").write_bytes(notes)
        (directory / "evidence.json").write_text(json.dumps(evidence(release)))
        output(retain="true")
    output(original=run, previous=previous)


def restore(run, tag, directory, expected=None):
    item, archive = artifact(run, "python-release-" + tag)
    with archive:
        raw = archive.read("record.json")
        record = json.loads(raw)
        notes = archive.read("notes.md")
        proof = json.loads(archive.read("evidence.json"))
        distributions.check_record(record)
        source = {
            "run": run,
            "id": item["id"],
            "digest": item["digest"],
            "record": hashlib.sha256(raw).hexdigest(),
        }
        if expected is not None and source != expected:
            raise ValueError(f"Expected original artifact {expected}, found {source}")
        if (
            record != dict(identity(proof, run, notes), files=record["files"])
            or record["tag"] != tag
        ):
            raise ValueError(f"Expected {tag} in original run {run}, found {record}")
        files = [
            "record.json",
            "notes.md",
            "evidence.json",
            *("dist/" + f for f in record["files"]),
        ]
        if sorted(files) != sorted(f.filename for f in archive.infolist() if not f.is_dir()):
            raise ValueError(f"Expected release archive {files}, found {archive.namelist()}")
        dist = directory / "dist"
        dist.mkdir(parents=True)
        for name in record["files"]:
            (dist / name).write_bytes(archive.read("dist/" + name))
    distributions.verify_files(dist, record)
    return record, notes, proof, source


def require_state(status, allowed):
    report("PyPI comparison\n\n    " + json.dumps(status) + "\n")
    if status["state"] not in allowed:
        raise ValueError(f"Stop for manual review: {status}")
    return status["state"]


def approve(inputs, directory, source):
    # No checkout here. Only use the verified artifact and read-only API calls.
    if os.environ["GITHUB_RUN_ATTEMPT"] != "1" or inputs.get("mode", "publish") != "publish":
        raise ValueError("Each upload requires a new dispatch and approval")
    record, _, proof, _ = restore(source["run"], inputs["tag"], directory, source)
    repo = int(os.environ["GITHUB_REPOSITORY_ID"])
    pr, tag, sha = record["pr"], record["tag"], record["sha"]
    pull = gate.release_pull(pr, sha, repo)
    ci = gate.ci_run(repo, tag, sha)
    if (
        pull["body"].splitlines()[0] != f"<!-- python-release:{proof['preparation']} -->"
        or not gate.tag_exists(tag, sha)
        or gate.creation_attempt(repo, proof["merge_run"], tag, pr, sha) != proof["tag_attempt"]
        or not ci
        or not gate.successful(ci)
        or any(ci[k] != v for k, v in proof["ci"].items())
    ):
        raise ValueError("Release PR, tag proof or exact CI changed before upload")
    approval = receipt(os.environ["GITHUB_RUN_ID"], source, protections())
    (directory / "receipt.json").write_text(json.dumps(approval))
    (directory / "record.json").write_text(json.dumps(record))


def check_approval(release, run, source):
    if not run or not step(run, jobs(run, release), "Upload"):
        raise ValueError(f"Expected an approved upload step in run {run}, review manually")
    _, archive = artifact(run, RECEIPT)
    with archive:
        saved = json.loads(archive.read("receipt.json"))
    expected = receipt(run, source, saved["environment"])
    if saved != expected:
        raise ValueError(f"Expected approval receipt {expected}, found {saved}")
    report(f"Approved by {saved['login']} in [run {run}]({REPO}/actions/runs/{run}).\n")


def reviewed_build(release, directory, original):
    if not step(original, jobs(original, release), "Prepare"):
        raise ValueError(f"Missing successful release retention in run {original}, review manually")
    record, notes, proof, source = restore(original, release["tag"], directory)
    expected = evidence(release)
    if proof != expected or notes != Path(candidate.NOTES).read_bytes():
        raise ValueError(f"Expected reviewed release {expected}, found {proof}")
    text = notes.decode()
    version, sha, tag = record["version"], record["sha"], record["tag"]
    report(
        f"## {distributions.PROJECT} {version} · [{tag}]({REPO}/tree/{tag})\n\n"
        f"[PR {record['pr']}]({REPO}/pull/{record['pr']}) · [{sha}]({REPO}/commit/{sha}) · "
        f"[Python CI]({release['ci']['html_url']})\n\nPassed — {CHECKS}\n\n"
        f"Reviewed notes · SHA-256 {record['notes_sha256']}\n\n{text}\n"
    )
    if record["pr"] == gate.RECOVERY_PR:
        report(
            f"Recovery of [PR #{gate.RECOVERY_PR}]({REPO}/pull/{gate.RECOVERY_PR}). "
            f"[Review the automation changes since the release merge]"
            f"({REPO}/compare/{gate.RECOVERY_MERGE}...{sha}) before approving.\n"
        )
    return record, text, source


def confirm_publication(release, run, source):
    check_approval(release, run, source)
    version, tag = release["version"], release["tag"]
    report(
        f"[PyPI files and attestations](https://pypi.org/project/{distributions.PROJECT}/{version}/#files) · "
        f"[GitHub Release]({REPO}/releases/tag/{tag}) · "
        f"[Docs PR]({REPO}/pulls?q=is%3Apr+head%3Adocs%2F{tag})\n\n"
        "Manually confirm both PyPI attestations and review the docs draft and pending checks."
    )


def inspect(release, record, source, mode, previous):
    state = require_state(pypi.reconcile(record), {"absent", "match"})
    if state == "match":
        confirm_publication(release, previous, source)
        output(upload_run=previous)
        return
    if previous:
        check_approval(release, previous, source)
    if mode != "publish" or os.environ["GITHUB_RUN_ATTEMPT"] != "1":
        raise ValueError("PyPI absent. Dispatch again on the same tag for fresh approval")
    protections()
    output(upload="true", source=json.dumps(source), upload_run=os.environ["GITHUB_RUN_ID"])


def verify(release, record, source, run):
    require_state(pypi.reconcile(record, after_upload=True), {"match"})
    confirm_publication(release, run, source)


def main():
    command = sys.argv[1]
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    inputs = event["inputs"]
    tag, mode = inputs["tag"], inputs.get("mode", "publish")
    repo = int(os.environ["GITHUB_REPOSITORY_ID"])
    if (
        event["repository"]["id"] != repo
        or event["repository"]["full_name"] != github_api.REPOSITORY
        or os.environ["GITHUB_EVENT_NAME"] != "workflow_dispatch"
        or os.environ["GITHUB_REF"] != "refs/tags/" + tag
        or os.environ["GITHUB_SHA"] != inputs["sha"]
        or mode not in {"publish", "github", "docs"}
    ):
        raise ValueError("Unsupported publisher dispatch")
    directory = Path(os.environ["RUNNER_TEMP"]) / "release"

    def reviewed():
        release = gate.validate(inputs, repo)
        record, notes, source = reviewed_build(release, directory, os.environ["ORIGINAL"])
        return release, record, notes, source, os.environ["UPLOAD_RUN"]

    def verified():
        release, record, notes, source, run = reviewed()
        verify(release, record, source, run)
        return record, notes

    match command:
        case "approve":
            approve(inputs, directory, json.loads(os.environ["SOURCE"]))
        case "before-upload":
            record = json.loads((directory / "record.json").read_text())
            distributions.verify_files(directory / "dist", record)
            require_state(pypi.reconcile(record), {"absent"})
        case "prepare":
            prepare(gate.validate(inputs, repo), directory, mode)
        case "inspect":
            release, record, _, source, run = reviewed()
            inspect(release, record, source, mode, run)
        case "verify":
            verified()
        case "github":
            record, notes = verified()
            if not notes.strip():
                raise ValueError("Empty reviewed notes")
            from .github_release import finish

            report(f"Published or already complete — {finish(record, notes, directory / 'dist')}")
        case _:
            raise ValueError(f"Unsupported publisher command: {command}")


if __name__ == "__main__":
    main()
