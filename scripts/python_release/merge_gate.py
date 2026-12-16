"""Bind Python publishing to the reviewed merge, its tag creation job and exact-SHA CI."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

from . import candidate, github_api
from .evidence import git, require_sha

MERGE = "merge-python.yml"
CI = "ci-python.yml"


# The original 0.9.0 publisher cannot read the PR merge SHA. Only the
# reviewed repair merge may supply its replacement workflow and helpers.
RECOVERY_PR = 584
RECOVERY_MERGE = "660c18501081a35822962cd3b08f0dac4ea82aaa"
RECOVERY_TAG = "python-v0.9.0"
REPAIR_BRANCH = "codex/python-release-recovery"
REPAIR_PATHS = frozenset(
    {
        ".github/workflows/merge-python.yml",
        "CONTRIBUTING.md",
        "scripts/python_release/candidate.py",
        "scripts/python_release/github_api.py",
        "scripts/python_release/merge_gate.py",
        "scripts/python_release/prepare.py",
        "scripts/python_release/publish.py",
        "tests/releases/test_github_api.py",
        "tests/releases/test_prepare.py",
        "tests/releases/test_recovery.py",
        "tests/releases/test_rehearsal.py",
    }
)


def eligible(pr: dict, repo_id: int) -> bool:
    return (
        pr.get("merged") is True
        and pr["base"]["ref"] == "main"
        and pr["base"]["repo"]["id"] == repo_id
        and pr["head"]["ref"] == "release/python"
        and (pr["head"]["repo"] or {}).get("id") == repo_id
        and (pr.get("body") or "").startswith("<!-- python-release:")
    )


def release_pull(pr_number: int, sha: str, repo_id: int) -> dict:
    """Check both live PR identities again on the checkout-free approval runner."""
    require_sha(sha)
    pr = github_api.request(f"pulls/{pr_number}")
    if not eligible(pr, repo_id) or pr["number"] != pr_number:
        raise ValueError("expected this repository's merged release PR")
    if not pr.get("merge_commit_sha"):
        raise ValueError("missing PR merge_commit_sha, check the GitHub REST API version")
    if pr_number != RECOVERY_PR:
        if pr["merge_commit_sha"] != sha:
            raise ValueError("expected release PR merged into main at HEAD")
        return pr

    if pr["merge_commit_sha"] != RECOVERY_MERGE or sha == RECOVERY_MERGE:
        raise ValueError("expected the original release and a distinct repair merge")
    repairs = github_api.request(f"commits/{sha}/pulls")
    if len(repairs) != 1 or not (
        repairs[0].get("merged_at")
        and repairs[0].get("merge_commit_sha") == sha
        and repairs[0]["base"]["ref"] == "main"
        and repairs[0]["base"]["repo"]["id"] == repo_id
        and repairs[0]["head"]["ref"] == REPAIR_BRANCH
        and (repairs[0]["head"]["repo"] or {}).get("id") == repo_id
    ):
        raise ValueError("expected one merged recovery PR at the selected main commit")
    return pr


def reviewed(pr_number: int, sha: str, repo_id: int, event_pr: dict | None = None) -> str:
    pr = release_pull(pr_number, sha, repo_id)
    if (
        git("rev-parse", "HEAD").strip() != sha
        or git("merge-base", "origin/main", sha).strip() != sha
    ):
        raise ValueError("expected this repository's release PR merged into main at HEAD")
    original = pr["merge_commit_sha"]
    repair_paths = frozenset()
    if pr_number == RECOVERY_PR:
        if event_pr is not None or git("merge-base", original, sha).strip() != original:
            raise ValueError("recovery requires a manual dispatch on the repair merge")
        repair_paths = frozenset(
            git("diff", "--name-only", "--no-renames", original, sha).splitlines()
        )
        if not repair_paths or repair_paths - REPAIR_PATHS:
            raise ValueError("changes outside the reviewed release repair")
    # Check the same pre-release base and reviewed blobs, including during recovery.
    record = candidate.check(git("rev-parse", original + "^1").strip(), repair_paths=repair_paths)
    if pr_number == RECOVERY_PR and "python-v" + record["version"] != RECOVERY_TAG:
        raise ValueError("unexpected recovery version")
    digest = hashlib.sha256(Path(candidate.RECORD).read_bytes()).hexdigest()
    marker = f"<!-- python-release:{digest} -->"
    if (
        pr["body"].splitlines()[0] != marker
        or pr["commits"] != 1
        or pr["changed_files"] != len(candidate.PATHS)
        or event_pr is not None
        and (
            event_pr["head"]["sha"] != pr["head"]["sha"]
            or event_pr["body"].splitlines()[0] != marker
        )
    ):
        raise ValueError("refresh the prepared PR and review its record")
    files = github_api.request(f"pulls/{pr_number}/files")
    blobs = git("rev-parse", *(f"{sha}:{p}" for p in candidate.PATHS)).splitlines()
    if {f["filename"]: f["sha"] for f in files} != dict(zip(candidate.PATHS, blobs, strict=True)):
        raise ValueError("merged files differ from the reviewed PR")
    return "python-v" + record["version"]


def tag_exists(tag: str, sha: str) -> bool:
    refs = github_api.request(f"git/matching-refs/tags/{tag}")
    for ref in refs:
        if ref["ref"] == "refs/tags/" + tag:
            if ref["object"]["type"] != "commit" or ref["object"]["sha"] != sha:
                raise ValueError("conflicting release tag")
            return True
    return False


def same_repository(run: dict, repo_id: int) -> bool:
    return run["repository"]["id"] == repo_id and run["head_repository"]["id"] == repo_id


def successful(job: dict) -> bool:
    return job["status"] == "completed" and job["conclusion"] == "success"


def creation_attempt(repo_id: int, run_id: int, tag: str, pr: int, sha: str) -> int | None:
    # A separate job with this exact name succeeds only after POST and read-back.
    run = github_api.request(f"actions/runs/{run_id}")
    if pr == RECOVERY_PR:
        expected = (
            tag == RECOVERY_TAG
            and run["event"] == "workflow_dispatch"
            and run["head_branch"] == "main"
            and run["head_sha"] == sha
        )
    else:
        expected = run["event"] == "pull_request" and run["head_sha"] in (
            sha,
            github_api.request(f"pulls/{pr}")["head"]["sha"],
        )
    if (
        run["id"] != run_id
        or run["path"] != ".github/workflows/" + MERGE
        or not expected
        or not same_repository(run, repo_id)
    ):
        raise ValueError("wrong merge workflow or repository")
    for attempt in range(run["run_attempt"], 0, -1):
        jobs = github_api.request(f"actions/runs/{run_id}/attempts/{attempt}/jobs")["jobs"]
        for job in jobs:
            if job["name"] == f"Create {tag} for PR {pr} at {sha}" and successful(job):
                return attempt
    return None


def ci_run(repo_id: int, tag: str, sha: str) -> dict | None:
    total = None
    results = {}
    for page in range(1, 11):
        result = github_api.request(
            f"actions/workflows/{CI}/runs?head_sha={sha}&per_page=100&page={page}"
        )
        count = result.get("total_count")
        if type(count) is not int or count < 0 or (total is not None and count != total):
            raise ValueError("inconsistent Python CI result count")
        if count > 1000:
            raise ValueError("too many Python CI results")
        total = count
        batch = result.get("workflow_runs")
        if not isinstance(batch, list) or len(batch) != min(100, total - len(results)):
            raise ValueError("incomplete Python CI results")
        for run in batch:
            run_id = run.get("id")
            if type(run_id) is not int or run_id in results:
                raise ValueError("invalid or duplicate Python CI run ID")
            results[run_id] = run
        if len(results) == total:
            break

    runs = [
        run
        for run in results.values()
        if run["path"] == ".github/workflows/" + CI
        and run["head_sha"] == sha
        and same_repository(run, repo_id)
        and (run["event"], run["head_branch"]) in {("push", "main"), ("workflow_dispatch", tag)}
    ]
    if len(runs) > 1:
        raise ValueError("ambiguous Python CI runs; retry the original CI run")
    return runs[0] if runs else None


def wait_ci(repo_id: int, tag: str, sha: str) -> dict:
    expected = None
    for poll in range(120):
        run = ci_run(repo_id, tag, sha)
        if run:
            if expected is not None and run["id"] != expected:
                raise ValueError("different Python CI run")
            expected = run["id"]
            if successful(run):
                return run
            if run["status"] == "completed":
                raise ValueError(f"Python CI {run['conclusion']}: {run['html_url']}")
        elif poll == 2 and expected is None:
            dispatched = github_api.request(f"actions/workflows/{CI}/dispatches", {"ref": tag})
            expected = dispatched["workflow_run_id"]
        time.sleep(30)
    raise ValueError("Python CI missing or pending; retry after it succeeds")


def validate(inputs: dict, repo_id: int) -> dict:
    pr, sha = int(inputs["pr"]), inputs["sha"]
    tag = reviewed(pr, sha, repo_id)
    run_id, attempt = int(inputs["merge_run"]), int(inputs["tag_attempt"])
    if (
        os.environ["GITHUB_EVENT_NAME"] != "workflow_dispatch"
        or os.environ["GITHUB_REF"] != "refs/tags/" + tag
        or os.environ["GITHUB_SHA"] != sha
        or inputs["tag"] != tag
        or not tag_exists(tag, sha)
        or creation_attempt(repo_id, run_id, tag, pr, sha) != attempt
    ):
        raise ValueError("unproven tag dispatch")
    ci = ci_run(repo_id, tag, sha)
    if not ci or not successful(ci):
        raise ValueError("successful Python CI required on the merged SHA")
    return {
        "pr": pr,
        "sha": sha,
        "tag": tag,
        "version": tag[8:],
        "merge_run": run_id,
        "tag_attempt": attempt,
        "ci": {key: ci[key] for key in ("id", "run_attempt", "html_url")},
    }


def merge(command: str, event: dict, repo_id: int) -> None:
    if event["action"] != "closed" or not eligible(event["pull_request"], repo_id):
        return
    pr, sha = event["number"], event["pull_request"]["merge_commit_sha"]
    tag = reviewed(pr, sha, repo_id, event["pull_request"])
    advance(command, pr, sha, tag, repo_id)


def recover(command: str, event: dict, repo_id: int) -> None:
    if (
        os.environ["GITHUB_REF"] != "refs/heads/main"
        or event.get("inputs", {}).get("recover") != RECOVERY_TAG
    ):
        raise ValueError("only the 0.9.0 recovery is supported on main")
    sha = os.environ["GITHUB_SHA"]
    tag = reviewed(RECOVERY_PR, sha, repo_id)
    ci = ci_run(repo_id, tag, sha)
    if not ci or not successful(ci) or ci["event"] != "push":
        raise ValueError("passing Python CI required on the repair merge before tagging")
    advance(command, RECOVERY_PR, sha, tag, repo_id)


def advance(command: str, pr: int, sha: str, tag: str, repo_id: int) -> None:
    run_id = int(os.environ["GITHUB_RUN_ID"])
    exists = tag_exists(tag, sha)
    attempt = creation_attempt(repo_id, run_id, tag, pr, sha)
    if exists != (attempt is not None):
        raise ValueError("tag and original merge-run evidence do not agree")
    if command == "inspect":
        with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
            print(
                f"pr={pr}",
                f"sha={sha}",
                f"tag={tag}",
                f"create={str(not exists).lower()}",
                sep="\n",
                file=output,
            )
    elif command == "create" and not exists:
        github_api.request("git/refs", {"ref": "refs/tags/" + tag, "sha": sha})
        if not tag_exists(tag, sha):
            raise ValueError("missing release tag after creation")
    elif command == "dispatch" and attempt:
        wait_ci(repo_id, tag, sha)
        if not tag_exists(tag, sha):
            raise ValueError("missing release tag")
        inputs = {
            "pr": str(pr),
            "sha": sha,
            "tag": tag,
            "merge_run": str(run_id),
            "tag_attempt": str(attempt),
        }
        print(
            github_api.request(
                "actions/workflows/publish-python.yml/dispatches", {"ref": tag, "inputs": inputs}
            )
        )
    else:
        raise ValueError("unexpected merge operation")


def main() -> None:
    command = sys.argv[1]
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    repo_id = int(os.environ["GITHUB_REPOSITORY_ID"])
    if (
        event["repository"]["id"] != repo_id
        or event["repository"]["full_name"] != github_api.REPOSITORY
    ):
        raise ValueError("unexpected repository")
    if os.environ["GITHUB_EVENT_NAME"] == "pull_request":
        merge(command, event, repo_id)
    elif os.environ["GITHUB_EVENT_NAME"] == "workflow_dispatch":
        recover(command, event, repo_id)
    else:
        raise ValueError("expected a release PR merge")


if __name__ == "__main__":
    main()
