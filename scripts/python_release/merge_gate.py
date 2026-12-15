"""Bind Python publishing to the reviewed merge, its tag creation job and exact-SHA CI."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

from . import candidate
from .evidence import REPO, git, require_sha

MERGE = "merge-python.yml"
CI = "ci-python.yml"
REPOSITORY = REPO.removeprefix("https://github.com/")


def api(path: str, data: dict | None = None):
    request = Request(
        f"https://api.github.com/repos/{REPOSITORY}/{path}",
        data=None if data is None else json.dumps(data).encode(),
        headers={
            "Authorization": "Bearer " + os.environ["GITHUB_TOKEN"],
            "X-GitHub-Api-Version": "2026-03-10",
            "Content-Type": "application/json",
        },
    )
    with urlopen(request, timeout=30) as response:
        return json.load(response)


def eligible(pr: dict, repo_id: int) -> bool:
    return (
        pr.get("merged") is True
        and pr["base"]["ref"] == "main"
        and pr["base"]["repo"]["id"] == repo_id
        and pr["head"]["ref"] == "release/python"
        and (pr["head"]["repo"] or {}).get("id") == repo_id
        and (pr.get("body") or "").startswith("<!-- python-release:")
    )


def reviewed(pr_number: int, sha: str, repo_id: int, event_pr: dict | None = None) -> str:
    require_sha(sha)
    pr = api(f"pulls/{pr_number}")
    if (
        not eligible(pr, repo_id)
        or pr["number"] != pr_number
        or pr["merge_commit_sha"] != sha
        or git("rev-parse", "HEAD").strip() != sha
        or git("merge-base", "origin/main", sha).strip() != sha
    ):
        raise ValueError("expected this repository's release PR merged into main at HEAD")
    # Preparation folds refreshes into a single commit. The first parent is pre-merge
    # main for a merge commit, squash or single-commit rebase.
    record = candidate.check(git("rev-parse", sha + "^1").strip())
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
    files = api(f"pulls/{pr_number}/files")
    blobs = git("rev-parse", *(f"{sha}:{p}" for p in candidate.PATHS)).splitlines()
    if {f["filename"]: f["sha"] for f in files} != dict(zip(candidate.PATHS, blobs, strict=True)):
        raise ValueError("merged files differ from the reviewed PR")
    return "python-v" + record["version"]


def tag_exists(tag: str, sha: str) -> bool:
    refs = api(f"git/matching-refs/tags/{tag}")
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
    run = api(f"actions/runs/{run_id}")
    if (
        run["id"] != run_id
        or run["path"] != ".github/workflows/" + MERGE
        or run["event"] != "pull_request"
        or run["head_sha"] not in (sha, api(f"pulls/{pr}")["head"]["sha"])
        or not same_repository(run, repo_id)
    ):
        raise ValueError("wrong merge workflow or repository")
    for attempt in range(run["run_attempt"], 0, -1):
        jobs = api(f"actions/runs/{run_id}/attempts/{attempt}/jobs")["jobs"]
        for job in jobs:
            if job["name"] == f"Create {tag} for PR {pr} at {sha}" and successful(job):
                return attempt
    return None


def ci_run(repo_id: int, tag: str, sha: str) -> dict | None:
    total = None
    results = {}
    for page in range(1, 11):
        result = api(f"actions/workflows/{CI}/runs?head_sha={sha}&per_page=100&page={page}")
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
            dispatched = api(f"actions/workflows/{CI}/dispatches", {"ref": tag})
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
    run_id = int(os.environ["GITHUB_RUN_ID"])
    exists = tag_exists(tag, sha)
    attempt = creation_attempt(repo_id, run_id, tag, pr, sha)
    if exists != (attempt is not None):
        raise ValueError("tag and original merge-run evidence do not agree")
    if command == "inspect":
        with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
            print(f"tag={tag}", f"create={str(not exists).lower()}", sep="\n", file=output)
    elif command == "create" and not exists:
        api("git/refs", {"ref": "refs/tags/" + tag, "sha": sha})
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
            api("actions/workflows/publish-python.yml/dispatches", {"ref": tag, "inputs": inputs})
        )
    else:
        raise ValueError("unexpected merge operation")


def main() -> None:
    command = sys.argv[1]
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    repo_id = int(os.environ["GITHUB_REPOSITORY_ID"])
    if event["repository"]["id"] != repo_id or event["repository"]["full_name"] != REPOSITORY:
        raise ValueError("unexpected repository")
    if os.environ["GITHUB_EVENT_NAME"] == "pull_request":
        merge(command, event, repo_id)
    else:
        raise ValueError("expected a release PR merge")


if __name__ == "__main__":
    main()
