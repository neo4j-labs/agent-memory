"""Repository JSON requests for the Python release workflows."""

import json
import os
import subprocess
from urllib.request import Request, urlopen

from .evidence import REPO

REPOSITORY = REPO.removeprefix("https://github.com/")


# GitHub removed merge_commit_sha from REST PR payloads in 2026-03-10.
# Migrate these reads before 2022-11-28 retires on 2028-03-10. Dispatches
# still need the new API's workflow_run_id response.
PR_VERSION = "2022-11-28"


def request(path: str, data: dict | None = None):
    """Return the JSON response from a repository GET or POST."""
    body = None if data is None else json.dumps(data).encode()
    endpoint = path.partition("?")[0]
    pull_read = body is None and (
        endpoint.startswith("pulls/") or endpoint.endswith("/pulls") or endpoint == "pulls"
    )
    req = Request(
        f"https://api.github.com/repos/{REPOSITORY}/{path}",
        data=body,
        headers={
            "Authorization": "Bearer " + os.environ["GITHUB_TOKEN"],
            "X-GitHub-Api-Version": PR_VERSION if pull_read else "2026-03-10",
            "Content-Type": "application/json",
        },
    )
    with urlopen(req, timeout=30) as response:
        return json.load(response)


def update_docs_pr_body(number: int, body: str) -> None:
    """Send the description on stdin and raise CalledProcessError if gh rejects the update."""
    endpoint = f"repos/{REPOSITORY}/pulls/{number}"
    subprocess.run(
        [
            "gh",
            "api",
            endpoint,
            "--hostname",
            "github.com",
            "--method",
            "PATCH",
            "--input",
            "-",
            "--silent",
        ],
        input=json.dumps({"body": body}).encode(),
        check=True,
    )
