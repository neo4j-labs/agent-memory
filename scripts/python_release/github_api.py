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


def request(path: str, data: dict | None = None, *, method: str | None = None):
    """Read JSON with GET or submit it with POST. Docs PR updates use gh PATCH."""
    body = None if data is None else json.dumps(data).encode()
    if method == "PATCH":
        endpoint = f"repos/{{owner}}/{{repo}}/{path}"
        subprocess.run(
            ["gh", "api", endpoint, "--method", method, "--input", "-"],
            input=body,
            check=True,
        )
        return

    endpoint = path.partition("?")[0]
    pull_read = body is None and (
        endpoint.startswith("pulls/") or endpoint.endswith("/pulls") or endpoint == "pulls"
    )
    req = Request(
        f"https://api.github.com/repos/{REPOSITORY}/{path}",
        data=body,
        method=method,
        headers={
            "Authorization": "Bearer " + os.environ["GITHUB_TOKEN"],
            "X-GitHub-Api-Version": PR_VERSION if pull_read else "2026-03-10",
            "Content-Type": "application/json",
        },
    )
    with urlopen(req, timeout=30) as response:
        return json.load(response)
