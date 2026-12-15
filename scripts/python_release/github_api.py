"""Repository JSON requests for the Python release workflows."""

import json
import os
import subprocess
from urllib.request import Request, urlopen

from .evidence import REPO

REPOSITORY = REPO.removeprefix("https://github.com/")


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

    req = Request(
        f"https://api.github.com/repos/{REPOSITORY}/{path}",
        data=body,
        method=method,
        headers={
            "Authorization": "Bearer " + os.environ["GITHUB_TOKEN"],
            "X-GitHub-Api-Version": "2026-03-10",
            "Content-Type": "application/json",
        },
    )
    with urlopen(req, timeout=30) as response:
        return json.load(response)
