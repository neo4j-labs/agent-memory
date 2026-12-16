"""Prepare a Python PR from a disposable main checkout. Only submit writes remotely."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from urllib.request import urlopen

from . import candidate, drafts, editorial, github_api, prompt_batches
from .candidate import NOTES, PATHS, RECORD, digest, read
from .evidence import CHANGELOG, PACKAGE, REPO, collect, git

BRANCH = "release/python"
REF = "refs/heads/" + BRANCH
PROJECT = REPO.removeprefix("https://github.com/")
END = "<!-- end python-release -->"


def pulls(query: str) -> list[dict]:
    pages = subprocess.check_output(
        [
            "gh",
            "api",
            "-H",
            f"X-GitHub-Api-Version: {github_api.PR_VERSION}",
            "--paginate",
            "--slurp",
            f"repos/{PROJECT}/pulls?base=main&per_page=100&{query}",
        ]
    )
    return [pr for page in json.loads(pages) for pr in page]


def evidence() -> dict:
    with urlopen(f"https://pypi.org/pypi/{PACKAGE}/json", timeout=30) as response:
        pypi = json.load(response)
    return collect(git("rev-parse", "HEAD").strip(), pypi, pulls("state=closed"))


def remote_state() -> dict:
    refs = {
        ref: sha
        for sha, ref in (
            row.split() for row in git("ls-remote", "--heads", "origin", "main", REF).splitlines()
        )
    }
    if refs["refs/heads/main"] != git("rev-parse", "HEAD").strip():
        raise ValueError("start again from current main")
    head = refs.get(REF, "")
    matches = pulls(f"state=all&head={PROJECT.split('/')[0]}:{BRANCH}")
    pr = matches[0] if matches else None
    if pr and not pr["merged_at"]:
        if (
            pr["state"] != "open"
            or pr["head"]["repo"]["full_name"] != PROJECT
            or pr["head"]["sha"] != head
            or not re.match(r"<!-- python-release:[a-f0-9]{64} -->", pr["body"] or "")
            or END not in pr["body"]
        ):
            raise ValueError("closed, changed or unidentified release PR")
        return {"head": head, "number": pr["number"], "body": pr["body"]}
    # A merged PR may have left its branch behind. An interrupted push may also
    # have created a candidate branch before its PR could be opened.
    return {"head": head, "number": None, "body": ""}


def restore(state: dict, data: dict) -> dict[str, str] | None:
    head = state["head"]
    if not head:
        return
    git("fetch", "--no-tags", "origin", REF)
    changed = git("diff", "--no-renames", "--name-only", f"HEAD...{head}").splitlines()
    if set(changed) - set(PATHS):
        raise ValueError("unexpected release branch paths")
    candidate.ensure_paths()
    record = git("show", f"{head}:{RECORD}")
    if not state["number"] and Path(RECORD).exists() and record == read(RECORD):
        return
    if json.loads(record)["previous_tag"] != data["previous_tag"]:
        raise ValueError("stale release branch")
    return {
        RECORD: record,
        CHANGELOG: git("show", f"{head}:{CHANGELOG}"),
        NOTES: git("show", f"{head}:{NOTES}"),
    }


def review(directory: Path, version: str | None) -> str:
    data = evidence()
    state = remote_state()
    saved = directory / "state.json"
    overlay = None
    if saved.exists():
        if state != json.loads(saved.read_text()):
            raise ValueError("release PR changed during review")
    else:
        if git("status", "--porcelain"):
            raise ValueError("use a clean checkout")
        overlay = restore(state, data)
    path = directory / "draft.json"
    draft = drafts.load(path)
    fallback = "invalid" if path.exists() else os.getenv("DRAFT_FAILURE", "absent")
    record, files = candidate.proposal(data, draft, version, overlay, fallback=fallback)
    if not record["draft"] and os.getenv("GITHUB_ACTIONS"):
        print(
            f"::warning::{editorial.fallback_message(record)} Review the changelog fallback.",
            file=sys.stderr,
        )
    preview = editorial.preview(record, files[Path(NOTES)])
    files[directory / "preview.md"] = preview
    files[saved] = json.dumps(state)
    candidate.install(files)
    return preview


def submit(directory: Path) -> None:
    state = json.loads((directory / "state.json").read_text())
    if remote_state() != state:
        raise ValueError("release PR changed during review")
    record = candidate.check(git("rev-parse", "HEAD").strip())
    preview = editorial.preview(record, read(NOTES))
    if preview != (directory / "preview.md").read_text():
        raise ValueError("review the current preview first")
    # Large ranges can exceed the PR body limit. Keep the recommendation,
    # preview and links to the complete reviewed evidence in that case.
    if len(preview) > 60_000:
        preview = preview.partition("## Change evidence")[0][:55_000]
        preview += (
            f"\n\n[Full notes]({REPO}/blob/{BRANCH}/{NOTES}) · "
            f"[All sources, omissions and uncertainties]({REPO}/blob/{BRANCH}/{RECORD})"
        )
    title = f"Release Python {record['version']}"
    body = f"""<!-- python-release:{digest(read(RECORD))} -->
## Before merging

- [ ] Review version, changelog coverage and cited changes.
- [ ] Check breaking changes, migration steps and unresolved items.
- [ ] Approve pending Actions runs if prompted and check Python CI.

{preview}
{END}""" + state["body"].partition(END)[2]
    if len(body) > 65536:
        raise ValueError("shorten the review preview to fit the GitHub PR description")

    git("add", "--", *PATHS)
    head = state["head"]
    if not head or git("write-tree").strip() != git("rev-parse", f"{head}^{{tree}}").strip():
        git("commit", "-m", title)
        git("push", f"--force-with-lease={REF}:{head}", "origin", f"HEAD:{REF}")
    payload = {"title": title, "body": body}
    endpoint = f"repos/{PROJECT}/pulls"
    if state["number"]:
        endpoint += f"/{state['number']}"
        method = "PATCH"
    else:
        payload.update(base="main", head=BRANCH)
        method = "POST"
    result = subprocess.check_output(
        ["gh", "api", endpoint, "--method", method, "--input", "-"],
        input=json.dumps(payload).encode(),
    )
    print(json.loads(result)["html_url"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prompt", "combine", "review", "submit"))
    parser.add_argument("directory", type=Path, help="fresh working directory outside the checkout")
    parser.add_argument("--version", help="override the version during review")
    args = parser.parse_args()
    directory = args.directory
    directory.mkdir(parents=True, exist_ok=True)
    if args.command == "prompt":
        try:
            indices = prompt_batches.write_prompts(directory, evidence())
        except prompt_batches.Oversize as exc:
            if not os.getenv("GITHUB_OUTPUT"):
                raise
            print(f"::warning::{exc}")
            with Path(os.environ["GITHUB_OUTPUT"]).open("a") as out:
                print("failure=budget", file=out)
            return
        (directory / "batches.json").write_text(json.dumps(indices))
        if os.getenv("GITHUB_OUTPUT"):
            with Path(os.environ["GITHUB_OUTPUT"]).open("a") as out:
                print(f"batches={json.dumps(indices)}", file=out)
    elif args.command == "combine":
        prompt_batches.combine(directory)
    elif args.command == "review":
        print(review(directory, args.version or None), end="")
    else:
        submit(directory)


if __name__ == "__main__":
    main()
