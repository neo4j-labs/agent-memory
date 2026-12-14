"""Prepare a Python PR from a disposable main checkout. Only submit writes remotely."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path
from urllib.request import urlopen

from . import candidate, editorial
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


def restore(state: dict, data: dict) -> None:
    head = state["head"]
    if not head:
        return
    git("fetch", "--no-tags", "origin", REF)
    changed = git("diff", "--no-renames", "--name-only", f"HEAD...{head}").splitlines()
    if set(changed) - set(PATHS):
        raise ValueError("unexpected release branch paths")
    record = git("show", f"{head}:{RECORD}")
    if not state["number"] and Path(RECORD).exists() and record == read(RECORD):
        return
    if json.loads(record)["previous_tag"] != data["previous_tag"]:
        raise ValueError("stale release branch")
    candidate.ensure_paths()
    Path(RECORD).parent.mkdir(parents=True, exist_ok=True)
    for path in (RECORD, CHANGELOG, NOTES):
        Path(path).write_text(git("show", f"{head}:{path}"), encoding="utf-8")


def review(directory: Path, version: str | None) -> str:
    data = evidence()
    state = remote_state()
    saved = directory / "state.json"
    if saved.exists():
        if state != json.loads(saved.read_text()):
            raise ValueError("release PR changed during review")
    else:
        if git("status", "--porcelain"):
            raise ValueError("use a clean checkout")
        restore(state, data)
    try:
        draft = json.loads((directory / "draft.json").read_text())
        # Reject JSON with lone surrogates before the renderer writes UTF-8.
        json.dumps(draft, ensure_ascii=False).encode()
    except (OSError, ValueError, RecursionError):
        draft = None
    candidate.prepare(data, draft, version, redraft=True)
    record = candidate.check(data["base_sha"], version)
    saved.write_text(json.dumps(state))
    preview = editorial.preview(record, read(NOTES))
    (directory / "preview.md").write_text(preview)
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
    parser.add_argument("command", choices=("prompt", "review", "submit"))
    parser.add_argument("directory", type=Path, help="fresh working directory outside the checkout")
    parser.add_argument("--version", help="override the version during review")
    args = parser.parse_args()
    directory = args.directory
    directory.mkdir(parents=True, exist_ok=True)
    if args.command == "prompt":
        (directory / "prompt.txt").write_text(editorial.prompt(evidence()))
        (directory / "schema.json").write_text(json.dumps(editorial.schema()))
    elif args.command == "review":
        print(review(directory, args.version or None), end="")
    else:
        submit(directory)


if __name__ == "__main__":
    main()
