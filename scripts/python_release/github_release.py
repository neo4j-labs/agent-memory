"""Finish a reviewed release, or preview the separate draft-only 0.8.0 recovery."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from http.client import HTTPSConnection
from pathlib import Path

from . import distributions, pypi
from .candidate import NOTES
from .evidence import CHANGELOG, PYTHON, REPO, git

REPO_PATH = "/repos/" + REPO.removeprefix("https://github.com/")
HISTORICAL = "python-v0.8.0"
HISTORICAL_SHA = "f5dfb798a5cea3ebdead6325d9a25e352d1d545a"
PREVIOUS = "python-v0.7.0"
PREVIOUS_SHA = "4866fdc917f61899efcfd7fdebe459cbc2a02450"


def _api(method, endpoint, data=None):
    upload = isinstance(data, bytes)
    host = "uploads.github.com" if upload else "api.github.com"
    headers = {
        "User-Agent": "neo4j-agent-memory-release",
        "Authorization": f"Bearer {os.environ['GH_TOKEN']}",
        "Content-Type": "application/octet-stream" if upload else "application/json",
    }
    conn = HTTPSConnection(host, timeout=60)
    try:
        body = data if upload or data is None else json.dumps(data).encode()
        conn.request(method, REPO_PATH + endpoint, body, headers)
        response = conn.getresponse()
        result = response.read()
        if response.status not in (200, 201):
            raise OSError(f"GitHub {method} {endpoint} returned {response.status}: {result!r}")
        return json.loads(result)
    finally:
        conn.close()


def _require_tag(tag, sha):
    obj = _api("GET", f"/git/ref/tags/{tag}")["object"]
    if obj["type"] == "tag":
        obj = _api("GET", f"/git/tags/{obj['sha']}")["object"]
    if obj["type"] != "commit" or obj["sha"] != sha:
        raise ValueError(f"Expected {tag} at {sha}, found {obj}")


def _existing(tag):
    # The public by-tag endpoint misses unpublished drafts. List with write access.
    matches = []
    page = 1
    while True:
        releases = _api("GET", f"/releases?per_page=100&page={page}")
        matches.extend(item for item in releases if item["tag_name"] == tag)
        if len(releases) < 100:
            break
        page += 1
    if len(matches) > 1:
        raise ValueError(f"Multiple releases for {tag}, review manually")
    return matches[0] if matches else None


def _missing(release, tag, sha, notes, files):
    if (
        release["tag_name"] != tag
        or release["target_commitish"] != sha
        or release["body"] != notes
        or release["prerelease"]
    ):
        raise ValueError(f"Conflicting release target or notes for {tag}, review manually")
    missing = files.copy()
    for asset in release["assets"]:
        name = asset["name"]
        expected = missing.pop(name, None)
        if (
            expected is None
            or asset["state"] != "uploaded"
            or asset.get("digest") != f"sha256:{expected}"
        ):
            raise ValueError(f"Conflicting {name}: expected {expected}, found {asset}")
    return missing


def _attach(release, tag, sha, notes, files, dist):
    if release is None:
        _require_tag(tag, sha)
        release = _api(
            "POST",
            "/releases",
            {
                "tag_name": tag,
                "target_commitish": sha,
                "name": tag,
                "body": notes,
                "draft": True,
                "generate_release_notes": False,
                "make_latest": "false",
            },
        )
        if not release["draft"]:
            raise ValueError("Expected GitHub to create a draft")
    missing = _missing(release, tag, sha, notes, files)
    endpoint = f"/releases/{release['id']}"
    for name in missing:
        _api("POST", f"{endpoint}/assets?name={name}", (dist / name).read_bytes())
    if missing:
        release = _api("GET", endpoint)
        if _missing(release, tag, sha, notes, files):
            raise ValueError(f"Incomplete release assets for {tag}")
    return release


def finish(record: dict, dist: Path) -> str:
    """Use the validated original run record and distributions, including on retry."""
    distributions.verify_files(dist, record)
    tag, sha, files = record["tag"], record["sha"], record["files"]
    if tag == HISTORICAL:
        raise ValueError("Use draft-only recover-080 for 0.8.0")
    data = subprocess.check_output(["git", "show", f"{sha}:{NOTES}"])
    if not data.strip() or hashlib.sha256(data).hexdigest() != record["notes_sha256"]:
        raise ValueError("Reviewed notes digest mismatch")
    notes = data.decode("utf-8")
    status = pypi.reconcile(record, after_upload=True)
    if status["state"] != "match":
        raise ValueError(f"Cannot confirm PyPI publication: {status}")
    _require_tag(tag, sha)
    release = _attach(_existing(tag), tag, sha, notes, files, dist)
    if release["draft"]:
        _require_tag(tag, sha)
        release = _api("PATCH", f"/releases/{release['id']}", {"draft": False})
        if release["draft"] or _missing(release, tag, sha, notes, files):
            raise ValueError(f"GitHub failed to publish {tag} with both files")
    return release["html_url"]


def _historical_notes():
    for tag, sha in ((PREVIOUS, PREVIOUS_SHA), (HISTORICAL, HISTORICAL_SHA)):
        _require_tag(tag, sha)
        if git("rev-parse", f"refs/tags/{tag}^{{commit}}").strip() != sha:
            raise ValueError(f"Unexpected local tag {tag}")
    changelog = git("show", f"{HISTORICAL_SHA}:{CHANGELOG}")
    _, start, rest = changelog.partition("## [0.8.0] - ")
    section, end, _ = rest.partition("\n## [0.7.0]")
    commits = git(
        "rev-list",
        "--first-parent",
        "--reverse",
        f"{PREVIOUS_SHA}..{HISTORICAL_SHA}",
        "--",
        *PYTHON,
    ).splitlines()
    if not start or not end or not section.strip() or not commits:
        raise ValueError("Missing tagged changelog or Python changes for 0.8.0")
    links = "\n".join(f"- [`{sha[:8]}`]({REPO}/commit/{sha})" for sha in commits)
    return (
        f"{start}{section.strip()}\n\n"
        f"[Tagged changelog]({REPO}/blob/{HISTORICAL}/{CHANGELOG})\n\n"
        f"### Python changes since `{PREVIOUS}`\n\n{links}\n\n"
        "The attached files match the original PyPI 0.8.0 filenames, package versions "
        "and SHA-256 hashes. These checks cannot prove which source commit produced "
        "the historical upload.\n"
    )


def recover_080(*, create_draft=False):
    """Existing drafts and published releases are always left alone."""
    notes = _historical_notes()
    if existing := _existing(HISTORICAL):
        raise ValueError(f"Existing release left unchanged: {existing['html_url']}")
    index = pypi.lookup("0.8.0")
    if not index or index.keys() != distributions.filenames("0.8.0"):
        raise ValueError(f"Unexpected PyPI 0.8.0 distributions: {index}")
    files = {name: item["sha256"] for name, item in index.items()}
    with tempfile.TemporaryDirectory() as tmp:
        dist = Path(tmp)
        pypi.download_verified("0.8.0", files, dist)
        for name in files:
            text = distributions._metadata(dist / name, "0.8.0")
            distributions.check_package(text, "0.8.0")
        print(notes)
        print(json.dumps(files, indent=2, sort_keys=True))
        print("Maintainer review required. Keep latest unchanged when reviewing the draft.")
        if create_draft:
            release = _attach(None, HISTORICAL, HISTORICAL_SHA, notes, files, dist)
            if not release["draft"]:
                raise ValueError("Expected a draft for 0.8.0")
            print(release["html_url"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    normal = commands.add_parser("finish")
    normal.add_argument("--record", type=Path, required=True)
    normal.add_argument("--dist", type=Path, required=True)
    recovery = commands.add_parser("recover-080")
    recovery.add_argument("--create-draft", action="store_true")
    args = parser.parse_args()
    if args.command == "finish":
        print(finish(json.loads(args.record.read_text(encoding="utf-8")), args.dist))
    else:
        recover_080(create_draft=args.create_draft)


if __name__ == "__main__":
    main()
