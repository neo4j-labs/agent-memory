"""Collect a reproducible Python change range. All remote metadata is supplied as data."""

from __future__ import annotations

import re
import subprocess
from collections.abc import Callable

REPO = "https://github.com/neo4j-labs/agent-memory"
PACKAGE = "neo4j-agent-memory"
VERSION = r"(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)"
HISTORY = re.compile(
    r"^\s*[>*_-]*\s*(?:since|formerly|previous(?:ly)?|historical(?:ly)?|before|"
    r"verified against|in (?:python )?v?\d+\.\d+)\b",
    re.I,
)
SPACE = r"(?:[ \t]|\\\r?\n)+"
# Quoted option values may contain shell separators, for example a URL with '&'.
PIP_INSTALL = re.compile(rf"""\bpip{SPACE}install(?={SPACE})(?:[^'"`#;&|]|"[^"]*"|'[^']*')*""")
REQUIREMENT = rf"""{PACKAGE}(?![\w.-])(?:\[[^\]\n]+\])?(?P<pin>[^\s'"\x60]*)"""
PIP_PIN = re.compile(rf"""(?P<install>{SPACE}['"]?)""" + REQUIREMENT)
UVX_VALUE = r"""(?:[^\s'"`#;&|]+|"[^"]*"|'[^']*')"""
# Only options taking a value can consume a separate word before the launched command.
UVX_TAKES_VALUE = (
    r"(?:-[wcbifPCp]|--(?:with|with-editable|with-requirements|constraints|build-constraints|"
    r"overrides|env-file|python-platform|torch-backend|index|default-index|index-url|"
    r"extra-index-url|find-links|index-strategy|keyring-provider|upgrade-package|upgrade-group|"
    r"resolution|prerelease|fork-strategy|exclude-newer|exclude-newer-package|no-sources-package|"
    r"reinstall-package|link-mode|config-setting|config-settings-package|no-build-isolation-package|"
    r"no-build-package|no-binary-package|cache-dir|refresh-package|python|color|allow-insecure-host|"
    r"directory|project|config-file))"
)
UVX_OPTION = (
    rf"(?:{UVX_TAKES_VALUE}{SPACE}(?!-){UVX_VALUE}|"
    rf"(?!--from\b)-{{1,2}}\w[\w.-]*(?:={UVX_VALUE})?)"
)
README_PIN = re.compile(
    r"(?:^[> *\t]*Python release:.*?(?<![\w.-])|"
    rf"""(?P<install>\buvx(?:{SPACE}{UVX_OPTION})*{SPACE}--from)(?:=|{SPACE})['"]?)""" + REQUIREMENT
)
PYTHON = ("src/", "tests/", "pyproject.toml", "uv.lock", "README-pypi.md")
CHANGELOG = "CHANGELOG.md"


def rewrite_current(text: str, update: Callable[[str], str]) -> str:
    """Keep a shell continuation with its first line when excluding historical examples."""
    lines = re.split(r"(?<!\\)(?<!\\\r)\n", text)
    return "\n".join(line if HISTORY.match(line) else update(line) for line in lines)


def pin_readme(text: str, version: str) -> str:
    """Update current instructions only. Require an install example and exact pins."""
    has_install = False

    def replace(match: re.Match) -> str:
        nonlocal has_install
        if match["install"]:
            has_install = True
        if not re.fullmatch("==" + VERSION, match["pin"]):
            raise ValueError(f"Expected an exact README-pypi.md pin in {match[0]!r}")
        return match[0].removesuffix(match["pin"]) + f"=={version}"

    def update(line: str) -> str:
        line = PIP_INSTALL.sub(lambda command: PIP_PIN.sub(replace, command[0]), line)
        return README_PIN.sub(replace, line)

    result = rewrite_current(text, update)
    if not has_install:
        raise ValueError("Missing current install examples in README-pypi.md")
    return result


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], encoding="utf-8", errors="replace")


def require_sha(sha: str) -> None:
    if not re.fullmatch("[0-9a-f]{40}", sha):
        raise ValueError("expected a full commit SHA")


def version_tuple(version: str) -> tuple[int, ...]:
    if not re.fullmatch(VERSION, version):
        raise ValueError("expected X.Y.Z")
    return tuple(map(int, version.split(".")))


def previous_tag(base: str, published: list[str]) -> str:
    require_sha(base)
    tags = git("tag", "--merged", base, "--list", "python-v*").splitlines()
    versions = [
        tag.removeprefix("python-v")
        for tag in tags
        if re.fullmatch("python-v" + VERSION, tag) and tag[8:] in published
    ]
    if not versions:
        raise ValueError("no reachable published Python tag")
    return "python-v" + max(versions, key=version_tuple)


def split_changelog(text: str) -> tuple[str, str, str]:
    heading = "## [Unreleased]\n"
    prefix, marker, rest = text.partition(heading)
    match = re.search(r"^## \[\d", rest, re.MULTILINE)
    if text.count(heading) != 1 or not match:
        raise ValueError("expected Unreleased followed by a dated changelog section")
    return prefix + marker, rest[: match.start()].strip(), rest[match.start() :]


def recommend(tag: str, changes: list[dict], entries: str) -> dict:
    major, minor, patch = version_tuple(tag[8:])
    titles = "\n".join(change["title"] for change in changes)
    if re.search(
        r"(?im)^(?:### Breaking|breaking change|\w+(?:\([^)]*\))?!:)", entries + "\n" + titles
    ):
        bump = (major + 1, 0, 0) if major else (0, minor + 1, 0)
        reason = "Breaking changes are flagged. Review migration and compatibility."
    elif re.search(r"(?im)^(?:### Added|feat(?:ure)?\b|add\b)", entries + "\n" + titles):
        bump = (major, minor + 1, 0)
        reason = "Unreleased or the Python change titles indicate new features."
    else:
        bump = (major, minor, patch + 1)
        reason = "No feature or breaking change is flagged. Check the fixes before merging."
    return {"version": ".".join(map(str, bump)), "reason": reason}


def change_url(sha: str, number: int | None) -> str:
    if number is None:
        return f"{REPO}/commit/{sha}"
    if type(number) is not int or number <= 0:
        raise ValueError("invalid PR number")
    return f"{REPO}/pull/{number}"


def collect(base: str, pypi: dict, prs: list[dict]) -> dict:
    """Use PyPI project JSON and GitHub REST PRs. A merge counts once, by its net change."""
    published = sorted(v for v, files in pypi["releases"].items() if files)
    tag = previous_tag(base, published)
    by_sha = {pr["merge_commit_sha"]: pr for pr in prs if pr.get("merged_at")}
    changes = []
    patches = []
    for sha in git("rev-list", "--first-parent", "--reverse", f"{tag}..{base}").splitlines():
        paths = git(
            "diff", "--name-only", "--no-renames", sha + "^", sha, "--", *PYTHON
        ).splitlines()
        if not paths:
            continue
        author, title = git("show", "-s", "--format=%an%n%s", sha).splitlines()[:2]
        pr = by_sha.get(sha)
        if pr:
            author, title = pr["user"]["login"], pr["title"]
            number = pr["number"]
        else:
            match = re.search(r"^Merge pull request #(\d+) from ([\w-]+)/|\(#(\d+)\)$", title)
            number = int(match[1] or match[3]) if match else None
            if match and match[2] and match[2] != "neo4j-labs":
                author = match[2]
        if (
            author.lower().endswith("[bot]")
            or author.lower() in ("dependabot", "renovate")
            or (not pr and "/dependabot/" in title)
        ):
            continue
        patches.append(
            f"commit {sha}\n" + git("diff", "--no-ext-diff", sha + "^", sha, "--", *PYTHON)
        )
        changes.append(
            {
                "sha": sha,
                "pr": number,
                "author": author,
                "title": title,
                "url": change_url(sha, number),
                "body": pr.get("body") if pr else None,
                "paths": paths,
            }
        )
    entries = split_changelog(git("show", f"{base}:{CHANGELOG}"))[1]
    return {
        "previous_tag": tag,
        "base_sha": base,
        "published": published,
        "changes": changes,
        "unreleased": entries,
        "recommendation": recommend(tag, changes, entries),
        "diff": "\n".join(patches),
    }
