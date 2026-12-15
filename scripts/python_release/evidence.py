"""Collect a reproducible Python change range. All remote metadata is supplied as data."""

from __future__ import annotations

import re
import shlex
import subprocess
from collections.abc import Callable
from itertools import groupby
from os.path import basename

REPO = "https://github.com/neo4j-labs/agent-memory"
PACKAGE = "neo4j-agent-memory"
VERSION = r"(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)"
HISTORY = re.compile(
    r"^\s*[>*_-]*\s*(?:since|formerly|previous(?:ly)?|historical(?:ly)?|before|"
    r"verified against|in (?:python )?v?\d+\.\d+)\b",
    re.I,
)
# Keep source offsets. A hash begins a comment only at the start of a word.
TOKEN = re.compile(
    r"""
    (?P<boundary> [#](?s:.*) | [;&|`] )
    | (?!\\\r?\n)  # A continuation can join word fragments, never start a word.
      (?: (?<!\w)'[^']*' | (?<=\w)'[^'`]*'  # Don't pair a prose apostrophe across inline code.
        | "(?:\\\r?\n|\\.|[^"\\])*" | \\\r?\n(?=[^\s;&|`]) | \\[^\r\n] | [^\s"'\\`;&|] )+
    | ['"]
    """,
    re.VERBOSE,
)
UVX_TAKES_VALUE = {
    "--allow-insecure-host",
    "--build-constraints",
    "--cache-dir",
    "--color",
    "--config-file",
    "--config-setting",
    "--config-settings-package",
    "--constraints",
    "--default-index",
    "--directory",
    "--env-file",
    "--exclude-newer",
    "--exclude-newer-package",
    "--extra-index-url",
    "--find-links",
    "--fork-strategy",
    "--index",
    "--index-strategy",
    "--index-url",
    "--keyring-provider",
    "--link-mode",
    "--no-binary-package",
    "--no-build-isolation-package",
    "--no-build-package",
    "--no-sources-package",
    "--overrides",
    "--prerelease",
    "--project",
    "--python",
    "--python-platform",
    "--refresh-package",
    "--reinstall-package",
    "--resolution",
    "--torch-backend",
    "--upgrade-group",
    "--upgrade-package",
    "--with-editable",
    "--with-requirements",
    "-C",
    "-P",
    "-b",
    "-c",
    "-f",
    "-i",
    "-p",
    "-w",
}
EXTRAS = r"(?:\[[^\]]+\])?"
REQUIREMENT = re.compile(rf"(?P<name>[A-Za-z0-9._-]+){EXTRAS}(?P<pin>.*)")
RELEASE_LINE = re.compile(r"^[> *\t]*Python release:")
RELEASE_PIN = re.compile(rf"""(?<![\w.-]){PACKAGE}(?![\w.-]){EXTRAS}(?P<pin>[^\s'"`]*)""")
PYTHON = ("src/", "tests/", "pyproject.toml", "uv.lock", "README-pypi.md")
CHANGELOG = "CHANGELOG.md"


def normalize_project_name(name: str) -> str:
    """PEP 503 name normalisation (``Neo4J_Agent.Memory`` -> ``neo4j-agent-memory``)."""
    return re.sub(r"[-_.]+", "-", name).lower()


def rewrite_current(text: str, update: Callable[[str], str]) -> str:
    """Keep a shell continuation with its first line when excluding historical examples."""
    lines = re.split(r"(?<!\\)(?<!\\\r)\n", text)
    return "\n".join(line if HISTORY.match(line) else update(line) for line in lines)


def _install_arguments(line: str) -> list[tuple[str, re.Match]] | None:
    """Return decoded install arguments and source tokens, or None for prose."""
    arguments = []
    command = False
    for boundary, tokens in groupby(TOKEN.finditer(line), lambda t: t.lastgroup):
        if boundary:
            if any(token[0].startswith("#") for token in tokens):
                command = True  # Never treat a shell comment as release prose.
            continue
        # Decode adjacent quoted and unquoted segments before comparing any words.
        words = (
            (shlex.split(re.sub(r"\\\r?\n", "", token[0]))[0], token)
            for token in tokens
            if token[0] not in {"'", '"'}
        )
        # This also covers python -m pip and Markdown prose before a command.
        executables = (basename(word) for word, _ in words)
        tool = next((name for name in executables if name in {"pip", "uvx"}), None)
        if tool is None:
            continue
        command = True
        if tool == "pip":
            # Global options and their values precede the install subcommand.
            if any(word == "install" for word, _ in words):
                arguments.extend(words)
        elif tool == "uvx":
            for word, token in words:
                if word == "--" or not word.startswith("-"):
                    break  # The launched command owns all remaining arguments.
                if word in {"--from", "--with"}:
                    value = next(words, None)
                    if value:
                        arguments.append(value)
                elif word.startswith(("--from=", "--with=")):
                    arguments.append((word.partition("=")[2], token))
                elif word in UVX_TAKES_VALUE:
                    next(words, None)

    return arguments if command else None


def rewrite_installs(text: str, version: str, *, prose: Callable[[str], str] | None = None) -> str:
    """Rewrite exact install pins. Consumer docs supply their own non-command updates."""
    strict = prose is None
    has_install = False
    fence = ""

    def replace(match: re.Match, source: str | None = None) -> str:
        if not re.fullmatch("==" + VERSION, match["pin"]):
            if not strict:
                return source or match[0]
            raise ValueError(f"Expected an exact README-pypi.md pin in {match[0]!r}")
        # Replace only the literal version in the original spelling of the word.
        prefix, old, suffix = (source or match[0]).rpartition(match["pin"][2:])
        if not old or suffix.strip("\"'"):
            if not strict:
                return source or match[0]
            raise ValueError(f"Expected a literal README-pypi.md version in {source!r}")
        return prefix + version + suffix

    def update(line: str, release: bool) -> str:
        nonlocal has_install
        arguments = _install_arguments(line)
        if arguments is None:
            if prose:
                return prose(line)
            return RELEASE_PIN.sub(replace, line) if release else line
        # Work from the end so changes in version length never shift later offsets.
        for word, token in reversed(arguments):
            match = REQUIREMENT.fullmatch(word)
            if match and normalize_project_name(match["name"]) == PACKAGE:
                has_install = True
                start, end = token.span()
                line = line[:start] + replace(match, token[0]) + line[end:]
        return line

    def update_inline(line: str) -> str:
        nonlocal fence
        # Inside a listing a leading hash is a comment, never a heading.
        if fence:
            if line.strip().startswith(fence) and not line.strip().strip(fence[0]):
                fence = ""
            return update(line, False)
        if marker := re.match(r" {0,3}(`{3,}|~{3,}|-{4,}(?=\s*$))", line):
            fence = marker[1]
            return line

        # The release label applies to prose across the entire logical line.
        release = bool(RELEASE_LINE.match(line))
        if "`" not in line:
            return update(line, release)

        # Skip Markdown heading markers when finding inline code. A shell
        # comment or quoted argument still owns any backticks inside it.
        heading = re.match(r" {0,3}#{1,6}[ \t]+", line)
        offset = heading.end() if heading else 0
        if heading and HISTORY.match(line[offset:]):
            return line
        parts = []
        start = 0
        for token in TOKEN.finditer(line, offset):
            if token[0] == "`":
                parts.append(update(line[start : token.start()], release))
                start = token.end()
        parts.append(update(line[start:], release))
        return "`".join(parts)

    result = rewrite_current(text, update_inline)
    if strict and not has_install:
        raise ValueError("Missing current install examples in README-pypi.md")
    return result


def pin_readme(text: str, version: str) -> str:
    """Require a current install example and exact pins in the packaged README."""
    return rewrite_installs(text, version)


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
