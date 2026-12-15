"""Collect a reproducible Python change range. All remote metadata is supplied as data."""

from __future__ import annotations

import re
import shlex
import subprocess
from collections.abc import Iterator
from itertools import groupby
from os.path import basename
from typing import Literal, NamedTuple

REPO = "https://github.com/neo4j-labs/agent-memory"
PACKAGE = "neo4j-agent-memory"
VERSION = r"(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)"
HISTORY = re.compile(
    r"^\s*[>*_-]*\s*(?:since|formerly|previous(?:ly)?|historical(?:ly)?|before|"
    r"verified against|in (?:python )?v?\d+\.\d+)\b",
    re.I,
)
# Don't pair a prose apostrophe across inline code.
QUOTED = r"""
    (?<!\w)'[^']*' | (?<=\w)'[^'`]*' | "(?:\\\r?\n|\\.|[^"\\])*"
"""
# Outside inline code, skip quoted arguments, escapes and shell comments.
# Inside it, the closing backtick takes precedence over any shell syntax.
INLINE = re.compile(
    rf"`(?P<code>[^`]*)` | {QUOTED} | \\[^\r\n] | (?<![^\s;&|])[#](?s:.*)",
    re.VERBOSE,
)
# Keep source offsets. A hash begins a comment only at the start of a word.
TOKEN = re.compile(
    rf"""
    (?P<boundary> [#](?s:.*) | [;&|`] )
    | (?!\\\r?\n)  # A continuation can join word fragments, never start a word.
      (?: {QUOTED} | \\\r?\n(?=[^\s;&|`]) | \\[^\r\n] | [^\s"'\\`;&|] )+
    | ['"]
    """,
    re.VERBOSE,
)
EXTRAS = r"(?:\[[^\]]+\])?"
REQUIREMENT = re.compile(rf"(?P<name>[A-Za-z0-9._-]+){EXTRAS}(?P<pin>.*)")
RELEASE_LINE = re.compile(r"^[> *\t]*Python release:")
SETUP_PROSE = re.compile(r"^(?:=+ |Install Python |Use |This |These |\* |:description:)")
LISTING = re.compile(
    r"^ {0,3}(?:"
    r"(?P<markdown>`{3,}|~{3,})[ \t]*(?P<language>\S*)[^\n]*"
    r"|\[source[ \t]*,[ \t]*(?P<source>[^,\]\s]+)[^\n]*\][ \t]*\r?\n"
    r"[ \t]*(?P<asciidoc>-{4,})[ \t]*\r?)\n",
    re.MULTILINE | re.IGNORECASE,
)
MCP_JSON_PIN = re.compile(rf'("args"\s*:\s*\[\s*"--from"\s*,\s*"{PACKAGE}{EXTRAS}==){VERSION}(?=")')
RELEASE_PIN = re.compile(rf"""(?<![\w.-]){PACKAGE}(?![\w.-]){EXTRAS}(?P<pin>[^\s'"`]*)""")
PYTHON = ("src/", "tests/", "pyproject.toml", "uv.lock", "README-pypi.md")
CHANGELOG = "CHANGELOG.md"


def normalize_project_name(name: str) -> str:
    """PEP 503 name normalisation (``Neo4J_Agent.Memory`` -> ``neo4j-agent-memory``)."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _line_spans(text: str, *, shell: bool) -> Iterator[tuple[str, str]]:
    """Keep history and shell continuations together inside each physical block."""
    for line in re.split(r"((?<!\\)(?<!\\\r)\n)", text):
        if not line:
            continue
        if line == "\n" or HISTORY.match(line):
            yield "literal", line
        elif shell:
            yield "shell", line
        else:
            yield from _inline_spans(line)


def _inline_spans(line: str) -> Iterator[tuple[str, str]]:
    # A heading can contain inline code. Quoted arguments and shell comments
    # own any backticks inside them.
    heading = re.match(r" {0,3}#{1,6}[ \t]+", line)
    offset = heading.end() if heading else 0
    if heading and HISTORY.match(line[offset:]):
        yield "literal", line
        return

    prose = "release" if RELEASE_LINE.match(line) else "prose"
    start = 0
    for match in INLINE.finditer(line, offset) if "`" in line else ():
        source = match["code"]
        if source is None:
            continue
        yield prose, line[start : match.start()]
        yield "literal", "`"
        if line[: match.start()] == "Expected: ":
            yield "expected", source
        elif RELEASE_PIN.fullmatch(source):
            yield prose, source
        else:
            yield "inline", source
        yield "literal", "`"
        start = match.end()
    if not start and prose != "release" and not SETUP_PROSE.match(line):
        # Unfenced instructions can be direct commands or standalone pins.
        yield "unfenced", line
    else:
        yield prose, line[start:]


def document_spans(text: str) -> Iterator[tuple[str, str]]:
    """Resolve physical fences before logical lines, then inline code before commands."""
    start = 0
    while opening := LISTING.search(text, start):
        yield from _line_spans(text[start : opening.start()], shell=False)
        yield "literal", opening[0]
        fence = opening["markdown"] or opening["asciidoc"]
        language = (opening["source"] or opening["language"]).lower()
        closer = re.compile(rf"^ {{0,3}}{fence}{fence[0]}*[ \t]*\r?$", re.MULTILINE)
        closing = closer.search(text, opening.end())
        body = text[opening.end() : closing.start() if closing else len(text)]
        if language in {"", "bash", "sh", "shell", "console"}:
            yield from _line_spans(body, shell=True)
        else:
            yield ("json" if language == "json" else "literal"), body
        if closing:
            yield "literal", closing[0]
        start = closing.end() if closing else len(text)
    yield from _line_spans(text[start:], shell=False)


class Command(NamedTuple):
    """One shell command's SDK version offsets or a diagnostic, independent of policy."""

    kind: Literal["install", "unsupported", "non-install"]
    versions: tuple[tuple[int, int], ...] = ()
    diagnostic: str = ""


NON_INSTALL = Command("non-install")
Word = tuple[str, re.Match]  # Decoded argument and its original token, including quotes.

PIP_GLOBAL = {"--quiet": "flag", "-q": "flag", "--log": "value", "--timeout": "value"}
OPTION_RULES = {
    "pip": PIP_GLOBAL,
    "install": {
        **PIP_GLOBAL,
        "-U": "flag",
        "--upgrade": "flag",
        "--target": "value",
        "-t": "value",
        "--index-url": "value",
        "-i": "value",
        "--extra-index-url": "value",
    },
    "uvx": {
        "--offline": "flag",
        "--quiet": "flag",
        "--isolated": "flag",
        "-q": "flag",
        "--python": "value",
        "-p": "value",
        "--index": "value",
        "--with-requirements": "value",
        "--from": "requirement",
        "--with": "requirement",
    },
}


def _sdk_requirement(word: str) -> re.Match | None:
    match = REQUIREMENT.fullmatch(word)
    return match if match and normalize_project_name(match["name"]) == PACKAGE else None


def _ambiguous_install(words: list[Word], reason: str) -> Command:
    if any(_sdk_requirement(w.partition("=")[2] if w.startswith("-") else w) for w, _ in words):
        return Command("unsupported", diagnostic=f"Unsupported SDK install {reason}")
    return NON_INSTALL


def _requirements(arguments: list[Word]) -> Command:
    versions = []
    for word, token in arguments:
        match = _sdk_requirement(word)
        if not match:
            continue
        if not re.fullmatch("==" + VERSION, match["pin"]):
            return Command("unsupported", diagnostic=f"Expected an exact SDK pin in {word!r}")
        # A decoded exact pin may still be split by quotes or escapes.
        prefix, old, suffix = token[0].rpartition(match["pin"][2:])
        if not old or suffix.strip("\"'"):
            return Command(
                "unsupported", diagnostic=f"Expected a literal SDK version in {token[0]!r}"
            )
        start = token.start() + len(prefix)
        versions.append((start, start + len(old)))
    return Command("install", tuple(versions)) if versions else NON_INSTALL


def _python_pip_start(words: list[Word]) -> int | None:
    """Locate pip arguments without treating a script or another module as an install."""
    i = 1
    while i < len(words):
        flag = words[i][0]
        i += 1
        if not flag.startswith("-") or flag in {"-", "--"}:
            return None
        if flag.startswith("--"):
            if flag == "--check-hash-based-pycs":
                i += 1
            continue
        # The first value-taking short option owns the rest of the cluster
        # or the next word. Only -m selects a module (-Im pip, -mpip).
        option = re.search(r"[cmWX]", flag)
        if option is None:
            continue
        value = flag[option.end() :]
        if not value and i < len(words):
            value = words[i][0]
            i += 1
        if option[0] == "m":
            return i if value == "pip" else None
        if option[0] == "c":
            return None
    return None


def _launcher(words: list[Word]) -> tuple[str, int, bool] | Command:
    """Resolve the tool, first option and whether the launcher is unsupported."""
    tool = basename(words[0][0])
    i = 1
    # Parse unsupported launchers only to distinguish installs from other
    # subcommands and option values. Never rewrite those commands as prose.
    unsupported = False
    if tool == "uv":
        while i < len(words) and words[i][0] in {"--quiet", "-q", "--offline"}:
            i += 1
        if i < len(words) and words[i][0] == "pip":
            unsupported = i > 1
            tool, i = "pip", i + 1
    elif re.fullmatch(r"pip\d+(?:\.\d+)?", tool):
        unsupported = True
        tool = "pip"
    elif re.fullmatch(r"python(?:3(?:\.\d+)?)?", tool):
        pip_start = _python_pip_start(words)
        if pip_start is None:
            return NON_INSTALL
        unsupported = words[1][0] != "-m"
        tool, i = "pip", pip_start

    if tool not in {"pip", "uvx"}:
        if tool not in {"echo", "printf"} and any(
            w.partition("=")[0] in {"install", "--from", "--with"} for w, _ in words[1:]
        ):
            return _ambiguous_install(words, f"via {tool!r}")
        return NON_INSTALL

    return tool, i, unsupported


def _command_arguments(words: list[Word]) -> Command:
    """Read options once, switching from pip global rules only at the install subcommand."""
    launcher = _launcher(words)
    if isinstance(launcher, Command):
        return launcher
    phase, i, unsupported = launcher
    arguments = []
    while i < len(words):
        word, token = words[i]
        i += 1
        if word == "--":
            if phase == "install":
                arguments.extend(words[i:])
            break
        if not word.startswith("-"):
            if phase == "pip" and word == "install":
                phase = "install"
            elif phase == "install":
                arguments.append((word, token))
            else:
                break  # Another pip subcommand or the launched uvx tool owns the rest.
            continue

        option, equals, value = word.partition("=")
        rule = OPTION_RULES[phase].get(option)
        if rule == "flag" and not equals:
            continue
        if rule in {"value", "requirement"}:
            if not equals and i < len(words):
                value, token = words[i]
                i += 1
            if value and not value.startswith("-"):
                if rule == "requirement":
                    arguments.append((value, token))
                continue

        # Never guess an unknown option's arity. Discard just this command.
        return _ambiguous_install(words, f"option {word!r}")
    if unsupported:
        return _ambiguous_install(arguments, f"via {words[0][0]!r}")
    return _requirements(arguments)


def _commands(line: str) -> Iterator[Command]:
    for boundary, tokens in groupby(TOKEN.finditer(line), lambda t: t.lastgroup):
        if boundary:
            continue
        # Decode adjacent quoted and unquoted segments before comparing any words.
        words = []
        unmatched = False
        for token in tokens:
            if token[0] in {"'", '"'}:
                unmatched = True
                continue
            words.append((shlex.split(re.sub(r"\\\r?\n", "", token[0]))[0], token))
        if words:
            command = _command_arguments(words)
            if unmatched and command.kind == "install":
                command = Command("unsupported", diagnostic="Unsupported SDK install quoting")
            yield command


def replace_versions(source: str, ranges: tuple[tuple[int, int], ...], version: str) -> str:
    """Replace only recognized versions, working backwards to preserve offsets."""
    for start, end in reversed(ranges):
        source = source[:start] + version + source[end:]
    return source


class Span(NamedTuple):
    kind: str
    source: str
    commands: tuple[Command, ...]

    def pinned(self, version: str) -> str:
        ranges = tuple(span for command in self.commands for span in command.versions)
        return replace_versions(self.source, ranges, version)


def recognize_installs(text: str) -> Iterator[Span]:
    """Recognize shell commands in listings, inline code and unfenced instructions."""
    for kind, source in document_spans(text):
        commands = tuple(_commands(source)) if kind in {"shell", "inline", "unfenced"} else ()
        yield Span(kind, source, commands)


def pin_readme(text: str, version: str) -> str:
    """Require a current install example and exact pins in the packaged README."""

    def replace(match: re.Match) -> str:
        if not re.fullmatch("==" + VERSION, match["pin"]):
            raise ValueError(f"Expected an exact README-pypi.md pin in {match[0]!r}")
        return match[0].removesuffix(match["pin"]) + "==" + version

    has_install = False
    result = []
    for span in recognize_installs(text):
        for command in span.commands:
            if command.kind == "unsupported":
                raise ValueError(f"{command.diagnostic} in README-pypi.md")
            if command.kind == "install":
                has_install = True
        if span.kind == "release":
            result.append(RELEASE_PIN.sub(replace, span.source))
        else:
            result.append(span.pinned(version))
    if not has_install:
        raise ValueError("Missing current install examples in README-pypi.md")
    return "".join(result)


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
