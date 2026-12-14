"""Prepare or check an isolated Python release checkout. No remote writes or model calls."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import UTC, date, datetime
from pathlib import Path

from . import editorial
from .evidence import (
    CHANGELOG,
    PACKAGE,
    PYTHON,
    README_PIN,
    REPO,
    VERSION,
    change_url,
    collect,
    git,
    previous_tag,
    require_sha,
    split_changelog,
    version_tuple,
)

RECORD = ".github/python-release/record.json"
NOTES = ".github/python-release/notes.md"
RUNTIME = "src/neo4j_agent_memory/__init__.py"
PATHS = ("pyproject.toml", RUNTIME, "uv.lock", "README-pypi.md", CHANGELOG, NOTES, RECORD)


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def read(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


def metadata(base: str, version: str) -> dict[str, str]:
    """Replace only the project table, runtime constant, root package and current install pins."""
    patterns = {
        "pyproject.toml": r'(^\[project\]\n(?:[^\[\n][^\n]*\n|\n)*?version *= *")',
        RUNTIME: r'(^__version__ *= *")',
        "uv.lock": rf'(^\[\[package\]\]\nname = "{PACKAGE}"\nversion = ")',
    }
    files = {}
    for path, pattern in {**patterns, "README-pypi.md": None}.items():
        source = git("show", f"{base}:{path}")
        matcher = README_PIN if pattern is None else re.compile(pattern + VERSION + '(?=")', re.M)
        files[path], count = matcher.subn(rf"\g<1>{version}", source)
        if not count or (path != "README-pypi.md" and count != 1):
            raise ValueError(f"missing or ambiguous version in {path}")
    return files


def changelog(base: str, version: str, day: str, body: str) -> str:
    prefix, _, history = split_changelog(git("show", f"{base}:{CHANGELOG}"))
    link = f"[{version}]: {REPO}/releases/tag/python-v{version}\n"
    footer = re.search(r"^\[\d+\.\d+\.\d+\]: ", history, re.M)
    if footer:
        history = history[: footer.start()] + link + history[footer.start() :]
    else:
        history += "\n" + link
    return f"{prefix}\n## [{version}] - {day}\n\n{body}\n\n{history}"


def current_body(record: dict) -> str:
    _, unreleased, released = split_changelog(read(CHANGELOG))
    heading = f"## [{record['version']}] - {record['date']}\n"
    body, marker, _ = released.removeprefix(heading).partition("\n## [")
    if unreleased or not marker or not released.startswith(heading):
        raise ValueError("expected empty Unreleased and dated candidate heading")
    return body.strip()


def ensure_paths() -> None:
    for path in PATHS:
        file = Path(path)
        if file.is_symlink() or any(p.is_symlink() for p in file.parents):
            raise ValueError(f"unexpected symlink in {path}")


def validate_version(version: str, tag: str, published: list[str]) -> None:
    if version_tuple(version) <= version_tuple(tag[8:]) or version in published:
        raise ValueError("version must be newer and unpublished")


def prepare(
    evidence: dict, draft: dict | None = None, version: str | None = None, *, redraft: bool = False
) -> dict:
    """Run on a disposable checkout at the reviewed base, or refresh its release PR."""
    ensure_paths()
    base, tag = evidence["base_sha"], evidence["previous_tag"]
    if previous_tag(base, evidence["published"]) != tag:
        raise ValueError("stale previous tag")
    old = json.loads(read(RECORD)) if Path(RECORD).exists() else {}
    refresh = old.get("previous_tag") == tag
    version = version or (old["version"] if refresh else evidence["recommendation"]["version"])
    validate_version(version, tag, evidence["published"])
    day = old["date"] if refresh else datetime.now(UTC).date().isoformat()
    changes = [{k: c[k] for k in ("sha", "url", "pr", "author")} for c in evidence["changes"]]
    urls = {c["url"] for c in changes}
    try:
        editorial.validate(draft, urls)
    except ValueError:
        draft = None
    manual = False
    body, highlights = editorial.render(evidence["unreleased"], draft)
    if refresh:
        old_body = current_body(old)
        old_notes = read(NOTES)
        old_tail = editorial.notes_tail(old["version"], old["changes"])
        if old_notes.count(old_tail) != 1:
            raise ValueError("restore the generated installation links and credits before refresh")
        manual = old["manual"] or any(
            digest(read(p)) != old["sha256"][p] for p in (CHANGELOG, NOTES)
        )
        old_highlights = old_notes.replace(old_tail, "").rstrip()
        if redraft and draft is None and old["draft"]:
            # A failed new attempt uses the fallback for each unedited file.
            if manual:
                generated_body, generated_highlights = editorial.render("", old["draft"])
                if old_body != generated_body:
                    body = old_body
                if old_highlights != generated_highlights:
                    highlights = old_highlights
        elif manual or (draft is None and base == old["base_sha"]):
            body, highlights = old_body, old_highlights
            draft = old["draft"]
            if draft:
                editorial.validate(draft, urls)
    files = metadata(base, version)
    files[CHANGELOG] = changelog(base, version, day, body)
    files[NOTES] = highlights + "\n\n" + editorial.notes_tail(version, changes)
    record = {
        "base_sha": base,
        "previous_tag": tag,
        "version": version,
        "date": day,
        "recommendation": evidence["recommendation"],
        "published": evidence["published"],
        "changes": changes,
        "draft": draft,
        "manual": manual,
        "notes_path": NOTES,
        "sha256": {p: digest(text) for p, text in files.items()},
    }
    record["preview_sha256"] = digest(editorial.preview(record, files[NOTES]))
    files[RECORD] = json.dumps(record, indent=2, sort_keys=True) + "\n"
    for path, text in files.items():
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(text, encoding="utf-8")
    return record


def check(main: str, version: str | None = None) -> dict:
    """Compare the candidate checkout with pre-merge main, including unstaged changes."""
    ensure_paths()
    require_sha(main)
    record = json.loads(read(RECORD))
    base, tag, approved = record["base_sha"], record["previous_tag"], record["version"]
    require_sha(base)
    if version is not None and version != approved:
        raise ValueError("approved version mismatch")
    validate_version(approved, tag, record["published"])
    if (
        previous_tag(base, record["published"]) != tag
        or git("merge-base", main, base).strip() != base
    ):
        raise ValueError("invalid reviewed range")
    if git("diff", "--name-only", base, main, "--", *PYTHON, CHANGELOG, NOTES, RECORD):
        raise ValueError("relevant main drift, refresh the release PR")
    # Exclude changes made only on main after the candidate branched.
    fork = git("merge-base", main, "HEAD").strip()
    changed = set(git("diff", "--no-renames", "--name-only", fork).splitlines())
    changed.update(git("ls-files", "--others", "--exclude-standard").splitlines())
    if changed - set(PATHS) or record["notes_path"] != NOTES:
        raise ValueError("unexpected candidate paths")
    for path, expected in metadata(base, approved).items():
        if read(path) != expected:
            raise ValueError(f"stale version metadata in {path}")
    date.fromisoformat(record["date"])
    if changelog(base, approved, record["date"], current_body(record)) != read(CHANGELOG):
        raise ValueError("changelog history or footer mismatch")
    notes = read(NOTES)
    if not notes.endswith(editorial.notes_tail(approved, record["changes"])):
        raise ValueError("stale notes install, links or credits")
    reviewed = set(git("rev-list", "--first-parent", f"{tag}..{base}", "--", *PYTHON).splitlines())
    for change in record["changes"]:
        if change["sha"] not in reviewed or change["url"] != change_url(
            change["sha"], change["pr"]
        ):
            raise ValueError("unsupported change evidence")
    if record["draft"] is not None:
        editorial.validate(record["draft"], {c["url"] for c in record["changes"]})
    if record["sha256"] != {
        p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in PATHS if p != RECORD
    }:
        raise ValueError("file digest mismatch, refresh reviewed edits")
    if digest(editorial.preview(record, notes)) != record["preview_sha256"]:
        raise ValueError("preview digest mismatch")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    gather = commands.add_parser("collect")
    gather.add_argument("--base", required=True)
    for flag in ("pypi", "prs", "output"):
        gather.add_argument("--" + flag, type=Path, required=True)
    commands.add_parser("prompt").add_argument("--evidence", type=Path, required=True)
    build = commands.add_parser("prepare")
    build.add_argument("--evidence", type=Path, required=True)
    build.add_argument("--draft", type=Path)
    build.add_argument("--version")
    verify = commands.add_parser("check")
    verify.add_argument("--main", required=True)
    verify.add_argument("--version")
    commands.add_parser("preview")
    args = parser.parse_args()
    if args.command == "collect":
        data = collect(
            args.base, json.loads(args.pypi.read_text()), json.loads(args.prs.read_text())
        )
        args.output.write_text(json.dumps(data))
    elif args.command == "prompt":
        print(editorial.prompt(json.loads(args.evidence.read_text())))
    elif args.command == "prepare":
        try:
            draft = json.loads(args.draft.read_text()) if args.draft else None
        except (OSError, ValueError):
            draft = None
        result = prepare(json.loads(args.evidence.read_text()), draft, args.version)
        print(json.dumps(result))
    elif args.command == "check":
        print(json.dumps(check(args.main, args.version)))
    else:
        print(editorial.preview(json.loads(read(RECORD)), read(NOTES)), end="")


if __name__ == "__main__":
    main()
