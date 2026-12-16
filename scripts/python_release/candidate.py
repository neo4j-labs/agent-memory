"""Prepare or check an isolated Python release checkout. No remote writes or model calls."""

from __future__ import annotations

import hashlib
import json
import re
from contextlib import ExitStack
from datetime import UTC, date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from . import editorial
from .evidence import (
    CHANGELOG,
    PACKAGE,
    PYTHON,
    REPO,
    VERSION,
    change_url,
    git,
    pin_readme,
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
    for path, pattern in patterns.items():
        source = git("show", f"{base}:{path}")
        matcher = re.compile(pattern + VERSION + '(?=")', re.M)
        files[path], count = matcher.subn(rf"\g<1>{version}", source)
        if count != 1:
            raise ValueError(f"missing or ambiguous version in {path}")
    files["README-pypi.md"] = pin_readme(git("show", f"{base}:README-pypi.md"), version)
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


def current_body(record: dict, text: str) -> str:
    _, unreleased, released = split_changelog(text)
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


def prepare(evidence: dict, draft: dict | None = None, version: str | None = None) -> dict:
    """Run on a disposable checkout at the reviewed base, or refresh its release PR."""
    record, files = proposal(evidence, draft, version)
    install(files)
    return record


def proposal(
    evidence: dict,
    draft: dict | None,
    version: str | None,
    overlay: dict[str, str] | None = None,
    *,
    fallback: str = "absent",
) -> tuple[dict, dict[Path, str]]:
    """Render and validate the entire candidate without changing the checkout."""
    ensure_paths()
    base, tag = evidence["base_sha"], evidence["previous_tag"]
    if previous_tag(base, evidence["published"]) != tag:
        raise ValueError("stale previous tag")
    previous = overlay.__getitem__ if overlay else read
    old = json.loads(previous(RECORD)) if overlay or Path(RECORD).exists() else {}
    refresh = old.get("previous_tag") == tag
    version = version or (old["version"] if refresh else evidence["recommendation"]["version"])
    validate_version(version, tag, evidence["published"])
    day = old["date"] if refresh else datetime.now(UTC).date().isoformat()
    changes = [{k: c[k] for k in ("sha", "url", "pr", "author")} for c in evidence["changes"]]
    urls = {c["url"] for c in changes}
    draft_error = None
    try:
        editorial.validate(draft, urls)
    except editorial.DraftError as exc:
        if draft is not None or fallback == "invalid":
            fallback = "invalid"
            draft_error = str(exc)
        draft = None
    manual_changelog = manual_notes = False
    body, highlights = editorial.render(evidence["unreleased"], draft)
    if refresh:
        old_changelog = previous(CHANGELOG)
        old_body = current_body(old, old_changelog)
        old_notes = previous(NOTES)
        old_tail = editorial.notes_tail(old["version"], old["changes"])
        if old_notes.count(old_tail) != 1:
            raise ValueError("restore the generated installation links and credits before refresh")
        manual_changelog = (
            old["manual_changelog"] or digest(old_changelog) != old["sha256"][CHANGELOG]
        )
        manual_notes = old["manual_notes"] or digest(old_notes) != old["sha256"][NOTES]
        if manual_changelog:
            body = old_body
        if manual_notes:
            highlights = old_notes.replace(old_tail, "").rstrip()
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
        "manual_changelog": manual_changelog,
        "manual_notes": manual_notes,
        "notes_path": NOTES,
        "sha256": {p: digest(text) for p, text in files.items()},
    }
    if draft is None:
        record["fallback"] = fallback
        if draft_error:
            record["draft_error"] = draft_error
    record["preview_sha256"] = digest(editorial.preview(record, files[NOTES]))
    files[RECORD] = json.dumps(record, indent=2, sort_keys=True) + "\n"
    checked = check(base, version, proposed=files)
    return checked, {Path(path): files[path] for path in PATHS}


def install(files: dict[Path, str]) -> None:
    """Stage beside each target and unwind handled failures in the disposable checkout."""
    # The checkout-free Upload job imports candidate without the writer helpers.
    from .rollback import create_parents, register_restore

    with ExitStack() as rollback:
        with ExitStack() as staging:
            staged = {}
            for target, text in files.items():
                create_parents(rollback, target)
                directory = staging.enter_context(TemporaryDirectory(dir=target.parent))
                staged[target] = Path(directory) / target.name
                staged[target].write_bytes(text.encode("utf-8"))
            for target, source in staged.items():
                original = target.read_bytes() if target.exists() else None
                register_restore(rollback, target, original)
                source.replace(target)
        rollback.pop_all()


def check(
    main: str,
    version: str | None = None,
    *,
    proposed: dict[str, str] | None = None,
    repair_paths: frozenset[str] = frozenset(),
) -> dict:
    """Compare the proposed or checked-out candidate with pre-merge main."""
    ensure_paths()
    require_sha(main)
    content = read if proposed is None else proposed.__getitem__
    record = json.loads(content(RECORD))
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
    if changed - set(PATHS) - repair_paths or record["notes_path"] != NOTES:
        raise ValueError("unexpected candidate paths")
    for path, expected in metadata(base, approved).items():
        if content(path) != expected:
            raise ValueError(f"stale version metadata in {path}")
    date.fromisoformat(record["date"])
    text = content(CHANGELOG)
    if changelog(base, approved, record["date"], current_body(record, text)) != text:
        raise ValueError("changelog history or footer mismatch")
    notes = content(NOTES)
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
        p: digest(proposed[p])
        if proposed is not None
        else hashlib.sha256(Path(p).read_bytes()).hexdigest()
        for p in PATHS
        if p != RECORD
    }:
        raise ValueError("file digest mismatch, refresh reviewed edits")
    if digest(editorial.preview(record, notes)) != record["preview_sha256"]:
        raise ValueError("preview digest mismatch")
    return record
