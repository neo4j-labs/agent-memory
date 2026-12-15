"""Mechanical Python release updates. Run in a disposable candidate checkout."""

import os
import re
import subprocess
import tomllib
from contextlib import ExitStack
from pathlib import Path

from .evidence import MCP_JSON_PIN, recognize_installs, replace_versions, version_tuple

SDK = "neo4j-agent-memory"
# Match existing source pins more loosely than requested release versions.
VERSION = r"\d+\.\d+\.\d+"
GOOGLE = Path("examples/financial-services-advisor/google-cloud-financial-advisor")
DOCKER = GOOGLE / "backend/requirements-docker.txt"
CONSUMER_VERSION_FILE = Path("scripts/python_release/consumer-version.txt")
PIN = re.compile(
    rf"(?<![\w.-])({SDK}(?:\[[\w., -]+\])?[ \t]*)(==|>=)[ \t]*{VERSION}"
    r"(?:[ \t]*,[ \t]*<[ \t]*\d+\.\d+(?:\.\d+)?)?"
)
EXCLUSIONS = {".git", ".venv", "node_modules", "dist", "build", "__pycache__", "frontend"}

# The SDK check in the tutorial setup is a specific command. Retain its
# quoting, whitespace and backslash continuations byte for byte.
BREAK = r"(?:\s|\\\r?\n)+"
ASSERTION = rf"""assert version\(['"]{SDK}['"]\) == ['"](?P<assertion>{VERSION})['"]"""
CONFIRMATION = rf"SDK (?P<confirmation>{VERSION}) import verified"
IMPORT_CHECK = re.compile(
    rf'python -c "from importlib.metadata import version;{BREAK}'
    rf"import neo4j_agent_memory;{BREAK}{ASSERTION};{BREAK}"
    rf"""print\('{CONFIRMATION}'\)"\s*"""
)


def allowed_content(path: str) -> bool:
    """Allow authored example programs and docs, never generated output or package files."""
    p = Path(path)
    if p.is_absolute() or str(p) != path or ".." in p.parts or EXCLUSIONS.intersection(p.parts):
        return False
    if path in {"README.md", "docs/modules/ROOT/nav.adoc"}:
        return True
    if path.startswith(("docs/modules/ROOT/pages/", "docs/modules/ROOT/partials/")):
        return p.suffix == ".adoc"
    return path.startswith(("examples/", "docs/modules/ROOT/examples/")) and p.suffix in {
        ".md",
        ".py",
    }


def read_consumer_version(root: Path) -> str:
    """Read the published version expected by consumer tests in this checkout."""
    return (root / CONSUMER_VERSION_FILE).read_text(encoding="utf-8").strip()


def next_minor(version: str) -> str:
    """Return the exclusive major.minor cap for a released version."""
    major, minor, _ = version_tuple(version)
    return f"{major}.{minor + 1}"


def _targets(root):
    for path in ("README.md", "docs/MAINTAINING.md", CONSUMER_VERSION_FILE):
        if (root / path).is_file():
            yield Path(path)
    for folder in ("examples", "docs/modules/ROOT"):
        for base, dirs, files in os.walk(root / folder):
            dirs[:] = sorted(set(dirs) - EXCLUSIONS)
            for name in sorted(files):
                path = (Path(base) / name).relative_to(root)
                if allowed_content(str(path)) or (
                    folder == "examples"
                    and (
                        name in {"pyproject.toml", "requirements.txt", "uv.lock"}
                        or name.endswith((".json.example", ".sh"))
                    )
                ):
                    yield path


def _rewrite(path, text, version, cap):
    if path == CONSUMER_VERSION_FILE:
        return f"{version}\n"

    def pin(match):
        return match[1] + ("==" + version if match[2] == "==" else f">={version},<{cap}")

    def update(span):
        line = span.pinned(version)
        if span.kind == "json":
            return MCP_JSON_PIN.sub(rf"\g<1>{version}", line)
        if span.kind in {"prose", "release"}:
            line = PIN.sub(pin, line)
        elif span.kind == "unfenced" and PIN.fullmatch(line.strip()):
            return PIN.sub(pin, line)

        if path.suffix != ".adoc":
            return line
        if span.kind == "shell" and (check := IMPORT_CHECK.fullmatch(line)):
            return replace_versions(
                line, (check.span("assertion"), check.span("confirmation")), version
            )
        if span.kind in {"unfenced", "expected"} and re.fullmatch(CONFIRMATION, line.strip()):
            return re.sub(VERSION, version, line)
        if span.kind == "unfenced" and re.fullmatch(ASSERTION, line.strip()):
            return re.sub(VERSION, version, line)
        if span.kind == "prose":
            return re.sub(
                rf"(^[= ]*Install Python |published Python (?={VERSION} package)){VERSION}",
                rf"\g<1>{version}",
                line,
            )
        return line

    if path.suffix in {".adoc", ".md"}:
        return "".join(update(span) for span in recognize_installs(text))
    text = PIN.sub(pin, text)
    if path.name == "pyproject.toml":
        text = re.sub(rf'({SDK} = .*tag = "python-v){VERSION}', rf"\g<1>{version}", text)
    return text


def _locked(path, version):
    packages = tomllib.loads(path.read_text())["package"]
    return [p["version"] for p in packages if p["name"] == SDK] == [version]


def _plan_pins(root: Path, version: str):
    """Schedule dependent work even when regenerating a lock may leave it unchanged."""
    cap = next_minor(version)
    rewrites = {}
    candidates = set()
    for path in _targets(root):
        file = root / path
        if file.is_symlink():
            raise ValueError(f"unexpected symlink: {path}")
        if path.name == "uv.lock":
            if SDK in file.read_text():
                candidates.add(path)
            continue
        with file.open(newline="") as source:
            before = source.read()
        if path.name == "pyproject.toml" and PIN.search(before):
            candidates.add(path.with_name("uv.lock"))
        after = _rewrite(path, before, version, cap)
        if before != after:
            rewrites[path] = after

    locks = []
    for path in sorted(candidates):
        lock = root / path
        if lock.is_symlink():
            raise ValueError(f"unexpected symlink: {path}")
        if (
            path.with_name("pyproject.toml") in rewrites
            or not lock.exists()
            or not _locked(lock, version)
        ):
            locks.append(path)

    export = root / DOCKER
    if export.is_symlink():
        raise ValueError(f"unexpected symlink: {DOCKER}")
    refresh_export = (root / GOOGLE).exists() and (
        DOCKER.with_name("uv.lock") in locks
        or not export.exists()
        or f"{SDK}=={version}" not in export.read_text().splitlines()
    )
    return rewrites, locks, refresh_export


def update_pins(root: Path, version: str, *, check=False) -> list[str]:
    """Report planned paths in check mode, or apply and report only byte changes."""
    rewrites, locks, refresh_export = _plan_pins(root, version)
    targets = [*rewrites, *locks]
    if refresh_export:
        targets.append(DOCKER)
    if check:
        return sorted(map(str, targets))

    before = {
        path: (root / path).read_bytes() if (root / path).exists() else None for path in targets
    }
    with ExitStack() as rollback:
        for path, original in before.items():
            if original is None:
                rollback.callback((root / path).unlink, missing_ok=True)
            else:
                rollback.callback((root / path).write_bytes, original)

        for path, text in rewrites.items():
            (root / path).write_text(text, newline="")
        for path in locks:
            # Keep dev sources and uv's existing resolutions for unrelated packages.
            lock = root / path
            subprocess.run(["uv", "lock"], cwd=lock.parent, check=True)
            if not _locked(lock, version):
                raise ValueError(f"{path} did not resolve {SDK} {version}")
        if refresh_export:
            subprocess.run(["make", "docker-requirements"], cwd=root / GOOGLE, check=True)
            if f"{SDK}=={version}" not in (root / DOCKER).read_text().splitlines():
                raise ValueError(f"stale export: {DOCKER}")

        changed = sorted(
            str(path) for path in targets if before[path] != (root / path).read_bytes()
        )
        rollback.pop_all()
    return changed
