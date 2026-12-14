"""Mechanical Python release updates. Run in a disposable candidate checkout."""

import argparse
import json
import os
import re
import subprocess
import tomllib
from pathlib import Path

SDK = "neo4j-agent-memory"
VERSION = r"\d+\.\d+\.\d+"
GOOGLE = Path("examples/financial-services-advisor/google-cloud-financial-advisor")
DOCKER = GOOGLE / "backend/requirements-docker.txt"
EXPECTATIONS = {
    "tests/docs/test_core_python_tutorials.py": r'str\(sdk\[0\]\.specifier\) == "==',
    "tests/examples/test_claude_code_team_memory_example.py": r'requirement.specifiers == \(\("==", "',
    "tests/examples/test_support_desk_agent_example.py": r'assert_library_pin\(.+minimum="',
    "tests/examples/_manifests.py": r'MIN_EXAMPLE_PIN = "',
}
PIN = re.compile(
    rf"(?<![\w.-])({SDK}(?:\[[\w., -]+\])?[ \t]*)(==|>=)[ \t]*{VERSION}"
    r"(?:[ \t]*,[ \t]*<[ \t]*\d+\.\d+(?:\.\d+)?)?"
)
EXCLUSIONS = {".git", ".venv", "node_modules", "dist", "build", "__pycache__", "frontend"}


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


def _targets(root):
    for path in [
        "README.md",
        "docs/MAINTAINING.md",
        *EXPECTATIONS,
        "tests/examples/test_manifest_pins.py",
    ]:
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
    if str(path) in EXPECTATIONS:
        text = re.sub(
            rf"{SDK}\[\.\.\.\]>={VERSION},<\d+\.\d+", f"{SDK}[...]>={version},<{cap}", text
        )
        text = re.sub(f"({EXPECTATIONS[str(path)]}){VERSION}", rf"\g<1>{version}", text)
        return re.sub(r'EXPECTED_CAP_HINT = "<\d+\.\d+"', f'EXPECTED_CAP_HINT = "<{cap}"', text)
    if path.name == "test_manifest_pins.py":
        # Keep the deliberately stale input and comparison table. Move only the
        # positive samples with the floor, including the above-minimum case.
        major, minor, patch = version.split(".")
        above = f"{major}.{minor}.{int(patch) + 1}"

        def sample(match):
            block = match[0]
            if "test_rejects_a_stale_floor" in block:
                return block
            floor = above if "test_accepts_a_floor_above_the_minimum" in block else version
            block = re.sub(
                rf"({SDK}(?:\[[\w,]+\])?>=){VERSION}(?:,<\d+\.\d+)?",
                lambda m: m[1] + floor + (f",<{cap}" if ",<" in m[0] else ""),
                block,
            )
            block = re.sub(rf'(floor == "){VERSION}', rf"\g<1>{floor}", block)
            return re.sub(r'(cap == ")\d+\.\d+', rf"\g<1>{cap}", block)

        return re.sub(r"(?ms)^def test_.*?(?=\n\n\n|\Z)", sample, text)

    def pin(match):
        return match[1] + ("==" + version if match[2] == "==" else f">={version},<{cap}")

    if path.suffix in {".adoc", ".md"}:
        history = re.compile(
            r"^\s*[>*_-]*\s*(?:since|formerly|previous(?:ly)?|historical(?:ly)?|before|"
            r"verified against|in (?:python )?v?\d+\.\d+)\b",
            re.I,
        )
        text = "".join(
            line if history.match(line) else PIN.sub(pin, line)
            for line in text.splitlines(keepends=True)
        )
    else:
        text = PIN.sub(pin, text)
    if path.suffix == ".adoc":
        # Explicit setup instructions and the tutorial's observable import check.
        # Leave claims about behaviour in particular releases for editorial review.
        text = re.sub(
            rf"""(version\(['"]{SDK}['"]\) == ['"]|SDK (?={VERSION} import verified)|"""
            rf"""Install Python |published Python (?={VERSION} package)){VERSION}""",
            rf"\g<1>{version}",
            text,
        )
    if path.name == "pyproject.toml":
        text = re.sub(rf'({SDK} = .*tag = "python-v){VERSION}', rf"\g<1>{version}", text)
    return text


def _locked(path, version):
    packages = tomllib.loads(path.read_text())["package"]
    return [p["version"] for p in packages if p["name"] == SDK] == [version]


def update_pins(root: Path, version: str, *, check=False) -> list[str]:
    """Return changed paths. In check mode report stale files without writing."""
    if not re.fullmatch(VERSION, version):
        raise ValueError("expected X.Y.Z")
    major, minor, _ = version.split(".")
    cap = f"{major}.{int(minor) + 1}"
    changed = []
    locks = set()
    for path in _targets(root):
        file = root / path
        if file.is_symlink():
            raise ValueError(f"unexpected symlink: {path}")
        if path.name == "uv.lock":
            if SDK in file.read_text():
                locks.add(path)
            continue
        before = file.read_text()
        if path.name == "pyproject.toml" and PIN.search(before):
            locks.add(path.with_name("uv.lock"))
        after = _rewrite(path, before, version, cap)
        if before != after:
            changed.append(str(path))
            if not check:
                file.write_text(after)
    for path in sorted(locks):
        lock = root / path
        if lock.is_symlink():
            raise ValueError(f"unexpected symlink: {path}")
        if (
            str(path.with_name("pyproject.toml")) in changed
            or not lock.exists()
            or not _locked(lock, version)
        ):
            if check:
                changed.append(str(path))
                continue
            # Keep dev sources and uv's existing resolutions for unrelated packages.
            before = lock.read_bytes() if lock.exists() else None
            subprocess.run(["uv", "lock"], cwd=lock.parent, check=True)
            if not _locked(lock, version):
                raise ValueError(f"{path} did not resolve {SDK} {version}")
            if before != lock.read_bytes():
                changed.append(str(path))
    export = root / DOCKER
    if (root / GOOGLE).exists():
        before = export.read_text() if export.exists() else ""
        exact = f"{SDK}=={version}"
        if exact not in before.splitlines() or str(DOCKER.with_name("uv.lock")) in changed:
            if check:
                changed.append(str(DOCKER))
            else:
                subprocess.run(["make", "docker-requirements"], cwd=root / GOOGLE, check=True)
                if exact not in export.read_text().splitlines():
                    raise ValueError(f"stale export: {DOCKER}")
                if before != export.read_text():
                    changed.append(str(DOCKER))
    return sorted(changed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    paths = update_pins(Path.cwd(), args.version, check=args.check)
    print(json.dumps(paths))
    raise SystemExit(int(args.check and bool(paths)))
