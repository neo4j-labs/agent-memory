"""Build and test Python distributions, or validate retained files against a release record."""

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from email.parser import Parser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROJECT = "neo4j-agent-memory"
SHA256 = re.compile(r"[0-9a-f]{64}")


def filenames(version: str) -> set[str]:
    if not re.fullmatch(r"(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}", version):
        raise ValueError(f"Invalid release version {version!r}")
    stem = f"neo4j_agent_memory-{version}"
    return {f"{stem}-py3-none-any.whl", f"{stem}.tar.gz"}


def check_identity(version: str, tag: str, sha: str, pr: int, notes_sha256: str, run_id: str):
    filenames(version)
    if tag != f"python-v{version}" or not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError("Expected the Python version tag and full merge SHA")
    if type(pr) is not int or pr < 1 or not re.fullmatch(r"[1-9][0-9]*", run_id):
        raise ValueError("Expected positive PR and run numbers")
    if not SHA256.fullmatch(notes_sha256):
        raise ValueError("Invalid reviewed notes digest")


def check_record(record: dict):
    identity = record.copy()
    files = identity.pop("files")
    check_identity(**identity)
    if files.keys() != filenames(record["version"]) or not all(
        SHA256.fullmatch(digest) for digest in files.values()
    ):
        raise ValueError(f"Invalid distribution names or hashes in record: {files}")


def _digests(dist: Path, version: str) -> dict[str, str]:
    expected = filenames(version)
    paths = list(dist.iterdir())
    observed = {path.name for path in paths}
    if observed != expected or any(path.is_symlink() or not path.is_file() for path in paths):
        raise ValueError(f"Expected regular files {expected}, found {observed}")
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def verify_files(dist: Path, record: dict):
    check_record(record)
    actual = _digests(dist, record["version"])
    if actual != record["files"]:
        raise ValueError(f"Expected {record['files']}, found {actual}")


def _metadata(path: Path, version: str) -> str:
    stem = f"neo4j_agent_memory-{version}"
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as wheel:
            data = wheel.read(f"{stem}.dist-info/METADATA")
    else:
        with tarfile.open(path) as sdist:
            data = sdist.extractfile(f"{stem}/PKG-INFO").read()
    return data.decode("utf-8")


def check_package(text: str, version: str):
    message = Parser().parsestr(text)
    if (
        message.defects
        or message.get_all("Name") != [PROJECT]
        or message.get_all("Version") != [version]
    ):
        raise ValueError(
            f"Expected {PROJECT} {version}, got {message['Name']} {message['Version']}"
        )
    return message


def check_metadata(text: str, version: str, readme: str):
    description = check_package(text, version).get_payload().strip()
    if description != readme.strip():
        raise ValueError("Packaged description differs from README-pypi.md")
    # Check the package callout, pip installs and uvx --from, leaving historical prose alone.
    pins = re.findall(r"neo4j-agent-memory(?:\[[^\]]+\])?\s*==\s*([\w.+*-]+)", description)
    installs = re.findall(
        r"(?:pip install|uvx --from)\s+['\"]?neo4j-agent-memory(?:\[[^\]]+\])?([^\s'\x60\"]*)",
        description,
    )
    if set(pins) != {version} or set(installs) != {f"=={version}"}:
        raise ValueError(
            f"Expected current install examples for {version}, found {pins}, {installs}"
        )


_PROBE = """
import sys
from importlib.metadata import version
from pathlib import Path
import neo4j_agent_memory as package

location = Path(package.__file__).resolve()
if not location.is_relative_to(Path(sys.prefix).resolve()):
    raise SystemExit(f"Unexpected import location {location}")
if version("neo4j-agent-memory") != sys.argv[1] or package.__version__ != sys.argv[1]:
    raise SystemExit(f"Unexpected installed version at {location}")
print(f"Verified {package.__version__} at {location}", file=sys.stderr)
"""


def smoke_install(path: Path, version: str):
    with tempfile.TemporaryDirectory() as tmp:
        env = Path(tmp).resolve() / "env"
        if env.is_relative_to(ROOT):
            raise ValueError("Use a temporary directory outside the checkout")
        python = env / "bin/python"
        subprocess.run(["uv", "venv", "--python", sys.executable, env], cwd=tmp, check=True)
        subprocess.run(
            ["uv", "pip", "install", "--python", python, path.resolve()], cwd=tmp, check=True
        )
        subprocess.run([python, "-I", "-c", _PROBE, version], cwd=tmp, check=True)


def build(dist: Path, **identity) -> dict:
    check_identity(**identity)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if identity["sha"] != head:
        raise ValueError(f"Expected merge SHA {identity['sha']}, checked out {head}")
    dist = dist.resolve()
    dist.mkdir(parents=True, exist_ok=True)
    if any(dist.iterdir()):
        raise ValueError(f"Build directory must be empty: {dist}")
    subprocess.run(
        ["uv", "build", "--no-create-gitignore", "--out-dir", dist], cwd=ROOT, check=True
    )
    version = identity["version"]
    record = dict(identity, files=_digests(dist, version))
    readme = (ROOT / "README-pypi.md").read_text(encoding="utf-8")
    for name in record["files"]:
        check_metadata(_metadata(dist / name, version), version, readme)
        smoke_install(dist / name, version)
    verify_files(dist, record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["build", "validate"])
    parser.add_argument("--dist", type=Path, required=True)
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--pr", type=int, required=True)
    for arg in ("version", "tag", "sha", "notes-sha256", "run-id"):
        parser.add_argument(f"--{arg}", required=True)
    args = vars(parser.parse_args())
    command = args.pop("command")
    dist = args.pop("dist")
    path = args.pop("record")
    if command == "build":
        if path.resolve().is_relative_to(dist.resolve()):
            parser.error("Store the record outside the distribution directory")
        record = build(dist, **args)
        with path.open("x", encoding="utf-8") as out:
            json.dump(record, out, indent=2, sort_keys=True)
    else:
        record = json.loads(path.read_text(encoding="utf-8"))
        if record != dict(args, files=record["files"]):
            parser.error("Release record does not match the expected identity")
        verify_files(dist, record)
    print(json.dumps(record, sort_keys=True))


if __name__ == "__main__":
    main()
