"""Read PyPI evidence and recover original distributions without publishing."""

import hashlib
import json
import time
from http.client import HTTPException, HTTPSConnection
from pathlib import Path
from urllib.parse import urlsplit

from .distributions import PROJECT, SHA256, check_record, filenames


def _get(host: str, path: str) -> tuple[int, bytes]:
    connection = HTTPSConnection(host, timeout=10)
    try:
        connection.request("GET", path)
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


def lookup(version: str) -> dict | None:
    """Read the version endpoint once. Only a PyPI JSON 404 establishes absence."""
    filenames(version)
    status, data = _get("pypi.org", f"/pypi/{PROJECT}/{version}/json")
    if status == 404 and json.loads(data) == {"message": "Not Found"}:
        return None
    if status != 200:
        raise OSError(f"PyPI version lookup returned HTTP {status}")
    metadata = json.loads(data)
    info = metadata["info"]
    if info["name"] != PROJECT or info["version"] != version:
        raise ValueError(f"Unexpected PyPI project or version: {info['name']} {info['version']}")
    if not isinstance(metadata["urls"], list):
        raise ValueError("Missing PyPI file list")
    files = {}
    for item in metadata["urls"]:
        name = item["filename"]
        digest = item["digests"]["sha256"]
        if not isinstance(name, str) or name in files or not SHA256.fullmatch(digest):
            raise ValueError(f"Invalid or duplicate PyPI file: {name!r}")
        files[name] = {"sha256": digest, "url": item["url"]}
    return files


def _classify_lookup(
    version: str, expected: dict[str, str], *, after_upload: bool
) -> tuple[dict, bool]:
    """Classify one lookup into a fresh result and whether retrying is allowed."""
    try:
        files = lookup(version)
    except (OSError, HTTPException) as error:
        return (
            {
                "state": "unknown",
                "expected": expected,
                "observed": None,
                "detail": str(error),
            },
            True,
        )
    except (ValueError, KeyError, TypeError) as error:
        return (
            {
                "state": "unknown",
                "expected": expected,
                "observed": None,
                "detail": f"Invalid PyPI metadata: {error}",
            },
            False,
        )
    if files is None:
        if not after_upload:
            return {"state": "absent", "expected": expected, "observed": None}, False
        return (
            {
                "state": "unknown",
                "expected": expected,
                "observed": None,
                "detail": "PyPI has not confirmed publication",
            },
            True,
        )
    observed = {name: file["sha256"] for name, file in files.items()}
    if observed == expected:
        return {"state": "match", "expected": expected, "observed": observed}, False
    if not observed.items() < expected.items():
        return {"state": "conflict", "expected": expected, "observed": observed}, False
    return {"state": "partial", "expected": expected, "observed": observed}, after_upload


def reconcile(record: dict, *, after_upload: bool = False) -> dict:
    """Only 'absent' is eligible for approval. After upload only 'match' can advance."""
    check_record(record)
    expected = record["files"]
    result = {"state": "unknown", "expected": expected, "observed": None}
    for delay in (0, 2, 5, 10):
        if delay:
            time.sleep(delay)
        result, retry = _classify_lookup(record["version"], expected, after_upload=after_upload)
        if not retry:
            return result
    return result


def download_verified(version: str, expected: dict[str, str], dist: Path):
    """Fetch exact known files only. A historical recovery can supply PyPI's original hashes."""
    files = lookup(version)
    if files is None or expected.keys() != filenames(version):
        raise ValueError(f"No complete original evidence for {version}")
    observed = {name: file["sha256"] for name, file in files.items()}
    if observed != expected:
        raise ValueError(f"Expected {expected}, found {observed}")
    dist.mkdir(parents=True, exist_ok=True)
    if any(dist.iterdir()):
        raise ValueError(f"Download directory must be empty: {dist}")
    verified = {}
    for name, item in files.items():
        url = urlsplit(item["url"])
        if (
            url.scheme != "https"
            or url.netloc != "files.pythonhosted.org"
            or not url.path.endswith("/" + name)
        ):
            raise ValueError(f"Unexpected PyPI URL for {name}")
        status, data = _get(url.netloc, url.path)
        digest = hashlib.sha256(data).hexdigest()
        if status != 200 or digest != expected[name]:
            raise ValueError(f"{name}: HTTP {status}, expected {expected[name]}, received {digest}")
        verified[name] = data
    for name, data in verified.items():
        with (dist / name).open("xb") as out:
            out.write(data)
