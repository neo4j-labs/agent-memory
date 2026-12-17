"""Version 1 of the scoped, current-head-only transfer format."""

from __future__ import annotations

import json
import math
import os
from collections import Counter
from contextlib import contextmanager
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Any, Callable, Iterator, Sequence

from neo4j_agent_memory.errors import LocalStoreError
from neo4j_agent_memory.scope import _literal_id

if TYPE_CHECKING:
    from neo4j_agent_memory.slices import SliceInfo

FORMAT = "neo4j-agent-memory-slice"
VERSION = 1
COUNTS = {"node": "nodes", "rel": "relationships", "withdrawn": "withdrawn", "redirect": "redirects", "tombstone": "tombstones",
          "withdrawal": "withdrawals", "erasure": "erasures"}
GRAPH_VECTORS = frozenset(("structEmbedding", "neighbourhoodEmbedding"))
# Skill publication releases the procedure. Its training trace and step IDs remain private.
# Former agent IDs belong to unassigned runs, outside any agent's slice.
# Served users and message ids copied by a merge are private erasure evidence.
RESERVED = {"syncState", "sliceId", "pulledAt", "journalId", "priorSpace", "pendingLinks",
            "leaderTraceId", "provenanceJson", "summaryGeneration", "summaryInputs", "summaryInputVersion",
            "formerAgentId", "forUserId", "mergedMessages"}


def require(test: Any, detail: str) -> None:
    if not test:
        raise LocalStoreError(detail)


def timestamp(value: Any) -> bool:
    return isinstance(value, datetime) and value.utcoffset() is not None


def opaque_id(value: Any) -> bool:
    """Record keys and revisions are compared literally, never as space patterns."""
    return isinstance(value, str) and bool(value.strip())


def string(value: Any) -> bool:
    """A space owner must be an exact identity."""
    _literal_id(value)
    return opaque_id(value)


def pin_id(value: Any) -> bool:
    return opaque_id(value) and value != "*"


def group_link(parts: dict, nodes: dict, source: tuple, target: tuple, kind: str) -> None:
    """Children that travel with a selected or pinned item, shared by export and validation."""
    if kind in ("HAS_VERSION", "HAS_COMPONENT") or (kind == "HAS_STEP" and source[0] == "SkillVersion"):
        parts[source].add(target)
    if kind == "ALIAS_OF" or (kind in ("ABOUT", "GROUNDED_IN") and nodes[source]["props"].get("space") == "org:"):
        parts[target].add(source)


def closure(parts: dict, roots: set) -> set:
    result = set(roots)
    stack = list(roots)
    while stack:
        for child in parts[stack.pop()] - result:
            result.add(child)
            stack.append(child)
    return result


def _default(value: Any) -> dict:
    if timestamp(value):
        return {"$datetime": value.isoformat()}
    raise LocalStoreError("only timezone-aware timestamps are supported in a slice")


def encoded(record: dict | list) -> bytes:
    return (json.dumps(record, default=_default, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
            + "\n").encode("utf-8")


def _object(pairs: list[tuple[str, Any]]) -> Any:
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate field")
    if set(obj) == {"$datetime"}:
        value = datetime.fromisoformat(obj["$datetime"])
        require(timestamp(value), "slice timestamp has no time zone")
        return value
    return obj


def _number(token: str) -> float:
    n = float(token)
    require(math.isfinite(n), "invalid slice number")
    return n


@contextmanager
def staged(path: Path, header: dict, records: Sequence[dict | bytes]) -> Iterator[tuple[Path, SliceInfo]]:
    """Budgeted nodes arrive as their exact encoded lines. Other records are plain maps."""
    counts = Counter("node" if isinstance(r, bytes) else r["t"] for r in records)
    header.update({name: counts[tag] for tag, name in COUNTS.items()})
    path.parent.mkdir(parents=True, exist_ok=True)
    # Use a distinct private file even for concurrent exports to the same path.
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        try:
            f.write(encoded(header))
            digest = sha256()
            for row in records:
                line = row if isinstance(row, bytes) else encoded(row)
                f.write(line)
                digest.update(line)
            f.write(encoded({"t": "checksum", "sha256": digest.hexdigest()}))
            f.close()
            yield Path(f.name), info(header, records)
        finally:
            Path(f.name).unlink(missing_ok=True)


def write(path: Path, header: dict, records: Sequence[dict | bytes]) -> SliceInfo:
    with staged(path, header, records) as (temp, result):
        os.replace(temp, path)
        return result


def info(header: dict, records: Sequence[dict | bytes]) -> SliceInfo:
    from neo4j_agent_memory.slices import SliceInfo

    return SliceInfo(header["sliceId"], header["agent"], tuple(header["users"]), tuple(header["spaces"]),
                     header["issuedAt"], header["expiresAt"], header["nodes"], header["relationships"],
                     tuple(r["id"] for r in records if isinstance(r, dict) and r["t"] == "withdrawn"),
                     header["complete"], header["origin"],
                     header["tombstones"], header["withdrawals"], header["erasures"])


def read(path: Path) -> tuple[dict, list[dict]]:
    header, records, _ = read_verified(path)
    return header, records


def read_verified(path: Path) -> tuple[dict, list[dict], str]:
    """Bind a restart to the verified record bytes and the complete header."""
    try:
        with path.open("rb") as f:
            def decode(line: bytes) -> dict:
                obj = json.loads(line.decode("utf-8"), object_pairs_hook=_object,
                                 parse_float=_number, parse_constant=_number)
                require(isinstance(obj, dict), "expected a JSON object")
                return obj

            header = decode(f.readline())
            require(header.get("format") == FORMAT and type(header.get("version")) is int
                    and header["version"] == VERSION, "unknown slice format or version")
            require(header.get("complete") is True, "incomplete slice")
            require(all(string(header[k]) for k in ("origin", "agent", "sliceId")), "invalid slice identity")
            require(timestamp(header["issuedAt"]) and timestamp(header["expiresAt"])
                    and header["issuedAt"] < header["expiresAt"], "invalid slice dates")
            require(type(header["personalVectors"]) is bool, "invalid personal vectors flag")
            for name in ("users", "spaces"):
                values = header[name]
                require(isinstance(values, list) and all(map(string, values)) and len(set(values)) == len(values),
                        "invalid slice " + name)
            # Check the bytes as received, including the line terminators. The
            # checksum detects corruption. It does not authenticate the sender.
            digest = sha256()
            records = []
            for line in f:
                row = decode(line)
                if row.get("t") == "checksum":
                    require(row == {"t": "checksum", "sha256": digest.hexdigest()}, "invalid slice checksum")
                    require(not f.read(1), "unexpected data after slice checksum")
                    break
                digest.update(line)
                records.append(row)
            else:
                raise LocalStoreError("missing slice checksum")
        counts = Counter(r["t"] for r in records)
        require(counts.keys() <= COUNTS.keys(), "unknown slice record type")
        for tag, name in COUNTS.items():
            # Ordinary slices have no redirects. Preserve the original v1
            # envelope when reading files produced before that record existed.
            count = header.get(name, 0 if tag == "redirect" else None)
            require(type(count) is int and counts[tag] == count, f"wrong {name} count")
        require(all(set(r) == {"id", "t"} and pin_id(r["id"]) for r in records if r["t"] == "withdrawn"),
                "invalid withdrawn id")
        return header, records, sha256(encoded(header) + digest.digest()).hexdigest()
    except (ValueError, TypeError, KeyError, RecursionError, OverflowError) as exc:
        raise LocalStoreError("invalid slice data") from exc


def exact_ids(values: Sequence[str], name: str, valid: Callable[[object], bool]) -> tuple[str, ...]:
    if isinstance(values, str) or not isinstance(values, Sequence) or not all(map(valid, values)):
        raise ValueError(f"{name} must be a sequence of exact ids")
    return tuple(dict.fromkeys(values))



def read_info(path: str | Path) -> SliceInfo:
    """Check the transfer envelope and return its identity, lifetime and counts."""
    return info(*read(Path(path)))
