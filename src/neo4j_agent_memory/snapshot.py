"""Store snapshot and restore, so a read-path change is measured without re-ingesting.

Embedded Relate: the store is one file. `snapshot_relate` and `restore_relate`
copy it, and refuse while any connection holds it (relate-db locks the file).
Every file written here, copy or snapshot, is readable and writable by its owner
only (mode 0600 on POSIX systems), as relate-db creates a store file.

Any store (used for Neo4j): `snapshot_graph` writes the memory graph through
plain Cypher to a JSON-lines file, `restore_graph` reads it back into a store
whose schema has been set up and which holds no data. Nodes keep their labels
and properties, relationships their type and properties. The file's first line
is a header: the format, its version (1), the counts, and `meta`, the source
store's schema record (`schemaVersion`, `embeddingModel`, `embeddingDimensions`,
and `schemaDraft`, absent from a file written before drafts, which is read as
no draft). The restore verifies the counts and every field of `meta`, and raises
instead of returning a store that differs, so a snapshot of another schema
version or draft is refused. A store holding a node with any
label the schema does not know cannot be snapshotted. A restore is not one
transaction: if it fails part way, the error says so and the target must be
wiped before another attempt.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import IO, Any, Iterator

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.errors import ReadOnlyError, SnapshotError
from neo4j_agent_memory.schema import manager, v1
from neo4j_agent_memory.schema.manager import META_WORKSPACE
from neo4j_agent_memory.stores.base import GraphStore, is_read_only

FORMAT = "neo4j-agent-memory-snapshot"
_PRIVATE_MODE = 0o600  # every file written here: readable and writable by its owner only
PAGE = 2000
BATCH = 1000


@dataclass(frozen=True, slots=True)
class SnapshotInfo:
    nodes: int
    relationships: int
    schema_version: int | None
    embedding_model: str | None
    embedding_dimensions: int | None


# --- Embedded Relate: copy the file ----------------------------------------------------


def _refuse_if_held(path: Path) -> None:
    import relate

    try:
        relate.connect(os.fspath(path), read_only=True).close()
    except Exception as error:
        raise SnapshotError(f"cannot use {path}: a connection holds it or it is not a store ({error}). Close the store first.") from error


def _private(path: Path, mode: str) -> IO[Any]:
    """`path` opened for writing (truncated), readable and writable by its owner only, as
    relate-db makes a store file: a snapshot holds every user's memory. The mode is set on the
    open file as well, for a file left by an interrupted run, which `os.open` keeps as it was."""
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0), _PRIVATE_MODE)
    try:
        if hasattr(os, "fchmod"):
            os.fchmod(descriptor, _PRIVATE_MODE)
        return os.fdopen(descriptor, mode)
    except BaseException:
        os.close(descriptor)
        raise


def _copy(source: Path, target: Path, overwrite: bool) -> Path:
    if not source.is_file():
        raise SnapshotError(f"{source} does not exist")
    if target.exists():
        if not overwrite:
            raise SnapshotError(f"{target} already exists; pass overwrite=True to replace it")
        _refuse_if_held(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    _refuse_if_held(source)
    temporary = target.with_name(target.name + ".partial")
    try:
        with source.open("rb") as reader, _private(temporary, "wb") as writer:
            shutil.copyfileobj(reader, writer)
        os.replace(temporary, target)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return target


async def snapshot_relate(store_path: str | os.PathLike[str], snapshot_path: str | os.PathLike[str], *, overwrite: bool = False) -> Path:
    """Copy a closed Relate store file to `snapshot_path`."""
    return await asyncio.to_thread(_copy, Path(store_path), Path(snapshot_path), overwrite)


async def restore_relate(snapshot_path: str | os.PathLike[str], store_path: str | os.PathLike[str], *, overwrite: bool = False) -> Path:
    """Copy a snapshot to `store_path`, which must be closed if it exists."""
    return await asyncio.to_thread(_copy, Path(snapshot_path), Path(store_path), overwrite)


# --- Any store: export and import through Cypher ---------------------------------------


def _encode(value: Any) -> Any:
    if isinstance(value, datetime):
        return {"$datetime": value.isoformat()}
    if isinstance(value, dict):
        return {key: _encode(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_encode(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise SnapshotError(f"a property value of type {type(value).__name__} cannot be written to a snapshot: {value!r}")


def _decode(value: Any) -> Any:
    if isinstance(value, dict):
        if set(value) == {"$datetime"}:
            return datetime.fromisoformat(value["$datetime"])
        return {key: _decode(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_decode(item) for item in value]
    return value


async def _meta(store: GraphStore) -> dict[str, Any] | None:
    rows = await store.read(Q.META_READ, {"id": v1.META_ID, "workspaceId": META_WORKSPACE})
    return rows[0] if rows else None


async def _count(store: GraphStore, cypher: str) -> int:
    return (await store.read(cypher, {}))[0]["n"]


async def snapshot_graph(store: GraphStore, path: str | os.PathLike[str]) -> SnapshotInfo:
    """Write every node and relationship to `path`. The store should not be written meanwhile."""
    meta = await _meta(store)
    if meta is None:
        raise SnapshotError("the store has no schema record; run setup() first")
    origin = await manager.current.read_origin(store)
    expected_nodes = await _count(store, Q.SNAPSHOT_COUNT_NODES)
    expected_relationships = await _count(store, Q.SNAPSHOT_COUNT_RELATIONSHIPS)
    unknown = await store.read(Q.snapshot_unknown_labels(), {})
    if unknown:
        raise SnapshotError(f"the store holds nodes with labels a snapshot cannot hold: {[row['labels'] for row in unknown]}")

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".partial")
    nodes = relationships = 0
    try:
        with _private(temporary, "w") as out:

            def emit(record: dict[str, Any]) -> None:
                out.write(json.dumps(record, separators=(",", ":")) + "\n")

            emit({"format": FORMAT, "version": 1, "origin": origin, "meta": {k: meta[k] for k in manager.current.META_PROPERTIES},
                  "nodes": expected_nodes, "relationships": expected_relationships})
            for label in Q.SNAPSHOT_LABELS:
                after = None
                while True:
                    page = await store.read(Q.snapshot_nodes_read(label), {"after": after, "limit": PAGE})
                    if not page:
                        break
                    for row in page:
                        if row["key"] is None:
                            raise SnapshotError(f"a {label} node lacks its {Q.snapshot_key(label)}; a snapshot identifies nodes by it")
                        emit({"t": "node", "labels": sorted(row["labels"]), "key": row["key"], "props": _encode(row["props"])})
                    nodes += len(page)
                    after = page[-1]["key"]
                    keys = [row["key"] for row in page]
                    for row in await store.read(Q.snapshot_relationships_read(label), {"keys": keys}):
                        if row["target"] is None:
                            raise SnapshotError(f"a relationship from {label} {row['source']!r} ends at a node with no id")
                        emit({"t": "rel", "source": row["source"], "sourceLabel": label, "target": row["target"],
                              "targetLabel": Q.primary_label(row["targetLabels"]), "type": row["type"], "props": _encode(row["props"])})
                        relationships += 1
            # The write stages' cursors (PipelineMeta nodes, outside SNAPSHOT_LABELS), so a
            # restored store is not processed again. A store with none writes no record.
            for row in await store.read(Q.SNAPSHOT_CURSORS_READ, {}):
                emit({"cursor": _encode(row["props"])})
            if (nodes, relationships) != (expected_nodes, expected_relationships):
                raise SnapshotError(
                    f"exported {nodes} nodes and {relationships} relationships but the store holds "
                    f"{expected_nodes} and {expected_relationships}; the store changed during the export"
                )
        os.replace(temporary, target)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return SnapshotInfo(nodes, relationships, meta["schemaVersion"], meta["embeddingModel"], meta["embeddingDimensions"])


def _records(path: Path) -> Iterator[dict[str, Any]]:
    with path.open() as source:
        for line in source:
            yield json.loads(line)


async def _flush(store: GraphStore, groups: dict[Any, list[dict[str, Any]]], write: Any) -> None:
    for group, rows in groups.items():
        for start in range(0, len(rows), BATCH):
            await store.write(write(*group), {"rows": rows[start : start + BATCH]})
    groups.clear()


async def restore_graph(store: GraphStore, path: str | os.PathLike[str]) -> SnapshotInfo:
    """Load a snapshot into a store that has been through setup() and holds no data."""
    if is_read_only(store):
        raise ReadOnlyError("restore_graph() writes, and the target store is open read-only; nothing was restored")
    source = Path(path)
    header = next(_records(source), None)
    if not header or header.get("format") != FORMAT or header.get("version") != 1:
        raise SnapshotError(f"{source} is not a version 1 snapshot")
    recorded = {"schemaDraft": None, **header["meta"]}  # a header written before drafts: no draft
    meta = await _meta(store)
    if meta is None:
        raise SnapshotError("the target store has no schema record; run setup() on it before restoring")
    differing = {k: (recorded[k], meta[k]) for k in recorded if recorded[k] != meta[k]}
    if differing:
        raise SnapshotError(f"the snapshot and the target store differ in schema and embedding settings (snapshot, store): {differing}")
    if await store.read(Q.ANY_DATA, {}):
        raise SnapshotError("the target store already holds data; restore into an empty store")
    origin = header.get("origin")
    if origin is not None and (not isinstance(origin, str) or not origin.strip()):
        raise SnapshotError("invalid snapshot origin")
    _check_labels(source)
    try:
        found = await _load(store, source)
        if origin is not None and found == (header["nodes"], header["relationships"]):
            await store.write(Q.META_WRITE, {"id": "store", "workspaceId": META_WORKSPACE, "meta": {"origin": origin}})
    except Exception as error:
        raise SnapshotError(f"the restore failed part way ({error}); the target holds a partial restore, so wipe it before retrying") from error
    if found != (header["nodes"], header["relationships"]):
        raise SnapshotError(
            f"restored {found[0]} nodes and {found[1]} relationships, the snapshot holds {header['nodes']} and "
            f"{header['relationships']}; the target holds a partial restore, so wipe it before retrying"
        )
    return SnapshotInfo(found[0], found[1], recorded["schemaVersion"], recorded["embeddingModel"], recorded["embeddingDimensions"])


def _check_labels(source: Path) -> None:
    """Refuse a file holding a label the restore cannot write, before anything is written."""
    for record in _records(source):
        if record.get("t") == "node":
            labels = record["labels"]
        elif record.get("t") == "rel":
            labels = [record["sourceLabel"], record["targetLabel"]]
        else:
            continue
        unknown = sorted(str(label) for label in labels if label not in Q.SNAPSHOT_LABELS)
        if unknown or not labels:
            raise SnapshotError(f"{source} holds labels a snapshot cannot hold: {unknown or 'none'}; nothing was restored")


async def _load(store: GraphStore, source: Path) -> tuple[int, int]:
    # Nodes first, then relationships, which need both ends to exist.
    pending: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    count = 0
    for record in _records(source):
        if record.get("t") != "node":
            continue
        primary = Q.primary_label(record["labels"])
        extra = tuple(label for label in record["labels"] if label != primary)
        pending[(primary, extra)].append({"key": record["key"], "props": _decode(record["props"])})
        count += 1
        if count % BATCH == 0:
            await _flush(store, pending, Q.snapshot_nodes_write)
    await _flush(store, pending, Q.snapshot_nodes_write)

    relationships = 0
    for record in _records(source):
        if record.get("t") != "rel":
            continue
        group = (record["sourceLabel"], record["targetLabel"])
        pending[group].append({"source": record["source"], "target": record["target"], "type": record["type"], "props": _decode(record["props"])})
        relationships += 1
        if relationships % BATCH == 0:
            await _flush(store, pending, Q.snapshot_relationships_write)
    await _flush(store, pending, Q.snapshot_relationships_write)

    cursors = [{"id": record["cursor"]["id"], "props": _decode(record["cursor"])} for record in _records(source) if "cursor" in record]
    for start in range(0, len(cursors), BATCH):
        await store.write(Q.SNAPSHOT_CURSORS_WRITE, {"rows": cursors[start : start + BATCH]})
    return await _count(store, Q.SNAPSHOT_COUNT_NODES), await _count(store, Q.SNAPSHOT_COUNT_RELATIONSHIPS)
