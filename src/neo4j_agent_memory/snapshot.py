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
store's schema record (`schemaVersion`, `embeddingModel` and `embeddingDimensions`).
The restore verifies the counts and every field of `meta`, and raises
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
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime
from itertools import islice
from pathlib import Path
from typing import IO, Any, AsyncIterator, Generator

from neo4j_agent_memory import keys, queries as Q
from neo4j_agent_memory._file_io import enter_file, file_call
from neo4j_agent_memory.errors import ReadOnlyError, SnapshotError
from neo4j_agent_memory.schema import manager, v1
from neo4j_agent_memory.schema.erasure_records import ERASURE_PREFIX
from neo4j_agent_memory.schema.sync_records import SYNC_RECORDS
from neo4j_agent_memory.schema.manager import META_WORKSPACE
from neo4j_agent_memory.spaces import sole_supporting_user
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
    skipped: int = 0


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


def _durable_metadata(props: dict) -> dict | None:
    """Keep only the fields needed to resume a cache or recognize a duplicate delivery."""
    for record in SYNC_RECORDS:
        if record.matches(props["id"]):
            return {**{k: props[k] for k in ("id", "workspaceId") if k in props}, **record.properties(props)}
    if "leaseHolder" in props or "leaseUntil" in props:
        if props.get("updatedAt") is None and props.get("throughIndex") is None:
            return None
        return {k: v for k, v in props.items() if k not in ("leaseHolder", "leaseUntil")}
    return props


def _emit(out: IO[str], record: dict[str, Any]) -> None:
    out.write(json.dumps(record, separators=(",", ":")) + "\n")


def _emit_nodes(out: IO[str], label: str, rows: list[dict[str, Any]]) -> None:
    for row in rows:
        if row["key"] is None:
            raise SnapshotError(f"a {label} node lacks its {Q.snapshot_key(label)}; a snapshot identifies nodes by it")
        _emit(out, {"t": "node", "labels": sorted(row["labels"]), "key": row["key"], "props": _encode(row["props"])})


def _emit_links(out: IO[str], label: str, rows: list[dict[str, Any]]) -> None:
    for row in rows:
        if row["target"] is None:
            raise SnapshotError(f"a relationship from {label} {row['source']!r} ends at a node with no id")
        _emit(out, {"t": "rel", "source": row["source"], "sourceLabel": label, "target": row["target"],
                    "targetLabel": Q.primary_label(row["targetLabels"]), "type": row["type"], "props": _encode(row["props"])})


def _emit_cursors(out: IO[str], rows: list[dict[str, Any]]) -> None:
    for row in rows:
        if props := _durable_metadata(row["props"]):
            _emit(out, {"cursor": _encode(props)})


async def snapshot_graph(store: GraphStore, path: str | os.PathLike[str]) -> SnapshotInfo:
    """Write every node and relationship to `path`. The store should not be written meanwhile."""
    meta = await _meta(store)
    if meta is None:
        raise SnapshotError("the store has no schema record; run setup() first")
    await manager.require_schema_record(store)
    level_keys = await manager.uses_level_keys(store)
    origin = await manager.current.read_origin(store)
    expected_nodes = await _count(store, Q.SNAPSHOT_COUNT_NODES)
    expected_relationships = await _count(store, Q.SNAPSHOT_COUNT_RELATIONSHIPS)
    unknown = await store.read(Q.snapshot_unknown_labels(), {})
    if unknown:
        raise SnapshotError(f"the store holds nodes with labels a snapshot cannot hold: {[row['labels'] for row in unknown]}")

    target = Path(path)
    await file_call(target.parent.mkdir, parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".partial")
    nodes = relationships = 0
    files = ExitStack()
    try:
        try:
            out = await enter_file(files, _private, temporary, "w")
            await file_call(_emit, out, {
                "format": FORMAT, "version": 1, "origin": origin, **({"levelEntityKeys": True} if level_keys else {}),
                "meta": {k: meta[k] for k in manager.current.META_PROPERTIES},
                "nodes": expected_nodes, "relationships": expected_relationships,
            })
            for label in Q.SNAPSHOT_LABELS:
                after = None
                while True:
                    page = await store.read(Q.snapshot_nodes_read(label), {"after": after, "limit": PAGE})
                    if not page:
                        break
                    await file_call(_emit_nodes, out, label, page)
                    nodes += len(page)
                    after = page[-1]["key"]
                    keys = [row["key"] for row in page]
                    links = await store.read(Q.snapshot_relationships_read(label), {"keys": keys})
                    await file_call(_emit_links, out, label, links)
                    relationships += len(links)
            # Durable PipelineMeta records live outside SNAPSHOT_LABELS.
            after, workspace = None, ""
            while True:
                page = await store.read(Q.SNAPSHOT_CURSORS_READ,
                                        {"after": after, "afterWorkspace": workspace, "limit": BATCH})
                await file_call(_emit_cursors, out, page)
                if len(page) < BATCH:
                    break
                after, workspace = page[-1]["id"], page[-1]["props"].get("workspaceId") or ""
            if (nodes, relationships) != (expected_nodes, expected_relationships):
                raise SnapshotError(
                    f"exported {nodes} nodes and {relationships} relationships but the store holds "
                    f"{expected_nodes} and {expected_relationships}; the store changed during the export"
                )
        finally:
            await file_call(files.close)
        await file_call(os.replace, temporary, target)
    except BaseException:
        await file_call(temporary.unlink, missing_ok=True)
        raise
    return SnapshotInfo(nodes, relationships, meta["schemaVersion"], meta["embeddingModel"], meta["embeddingDimensions"])


def _records(path: Path) -> Generator[dict[str, Any], None, None]:
    with path.open() as source:
        for line in source:
            yield json.loads(line)


async def _stream_records(path: Path) -> AsyncIterator[dict[str, Any]]:
    """Read and decode one bounded batch at a time between async store writes."""
    records = _records(path)
    try:
        while batch := await file_call(list, islice(records, BATCH)):
            for record in batch:
                yield record
    finally:
        await asyncio.to_thread(records.close)


async def _flush(store: GraphStore, groups: dict[Any, list[dict[str, Any]]], write: Any) -> None:
    for group, rows in groups.items():
        for start in range(0, len(rows), BATCH):
            await store.write(write(*group), {"rows": rows[start : start + BATCH]})
    groups.clear()


async def restore_graph(store: GraphStore, path: str | os.PathLike[str], *,
                        forgotten: GraphStore | str | os.PathLike[str] | None = None) -> SnapshotInfo:
    """Load a snapshot into a store that has been through setup() and holds no data."""
    if is_read_only(store):
        raise ReadOnlyError("restore_graph() writes, and the target store is open read-only; nothing was restored")
    source = Path(path)
    header = await asyncio.to_thread(lambda: next(_records(source), None))
    if not header or header.get("format") != FORMAT or header.get("version") != 1:
        raise SnapshotError(f"{source} is not a version 1 snapshot")
    recorded = header["meta"]
    if "schemaDraft" in recorded or "schemaDraft" in header:
        raise SnapshotError("a development draft snapshot cannot be restored, rebuild the store")
    if set(recorded) != set(manager.current.META_PROPERTIES):
        raise SnapshotError("invalid snapshot schema or embedding metadata")
    meta = await _meta(store)
    if meta is None:
        raise SnapshotError("the target store has no schema record; run setup() on it before restoring")
    await manager.require_schema_record(store)
    differing = {k: (recorded[k], meta[k]) for k in recorded if recorded[k] != meta[k]}
    if differing:
        raise SnapshotError(f"the snapshot and the target store differ in schema and embedding settings (snapshot, store): {differing}")
    if await store.read("MATCH (n) WHERE NOT n:PipelineMeta AND NOT n:Tombstone AND NOT n:Withdrawal "
                        "RETURN 1 AS found LIMIT 1", {}):
        raise SnapshotError("the target store already holds data; restore into an empty store")
    origin = header.get("origin")
    if origin is not None and (not isinstance(origin, str) or not origin.strip()):
        raise SnapshotError("invalid snapshot origin")
    await asyncio.to_thread(_check_labels, source)
    ledger = _Ledger(origin)
    await ledger.merge(store, target=True)
    if forgotten is not None:
        if isinstance(forgotten, (str, os.PathLike)):
            await asyncio.to_thread(ledger.read_file, Path(forgotten))
        else:
            await ledger.merge(forgotten)
    await asyncio.to_thread(ledger.read_file, source)
    await asyncio.to_thread(ledger.plan, source)
    try:
        await ledger.write(store)
        found = await _load(store, source, ledger)
        complete = ledger.complete(found, header)
        if complete:
            # Older version 2 snapshots predate the reverse membership links.
            await manager.current.backfill_support(store)
        if complete and origin is not None:
            level_keys = header.get("levelEntityKeys") is True
            await store.write(Q.META_WRITE, {"id": "store", "workspaceId": META_WORKSPACE,
                                             "meta": {"origin": origin, "levelEntityKeys": level_keys or None}})
            manager.remember_key_format(store, level_keys)
    except Exception as error:
        raise SnapshotError(f"the restore failed part way ({error}); the target holds a partial restore, so wipe it before retrying") from error
    if not complete:
        raise SnapshotError(
            f"restored {found[0]} nodes and {found[1]} relationships, the snapshot holds {header['nodes']} and "
            f"{header['relationships']}; the target holds a partial restore, so wipe it before retrying"
        )
    return SnapshotInfo(found[0], found[1], recorded["schemaVersion"], recorded["embeddingModel"],
                        recorded["embeddingDimensions"], len(ledger.skip) + ledger.links)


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


def _prepare_relationship(record: dict[str, Any], ledger: _Ledger) -> dict[str, Any] | None:
    """Apply redirects, erasures and legacy repairs before grouping a snapshot edge."""
    source, target = record["source"], record["target"]
    labels = record["sourceLabel"], record["targetLabel"]
    kind = record["type"]
    if kind == "ABOUT" and labels == ("Statement", "Entity"):
        target = ledger.fact_targets.pop((source, target), target)
    if (labels[0], source) in ledger.skip or (labels[1], target) in ledger.skip:
        return None
    props = _decode(record["props"])
    if labels[0] != "EntityContribution":
        ledger.clean_sources(props)
    if labels == ("Entity", "Entity"):
        if not ledger.restore_relationship(props):
            return None
        if kind == "SAME_AS":
            # Earlier version 2 snapshots predate the stored review key.
            props["itemId"] = keys.review_item_id(source, target)
    return {"source": source, "target": target, "type": kind, "props": props}


async def _load(store: GraphStore, source: Path, ledger: _Ledger) -> tuple[int, int]:
    # Nodes first, then relationships, which need both ends to exist.
    pending: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    count = 0
    async for record in _stream_records(source):
        if record.get("t") != "node":
            continue
        primary = Q.primary_label(record["labels"])
        if primary in ("Tombstone", "Withdrawal") or (primary, record["key"]) in ledger.skip:
            continue
        extra = tuple(label for label in record["labels"] if label != primary)
        props = ledger.properties((primary, record["key"]), _decode(record["props"]))
        pending[(primary, extra)].append({"key": record["key"], "props": props})
        count += 1
        if count % BATCH == 0:
            await _flush(store, pending, Q.snapshot_nodes_write)
    await _flush(store, pending, Q.snapshot_nodes_write)

    relationships = 0
    async for record in _stream_records(source):
        if record.get("t") != "rel":
            continue
        edge = _prepare_relationship(record, ledger)
        if edge is None:
            ledger.links += 1
            continue
        pending[record["sourceLabel"], record["targetLabel"]].append(edge)
        relationships += 1
        if relationships % BATCH == 0:
            await _flush(store, pending, Q.snapshot_relationships_write)
    await _flush(store, pending, Q.snapshot_relationships_write)

    await ledger.reselect(store)
    cursors = []
    async for record in _stream_records(source):
        cursor = record.get("cursor")
        if cursor is None or cursor["id"].startswith(ERASURE_PREFIX):
            continue
        props = _durable_metadata(cursor)
        if props is None or props.get("userId") in ledger.erased:
            continue
        cursors.append({"id": props["id"], "props": _decode(props)})
        if len(cursors) == BATCH:
            await store.write(Q.SNAPSHOT_CURSORS_WRITE, {"rows": cursors})
            cursors = []
    if cursors:
        await store.write(Q.SNAPSHOT_CURSORS_WRITE, {"rows": cursors})
    return await _count(store, Q.SNAPSHOT_COUNT_NODES), await _count(store, Q.SNAPSHOT_COUNT_RELATIONSHIPS)


_NodeKey = tuple[str, str]


class _Grounding:
    """Index only source ids and access metadata while planning an older snapshot.

    An erasure may leave an item intact but change who can read it. Reconstruct
    the surviving support before importing text, including on a partial restore.
    """

    def __init__(self) -> None:
        self.users: dict[str, str | None] = {}
        self.runs: dict[_NodeKey, str] = {}
        self.spaces: dict[_NodeKey, str] = {}
        self.sources: dict[_NodeKey, set[_NodeKey]] = defaultdict(set)
        self.peers: dict[_NodeKey, set[_NodeKey]] = defaultdict(set)
        self.changed: set[str] = set()
        self.history: set[_NodeKey] = set()

    def node(self, key: _NodeKey, props: dict) -> None:
        label, identifier = key
        if label == "Conversation":
            self.users[identifier] = props.get("userId")
        if run := props.get("conversationId"):
            self.runs[key] = run
        if label == "Proposal" and props.get("status") == "promoted" and props.get("kind") in ("fact", "decision"):
            # The direct source of a published statement lives on its private
            # proposal. A release can leave this as the only link to the user.
            if run := props.get("previousConversation"):
                self.runs[("Statement", props["itemId"])] = run
        if label in ("Statement", "Reflection", "SkillVersion"):
            self.spaces[key] = props.get("space", "")
        if label == "MemoryRevision" and props.get("head") is False:
            self.history.add(key)

    def edge(self, start: _NodeKey, kind: str, end: _NodeKey) -> None:
        if (start[0] in ("Statement", "Reflection", "SkillVersion")
                and kind in ("EXTRACTED_FROM", "GROUNDED_IN", "DISTILLED_FROM")):
            self.sources[start].add(end)
        elif kind == "RESTATES":
            self.peers[start].add(end)
            self.peers[end].add(start)
        elif start[0] == "Conversation" and kind in ("HAS_MESSAGE", "HAS_TRACE", "HAS_OBSERVATION", "HAS_REFLECTION"):
            self.runs[end] = start[1]

    def repair(self, ledger: _Ledger, children: dict[_NodeKey, list[_NodeKey]]) -> None:
        gone = {key for label, key in ledger.skip if label == "Conversation"}
        if not gone:
            return
        for key, space in self.spaces.items():
            if key in ledger.skip or space.startswith("user:"):
                continue
            label, _ = key
            sources = set(self.sources.get(key, ()))
            if label == "Statement":
                # Corroboration is through another statement in the same space.
                for peer in self.peers.get(key, ()):
                    if self.spaces.get(peer) == space:
                        sources.update(self.sources.get(peer, ()))
            if label == "Reflection":
                # A recurring reflection rests on periods, then on conversation summaries.
                for period in tuple(sources):
                    sources.update(self.sources.get(period, ()))
            support = {self.runs[s] for s in sources if self.runs.get(s) in self.users}
            lost_direct = self.runs.get(key) in gone
            if not lost_direct and support.isdisjoint(gone):
                continue
            remaining = support - gone
            if label == "SkillVersion":
                if remaining:
                    ledger.updates[key]["memberCount"] = sum(self.runs.get(s) in remaining for s in sources)
                else:
                    ledger.empty.add(key)
                continue
            if not remaining:
                ledger.skip.add(key)
                continue
            self.changed.add(key[1])
            if lost_direct:
                ledger.updates[key]["conversationId"] = None
            if space.startswith("agent:"):
                field = "userId" if label == "Reflection" else "boundUserId"
                ledger.updates[key][field] = sole_supporting_user({self.users.get(run) for run in remaining})
            if label == "Statement":
                # Keep content-free revision shells when explicitly tombstoned.
                # Older erasures left no such record, so still prune their history.
                ledger.skip.update(self.history.intersection(children.get(key, ())) - ledger.empty)


class _Ledger:
    """Combine deletion evidence before importing any content. Origin mismatches fail closed."""

    def __init__(self, origin: str | None):
        self.origin = origin
        self.marks: dict[tuple[str, str], dict] = {}
        self.erased: dict[str, dict] = {}
        self.skip: set[tuple[str, str]] = set()
        self.empty: set[tuple[str, str]] = set()
        self.rechoose: list[tuple[dict, list[dict]]] = []
        self.fact_targets: dict[tuple[str, str], str] = {}
        self.relations: dict[str, tuple[dict, bool]] = {}
        self.archive: set[tuple[str, str]] = set()
        self.updates: dict[_NodeKey, dict] = defaultdict(dict)
        self.links = 0
        self.extra = 0

    def add(self, label: str, p: dict) -> None:
        if label == "PipelineMeta":
            user = p["id"][7:]
            if user not in self.erased or p["erasedAt"] > self.erased[user]["erasedAt"]:
                self.erased[user] = p
        else:
            if p["origin"] != self.origin:
                raise SnapshotError("deletion records belong to a different store origin")
            self.marks[label, p["id"]] = p

    async def merge(self, store: GraphStore, *, target: bool = False) -> None:
        incoming = await manager.current.read_origin(store)
        if not target and incoming != self.origin:
            raise SnapshotError("the forgotten store and snapshot have different origins")
        for label in ("Tombstone", "Withdrawal", "PipelineMeta"):
            where = f" WHERE n.id STARTS WITH '{ERASURE_PREFIX}' AND n.erasedAt IS NOT NULL" if label == "PipelineMeta" else ""
            rows = await store.read(f"MATCH (n:{label}){where} RETURN properties(n) AS props", {})
            if rows and incoming != self.origin:
                raise SnapshotError("the target holds records of another origin")
            for row in rows:
                self.add(label, row["props"])

    def read_file(self, source: Path) -> None:
        records = _records(source)
        header = next(records, {})
        if header.get("format") != FORMAT or header.get("origin") != self.origin:
            raise SnapshotError("the forgotten file must be a snapshot of the same origin")
        for row in records:
            if "cursor" in row and "erasedAt" in row["cursor"]:
                self.add("PipelineMeta", _decode(row["cursor"]))
            elif row.get("t") == "node" and row["labels"][0] in ("Tombstone", "Withdrawal"):
                self.add(row["labels"][0], _decode(row["props"]))

    def plan(self, source: Path) -> None:
        if not self.marks and not self.erased:
            return
        retired, withdrawals = set(), defaultdict(set)
        for (label, _), props in self.marks.items():
            if label == "Tombstone":
                retired.add((props["identifier"], props.get("rev")))
            else:
                withdrawals[props["identifier"], props["space"]].add(props["rev"])
        self.extra = len(self.marks)
        # Do not leave owned child nodes (such as an alias or a skill step) orphaned.
        children = defaultdict(list)
        owners, versions, parent = {}, {}, {}
        merged: dict[str, str] = {}
        changed_entities: set[str] = set()
        support = defaultdict(dict)
        proposals: dict[_NodeKey, set[str]] = {}
        grounding = _Grounding() if self.erased else None
        for row in _records(source):
            if row.get("t") == "rel":
                a, b = (row["sourceLabel"], row["source"]), (row["targetLabel"], row["target"])
                if grounding:
                    grounding.edge(a, row["type"], b)
                if row["type"] == "HAS_VERSION":
                    parent[b] = a
                elif row["type"] == "CONTRIBUTES_TO":
                    parent[a] = b
                elif a[0] == "EntityContribution" and row["type"] in ("SUPPORTED_BY", "TARGETS"):
                    field = "positions" if row["type"] == "SUPPORTED_BY" else "values"
                    support[a][field] = _decode(row["props"])
                    children[b].append(a)
                if row["type"] in ("HAS_VERSION", "HAS_STEP", "HAS_COMPONENT", "HAS_VERDICT", "HAS_MESSAGE",
                                   "HAS_TRACE", "HAS_OBSERVATION", "HAS_REFLECTION", "USED_TOOL", "EARLIER_REVISION"):
                    children[a].append(b)
                elif row["type"] in ("ALIAS_OF", "CONTRIBUTES_TO"):
                    children[b].append(a)
                continue
            if row.get("t") != "node":
                continue
            label = Q.primary_label(row["labels"])
            if label in ("Tombstone", "Withdrawal"):
                self.extra -= 1
                continue
            key = (label, row["key"])
            p = _decode(row["props"])
            if grounding:
                grounding.node(key, p)
            if label == "Proposal":
                # Only the representative has a PROPOSES edge. Review text,
                # evidence and decisions also depend on unlinked supporters
                # and comparisons. Index their ids without keeping any text.
                proposals[key] = set(p.get("supportIds", ()))
                proposals[key].update(p[k] for k in ("itemId", "targetId", "supersedesId") if p.get(k))
                binding = p.get("previousBinding")
                if binding in self.erased and (
                    not p.get("createdAt") or p["createdAt"] < self.erased[binding]["erasedAt"]
                ):
                    self.skip.add(key)
                continue
            identifier, rev = p.get("identifier"), p.get("rev")
            if label in ("Entity", "Skill"):
                owners[key] = identifier, p.get("latestVersionId")
                if label == "Entity" and p.get("space") == "org:" and p.get("mergedInto"):
                    merged[key[1]] = p["mergedInto"]
            elif label in ("SkillVersion", "EntityContribution"):
                versions[key] = rev
                if p.get("source") == "relationship":
                    support[key]["item"] = p
                    if (p["entityId"], rev) in retired:
                        self.skip.add(key)
                if p.get("forUserId") in self.erased:
                    written = p.get("updatedAt") or p.get("createdAt")
                    if not written or written < self.erased[p["forUserId"]]["erasedAt"]:
                        self.skip.add(key)
            if (identifier, None) in retired:
                self.skip.add(key)
            elif (identifier, rev) in retired:
                if label == "MemoryRevision":
                    self.empty.add(key)
                elif label == "Skill" and p.get("latestVersionId"):
                    self.archive.add(key)
                else:
                    self.skip.add(key)
            left = withdrawals.get((identifier, p.get("space")))
            if left:
                superseded = set(p.get("parentRevs") or ())
                if label == "Skill" and p.get("space") == "org:" and p.get("status") == "published":
                    superseded.update(p.get("withdrawnRevs") or ())
                if not rev or rev in left or not left.issubset(superseded):
                    self.skip.add(key)
            owner = p.get("userId") or p.get("boundUserId")
            if owner is None and p.get("space") == "org:":
                owner = ""
            if owner in self.erased:
                when = p.get("createdAt") or p.get("saidAt") or p.get("revAt")
                if when is None or when < self.erased[owner]["erasedAt"]:
                    self.skip.add(key)
        if grounding:
            grounding.repair(self, children)
        # Contributions and skill versions store the revision, but the identifier lives
        # on the other end of the ownership relationship. Edges may precede either node.
        for child, rev in versions.items():
            owner = parent.get(child)
            if owner not in owners or owner in self.skip:
                continue
            identifier, latest = owners[owner]
            if (child not in self.skip and child not in self.empty and (identifier, rev) not in retired
                    and not (owner in self.archive and child[1] == latest)):
                continue
            if child[0] == "EntityContribution":
                self.skip.add(child)
                changed_entities.add(owner[1])
            else:
                self.empty.add(child)
                self.skip.update(children[child])
                if child[1] == latest:
                    self.archive.add(owner)
        queue = list(self.skip)
        while queue:
            for child in children.get(queue.pop(), ()):
                if child not in self.skip:
                    self.skip.add(child)
                    queue.append(child)
        # An older restore could have removed the target without unmerging
        # its members. They no longer have a group to consult.
        for member, target in list(merged.items()):
            if ("Entity", target) not in owners:
                self.updates["Entity", member].update(mergedInto=None, mergedAt=None)
                del merged[member]
        self._repair_entities(source, merged, changed_entities, children)
        if proposals:
            # Never import a stale review, even during a partial restore.
            # Surviving evidence can be considered anew by the curation stage.
            changed = {i for label, i in self.skip if label in ("Statement", "Observation", "Reflection")}
            if grounding:
                changed.update(grounding.changed)
            self.skip.update(key for key, ids in proposals.items() if not ids.isdisjoint(changed))
        if support:
            from neo4j_agent_memory._relationships import surviving_properties

            by_edge = defaultdict(list)
            for c in support.values():
                by_edge[c["item"]["entityId"]].append(c)
            for edge, entries in by_edge.items():
                lost = {c["item"]["id"] for c in entries if ("EntityContribution", c["item"]["id"]) in self.skip}
                if lost:
                    self.relations[edge] = surviving_properties(entries, lost), len(lost) == len(entries)

    def _repair_entities(self, source: Path, merged: dict[str, str], changed: set[str],
                         children: dict[_NodeKey, list[_NodeKey]]) -> None:
        """Retired owners still identify copies on the other members of their group."""
        from neo4j_agent_memory.write.remove_contributions import survivor_choices

        gone = {i for label, i in self.skip if label == "Entity"}
        targets = {merged.get(i, i) for i in changed}
        targets.update(t for i, t in merged.items() if i in gone or t in gone)
        if not targets:
            return
        groups = {t: [t] for t in targets}
        for member, target in merged.items():
            if target in groups:
                groups[target].append(member)

        # Read only affected groups into memory, after indexing all ownership
        # links. Do not keep vectors or the text of unrelated entities.
        ids = {i for group in groups.values() for i in group}
        needed = {("Entity", i) for i in ids}
        needed.update(child for i in ids for child in children.get(("Entity", i), ())
                      if child[0] in ("Alias", "EntityContribution"))
        records, facts, about = {}, set(), set()
        for row in _records(source):
            if row.get("t") == "node":
                if gone and "Fact" in row["labels"]:
                    facts.add(row["key"])
                key = Q.primary_label(row["labels"]), row["key"]
                if key in needed:
                    props = _decode(row["props"])
                    props.pop("embedding", None)
                    records[key] = props
            elif gone and row.get("type") == "ABOUT" and row["target"] in ids:
                about.add((row["source"], row["target"]))

        entities, remaining = {}, {}
        for i in ids:
            key = "Entity", i
            contributions = [child for child in children.get(key, ()) if child[0] == "EntityContribution"]
            entities[i] = records[key]
            entities[i]["contributions"] = [records[c] for c in contributions]
            if i in gone:
                remaining[i] = None
            elif i in changed:
                remaining[i] = [records[c] for c in contributions if c not in self.skip]

        redirects = {}
        for target, group in groups.items():
            kept = survivor_choices(entities, group, remaining)
            if not kept:
                continue
            survivor = target if target in kept else min(kept)
            redirects.update({i: survivor for i in group if i in gone})
            for i, selection in kept.items():
                key = "Entity", i
                if target in gone:
                    self.updates[key].update(mergedInto=None, mergedAt=None)
                if selection.aliases is not None:
                    self.updates[key]["aliases"] = selection.aliases
                for child in children.get(key, ()):
                    if child[0] == "Alias" and records[child].get("norm") in selection.removed_norms:
                        self.skip.add(child)
                if selection.choices is not None:
                    # Never import stale text or its embedding, even if the
                    # restore stops before run verdicts are available to rank.
                    self.updates[key].update(description=None, embedding=None)
                    if selection.choices:
                        entity = entities[i]
                        clean = {"key": entity["key"], "name": entity["name"], "description": None}
                        self.rechoose.append((clean, selection.choices))

        # Live deletion merges each fact link onto the surviving identity.
        for fact, old in sorted(about):
            target = redirects.get(old)
            if fact in facts and target and (fact, target) not in about:
                self.fact_targets[fact, old] = target
                about.add((fact, target))

    def restore_relationship(self, props: dict) -> bool:
        """Repair a shared edge before importing any of its erased properties."""
        changes, unsupported = self.relations.get(props.get("id"), ({}, False))
        if unsupported:
            if not props.get("sourceMessages"):
                return False
            props["method"] = "llm"
        for name, value in changes.items():
            if value is None:
                props.pop(name, None)
            else:
                props[name] = value
        return True

    def clean_sources(self, props: dict) -> dict:
        for field, labels in (("sourceMessages", ("Message",)), ("mergedMessages", ("Message",)),
                              ("sourceMsgIds", ("Message",)),
                              ("sourceObsIds", ("Observation",)), ("sourceIds", ("Observation", "Reflection")),
                              ("runIds", ("Conversation",)), ("conversationIds", ("Conversation",)),
                              ("traceIds", ("ReasoningTrace",))):
            if field in props:
                props[field] = [key for key in props[field] if all((label, key) not in self.skip for label in labels)]
        return props

    def properties(self, key: tuple[str, str], props: dict) -> dict:
        if key in self.empty:
            from neo4j_agent_memory.forgetting import emptied
            shell = emptied(props)
            if key[0] == "MemoryRevision" and props.get("head") and props.get("emptied"):
                # An emptied primary still authorizes reads of surviving revisions.
                # Keep the same guards as forgetting._revision_ops.
                for field in ("boundUserId", "userId", "conversationId", "conflictId"):
                    if field in props:
                        shell[field] = props[field]
            return shell
        if key[0] == "Statement" and ("Statement", props.get("mergedInto")) in self.skip:
            props.pop("mergedInto", None)
        if key in self.archive:
            from neo4j_agent_memory.forgetting import archived_skill
            return archived_skill(props)
        for name, value in self.updates.get(key, {}).items():
            if value is None:
                props.pop(name, None)
            else:
                props[name] = value
        return self.clean_sources(props)

    async def reselect(self, store: GraphStore) -> None:
        if not self.rechoose:
            return
        from neo4j_agent_memory.memory import Memory
        from neo4j_agent_memory.write.contributions import _choices

        memory = Memory(store)
        for entity, choices in self.rechoose:
            ops = await _choices(memory, [(entity["key"], entity, [self.clean_sources(c) for c in choices])])
            if ops:
                await store.write_batch(ops)

    async def write(self, store: GraphStore) -> None:
        groups = defaultdict(list)
        for (label, key), p in self.marks.items():
            groups[label, ()].append({"key": key, "props": p})
        await _flush(store, groups, Q.snapshot_nodes_write)
        for p in self.erased.values():
            await store.write(Q.SNAPSHOT_CURSORS_WRITE, {"rows": [{"id": p["id"], "props": p}]})

    def complete(self, found: tuple[int, int], header: dict) -> bool:
        return (found[0] - self.extra + len(self.skip), found[1] + self.links) == (header["nodes"], header["relationships"])
