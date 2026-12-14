"""Validate an untrusted slice, then replace the cache atomically."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import TYPE_CHECKING, Any, NotRequired, Sequence, TypedDict
from uuid import UUID

from neo4j_agent_memory import forgetting, keys, queries as Q
from neo4j_agent_memory._slice_format import (
    COUNTS, GRAPH_VECTORS, RESERVED, _object, closure, encoded, exact_ids, group_link, info, opaque_id,
    pin_id, read, require, string, timestamp,
)
from neo4j_agent_memory.errors import LocalStoreError
from neo4j_agent_memory.schema import v1, v2
from neo4j_agent_memory.schema.manager import require_schema_record
from neo4j_agent_memory.schema.sync_records import SLICE
from neo4j_agent_memory.schema.slices import LABELS, RELATIONSHIPS
from neo4j_agent_memory.slices import SliceBudget, SliceInfo, pinned, record
from neo4j_agent_memory.stores.relate_store import RelateStore

if TYPE_CHECKING:
    from pathlib import Path

    from neo4j_agent_memory.journal import RefreshJournal
    from neo4j_agent_memory.memory import Memory
    from neo4j_agent_memory.remote import PullRequest


_OWNERS = set(v2.MEMORY_LABELS)
_LEDGER = {
    "tombstone": {"t", "identifier", "origin", "rev", "reason", "at"},
    "withdrawal": {"t", "identifier", "origin", "rev", "space", "at"},
    "erasure": {"t", "user", "reason", "at"},
}
_RUN_NODES = {"Conversation", "Message", "ReasoningTrace", "AgentStep", "ToolCall"}


def _uuid(value: str) -> bool:
    return isinstance(value, str) and str(UUID(value)) == value


def _header(h: dict, local: dict | None, meta: list[dict], now: datetime) -> None:
    allowed = {"format", "version", "meta", "origin", "agent", "users", "spaces", "sliceId", "issuedAt",
               "expiresAt", "personalVectors", "complete", "budget", "budgetedBytes", "budgetedNodes",
               *COUNTS.values()}
    require(allowed - {"redirects"} <= h.keys() <= allowed | {"graphDimensions"}, "unknown or missing slice header fields")
    widths = h.get("graphDimensions", {})
    require(isinstance(widths, dict) and widths.keys() <= GRAPH_VECTORS
            and all(type(n) is int and 0 < n <= 512 for n in widths.values()), "invalid graph dimensions")
    require(h["origin"].startswith("store:") and _uuid(h["origin"][6:]), "invalid server origin")
    require(h["expiresAt"] > now, "expired slice")
    if local:
        require(h["origin"] == local["origin"] and h["agent"] == local["agent"], "wrong origin or agent")
        require(h["sliceId"] != local["sliceId"] and h["issuedAt"] > local["issuedAt"], "repeated or older slice")
    require(meta and h["meta"] == {k: meta[0][k] for k in v2.META_PROPERTIES},
            "schema record mismatch or missing setup")
    spaces = set(h["spaces"])
    expected = {"org:", "agent:" + h["agent"], *("user:" + u for u in h["users"])}
    require(expected <= spaces and all(s.startswith("team:") and string(s[5:]) for s in spaces - expected),
            "invalid carried spaces")


def _properties(props: dict, allowed: set, h: dict) -> None:
    require(isinstance(props, dict) and props.keys() <= allowed, "unrecognized property")
    for name, value in props.items():
        if name.lower().endswith("embedding"):
            width = (h.get("graphDimensions", {}).get(name) if name in GRAPH_VECTORS
                     else h["meta"]["embeddingDimensions"])
            require(isinstance(value, list) and len(value) == width
                    and all(type(v) in (float, int) for v in value), "invalid embedding")
            require(h["personalVectors"] or not props.get("space", "").startswith("user:"),
                    "unexpected personal embedding")
        values = value if isinstance(value, list) else [value]
        require(all(isinstance(v, (str, bool, int, float, datetime)) for v in values), "invalid property value")


def _node(h: dict, node: dict) -> tuple[str, str]:
    require(node.keys() == {"t", "labels", "key", "props"}, "invalid node record")
    labels = node["labels"]
    require(isinstance(labels, list) and labels and set(labels) <= LABELS.keys(), "unknown slice label")
    label = Q.primary_label(labels)
    if label == "Statement":
        require(len(labels) == 2 and len(set(labels) & {"Fact", "Preference", "Decision"}) == 1,
                "invalid statement labels")
    else:
        require(len(labels) == 1 and label not in ("Fact", "Preference", "Decision"), "invalid node labels")
    p = node["props"]
    _properties(p, set().union(*(LABELS[l] for l in labels)) - RESERVED, h)
    require(opaque_id(node["key"]) and p[Q.snapshot_key(label)] == node["key"], "invalid node key")
    if label in _OWNERS:
        require(_uuid(p["identifier"]) and opaque_id(p["rev"]) and isinstance(p["parentRevs"], list)
                and all(map(opaque_id, p["parentRevs"])), "invalid memory identifier or revision")
    if label in v2.SPACE_LABELS:
        space = p["space"]
        require(space in h["spaces"], "node outside slice spaces")
        if space.startswith("agent:"):
            require(p["agentId"] == h["agent"], "wrong owning agent")
            user = p.get("userId") if label in ("Observation", "Reflection") else p.get("boundUserId")
            require(not user or user in h["users"], "agent item bound to an unnamed user")
        elif space.startswith("team:"):
            require(p["teamId"] == space[5:], "wrong team")
        elif space.startswith("user:"):
            if "userId" in LABELS[label]:
                require(p.get("userId") == space[5:], "wrong user")
        require(not p.get("boundUserId") or space.startswith("agent:"), "unexpected binding")
        if label in _RUN_NODES:
            require(space.startswith("user:") and p.get("agentId") == h["agent"], "wrong run owner")
        if label == "Skill":
            require(p.get("status") == "published", "draft skill")
        if label == "Statement" and space == "org:":
            require(p.get("curated") is True, "uncurated workspace statement")
        require("mergedInto" not in p, "merged member")
    elif label in ("Agent", "CriteriaRevision"):
        require(p["id" if label == "Agent" else "agentId"] == h["agent"], "another agent's record")
    return label, node["key"]


def _link(r: dict, h: dict, nodes: dict, relations: set) -> tuple:
    require(r.keys() == {"t", "sourceLabel", "source", "targetLabel", "target", "type", "props"},
            "invalid relationship record")
    source, target = (r["sourceLabel"], r["source"]), (r["targetLabel"], r["target"])
    require(source in nodes and target in nodes, "dangling relationship")
    kind = r["type"]
    entity = kind in relations or kind == v1.NAMS_FALLBACK_RELATION
    if entity:
        require(source[0] == target[0] == "Entity", "invalid entity relation")
    require(entity or kind in RELATIONSHIPS, "unknown relationship type")
    allowed = RELATIONSHIPS.get(kind, RELATIONSHIPS["RELATED_TO"])
    _properties(r["props"], set(allowed), h)
    repeatable = entity or kind in getattr(v2, "REPEATABLE_RELATIONS", ())
    rid = r["props"].get("id") if repeatable else None
    require(not repeatable or opaque_id(rid), "missing repeatable relationship id")
    return source, target, kind, rid


def _ledger(h: dict, r: dict) -> None:
    kind = r["t"]
    require(set(r) == _LEDGER[kind] and timestamp(r["at"]), "malformed deletion record")
    if kind != "withdrawal":
        require(r["reason"] in forgetting.REASONS, "invalid deletion reason")
    if kind == "erasure":
        require(r["user"] in h["users"], "erasure of an unnamed user")
        return
    require(_uuid(r["identifier"]) and r["origin"] == h["origin"], "invalid deletion identity")
    require(opaque_id(r["rev"]) or (kind == "tombstone" and r["rev"] is None), "invalid deletion revision")
    if kind == "withdrawal":
        require(r["space"] in h["spaces"] and r["space"].startswith(("org:", "team:")),
                "withdrawal outside shared spaces")


def _validate(h: dict, records: list[dict], relations: set) -> tuple[dict, dict, list[dict]]:
    nodes, links, ledger = {}, {}, []
    identities = set()
    for r in records:
        if r["t"] == "node":
            key = _node(h, r)
            require(key not in nodes, "duplicate node")
            identifier = r["props"].get("identifier")
            if identifier:
                require(identifier not in identities, "duplicate memory identifier")
                identities.add(identifier)
            nodes[key] = r
        elif r["t"] == "rel":
            key = _link(r, h, nodes, relations)
            require(key not in links, "duplicate relationship")
            links[key] = r
        elif r["t"] in _LEDGER:
            _ledger(h, r)
            ledger.append(r)
    budget = SliceBudget(**h["budget"])
    n = h["budgetedNodes"]
    require(type(n) is int and 0 <= n <= min(len(nodes), budget.max_items), "slice exceeds node budget")
    budgeted = set(list(nodes)[:n])
    require(all(nodes[k]["props"].get("space") == "org:" for k in budgeted), "non-workspace item in budget")
    size = sum(len(encoded(nodes[k])) for k in budgeted)
    size += sum(len(encoded(r)) for (a, b, _, _), r in links.items() if a in budgeted and b in budgeted)
    require(size == h["budgetedBytes"] and size <= budget.max_bytes, "slice exceeds byte budget")
    return nodes, links, ledger


def _erased(props: dict, erased: dict) -> bool:
    space = props.get("priorSpace") or props.get("space", "")
    owner = space[5:] if space.startswith("user:") else props.get("boundUserId") or props.get("userId")
    if owner not in erased:
        return False
    when = next((props[k] for k in ("createdAt", "saidAt", "revAt", "startedAt") if k in props), None)
    return not timestamp(when) or when < erased[owner]


async def _deletions(memory: Memory, header: dict, nodes: dict, ledger: list[dict],
                     redirects: dict) -> tuple[list, set, dict]:
    refs = {(p["identifier"], p["rev"]) for row in nodes.values()
            if "identifier" in (p := row["props"])}
    origins = {(r["identifier"], None) for r in redirects.values()}
    retired = await forgetting.forgotten(memory, refs | origins)
    erased = await forgetting.erasures(memory, header["users"])
    rows = await memory.store.read(
        "UNWIND $ids AS id MATCH (w:Withdrawal {identifier:id}) RETURN w.identifier AS id, w.rev AS rev, w.space AS space",
        {"ids": [i for i, _ in refs]})
    withdrawn = {(r["id"], r["rev"], r["space"]) for r in rows}
    ops = []
    for r in ledger:
        if r["t"] == "tombstone":
            retired.add((r["identifier"], r["rev"]))
            ops.append(forgetting.record_op([dict(identifier=r["identifier"], revision=r["rev"], space=None)],
                                            at=r["at"], reason=r["reason"], origin=r["origin"], by=None, by_kind=None))
            ops.append(forgetting.confirm_tombstone(r["origin"], r["identifier"], r["rev"]))
        elif r["t"] == "withdrawal":
            withdrawn.add((r["identifier"], r["rev"], r["space"]))
            props = dict(identifier=r["identifier"], rev=r["rev"], space=r["space"],
                         origin=r["origin"], withdrawnAt=r["at"])
            key = keys.derived_id("withdrawal", r["origin"], r["identifier"], r["space"], r["rev"])
            ops.append((Q.WITHDRAWAL_RECORD, {"id": key, "props": props}))
        elif r["user"] not in erased or erased[r["user"]] < r["at"]:
            erased[r["user"]] = r["at"]
            ops.append(forgetting.erasure_op(r["user"], r["at"], r["reason"]))
    require(not origins.intersection(retired), "redirect for a forgotten entity")
    for row in nodes.values():
        p = row["props"]
        require(not _erased(p, erased), "node predates erasure")
        if "identifier" in p:
            i, rev = p["identifier"], p["rev"]
            require((i, None) not in retired and (i, rev) not in retired, "tombstoned memory")
            require((i, rev, p["space"]) not in withdrawn, "withdrawn memory")
    return ops, retired, erased


def _merge_links(links: dict) -> list:
    groups = defaultdict(list)
    for (a, b, kind, rid), r in links.items():
        groups[a[0], b[0], rid is not None].append(r)
    ops = []
    for (source, target, repeatable), rows in groups.items():
        # Only checked label constants enter query text. The type is always data.
        ident = " {id:row.props.id}" if repeatable else ""
        require(source in LABELS and target in LABELS, "invalid link endpoint")
        query = (f"UNWIND $rows AS row MATCH (a:{source} {{{Q.snapshot_key(source)}: row.source}}), "
                 f"(b:{target} {{{Q.snapshot_key(target)}: row.target}}) "
                 f"MERGE (a)-[r:$(row.type){ident}]->(b) SET r += row.props")
        ops.append((query, {"rows": rows}))
    return ops


async def _preserve(memory: Memory, records: list[dict], nodes: dict, retired: set, erased: dict,
                    *, expired: bool) -> tuple[list, list]:
    """Keep unacknowledged local work. A missing cache entry alone is never a withdrawal."""
    from neo4j_agent_memory.journal import classify_for_refresh

    journal = await classify_for_refresh(memory, erased)
    ops = []
    if journal.discard:
        ops.append(("MATCH (j:JournalEntry) WHERE j.id IN $ids DETACH DELETE j", {"ids": list(journal.discard)}))
    local = await memory.store.read(
        "MATCH (n {syncState:'local'}) RETURN labels(n) AS labels, properties(n) AS props", {})
    remove, lost, replaced = _preserve_nodes(local, nodes, retired, erased, journal, expired=expired)
    before, after = await _preserve_links(memory, records, nodes, retired, local, lost, journal, replaced)
    return [*ops, *remove, *before], after


def _preserve_nodes(local, nodes, retired, erased, journal: RefreshJournal, *, expired: bool):
    ops = []
    # A rejected edit and the server's current head can share the unique
    # graph key. Preserve the failed entry for retry/discard, replacing only
    # its quarantined copy and history. Surviving local links may reconnect.
    replaced = {
        p["journalId"] for row in local if (p := row["props"]).get("journalId") in journal.failed
        and p.get("space") == "quarantine:" and (label := Q.primary_label(row["labels"])) in ("Entity", "Statement")
        and (label, p["id"]) in nodes
    }
    lost = set()
    for row in local:
        p = row["props"]
        label = Q.primary_label(row["labels"])
        key = Q.snapshot_key(label)
        gone = (p.get("identifier"), None) in retired or (p.get("identifier"), p.get("rev")) in retired
        evict = expired and (p.get("priorSpace") or p.get("space", "")).startswith("user:")
        if gone or evict or _erased(p, erased) or p.get("journalId") in journal.discard or p.get("journalId") in replaced:
            lost.add((label, p[key]))
            if gone and p.get("identifier") and (p["identifier"], None) in retired:
                ops.extend(forgetting.remove_ops(label, p["identifier"]))
            else:
                ops.append((f"MATCH (n:{label} {{{key}:$key}}) DETACH DELETE n", {"key": p[key]}))
        else:
            require((label, p[key]) not in nodes, "slice collides with unacknowledged local work")
    return ops, lost, replaced


class _Unmatched(Enum):
    OUTSIDE_SELECTION = "outside selection"
    INVALIDATED = "invalidated"


def _held_endpoint(key, identifier, space, revision, *, nodes, redirects, withdrawn, retired):
    """Resolve the held identity or its authorized same-space merge survivor."""
    label, id_ = key
    move = redirects.get(id_) or redirects.get(identifier)
    if label == "Entity" and space is not None and move:
        survivor = ("Entity", move["survivor"])
        require(move["identifier"] == identifier and nodes[survivor]["props"]["space"] == space,
                "merge redirect changed entity identity or space")
        return survivor
    if key in nodes and (label != "Entity" or space is not None):
        incoming = nodes[key]["props"]
        if not identifier or identifier == incoming.get("identifier"):
            if label == "Entity":
                require(incoming["space"] == space, "held entity changed space")
            return key
    if (key in nodes or move or id_ in withdrawn or identifier in withdrawn
            or (identifier, None) in retired or (identifier, revision) in retired):
        return _Unmatched.INVALIDATED
    return _Unmatched.OUTSIDE_SELECTION


_NodeKey = tuple[str, str]


@dataclass(frozen=True)
class _Endpoint:
    key: _NodeKey
    identity: str | None = None
    space: str | None = None
    revision: str | None = None
    local: bool = False


class _LinkFields(TypedDict):
    source: list[str]
    lid: str
    target: list[str]
    pid: str
    identifier: str | None
    rev: str | None
    kind: str
    props: dict[str, Any]


class _SavedLink(_LinkFields):
    space: NotRequired[str | None]


class _DeferredLink(_LinkFields):
    space: str | None
    outgoing: bool


@dataclass(frozen=True)
class _HeldLink:
    source: _Endpoint
    target: _Endpoint
    kind: str
    props: dict

    @classmethod
    def from_local(cls, row: _SavedLink, outgoing: bool) -> _LocalLink:
        local = _Endpoint((Q.primary_label(row["source"]), row["lid"]), local=True)
        held = _Endpoint((Q.primary_label(row["target"]), row["pid"]), row["identifier"], row.get("space"), row["rev"])
        source, target = (local, held) if outgoing else (held, local)
        deferred: _DeferredLink = {**row, "space": held.space, "outgoing": outgoing}
        return _LocalLink(source, target, row["kind"], row["props"], local.key, deferred)

    @classmethod
    def between_held_entities(cls, row: dict) -> _HeldLink:
        source = _Endpoint(("Entity", row["source"]), row["src"], row["srcSpace"])
        target = _Endpoint(("Entity", row["target"]), row["dst"], row["dstSpace"])
        return cls(source, target, row["type"], row["props"])


@dataclass(frozen=True)
class _LocalLink(_HeldLink):
    owner: _NodeKey
    deferred: _DeferredLink


async def _held_links(memory, local, accepted, *, relationships: bool):
    if relationships:
        held = await memory.store.read(
            "MATCH (a:Entity)-[r]->(b:Entity) WHERE r.syncState='local' "
            "AND (a.syncState='pulled' OR a.journalId IN $accepted) "
            "AND (b.syncState='pulled' OR b.journalId IN $accepted) "
            "RETURN a.id AS source, a.identifier AS src, coalesce(a.priorSpace,a.space) AS srcSpace, "
            "b.id AS target, b.identifier AS dst, coalesce(b.priorSpace,b.space) AS dstSpace, "
            "type(r) AS type, properties(r) AS props", {"accepted": accepted})
        for row in held:
            yield _HeldLink.between_held_entities(row)
    for outgoing in (True, False):
        pattern = "-[r]->" if outgoing else "<-[r]-"
        links = await memory.store.read(
            "MATCH (l {syncState:'local'})" + pattern + "(p) "
            "WHERE p.syncState='pulled' OR (p.syncState='local' AND p.journalId IN $accepted) "
            "RETURN labels(l) AS source, coalesce(l.id,l.toolName) AS lid, labels(p) AS target, "
            "coalesce(p.id,p.toolName) AS pid, coalesce(p.priorSpace,p.space) AS space, "
            "p.identifier AS identifier, p.rev AS rev, "
            "type(r) AS kind, properties(r) AS props", {"accepted": accepted})
        for row in links:
            yield _HeldLink.from_local(row, outgoing)
    for row in local:
        if saved := row["props"].get("pendingLinks"):
            for link in json.loads(saved, object_pairs_hook=_object):
                yield _HeldLink.from_local(link, link["outgoing"])


async def _preserve_links(memory, records, nodes, retired, local, lost, journal: RefreshJournal, replaced):
    ops = []
    accepted = list(journal.accepted | replaced)
    withdrawn = {r["id"] for r in records if r["t"] == "withdrawn"}
    redirects = {r["id"]: r for r in records if r["t"] == "redirect"}
    authoritative = {r["props"]["id"] for r in records if r["t"] == "rel" and r["props"].get("id") is not None}

    def resolve(endpoint: _Endpoint) -> _NodeKey | _Unmatched:
        if endpoint.local:
            return endpoint.key
        return _held_endpoint(endpoint.key, endpoint.identity, endpoint.space, endpoint.revision,
                              nodes=nodes, redirects=redirects, withdrawn=withdrawn, retired=retired)

    if any(row["props"].get("pendingLinks") for row in local):
        ops.append(("MATCH (n {syncState:'local'}) WHERE n.pendingLinks IS NOT NULL REMOVE n.pendingLinks", {}))
    restore = {}
    pending = defaultdict(list)
    async for link in _held_links(memory, local, accepted, relationships=journal.has_relationships):
        if (isinstance(link, _LocalLink) and link.owner in lost) or link.props.get("journalId") in journal.discard:
            continue
        a, b = resolve(link.source), resolve(link.target)
        if isinstance(a, tuple) and isinstance(b, tuple):
            props = link.props
            if a[0] == b[0] == "Entity" and (a, b) != (link.source.key, link.target.key):
                if a == b:
                    continue
                props = dict(props, id=keys.relationship_id(a[1], link.kind, props.get("predicate"), b[1]))
            if props.get("id") not in authoritative:
                restore[a, b, link.kind, props.get("id")] = dict(source=a[1], target=b[1], type=link.kind, props=props)
        elif isinstance(link, _LocalLink):
            if _Unmatched.INVALIDATED in (a, b):
                label, key = link.owner
                ops.append((f"MATCH (n:{label} {{{Q.snapshot_key(label)}:$key}}) "
                            "SET n.priorSpace=coalesce(n.priorSpace,n.space), n.space='quarantine:'", {"key": key}))
            else:
                pending[link.owner].append(link.deferred)
    for (label, key), rows in pending.items():
        ops.append((f"MATCH (n:{label} {{{Q.snapshot_key(label)}:$key}}) SET n.pendingLinks=$links",
                    {"key": key, "links": encoded(rows).decode()}))
    return ops, _merge_links(restore)


def _requested(request: PullRequest, h: dict) -> None:
    """A response cannot expand the caller's selection by changing its own header."""
    require(set(h["users"]) == set(request.users), "slice names different users")
    require(h["personalVectors"] == request.personal_vectors, "unexpected personal vectors policy")
    if request.budget:
        require(h["budgetedNodes"] <= request.budget.max_items and h["budgetedBytes"] <= request.budget.max_bytes,
                "slice exceeds requested budget")


def _check_pins(pins: set[str], h: dict, nodes: dict, links: dict, rows: list[dict], *, exact: bool) -> dict:
    """Only the request or the cache's own references can exempt workspace records from the budget."""
    found, pinned = set(), set()
    for key, node in nodes.items():
        if match := pins.intersection((key[1], node["props"].get("identifier"))):
            found.update(match)
            pinned.add(key)
    redirects = {}
    identities = {n["props"].get("identifier") for n in nodes.values()}
    for row in rows:
        if row["t"] != "redirect":
            continue
        require(row.keys() == {"t", "id", "identifier", "survivor"} and pin_id(row["id"])
                and row["id"] in pins and row["id"] not in found and _uuid(row["identifier"]), "invalid merged pin")
        target = ("Entity", row["survivor"])
        require(target in nodes and row["identifier"] not in identities,
                "missing or invalid merge survivor")
        redirects[row["id"]] = row
        found.add(row["id"])
        pinned.add(target)
    withdrawn = [row["id"] for row in rows if row["t"] == "withdrawn"]
    require(set(withdrawn) <= pins - found and len(withdrawn) == len(set(withdrawn))
            and (not exact or set(withdrawn) == pins - found), "wrong pin resolution")
    uncharged = {k for k in list(nodes)[h["budgetedNodes"]:] if nodes[k]["props"].get("space") == "org:"}
    if uncharged:
        parts = defaultdict(set)
        for source, target, kind, _ in links:
            group_link(parts, nodes, source, target, kind)
        require(uncharged <= closure(parts, pinned), "workspace item outside budget or pins")
    return redirects


async def refresh(memory: Memory, path: Path, request: PullRequest | None = None, *,
                  expected_pins: Sequence[str] | None = None) -> SliceInfo:
    from neo4j_agent_memory._expiry import EVICT_UNOWNED_HISTORY
    from neo4j_agent_memory._local_stages import RESET_CURSORS

    require(isinstance(memory.store, RelateStore), "a local store requires embedded Relate")
    await require_schema_record(memory.store)
    h, rows = read(path)
    now = memory._now()
    try:
        meta = await memory.store.read(Q.META_READ, {"id": v1.META_ID, "workspaceId": ""})
        current = await record(memory)
        _header(h, current, meta, now)
        nodes, links, ledger = _validate(h, rows, set(memory.config.long_term.allowed_relations))
        if request is not None:
            _requested(request, h)
            expected_pins = request.pinned
        pins = await pinned(memory) if expected_pins is None else exact_ids(expected_pins, "pinned", pin_id)
        redirects = _check_pins(set(pins), h, nodes, links, rows, exact=expected_pins is not None)
        ops, retired, erased = await _deletions(memory, h, nodes, ledger, redirects)
        expired = bool(current and (current.get("expired") or current["expiresAt"] <= now))
        before, after = await _preserve(memory, rows, nodes, retired, erased, expired=expired)
    except (KeyError, TypeError, ValueError, IndexError, AttributeError) as exc:
        raise LocalStoreError("invalid slice field") from exc
    ops += before
    ops.append((Q.SUMMARY_INVALIDATE_CACHE, {}))
    ops.append(("MATCH (n) WHERE n.syncState IN ['pulled','derived'] DETACH DELETE n", {}))
    ops.append((EVICT_UNOWNED_HISTORY, {}))
    ops.append((RESET_CURSORS, {}))
    groups = defaultdict(list)
    for (label, key), r in nodes.items():
        props = dict(r["props"], syncState="pulled", pulledAt=now, sliceId=h["sliceId"])
        groups[label, tuple(l for l in r["labels"] if l != label)].append({"key": key, "props": props})
    for (label, extra), group in groups.items():
        ops.append((Q.snapshot_nodes_write(label, extra), {"rows": group}))
    ops.extend(_merge_links(links))
    ops.extend(after)
    fields = SLICE.properties(h)
    ops.append(("MERGE (p:PipelineMeta {id:$id, workspaceId:''}) SET p += $fields REMOVE p.expired",
                {"id": SLICE.key(h["agent"]), "fields": fields}))
    await memory.store.write_batch(ops)
    path.unlink()
    return info(h, rows)
