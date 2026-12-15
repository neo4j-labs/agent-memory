"""Bind one offline operation to the very transaction writing its graph changes."""

from __future__ import annotations

import json
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from neo4j_agent_memory import forgetting, keys, queries as Q
from neo4j_agent_memory._journal_dependencies import References, step_traces
from neo4j_agent_memory._local_policy import LocalOperation
from neo4j_agent_memory._write_batch import WriteEffects
from neo4j_agent_memory.schema.sync_records import JOURNAL_COUNTER
from neo4j_agent_memory.scope import Scope, _SessionScope

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory


def _encode(value: Any):
    if isinstance(value, datetime):
        if value.utcoffset() is None:
            raise ValueError("journal times must be timezone-aware")
        return value.isoformat()
    if isinstance(value, Enum):
        return value.value
    raise TypeError("journal values must be JSON serializable")


def dumps(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=_encode, allow_nan=False)


@dataclass
class _Pending:
    memory: Memory
    policy: LocalOperation
    id: str
    scope: Scope
    args: dict
    now: datetime
    written: bool = False


_active: ContextVar[_Pending | None] = ContextVar("journal_operation", default=None)


async def dispatch(memory: Memory, policy: LocalOperation, supplied: dict, fn):
    """Bind one admitted local write to its journal entry."""
    from neo4j_agent_memory.errors import LocalStoreError

    operation = policy.name
    now = memory._now()
    args = dict(supplied)
    policy.defaults.apply(args, now)
    scope = args.pop("scope")
    # A bound start_trace supplies the conversation id. Replay derives that
    # binding from the authorized scope, never from user-controlled arguments.
    session = {}
    if isinstance(scope, _SessionScope) and operation == "reasoning.start_trace":
        args.pop("session_id", None)
        session["session_id"] = scope._session.session_id
    if args.get("by") is not None or args.get("session_id") is not None:
        raise LocalStoreError("local identity comes from the slice")
    args.pop("by", None)
    args.pop("session_id", None)
    if args.get("role") == "system" or any(m.get("role") == "system" for m in args.get("messages", ())):
        raise LocalStoreError("system messages are not allowed on a local store")
    if args.get("level") in ("team", "workspace"):
        raise LocalStoreError("invalid local write level")
    pending = _Pending(memory, policy, keys.new_id(), scope, args, now)
    async with memory._serial("outbox"):
        token = _active.set(pending)
        try:
            return await fn(scope=scope, **args, **session)
        finally:
            _active.reset(token)


def _written(pending: _Pending, effects: WriteEffects) -> dict[str, list[str]]:
    args, policy = pending.args, pending.policy
    nodes = {}
    if policy.target is not None:
        ids = policy.target.ids(pending.scope, args)
        if ids:
            nodes[policy.target.label] = ids
    if effects.revision:
        nodes[effects.revision.label] = [effects.revision.graph_id]
    nodes.update(effects.marks)
    if pending.scope.conversation_id and not policy.deletes:
        nodes.setdefault("Conversation", [pending.scope.conversation_id])
    return nodes


async def _step_reference(memory: Memory, operation: str, scope: Scope, args: dict) -> dict[str, str]:
    refs = References.from_fields(operation, {"user_id": scope.user_id, "agent_id": scope.agent_id}, args)
    return refs.step_record(await step_traces(memory, [refs], scope.agent_id))


def _marks(nodes: dict, entry_id: str) -> list:
    marks = []
    for label, ids in nodes.items():
        if label == "relationship":
            match = "MATCH ()-[n]->() WHERE n.id IN $ids"
        else:
            match = f"UNWIND $ids AS id MATCH (n:{label} {{id:id}}) WHERE coalesce(n.syncState,'')<>'pulled'"
        # A rejected child or completion must not hide an accepted parent.
        owner = "coalesce(n.journalId,$entry)" if label in ("Conversation", "ReasoningTrace") else "$entry"
        marks.append((match + " SET n.syncState='local', n.journalId=" + owner, {"ids": ids, "entry": entry_id}))
        if label in ("Statement", "Entity"):
            # An offline edit may also archive the previous content. Keep it
            # with the owner through rejection, retry and cache replacement.
            marks.append((f"UNWIND $ids AS id MATCH (n:{label} {{id:id, journalId:$entry}})"
                          "-[:EARLIER_REVISION]->(r:MemoryRevision) SET r.syncState='local', r.journalId=$entry",
                          {"ids": ids, "entry": entry_id}))
    return marks


async def _identities(memory: Memory, effects: WriteEffects, args: dict) -> None:
    pending = effects.revision
    if pending is None:
        return
    previous = await memory._read(
        f"MATCH (n:{pending.label} {{id:$id}}) RETURN n.identifier AS identifier, n.rev AS rev, n.parentRevs AS parents, "
        "properties(n) AS props", {"id": pending.graph_id})
    identity, revision, parents = pending.identifier, pending.revision, []
    if previous:
        old = previous[0]
        identity = old["identifier"]
        parents = [old["rev"]]
        from neo4j_agent_memory.revisions import has_edit

        if not has_edit(pending, old["props"]):
            revision, parents = old["rev"], old["parents"] or []
    args.update(identifier=identity, rev=revision, parentRevs=parents)


async def _references(memory: Memory, args: dict) -> dict[str, str]:
    refs = {}
    entities = [*args.get("entities", ()), *args.get("influenced", ())]
    if "source_id" in args:
        entities.extend([args["source_id"], args["target_id"]])
    statements = [*args.get("rules", ()), *args.get("based_on", ())]
    if args.get("precedent"):
        statements.append(args["precedent"])
    for label, ids in (("Entity", entities), ("Statement", statements)):
        if ids:
            found = await memory._read(
                f"UNWIND $ids AS id MATCH (n:{label} {{id:id}}) RETURN n.id AS id, n.identifier AS identifier",
                {"ids": ids})
            refs.update((r["id"], r["identifier"]) for r in found)
    return refs


def _drop_edits(ids: list[str]) -> list:
    # A memory write may also have implicitly opened a conversation. Transfer
    # that parent's ownership to its next entry. A parent with no remaining
    # journalled work is just a cached byproduct, replaceable on refresh.
    return [
        ("UNWIND $ids AS id MATCH (j:JournalEntry {id:id}) DELETE j", {"ids": ids}),
        ("MATCH (c:Conversation {syncState:'local'}) WHERE c.journalId IN $ids "
         "OPTIONAL MATCH (j:JournalEntry {conversationId:c.id}) WITH c,j ORDER BY j.seq "
         "WITH c, head(collect(j.id)) AS owner SET c.journalId=owner, "
         "c.syncState=CASE WHEN owner IS NULL THEN 'derived' ELSE 'local' END", {"ids": ids}),
    ]


def _forget_prior_decision(edits: list, identifier: str, rev: str) -> list:
    """Remove an unsent edit without deleting later edits or uploading the forgotten text."""
    forgotten = [(row, args) for row, args in edits if args["rev"] == rev]
    children = [(row, args) for row, args in edits if rev in args["parentRevs"]]
    if not forgotten or not children or any(
            row["uncertain"] or row["state"] in ("applied", "duplicate") for row, _ in [*forgotten, *children]):
        return []  # A delivered revision needs an ordinary server-side forget.

    # Local decision edits form a single chain. When the root goes, its
    # surviving child becomes the create under the same public identifier.
    parents = forgotten[0][1]["parentRevs"]
    changes = [dict(id=row["id"], args=dumps(dict(args, parentRevs=parents))) for row, args in children]
    versions = {"identifier": identifier, "revs": [args["rev"] for _, args in children], "parents": parents}
    return [
        *_drop_edits([row["id"] for row, _ in forgotten]),
        ("UNWIND $changes AS change MATCH (j:JournalEntry {id:change.id}) "
         "SET j.args=change.args, j.createdHere=$created", {"changes": changes, "created": not parents}),
        ("MATCH (n:Statement {identifier:$identifier}) WHERE n.rev IN $revs SET n.parentRevs=$parents", versions),
        ("MATCH (n:MemoryRevision {identifier:$identifier}) WHERE n.rev IN $revs SET n.parentRevs=$parents", versions),
    ]


async def _deletions(memory: Memory, pending: _Pending, batch: list) -> tuple[list, bool]:
    """Set each provisional tombstone's true origin before the deletion is submitted."""
    from neo4j_agent_memory.slices import record

    source = await record(memory)
    identifier = pending.args.get("identifier")
    local_only = False
    changes = []
    if pending.policy.name == "forget_memory":
        rows = await memory._read(
            "MATCH (j:JournalEntry {identifier:$identifier}) WHERE j.op <> 'forget_memory' "
            "RETURN j.id AS id, j.op AS op, j.args AS args, j.state AS state, j.createdHere AS created, "
            "j.deliveryUncertain AS uncertain", {"identifier": identifier})
        rev = pending.args.get("rev")
        if rev:
            edits = [(row, json.loads(row["args"])) for row in rows if row["op"] == "reasoning.record_decision"]
            changes = _forget_prior_decision(edits, identifier, rev)
        local_only = bool(changes) or (any(r["created"] for r in rows) and not any(
            r["uncertain"] or r["state"] in ("applied", "duplicate") for r in rows))
        if not changes:
            # A lost response is not proof of non-delivery. Never upload the
            # forgotten content again or rewrite a possibly delivered child's
            # payload. Queue an ordinary server forget for ambiguous deliveries.
            removed = [r["id"] for r in rows if local_only or rev is None or json.loads(r["args"])["rev"] == rev]
            if removed:
                changes = _drop_edits(removed)
    out = []
    for query, params in batch:
        if query != Q.TOMBSTONE_RECORD:
            out.append((query, params))
            continue
        for item in params["rows"]:
            rows = await memory._read(
                "MATCH (n {identifier:$identifier}) WHERE n.syncState='pulled' RETURN n.id AS id LIMIT 1",
                {"identifier": item["identifier"]})
            origin = source["origin"] if rows else memory.origin
            key = forgetting.tombstone_id(origin, item["identifier"], item.get("rev"))
            # Extend ON CREATE SET so a duplicate cannot turn an authoritative
            # mark into a provisional one that discard could later remove.
            mark = query if local_only else query + ", t.provisionalEntry=$entry"
            out.append((mark, {**params, "origin": origin, "rows": [dict(item, tombstoneId=key)],
                               "entry": pending.id}))
    out.extend(changes)
    if pending.policy.name == "forget":
        out.append(("MATCH (j:JournalEntry {conversationId:$id}) DETACH DELETE j",
                    {"id": pending.scope.conversation_id}))
    return out, local_only


async def augment(memory: Memory, ops: Sequence[tuple[str, Mapping[str, Any]]], effects: WriteEffects | None) -> Sequence:
    """Add local bookkeeping and a single monotonic journal record to the caller's batch."""
    pending = _active.get()
    if pending is None or pending.memory is not memory:
        return ops
    if pending.written:
        from neo4j_agent_memory.errors import LocalStoreError
        raise LocalStoreError("one journal operation requires a single write batch")
    pending.written = True
    batch = list(ops)
    effects = effects or WriteEffects()
    args = dict(pending.args)
    if effects.completed_run_start is not None:
        args["started_at"] = effects.completed_run_start
    scope = pending.scope
    additions = []
    if pending.policy.deletes:
        batch, local_only = await _deletions(memory, pending, batch)
        if local_only:
            return batch
    else:
        refs = await _references(memory, args)
        if refs:
            args["references"] = refs
        await _identities(memory, effects, args)
        additions.extend(_marks(_written(pending, effects), pending.id))
    props = dict(id=pending.id, op=pending.policy.name, createdAt=pending.now, state="pending",
                 scope=dumps(dict(user_id=scope.user_id, conversation_id=scope.conversation_id,
                                  agent_id=scope.agent_id, team_id=scope.team_id, workspace_id=scope.workspace_id)),
                 args=dumps(args), conversationId=scope.conversation_id, identifier=args.get("identifier"),
                 createdHere="parentRevs" in args and not args["parentRevs"])
    props.update(await _step_reference(memory, pending.policy.name, scope, args))
    additions.append((Q.JOURNAL_APPEND, {"entry": props, "counterId": JOURNAL_COUNTER.key()}))
    return [*batch, *effects.on_success(additions)]


@dataclass(frozen=True)
class RefreshJournal:
    discard: set[str]
    accepted: set[str]
    failed: set[str]
    pending_relationships: set[str]


async def classify_for_refresh(memory: Memory, erased: Mapping[str, datetime]) -> RefreshJournal:
    rows = await memory.store.read(
        "MATCH (j:JournalEntry) RETURN j.id AS id, j.op AS op, j.scope AS scope, "
        "j.createdAt AS at, j.state AS state, j.identifier AS identifier", {},
    )
    discard, accepted, failed, pending = set(), set(), set(), set()
    for row in rows:
        scope = json.loads(row["scope"])
        user = scope.get("user_id") or scope.get("userId")
        if user in erased and row["at"] < erased[user]:
            discard.add(row["id"])
        elif row["state"] in ("applied", "duplicate"):
            accepted.add(row["id"])
        elif row["state"] in ("rejected", "blocked") and row["identifier"]:
            failed.add(row["id"])
        elif row["state"] == "pending" and row["op"] == "long_term.add_relationship":
            pending.add(row["id"])
    return RefreshJournal(discard | accepted, accepted, failed, pending)


async def pending_relationship_endpoints(memory: Memory) -> set[str]:
    rows = await memory.store.read(
        "MATCH (j:JournalEntry {op:'long_term.add_relationship'}) "
        "WHERE j.state IN ['pending','rejected','blocked'] RETURN j.args AS args", {},
    )
    return {endpoint for row in rows for endpoint in json.loads(row["args"]).get("references", {})}


def run_edit_fields(fields: dict, args: dict) -> dict:
    from neo4j_agent_memory.namespaces.runs import run_edit

    start = datetime.fromisoformat(args["started_at"]) if args.get("started_at") else None
    end = datetime.fromisoformat(args["completed_at"]) if args.get("completed_at") else None
    return run_edit(args, start, end, previous=fields)


async def run_ack_state(memory: Memory, ids: Sequence[str]) -> tuple[dict[str, dict], dict[str, dict]]:
    """Use the acknowledged projection, rebuilding older caches a page at a time."""
    rows = await memory._read(
        "UNWIND $ids AS id CALL (id) { MATCH (j:JournalEntry {conversationId:id}) "
        "WHERE j.runProjection IS NOT NULL AND j.state IN ['applied','duplicate'] "
        "RETURN j.id AS entry, j.seq AS seq, j.runProjection AS fields ORDER BY j.seq DESC LIMIT 1 } "
        "RETURN id, entry, seq, fields", {"ids": list(ids)},
    )
    checkpoints = {row["id"]: row for row in rows}
    fields = {cid: {} for cid in ids}
    for cid, row in checkpoints.items():
        values = json.loads(row["fields"])
        for key in ("startedAt", "completedAt"):
            if values.get(key) is not None:
                values[key] = datetime.fromisoformat(values[key])
        fields[cid] = values
    legacy = sorted(set(ids) - checkpoints.keys())
    if legacy:
        after = 0
        while True:
            page = await memory._read(
                "MATCH (j:JournalEntry) WHERE j.conversationId IN $ids AND j.op IN ['runs.start','runs.complete'] "
                "AND j.state IN ['applied','duplicate'] AND j.seq>$after "
                "RETURN j.conversationId AS id, j.id AS entry, j.seq AS seq, j.args AS args ORDER BY j.seq LIMIT 100",
                {"ids": legacy, "after": after},
            )
            if not page:
                break
            for row in page:
                cid = row["id"]
                fields[cid] = run_edit_fields(fields[cid], json.loads(row["args"]))
                checkpoints[cid] = row
            after = page[-1]["seq"]
    return fields, checkpoints

def run_projection_ops(old: dict, checkpoints: dict, changes: dict) -> list:
    """Move the projection to the acknowledged journal entry within its commit."""
    ops = []
    if obsolete := [entry for cid, entry in old.items() if checkpoints[cid]["entry"] != entry]:
        ops.append(("UNWIND $ids AS id MATCH (j:JournalEntry {id:id}) REMOVE j.runProjection", {"ids": obsolete}))
    if settled := [{"entry": row["entry"], "fields": dumps(changes[cid])} for cid, row in checkpoints.items()]:
        ops.append(("UNWIND $rows AS row MATCH (j:JournalEntry {id:row.entry}) SET j.runProjection=row.fields",
                    {"rows": settled}))
    return ops
