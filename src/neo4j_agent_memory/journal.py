"""Bind one offline operation to the very transaction writing its graph changes."""

from __future__ import annotations

import json
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from neo4j_agent_memory import keys, queries as Q
from neo4j_agent_memory.scope import Scope, _SessionScope

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory


# Operation names and argument names match the public methods. Generated ids
# and clock readings must be captured before the write can be retried.
_GENERATED = {
    "short_term.add_message": ("message_id", "created_at"),
    "reasoning.start_trace": ("trace_id", "started_at"),
    "reasoning.add_step": ("step_id", "created_at"),
    "reasoning.record_tool_call": ("tool_call_id", "created_at"),
    "reasoning.complete_trace": (None, "completed_at"),
    "runs.start": (None, "started_at"),
    "runs.complete": (None, "completed_at"),
    "long_term.add_fact": ("statement_id", None),
    "long_term.add_preference": ("statement_id", None),
    "reasoning.record_decision": ("decision_id", None),
}
_MANY = {"remember", "short_term.add_messages"}
_DELETE = {"short_term.delete_message", "forget", "forget_memory"}
ALLOWED = frozenset(_GENERATED) | _MANY | _DELETE | {"long_term.add_entity", "long_term.add_relationship"}
_TIMES = {"created_at", "started_at", "completed_at"}


def _fill(args: dict, name: str | None, value) -> None:
    if name and args.get(name) is None:
        args[name] = value


def _fixed(operation: str, supplied: dict, now: datetime) -> dict:
    args = dict(supplied)
    if operation in _MANY:
        args["messages"] = [dict(m, id=m.get("id") or keys.new_id(),
                                 created_at=now if m.get("created_at") is None else m["created_at"])
                            for m in supplied["messages"]]
    if operation in _GENERATED:
        key, time = _GENERATED[operation]
        if key and args.get(key) is None:
            args[key] = keys.new_id()
        _fill(args, time, now)
    return args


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
    operation: str
    id: str
    scope: Scope
    args: dict
    now: datetime
    written: bool = False


_active: ContextVar[_Pending | None] = ContextVar("journal_operation", default=None)


async def dispatch(memory: Memory, operation: str, supplied: dict, fn):
    """Called after local authorisation. remember() delegates to add_messages()."""
    from neo4j_agent_memory.errors import LocalStoreError

    current = _active.get()
    if current and current.memory is memory:
        if current.operation == "remember" and operation == "short_term.add_messages":
            return await fn(**supplied)
        raise LocalStoreError("a journalled write cannot start another write")
    if operation not in ALLOWED:
        raise LocalStoreError("operation is not allowed on a local store")
    now = memory._now()
    args = _fixed(operation, supplied, now)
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
    pending = _Pending(memory, operation, keys.new_id(), scope, args, now)
    async with memory._serial("outbox"):
        token = _active.set(pending)
        try:
            return await fn(scope=scope, **args, **session)
        finally:
            _active.reset(token)


def _written(pending: _Pending, ops: Sequence) -> dict[str, list[str]]:
    args, op = pending.args, pending.operation
    nodes = {}
    if op in _MANY:
        nodes["Message"] = [m["id"] for m in args["messages"]]
    if op == "short_term.add_message":
        nodes["Message"] = [args["message_id"]]
    if op.startswith("runs.") or op in _MANY or op == "short_term.add_message":
        nodes["Conversation"] = [pending.scope.conversation_id]
    if op in ("reasoning.start_trace", "reasoning.complete_trace"):
        nodes["ReasoningTrace"] = [args["trace_id"]]
    if op == "reasoning.add_step":
        nodes["AgentStep"] = [args["step_id"]]
    if op == "reasoning.record_tool_call":
        nodes["ToolCall"] = [args["tool_call_id"]]
    if "statement_id" in args or "decision_id" in args:
        nodes["Statement"] = [args.get("statement_id") or args.get("decision_id")]
    for query, params in ops:
        if query == Q.ENTITIES_WRITE:
            nodes["Entity"] = [e["id"] for e in params["entities"]]
        if query == Q.CONTRIBUTIONS_WRITE:
            nodes["EntityContribution"] = [e["id"] for e in params["contributions"]]
        if query in (Q.RELATIONSHIPS_WRITE, Q.RELATED_TO_WRITE):
            nodes["relationship"] = [e["id"] for e in params["relationships"]]
    if pending.scope.conversation_id and op not in _DELETE:
        nodes.setdefault("Conversation", [pending.scope.conversation_id])
    return nodes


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


def candidate(op: str, batch: Sequence):
    """The candidate minted by the public write, including its stamp."""
    for query, params in batch:
        if op == "reasoning.record_decision" and query in (Q.DECISION_RECORD, Q.PlacedDecision.RECORD):
            return "Statement", params
        if op in ("long_term.add_fact", "long_term.add_preference") and params.get("statements"):
            return "Statement", params["statements"][0]
        if op == "long_term.add_entity" and query == Q.ENTITIES_WRITE:
            return "Entity", params["entities"][0]
    return None, None


async def _identities(memory: Memory, pending: _Pending, ops: Sequence, args: dict) -> str | None:
    label, new = candidate(pending.operation, ops)
    if not new:
        return None
    previous = await memory._read(
        f"MATCH (n:{label} {{id:$id}}) RETURN n.identifier AS identifier, n.rev AS rev, n.parentRevs AS parents, "
        "properties(n) AS props", {"id": new["id"]})
    identity, revision, parents = new["identifier"], new["rev"], []
    if previous:
        old = previous[0]
        identity = old["identifier"]
        parents = [old["rev"]]
        props = old["props"]
        if label == "Entity":
            changed = ((new.get("description") is not None and new["description"] != props.get("description"))
                       or new["name"] not in (props.get("name"), *(props.get("aliases") or [])))
        else:
            changed = any(new["props"].get(k) != props.get(k)
                          for k in ("text", "chosen", "alternatives", "reason", "outcome", "status"))
        if not changed:
            revision, parents = old["rev"], old["parents"] or []
    args.update(identifier=identity, rev=revision, parentRevs=parents)
    return identity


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
    if pending.operation == "forget_memory":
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
            key = keys.derived_id("tombstone", origin, item["identifier"], item.get("rev") or "")
            # Extend ON CREATE SET so a duplicate cannot turn an authoritative
            # mark into a provisional one that discard could later remove.
            mark = query if local_only else query + ", t.provisionalEntry=$entry"
            out.append((mark, {**params, "origin": origin, "rows": [dict(item, tombstoneId=key)],
                               "entry": pending.id}))
    out.extend(changes)
    if pending.operation == "forget":
        out.append(("MATCH (j:JournalEntry {conversationId:$id}) DETACH DELETE j",
                    {"id": pending.scope.conversation_id}))
    return out, local_only


def on_success(op: str, ops: Sequence, additions: Sequence) -> list:
    """Guard bookkeeping in the same transaction as a conditional child write.

    A zero-row MATCH does not abort a batch. The normal public write checks its
    result after commit, so the local journal and the server receipt must also
    depend on the new child actually belonging to the specified parent.
    """
    if op == "reasoning.add_step":
        params = ops[0][1]
        guard = "MATCH (:AgentStep {id:$writtenId, traceId:$parentId}) "
        values = {"writtenId": params["stepId"], "parentId": params["traceId"]}
    elif op == "reasoning.record_tool_call":
        params = ops[0][1]
        guard = "MATCH (:ToolCall {id:$writtenId, stepId:$parentId}) "
        values = {"writtenId": params["toolCallId"], "parentId": params["stepId"]}
    elif op == "reasoning.complete_trace":
        params = ops[-1][1]
        guard = ("MATCH (written:ReasoningTrace {id:$writtenId, completedAt:$writtenAt}) "
                 "WHERE (written.success=$ok OR (written.success IS NULL AND $ok IS NULL)) "
                 "AND (written.outcome=$outcome OR (written.outcome IS NULL AND $outcome IS NULL)) ")
        values = {"writtenId": params["traceId"], "writtenAt": params["now"],
                  "ok": params["success"], "outcome": params["outcome"]}
    else:
        return list(additions)
    return [(guard + "WITH 1 AS matched " + query, {**params, **values}) for query, params in additions]


async def augment(memory: Memory, ops: Sequence[tuple[str, Mapping[str, Any]]]) -> Sequence:
    """Add local bookkeeping and a single monotonic journal record to the caller's batch."""
    pending = _active.get()
    if pending is None or pending.memory is not memory:
        return ops
    if pending.written:
        from neo4j_agent_memory.errors import LocalStoreError
        raise LocalStoreError("one journal operation requires a single write batch")
    pending.written = True
    batch = list(ops)
    args = dict(pending.args)
    scope = pending.scope
    additions = []
    if pending.operation == "runs.complete":
        # The receiving conversation may have been created days later.
        args["started_at"] = next(p["props"]["startedAt"] for q, p in ops if q == Q.Workbench.RUN_UPDATE)
    if pending.operation in _DELETE:
        batch, local_only = await _deletions(memory, pending, batch)
        if local_only:
            return batch
    else:
        refs = await _references(memory, args)
        if refs:
            args["references"] = refs
        await _identities(memory, pending, batch, args)
        additions.extend(_marks(_written(pending, ops), pending.id))
    props = dict(id=pending.id, op=pending.operation, createdAt=pending.now, state="pending",
                 scope=dumps(dict(user_id=scope.user_id, conversation_id=scope.conversation_id,
                                  agent_id=scope.agent_id, team_id=scope.team_id, workspace_id=scope.workspace_id)),
                 args=dumps(args), conversationId=scope.conversation_id, identifier=args.get("identifier"),
                 createdHere="parentRevs" in args and not args["parentRevs"])
    additions.append((Q.JOURNAL_APPEND, {"entry": props, "counterId": "journal:seq"}))
    return [*batch, *on_success(pending.operation, ops, additions)]
