"""Offline writes and acknowledgement handling. The network boundary is MemoryRemote."""

from __future__ import annotations

import json
from collections import ChainMap
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from neo4j_agent_memory.errors import ConfigError, RemoteError, ScopeError
from neo4j_agent_memory.remote import Ack, JournalOperation, MAX_JOURNAL_ENTRIES, MAX_REQUEST_BYTES, journal_json

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory
    from neo4j_agent_memory.remote import MemoryRemote
    from neo4j_agent_memory.scope import Grant, Principal
    from neo4j_agent_memory.slices import SliceBudget, SliceInfo


@dataclass(frozen=True, slots=True)
class JournalEntry(JournalOperation):
    """A committed offline operation and its local acknowledgement state."""

    state: str = "pending"
    acked_at: datetime | None = None
    ack_result: str | None = None
    error: str | None = None

    @classmethod
    def _stored(cls, row: dict) -> JournalEntry:
        return cls(row["id"], row["seq"], row["op"], json.loads(row["scope"]), json.loads(row["args"]),
                   row["createdAt"], row["state"], row.get("ackedAt"), row.get("ackResult"), row.get("error"))


@dataclass(frozen=True, slots=True)
class PushReport:
    """Acknowledgement counts and the operations that still require attention."""

    applied: int = 0
    duplicate: int = 0
    rejected: int = 0
    blocked: int = 0
    failures: tuple[JournalEntry, ...] = ()


async def entries(memory: Memory, states: Sequence[str]) -> list[JournalEntry]:
    rows = await memory._read("MATCH (j:JournalEntry) WHERE j.state IN $states "
                              "RETURN properties(j) AS entry ORDER BY j.seq", {"states": list(states)})
    return [JournalEntry._stored(r["entry"]) for r in rows]


async def _entry_pages(memory: Memory, states: Sequence[str], size: int, *, operation: str | None = None):
    after = 0
    while True:
        rows = await memory._read(
            "MATCH (j:JournalEntry) WHERE j.state IN $states AND j.seq > $after "
            "AND ($operation IS NULL OR j.op = $operation) "
            "RETURN properties(j) AS entry ORDER BY j.seq LIMIT $size",
            {"states": list(states), "after": after, "size": size, "operation": operation},
        )
        if not rows:
            return
        after = rows[-1]["entry"]["seq"]
        yield rows


async def _journal_step_parents(memory: Memory, size: int) -> dict[str, str]:
    """Keep step identities across pages, even after expiry removed their local nodes."""
    parents = {}
    for states in (("pending",), ("rejected", "blocked")):
        async for page in _entry_pages(memory, states, size, operation="reasoning.add_step"):
            for row in page:
                args = json.loads(row["entry"]["args"])
                step, trace = args.get("step_id"), args.get("trace_id")
                if isinstance(step, str) and step and isinstance(trace, str) and trace:
                    parents[step] = trace
    return parents


async def _pending_batches(memory: Memory, size: int):
    async for page in _entry_pages(memory, ["pending"], size):
        batch, uncertain, length = [], set(), 2
        for row in page:
            props = row["entry"]
            entry = JournalEntry._stored(props)
            encoded_size = len(journal_json(entry))
            if batch and length + encoded_size + 1 > MAX_REQUEST_BYTES:
                yield batch, uncertain
                batch, uncertain, length = [], set(), 2
            if encoded_size + 2 > MAX_REQUEST_BYTES:
                raise RemoteError("A journal entry exceeds the request byte limit", status=413)
            length += encoded_size + bool(batch)
            batch.append(entry)
            if props.get("deliveryUncertain"):
                uncertain.add(entry.id)
        yield batch, uncertain


def _dependencies(scope: dict, args: dict, traces: Mapping[str, str]) -> set[tuple[str, str]]:
    """Conversation and trace are independent chains. A tool call names only its step."""
    keys = {"conversation": scope.get("conversation_id"), "trace": args.get("trace_id")}
    if isinstance(step := args.get("step_id"), str):
        keys["step"] = step
        if not keys["trace"]:
            keys["trace"] = traces.get(step)
    return {(k, v) for k, v in keys.items() if isinstance(v, str) and v}


async def _step_traces(memory: Memory, data: Sequence[dict], agent: str) -> dict[str, str]:
    """Include steps accepted in an earlier request and steps not yet created."""
    traces, refs = {}, []
    for row in data:
        if not isinstance(row, dict) or not isinstance(args := row.get("args"), dict):
            continue
        step, trace = args.get("step_id"), args.get("trace_id")
        if not isinstance(step, str) or not step:
            continue
        if row.get("op") == "reasoning.add_step" and isinstance(trace, str) and trace:
            traces[step] = trace
        elif row.get("op") == "reasoning.record_tool_call" and isinstance(scope := row.get("scope"), dict):
            if scope.get("agent_id") == agent and isinstance(scope.get("user_id"), str):
                refs.append({"step": step, "user": scope["user_id"]})
    if refs:
        found = await memory._read(
            "UNWIND $refs AS ref MATCH (s:AgentStep {id:ref.step})<-[:HAS_STEP]-(t:ReasoningTrace {userId:ref.user}) "
            "MATCH (:Conversation {id:t.conversationId, agentId:$agent}) RETURN s.id AS step, t.id AS trace",
            {"refs": refs, "agent": agent})
        traces.update((r["step"], r["trace"]) for r in found)
    return traces


_ACK = (
    "UNWIND $rows AS row MATCH (j:JournalEntry {id:row.id, state:'pending'}) "
    "SET j.state=row.result, j.ackResult=row.result, j.ackedAt=$now, j.error=row.reason, "
    "j.deliveryUncertain=row.uncertain"
)
_HIDE = (
    "MATCH (n) WHERE n.syncState='local' AND n.journalId IN $ids AND coalesce(n.space,'')<>'quarantine:' "
    "SET n.priorSpace=n.space, n.space='quarantine:'"
)
_SHOW = (
    "MATCH (n) WHERE n.syncState='local' AND n.journalId IN $ids AND n.space='quarantine:' "
    "SET n.space=n.priorSpace REMOVE n.priorSpace"
)
_CANCEL_PROVISIONAL = (
    "MATCH (t:Tombstone) WHERE t.provisionalEntry IN $ids DETACH DELETE t"
)
_CONFIRM = (
    "MATCH (t:Tombstone) WHERE t.provisionalEntry IN $ids REMOVE t.provisionalEntry"
)
_HIDE_EDGES = "MATCH ()-[r]->() WHERE r.syncState='local' AND r.journalId IN $ids DELETE r"


async def _restore_edges(memory: Memory, batch: Sequence[JournalEntry], accepted: set[str]) -> list:
    """Restore accepted offline edges unless refresh installed authoritative content."""
    from neo4j_agent_memory import keys
    from neo4j_agent_memory.namespaces.long_term import relationship_batch, relationship_row
    from neo4j_agent_memory.scope import Scope

    rows = []
    for entry in batch:
        if entry.op != "long_term.add_relationship" or entry.id not in accepted:
            continue
        args = entry.args
        kind, predicate = keys.relation_type(args["relationship_type"], memory.config.long_term.allowed_relations)
        props = dict(args.get("properties") or {}, journalId=entry.id, syncState="local")
        row = relationship_row(args["source_id"], args["target_id"], kind, predicate, "explicit", props,
                               agent=entry.scope["agent_id"])
        rows.append((row, entry.created_at))
    if not rows:
        return []
    held = await memory._read(
        "UNWIND $edges AS edge MATCH (s:Entity {id:edge.sourceId})-[r]->(t:Entity {id:edge.targetId}) "
        "WHERE s.userId IS NULL AND s.mergedInto IS NULL AND t.mergedInto IS NULL AND type(r)=edge.type "
        "AND coalesce(r.predicate,'')=coalesce(edge.predicate,'') RETURN DISTINCT edge.id AS id",
        {"edges": [{k: row[k] for k in ("sourceId", "targetId", "type", "predicate", "id")} for row, _ in rows]},
    )
    present = {r["id"] for r in held}
    ops = []
    for row, at in rows:
        if row["id"] not in present:
            ops.extend(relationship_batch(Scope(""), at, [row]))
    return ops


def _trace_updates(batch: Sequence[JournalEntry], accepted: set[str]) -> list:
    """Roll back a rejected completion, keeping the trace's accepted start and steps."""
    rows = []
    for entry in batch:
        if entry.op == "reasoning.complete_trace":
            args = entry.args
            fields = (dict(completedAt=datetime.fromisoformat(args["completed_at"]), outcome=args.get("outcome"),
                           success=args.get("success")) if entry.id in accepted else
                      dict.fromkeys(("completedAt", "outcome", "success")))
            rows.append(dict(id=args["trace_id"], user=entry.scope["user_id"], fields=fields))
    return [("UNWIND $rows AS row MATCH (rt:ReasoningTrace {id:row.id, userId:row.user, syncState:'local'}) "
             "SET rt += row.fields", {"rows": rows})] if rows else []


def _run_edit(fields: dict, args: dict) -> dict:
    from neo4j_agent_memory.namespaces.runs import run_edit

    start = datetime.fromisoformat(args["started_at"]) if args.get("started_at") else None
    end = datetime.fromisoformat(args["completed_at"]) if args.get("completed_at") else None
    return run_edit(args, start, end, previous=fields)


async def _run_updates(memory: Memory, batch: Sequence[JournalEntry], accepted: set[str]) -> list:
    """A rejected run edit must not quarantine its accepted parent or leave its changes visible."""
    from neo4j_agent_memory.namespaces.runs import RUN_EDIT_FIELDS

    edits = [e for e in batch if e.op in ("runs.start", "runs.complete")]
    if not edits:
        return []
    owners = {e.scope["conversation_id"]: e.scope for e in edits}
    rollback = {e.scope["conversation_id"] for e in edits if e.id not in accepted}
    # Until the first refresh the journal holds all accepted edits. Do
    # not apply an older acknowledgement over a newer still-pending edit
    # when the same conversation spans multiple requests.
    history = await memory._read(
        "MATCH (j:JournalEntry) WHERE j.conversationId IN $ids AND j.op IN ['runs.start','runs.complete'] "
        "AND (j.state IN ['applied','duplicate'] OR (j.state='pending' AND j.seq>$last)) "
        "RETURN j.conversationId AS id, j.args AS args, j.state AS state ORDER BY j.seq",
        {"ids": list(owners), "last": batch[-1].seq})
    changes = {cid: {} for cid in owners}
    for row in history:
        if row["state"] == "pending":
            if row["id"] not in rollback:
                changes.pop(row["id"], None)
        else:
            changes[row["id"]] = _run_edit(changes[row["id"]], json.loads(row["args"]))
    for entry in edits:
        cid = entry.scope["conversation_id"]
        if entry.id in accepted and cid in changes:
            changes[cid] = _run_edit(changes[cid], entry.args)
    # A refresh may have replaced the parent with its pulled copy. That
    # copy is already authoritative: only a successful retry changes it.
    rows = [dict(id=cid, user=owners[cid]["user_id"], agent=owners[cid]["agent_id"],
                 rollback=cid in rollback, fields=fields) for cid, fields in changes.items()]
    empty = dict.fromkeys(RUN_EDIT_FIELDS)
    return [("UNWIND $rows AS row MATCH (c:Conversation {id:row.id, userId:row.user, agentId:row.agent}) "
             "FOREACH (_ IN CASE WHEN row.rollback AND c.syncState='local' THEN [1] ELSE [] END | SET c += $empty) "
             "SET c += row.fields", {"rows": rows, "empty": empty})] if rows else []


async def _acknowledge(memory: Memory, batch: Sequence[JournalEntry], acks: Sequence[Ack],
                       uncertain: set[str]) -> list[JournalEntry]:
    """Accept a complete, ordered reply for exactly this batch or change nothing."""
    try:
        acks = [ack if isinstance(ack, Ack) else Ack(ack.entry_id, ack.result, ack.reason) for ack in acks]
    except (AttributeError, TypeError, ValueError):
        raise ScopeError("remote returned invalid acknowledgements") from None
    if len(batch) != len(acks) or any(ack.entry_id != entry.id for entry, ack in zip(batch, acks)):
        raise ScopeError("remote returned invalid acknowledgements")
    now = memory._now()
    rows = [dict(id=a.entry_id, result=a.result, reason=a.reason,
                 uncertain=True if a.entry_id in uncertain and not a.accepted else None)
            for a in acks]
    accepted = [a.entry_id for a in acks if a.accepted]
    denied = [a.entry_id for a in acks if a.result == "rejected"]
    failures = [replace(e, state=a.result, acked_at=now, ack_result=a.result, error=a.reason)
                for e, a in zip(batch, acks) if not a.accepted]
    ops = [(_ACK, {"rows": rows, "now": now})]
    ops.extend(await _run_updates(memory, batch, set(accepted)))
    ops.extend(_trace_updates(batch, set(accepted)))
    if failures:
        from neo4j_agent_memory._local_stages import invalidate

        ops.append((_HIDE, {"ids": [entry.id for entry in failures]}))
        if edges := [e.id for e in failures if e.op == "long_term.add_relationship"]:
            ops.append((_HIDE_EDGES, {"ids": edges}))
        ops.extend(invalidate(failures))
    if denied:
        ops.append((_CANCEL_PROVISIONAL, {"ids": denied}))
    if accepted:
        ops.extend([(_CONFIRM, {"ids": accepted}), (_SHOW, {"ids": accepted})])
        ops.extend(await _restore_edges(memory, batch, set(accepted)))
    await memory._write_metadata(ops)
    return failures


class Outbox:
    """Send committed local operations in their original sequence."""

    def __init__(self, memory: Memory):
        if not memory.config.outbox.enabled or not memory.config.local.enabled:
            raise ConfigError("outbox requires local.enabled and outbox.enabled")
        self._m = memory

    async def rejected(self) -> list[JournalEntry]:
        """Rejected and blocked operations, including the rejection reason."""
        from neo4j_agent_memory._expiry import check

        await check(self._m)
        return await entries(self._m, ["rejected", "blocked"])

    async def retry(self, ids: Sequence[str]) -> None:
        """Queue selected failures for the next push at their original positions."""
        await self._change(ids, discard=False)

    async def discard(self, ids: Sequence[str]) -> None:
        """Drop selected failures and their quarantined local nodes without a tombstone."""
        await self._change(ids, discard=True)

    async def _change(self, ids: Sequence[str], *, discard: bool) -> None:
        from neo4j_agent_memory._expiry import check

        if isinstance(ids, (str, bytes)) or any(not isinstance(i, str) for i in ids):
            raise TypeError("ids must be a sequence of entry ids")
        memory = self._m
        memory._writable()
        async with memory._serial("outbox"):
            # Delivery recovery by previously known id remains available
            # after expiry. Never return personal journal arguments here.
            await check(memory, maintenance=True)
            rows = await memory._read(
                "UNWIND $ids AS id MATCH (j:JournalEntry {id:id}) WHERE j.state IN ['rejected','blocked'] "
                "RETURN j.id AS id",
                {"ids": list(ids)})
            if not set(ids) <= {row["id"] for row in rows}:
                raise ValueError("only rejected and blocked entries may be retried or discarded")
            params = {"ids": list(ids)}
            if discard:
                ops = [
                    (_CANCEL_PROVISIONAL, params),
                    ("MATCH (n:Statement)-[:EARLIER_REVISION]->(r:MemoryRevision) "
                     "WHERE n.syncState='local' AND n.journalId IN $ids DETACH DELETE r", params),
                    ("MATCH (n:Entity)<-[:ALIAS_OF]-(a:Alias) "
                     "WHERE n.syncState='local' AND n.journalId IN $ids DETACH DELETE a", params),
                    ("MATCH (n) WHERE n.syncState='local' AND n.journalId IN $ids DETACH DELETE n", params),
                    (_HIDE_EDGES, params),
                    ("MATCH (j:JournalEntry) WHERE j.id IN $ids DETACH DELETE j", params),
                ]
            else:
                ops = [("MATCH (j:JournalEntry) WHERE j.id IN $ids SET j.state='pending' "
                        "REMOVE j.error, j.ackedAt, j.ackResult", params)]
            await memory._write_metadata(ops)

    async def push(self, remote: MemoryRemote) -> PushReport:
        """Push pending entries to the source of the local slice."""
        from neo4j_agent_memory.slices import record
        from neo4j_agent_memory._expiry import check

        memory = self._m
        memory._writable()
        async with memory._serial("outbox"):
            await check(memory, maintenance=True)
            size = min(memory.config.outbox.batch, MAX_JOURNAL_ENTRIES)
            batches = _pending_batches(memory, size)
            first = await anext(batches, None)
            if first is None:
                return PushReport()
            source = await record(memory)
            peer = await remote.identify()
            if not source or peer.origin != source["origin"] or peer.agent_id != source["agent"]:
                raise ScopeError("remote does not match the local slice")

            step_parents = await _journal_step_parents(memory, size)
            blocked: dict[tuple[str, str], int] = {}

            def block(entry: JournalEntry, traces: Mapping[str, str]) -> None:
                for key in _dependencies(entry.scope, entry.args, traces):
                    blocked[key] = min(entry.seq, blocked.get(key, entry.seq))

            async for page in _entry_pages(memory, ["rejected", "blocked"], size):
                failed_before = [JournalEntry._stored(row["entry"]) for row in page]
                traces = ChainMap(await _step_traces(memory, [e.to_dict() for e in failed_before], peer.agent_id), step_parents)
                for failure in failed_before:
                    block(failure, traces)
            totals = {"applied": 0, "duplicate": 0, "rejected": 0, "blocked": 0}
            failures = []
            next_batch = first
            while next_batch is not None:
                batch, uncertain = next_batch
                traces = ChainMap(await _step_traces(memory, [e.to_dict() for e in batch], peer.agent_id), step_parents)
                deferred = set()
                for entry in batch:
                    if any(blocked.get(k, entry.seq) < entry.seq for k in _dependencies(entry.scope, entry.args, traces)):
                        deferred.add(entry.id)
                        block(entry, traces)
                send = [e for e in batch if e.id not in deferred]
                # A crash or lost reply can leave a committed operation pending.
                # Mark it before handing it to the transport, in durable storage.
                submitted = [e.id for e in send if "parentRevs" in e.args]
                if submitted:
                    await memory._write_metadata([(
                        "UNWIND $ids AS id MATCH (j:JournalEntry {id:id, state:'pending'}) SET j.deliveryUncertain=true",
                        {"ids": submitted})])
                received = await remote.push(send) if send else []
                if len(received) != len(send):
                    raise ScopeError("remote returned invalid acknowledgements")
                stream = iter(received)
                acks = [Ack(e.id, "blocked", "blocked") if e.id in deferred else next(stream) for e in batch]
                # A flush that read pending work must finish before its outputs
                # can be invalidated. Hold no processing lock over the network.
                async with memory._flush_lock():
                    failed = await _acknowledge(memory, batch, acks, uncertain)
                failures.extend(failed)
                for entry in failed:
                    block(entry, traces)
                for ack in acks:
                    totals[ack.result] += 1
                next_batch = await anext(batches, None)
            return PushReport(**totals, failures=tuple(failures))


async def pull(memory: Memory, remote: MemoryRemote, *, users: Sequence[str] = (), budget: SliceBudget | None = None,
               personal_vectors: bool = False) -> SliceInfo:
    """Push first. Never replace the current slice on a transport or validation error."""
    from neo4j_agent_memory import slices
    from neo4j_agent_memory.remote import PullRequest

    report = await memory.outbox.push(remote) if memory.config.outbox.enabled else None
    pins = tuple(await slices.pinned(memory))
    request = PullRequest(tuple(users), personal_vectors=personal_vectors, pinned=pins, budget=budget)
    with TemporaryDirectory() as directory:
        path = Path(directory) / "memory.jsonl"
        await remote.pull(request, path)
        info = await slices._apply(memory, path, request)
    return replace(info, push_report=report)


async def apply(memory: Memory, principal: Principal, grants: Sequence[Grant],
                entries: Sequence[JournalEntry | dict], *, team_id: str | None = None) -> list[Ack]:
    """Replay a batch on the server using only the key's authenticated principal and grants."""
    from neo4j_agent_memory._replay import replay

    return await replay(memory, principal, grants, entries, team_id=team_id)
