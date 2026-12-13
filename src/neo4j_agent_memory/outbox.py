"""Offline writes and acknowledgement handling. The network boundary is MemoryRemote."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from neo4j_agent_memory.errors import ConfigError, ScopeError

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory
    from neo4j_agent_memory.remote import Ack, MemoryRemote
    from neo4j_agent_memory.scope import Grant, Principal
    from neo4j_agent_memory.slices import SliceBudget, SliceInfo


@dataclass(frozen=True, slots=True)
class JournalEntry:
    """One committed offline operation. State and acknowledgements stay on the local disk."""

    id: str
    seq: int
    op: str
    scope: dict[str, Any]
    args: dict[str, Any]
    created_at: datetime
    state: str = "pending"
    acked_at: datetime | None = None
    ack_result: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return only the six allowed wire fields."""
        return dict(id=self.id, seq=self.seq, op=self.op, scope=self.scope, args=self.args,
                    created_at=self.created_at.isoformat())

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> JournalEntry:
        """Reject injected acknowledgement state, provenance and invalid sequence numbers."""
        if set(data) != {"id", "seq", "op", "scope", "args", "created_at"}:
            raise ValueError("invalid journal entry fields")
        if any(not isinstance(data[k], str) or not data[k].strip() for k in ("id", "op", "created_at")):
            raise ValueError("invalid journal entry id, operation or time")
        if type(data["seq"]) is not int or data["seq"] < 1:
            raise ValueError("invalid journal sequence")
        if not all(isinstance(data[k], dict) for k in ("scope", "args")):
            raise ValueError("invalid journal arguments")
        created = datetime.fromisoformat(data["created_at"])
        if created.utcoffset() is None:
            raise ValueError("journal time must be timezone-aware")
        return cls(data["id"], data["seq"], data["op"], data["scope"], data["args"], created)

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


def _dependencies(scope: dict, args: dict, traces: dict) -> set[tuple[str, str]]:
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


def _edge_op(memory: Memory, entry: JournalEntry) -> tuple[str, dict]:
    """Rebuild an offline relationship from its original journal entry."""
    from neo4j_agent_memory import keys, queries as Q
    from neo4j_agent_memory.scope import Scope
    from neo4j_agent_memory.schema.v1 import NAMS_FALLBACK_RELATION

    args = entry.args
    kind, predicate = keys.relation_type(args["relationship_type"], memory.config.long_term.allowed_relations)
    source, target = args["source_id"], args["target_id"]
    props = dict(args.get("properties") or {}, journalId=entry.id, syncState="local")
    row = dict(sourceId=source, targetId=target, type=kind, predicate=predicate,
               id=keys.derived_id("relationship", source, kind, predicate or "", target),
               method="explicit", createdByAgent=entry.scope["agent_id"], props=props)
    query = Q.RELATED_TO_WRITE if kind == NAMS_FALLBACK_RELATION else Q.RELATIONSHIPS_WRITE
    return query, {**Scope("").params(), "relationships": [row], "now": entry.created_at}


async def _restore_edges(memory: Memory, batch: Sequence[JournalEntry], accepted: set[str]) -> list:
    """A quarantined relationship lives only in the journal until a successful retry."""
    from neo4j_agent_memory import queries as Q

    ops = []
    for entry in batch:
        if entry.op != "long_term.add_relationship" or entry.id not in accepted:
            continue
        query, params = _edge_op(memory, entry)
        if await memory._read(Q.RELATIONSHIP_GET, {**params, **params["relationships"][0]}):
            continue  # Still present, or replaced by an authoritative edge at refresh.
        ops.append((query, params))
    return ops


_RUN_TEXT = ("task", "kind", "subject", "outcome")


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


def _run_edit(fields: dict, args: dict) -> None:
    """Apply only the public run fields, with the same partial updates as runs._save."""
    from neo4j_agent_memory.namespaces._args import _text_arg

    for key in _RUN_TEXT:
        if args.get(key) is not None:
            fields[key] = _text_arg(args[key], key)
    if args.get("success") is not None:
        fields["success"] = args["success"]
    for arg, key in (("started_at", "startedAt"), ("completed_at", "completedAt")):
        if args.get(arg):
            fields[key] = datetime.fromisoformat(args[arg])
    if fields.get("startedAt") and fields.get("completedAt"):
        fields["durationMs"] = (fields["completedAt"] - fields["startedAt"]) // timedelta(milliseconds=1)


async def _run_updates(memory: Memory, batch: Sequence[JournalEntry], accepted: set[str]) -> list:
    """A rejected run edit must not quarantine its accepted parent or leave its changes visible."""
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
            _run_edit(changes[row["id"]], json.loads(row["args"]))
    for entry in edits:
        cid = entry.scope["conversation_id"]
        if entry.id in accepted and cid in changes:
            _run_edit(changes[cid], entry.args)
    # A refresh may have replaced the parent with its pulled copy. That
    # copy is already authoritative: only a successful retry changes it.
    rows = [dict(id=cid, user=owners[cid]["user_id"], agent=owners[cid]["agent_id"],
                 rollback=cid in rollback, fields=fields) for cid, fields in changes.items()]
    empty = dict.fromkeys((*_RUN_TEXT, "success", "startedAt", "completedAt", "durationMs"))
    return [("UNWIND $rows AS row MATCH (c:Conversation {id:row.id, userId:row.user, agentId:row.agent}) "
             "FOREACH (_ IN CASE WHEN row.rollback AND c.syncState='local' THEN [1] ELSE [] END | SET c += $empty) "
             "SET c += row.fields", {"rows": rows, "empty": empty})] if rows else []


async def _acknowledge(memory: Memory, batch: Sequence[JournalEntry], acks: Sequence[Ack],
                       uncertain: set[str]) -> list[JournalEntry]:
    """Accept a complete, ordered reply for exactly this batch or change nothing."""
    if len(batch) != len(acks) or any(
        ack.entry_id != entry.id or ack.result not in ("applied", "duplicate", "blocked", "rejected")
        or (ack.result in ("rejected", "blocked") and (not isinstance(ack.reason, str) or not ack.reason))
        or (ack.result in ("applied", "duplicate") and ack.reason is not None)
        for entry, ack in zip(batch, acks)
    ):
        raise ScopeError("remote returned invalid acknowledgements")
    now = memory._now()
    rows = [dict(id=a.entry_id, result=a.result, reason=a.reason,
                 uncertain=True if a.entry_id in uncertain and a.result in ("rejected", "blocked") else None)
            for a in acks]
    accepted = [a.entry_id for a in acks if a.result in ("applied", "duplicate")]
    denied = [a.entry_id for a in acks if a.result == "rejected"]
    failures = [replace(e, state=a.result, acked_at=now, ack_result=a.result, error=a.reason)
                for e, a in zip(batch, acks) if a.result in ("rejected", "blocked")]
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
                "RETURN j.id AS id, j.state AS state, j.op AS op",
                {"ids": list(ids)})
            available = {row["id"]: row for row in rows}
            if not set(ids) <= available.keys():
                raise ValueError("only rejected and blocked entries may be retried or discarded")
            params = {"ids": list(ids)}
            if discard:
                provisional = [i for i in ids if available[i]["state"] == "blocked"
                               and available[i]["op"] in ("forget", "forget_memory", "short_term.delete_message")]
                ops = [
                    (_CANCEL_PROVISIONAL, {"ids": provisional}),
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
            pending = await entries(memory, ["pending"])
            if not pending:
                return PushReport()
            source = await record(memory)
            peer = await remote.identify()
            if not source or peer.origin != source["origin"] or peer.agent_id != source["agent"]:
                raise ScopeError("remote does not match the local slice")
            from neo4j_agent_memory.remote import Ack

            # A request boundary must not release a dependency. Account for
            # earlier failures still on disk, including after a client restart.
            failed_before = await entries(memory, ["rejected", "blocked"])
            uncertain = {r["id"] for r in await memory._read(
                "MATCH (j:JournalEntry {state:'pending', deliveryUncertain:true}) RETURN j.id AS id", {})}
            traces = await _step_traces(memory, [e.to_dict() for e in [*pending, *failed_before]], peer.agent_id)
            blocked: dict[tuple[str, str], int] = {}

            def block(entry: JournalEntry) -> None:
                for key in _dependencies(entry.scope, entry.args, traces):
                    blocked[key] = min(entry.seq, blocked.get(key, entry.seq))

            for failure in failed_before:
                block(failure)
            size = memory.config.outbox.batch
            totals = {"applied": 0, "duplicate": 0, "rejected": 0, "blocked": 0}
            failures = []
            for start in range(0, len(pending), size):
                batch = pending[start:start + size]
                deferred = set()
                for entry in batch:
                    if any(blocked.get(k, entry.seq) < entry.seq for k in _dependencies(entry.scope, entry.args, traces)):
                        deferred.add(entry.id)
                        block(entry)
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
                    block(entry)
                for ack in acks:
                    totals[ack.result] += 1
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
