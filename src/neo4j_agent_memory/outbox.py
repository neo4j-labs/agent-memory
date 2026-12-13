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


_ACK = (
    "UNWIND $rows AS row MATCH (j:JournalEntry {id:row.id, state:'pending'}) "
    "SET j.state=row.result, j.ackResult=row.result, j.ackedAt=$now, j.error=row.reason"
)
_HIDE = (
    "MATCH (n) WHERE n.syncState='local' AND n.journalId IN $ids AND n.priorSpace IS NULL "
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


_RUN_TEXT = ("task", "kind", "subject", "outcome")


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


async def _acknowledge(memory: Memory, batch: Sequence[JournalEntry], acks: Sequence[Ack]) -> list[JournalEntry]:
    """Accept a complete, ordered reply for exactly this batch or change nothing."""
    if len(batch) != len(acks) or any(
        ack.entry_id != entry.id or ack.result not in ("applied", "duplicate", "blocked", "rejected")
        or (ack.result in ("rejected", "blocked") and (not isinstance(ack.reason, str) or not ack.reason))
        or (ack.result in ("applied", "duplicate") and ack.reason is not None)
        for entry, ack in zip(batch, acks)
    ):
        raise ScopeError("remote returned invalid acknowledgements")
    now = memory._now()
    rows = [dict(id=a.entry_id, result=a.result, reason=a.reason) for a in acks]
    accepted = [a.entry_id for a in acks if a.result in ("applied", "duplicate")]
    denied = [a.entry_id for a in acks if a.result == "rejected"]
    failures = [replace(e, state=a.result, acked_at=now, ack_result=a.result, error=a.reason)
                for e, a in zip(batch, acks) if a.result in ("rejected", "blocked")]
    ops = [(_ACK, {"rows": rows, "now": now})]
    ops.extend(await _run_updates(memory, batch, set(accepted)))
    if failures:
        from neo4j_agent_memory._local_stages import invalidate

        ops.append((_HIDE, {"ids": [entry.id for entry in failures]}))
        ops.extend(invalidate(failures))
    if denied:
        ops.append((_CANCEL_PROVISIONAL, {"ids": denied}))
    if accepted:
        ops.extend([(_CONFIRM, {"ids": accepted}), (_SHOW, {"ids": accepted})])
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
        return await entries(self._m, ["rejected", "blocked"])

    async def retry(self, ids: Sequence[str]) -> None:
        """Queue selected failures for the next push at their original positions."""
        await self._change(ids, discard=False)

    async def discard(self, ids: Sequence[str]) -> None:
        """Drop selected failures and their quarantined local nodes without a tombstone."""
        await self._change(ids, discard=True)

    async def _change(self, ids: Sequence[str], *, discard: bool) -> None:
        if isinstance(ids, (str, bytes)) or any(not isinstance(i, str) for i in ids):
            raise TypeError("ids must be a sequence of entry ids")
        memory = self._m
        memory._writable()
        async with memory._serial("outbox"):
            available = {e.id for e in await self.rejected()}
            if not set(ids) <= available:
                raise ValueError("only rejected and blocked entries may be retried or discarded")
            params = {"ids": list(ids)}
            if discard:
                ops = [
                    ("MATCH (n) WHERE n.syncState='local' AND n.journalId IN $ids DETACH DELETE n", params),
                    ("MATCH ()-[r]->() WHERE r.journalId IN $ids DELETE r", params),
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
            blocked = {}
            for failed in await self.rejected():
                if conversation := failed.scope.get("conversation_id"):
                    blocked.setdefault(conversation, failed.seq)
            size = memory.config.outbox.batch
            totals = {"applied": 0, "duplicate": 0, "rejected": 0, "blocked": 0}
            failures = []
            for start in range(0, len(pending), size):
                batch = pending[start:start + size]
                deferred = {e.id for e in batch
                            if blocked.get(e.scope.get("conversation_id"), e.seq) < e.seq}
                send = [e for e in batch if e.id not in deferred]
                received = await remote.push(send) if send else []
                if len(received) != len(send):
                    raise ScopeError("remote returned invalid acknowledgements")
                stream = iter(received)
                acks = [Ack(e.id, "blocked", "blocked") if e.id in deferred else next(stream) for e in batch]
                # A flush that read pending work must finish before its outputs
                # can be invalidated. Hold no processing lock over the network.
                async with memory._flush_lock():
                    failed = await _acknowledge(memory, batch, acks)
                failures.extend(failed)
                for entry in failed:
                    if conversation := entry.scope.get("conversation_id"):
                        blocked[conversation] = min(entry.seq, blocked.get(conversation, entry.seq))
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

