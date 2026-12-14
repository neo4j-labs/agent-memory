"""One flush call's claims on stage cursors and per-user analysis records."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import TYPE_CHECKING, Any, Mapping, Sequence
from uuid import uuid4

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory._write_batch import CommitCondition, WriteOutcome
from neo4j_agent_memory.stores.base import GuardRefused
from neo4j_agent_memory.write.cursors import cursor_id, cursor_queries

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory


@dataclass(frozen=True)
class LeaseClaim:
    record: str
    key: tuple[str, str]
    user: str
    prior_erasure: Any
    generation: int


@dataclass(frozen=True)
class LeaseFence:
    leases: FlushLeases
    claims: tuple[LeaseClaim, ...]

    async def write(self, ops, condition: CommitCondition | None = None) -> WriteOutcome:
        return await self.leases.commit(self.claims, ops, condition)


class FlushLeases:
    """A peer's claim is deferred for the rest of this call, independently of ceilings.

    A claim also returns progress. The discovery read may predate a peer's completed
    write and release, even when this call wins the claim on the first try.
    """

    def __init__(self, memory: Memory) -> None:
        self.memory = memory
        self.holder = uuid4().hex
        self.held: dict[tuple[str, str], None] = {}
        self._claimed: set[str] = set()
        self._claims: dict[str, LeaseClaim] = {}
        self._admitted: dict[str, tuple[Any, int]] = {}

    async def conversation(self, stage: str, row: Mapping[str, Any]) -> Mapping[str, Any] | None:
        cid = row["id"]
        identity = {"stage": stage, "conversationId": cid, "userId": row.get("userId"),
                    "conversationCreatedAt": row.get("createdAt")}
        return await self._claim((stage, cid), cursor_id(stage, cid), identity)

    async def analysis(self, step: str, user: str) -> Mapping[str, Any] | None:
        from neo4j_agent_memory.write.analyse import record_id

        return await self._claim((step, user), record_id(step, user), {"step": step, "userId": user or None})

    async def _claim(self, key: tuple[str, str], record: str, identity: dict[str, Any]) -> Mapping[str, Any] | None:
        if key in self.held:
            return None
        now = self.memory._forget.now()
        params = {"recordId": record, "identity": identity, "leaseHolder": self.holder,
                  "now": now, "leaseUntil": now + timedelta(seconds=self.memory.config.flush.lease_seconds)}
        params.update(self.memory._forget._key(identity["userId"] or ""))
        store = self.memory.store
        if not self._claimed:
            await self.memory._prepare_write([(Q.FLUSH_CLAIM, params)])
        # Include a claim cancelled between commit and receipt of its result in cleanup.
        self._claimed.add(record)
        queries = cursor_queries(identity.get("stage"))
        returning = getattr(store, "_write_returning", None)
        if returning is None:  # third-party GraphStore with only the public methods
            await store.write(Q.FLUSH_CLAIM, params)
            rows = await store.read(queries.claim_read, {"recordId": record, "leaseHolder": self.holder,
                                                       "jobId": params["jobId"]})
        else:
            rows = await returning(queries.claim, params)
        if rows and rows[0]["leaseHolder"] == self.holder:
            if rows[0]["erasing"] is not None:
                return None
            user = identity["userId"] or ""
            admitted = self._admitted.setdefault(user, (rows[0]["erasedAt"], rows[0].get("generation", 0)))
            self._claims[record] = LeaseClaim(record, key, user, *admitted)
            return rows[0]
        self._claimed.discard(record)
        self.held[key] = None
        return None

    def fence(self, stage: str, user: str, *, conversation: str | None = None,
              sources: tuple[str, ...] = ()) -> LeaseFence:
        from neo4j_agent_memory.write.analyse import record_id

        record = cursor_id(stage, conversation) if conversation else record_id(stage, user)
        primary = self._claims.get(record)
        if primary is None or primary.user != user:
            raise RuntimeError(f"cannot commit unclaimed flush work for {stage}")
        claims = {owner: self._claims[record_id(stage, owner)] for owner in sources}
        claims[user] = primary
        return LeaseFence(self, tuple(claims[key] for key in sorted(claims)))

    async def commit(self, claims: Sequence[LeaseClaim], ops: Sequence[tuple[str, Mapping[str, Any]]],
                     condition: CommitCondition | None = None) -> WriteOutcome:
        """Fence delayed output by the item's claims and any source claims."""
        jobs = self.memory._forget
        params = [{"recordId": claim.record, "leaseHolder": self.holder,
                   "priorErasure": claim.prior_erasure, "jobGeneration": claim.generation,
                   **jobs._key(claim.user)} for claim in claims]
        guards = [(Q.FLUSH_GUARD_RESULT, values) for values in params]
        if condition is not None:
            guards.append(condition.op)
        try:
            await jobs.guarded_write(guards, ops)
        except GuardRefused as refusal:
            if refusal.index >= 0:
                if refusal.index < len(claims):
                    self.held[claims[refusal.index].key] = None
                return WriteOutcome(refusal.reason)
            # Only the dedicated refusal constraint reaches this path. A
            # subsequent read can refine the reason without hiding a write error.
            for claim in claims:
                key = jobs._key(claim.user)
                job = await self.memory.store.read(Q.FORGET_WRITE_ADMISSION, key)
                current = job[0] if job else {}
                if (jobs.interrupted(claim.user) or current.get("nextStatement") is not None
                        or current.get("generation", 0) != claim.generation):
                    self.held[claim.key] = None
                    return WriteOutcome.ERASED
            if condition is not None:
                for claim, values in zip(claims, params):
                    if not await self.memory.store.read(Q.FLUSH_CLAIM_READ, values):
                        self.held[claim.key] = None
                        return WriteOutcome.SUPERSEDED
                return condition.refused
            self.held.update((claim.key, None) for claim in claims)
            return WriteOutcome.SUPERSEDED
        return WriteOutcome.COMMITTED

    async def release(self) -> None:
        if self._claimed:
            await self.memory.store.write(Q.FLUSH_RELEASE, {"ids": sorted(self._claimed), "leaseHolder": self.holder})
