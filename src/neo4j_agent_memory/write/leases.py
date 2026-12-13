"""One flush call's claims on stage cursors and per-user analysis records."""

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING, Any, Mapping
from uuid import uuid4

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.write.cursors import cursor_id

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory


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
        returning = getattr(store, "_write_returning", None)
        if returning is None:  # third-party GraphStore with only the public methods
            await store.write(Q.FLUSH_CLAIM, params)
            rows = await store.read(Q.FLUSH_CLAIM_READ, {"recordId": record, "leaseHolder": self.holder,
                                                         "jobId": params["jobId"]})
        else:
            rows = await returning(Q.FLUSH_CLAIM, params)
        if rows and rows[0]["leaseHolder"] == self.holder:
            return rows[0] if rows[0]["erasing"] is None else None
        self._claimed.discard(record)
        self.held[key] = None
        return None

    async def release(self) -> None:
        if self._claimed:
            await self.memory.store.write(Q.FLUSH_RELEASE, {"ids": sorted(self._claimed), "leaseHolder": self.holder})
