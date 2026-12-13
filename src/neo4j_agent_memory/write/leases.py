"""One flush call's claims on stage cursors and per-user analysis records."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import timedelta
from typing import TYPE_CHECKING, Any, Mapping, Sequence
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
        self._by_user: dict[str, str] = {}
        self.superseded: set[str] = set()
        self._sources: ContextVar[tuple[str, ...]] = ContextVar("flush_sources", default=())
        self._item: ContextVar[str | None] = ContextVar("flush_item_claim", default=None)
        self._keys: dict[str, tuple[str, str]] = {}
        self._erased_at: dict[str, Any] = {}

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
            if rows[0]["erasing"] is not None:
                return None
            user = identity["userId"] or ""
            self._erased_at.setdefault(user, rows[0]["erasedAt"])
            self._by_user[user] = record
            self._keys[record] = key
            return rows[0]
        self._claimed.discard(record)
        self.held[key] = None
        return None

    @contextmanager
    def item(self, stage: str, user: str, conversation: str | None) -> Iterator[None]:
        """An item stage may claim many conversations before writing its first result."""
        from neo4j_agent_memory.write.analyse import record_id

        record = cursor_id(stage, conversation) if conversation else record_id(stage, user)
        if record not in self._keys:
            raise RuntimeError("cannot commit an unclaimed flush item")
        token = self._item.set(record)
        try:
            yield
        finally:
            self._item.reset(token)

    @contextmanager
    def sources(self, owners: tuple[str, ...]) -> Iterator[None]:
        """A cross-user reflection depends on each source user's claim."""
        token = self._sources.set(owners)
        try:
            yield
        finally:
            self._sources.reset(token)

    async def commit(self, user: str, ops: Sequence[tuple[str, Mapping[str, Any]]]) -> bool:
        """Fence delayed output, including work resuming after a completed erase.

        A round may collect windows from several conversations for the same
        user. Use the actual cursor for a window and the user's current claim
        for after-pass writes that carry no cursor.
        """
        record = self._item.get() or self._by_user.get(user)
        if record is None:  # cleanup of a vanished conversation has no claim
            await self.memory.store.write_batch(ops)
            return True
        for query, values in ops:
            if query == Q.CURSOR_WRITE:
                record = values["cursorId"]
                break
        jobs = self.memory._forget
        # Lock in a stable order when more than one user supports a summary.
        records = {owner: self._by_user[owner] for owner in self._sources.get()}
        records[user] = record
        guards = [(Q.FLUSH_GUARD, {"recordId": records[key], "leaseHolder": self.holder,
                                   "priorErasure": self._erased_at[key], **jobs._key(key)})
                  for key in sorted(records)]
        self.superseded.discard(user)
        try:
            await self.memory.store.write_batch([*guards, *ops])
        except Exception as error:
            # Classify only a rolled back write whose claim really was lost.
            # In particular, never retry or hide an already committed batch.
            if getattr(error, "committed", False):
                raise
            for key, claimed in records.items():
                params = {"recordId": claimed, "leaseHolder": self.holder, **jobs._key(key)}
                rows = await self.memory.store.read(Q.FLUSH_CLAIM_READ, params)
                if rows and rows[0]["erasing"] is None and rows[0]["erasedAt"] == self._erased_at[key]:
                    continue
                job = await self.memory.store.read(Q.FORGET_ADMISSION, jobs._key(key))
                current = job[0] if job else {}
                if (not jobs.interrupted(key) and current.get("nextStatement") is None
                        and current.get("erasedAt") == self._erased_at[key]):
                    self.superseded.add(user)
                self.held[self._keys[claimed]] = None
                return False
            raise
        return True

    async def release(self) -> None:
        if self._claimed:
            await self.memory.store.write(Q.FLUSH_RELEASE, {"ids": sorted(self._claimed), "leaseHolder": self.holder})
