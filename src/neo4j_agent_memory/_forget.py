"""Whole-user erase jobs and admission to a user's reads, writes and flush work."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping, Sequence
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any, TypeVar

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory._write_batch import WriteOutcome
from neo4j_agent_memory.errors import ScopeError
from neo4j_agent_memory.schema import manager as schema
from neo4j_agent_memory.scope import Scope
from neo4j_agent_memory.stores.base import GraphStore

if TYPE_CHECKING:
    from neo4j_agent_memory.write.leases import FlushLeases, LeaseFence

_FORGET_PREFIX = "forget:"
_JOB_PAGE = 100
_T = TypeVar("_T")


@dataclass(eq=False)
class _WriteIntent:
    forgotten: bool = False


class ForgetJobs:
    def __init__(self, store: Callable[[], GraphStore], batch_nodes: int | None, now: Callable[[], datetime]) -> None:
        self.now = now
        self._local_holders: set[str] = set()
        self._store = store
        self.batch_nodes = batch_nodes
        self._active_jobs: set[str] = set()
        self._during_flush: set[str] = set()
        self._flushes = 0
        self._writers: dict[str, set[asyncio.Future[None]]] = {}
        self._intents: dict[str, set[_WriteIntent]] = {}

    @property
    def store(self) -> GraphStore:
        return self._store()

    @staticmethod
    def _key(user: str) -> dict[str, str]:
        return {"jobId": _FORGET_PREFIX + user}

    async def hidden(self, user: str, supplied: datetime | None = None) -> bool:
        if user in self._active_jobs:
            return True
        if self.batch_nodes is None and supplied is None:
            return False
        rows = await self.store.read(Q.FORGET_JOB if supplied is None else Q.FORGET_ADMISSION, self._key(user))
        if not rows:
            return False
        if supplied is not None and (cutoff := rows[0].get("erasedAt")) is not None and supplied < cutoff:
            raise ScopeError("this user was erased; data dated before the erasure is not accepted")
        return rows[0].get("nextStatement") is not None

    async def read(self, user: str, read: Callable[[], Awaitable[_T]], hidden: _T) -> _T:
        """Apply the same visibility rule to a single query or a composite read."""
        if await self.hidden(user):
            return hidden
        return await read()

    def interrupted(self, user: str) -> bool:
        return user in self._active_jobs or user in self._during_flush

    async def blocked(self, user: str) -> bool:
        """Whether already-discovered work must be skipped, even after a job completes."""
        return self.interrupted(user) or await self.hidden(user)

    async def excluded_users(self) -> set[str]:
        if self.batch_nodes is None:
            return set()
        rows = await self.store.read(Q.FORGET_JOBS, {})
        return self._active_jobs | self._during_flush | {row["id"][len(_FORGET_PREFIX):] for row in rows}

    @asynccontextmanager
    async def flush(self, leases: FlushLeases | None = None) -> AsyncIterator[None]:
        self._flushes += 1
        if leases is not None:
            self._local_holders.add(leases.holder)
        try:
            yield
        finally:
            if leases is not None:
                self._local_holders.remove(leases.holder)
            self._flushes -= 1
            if not self._flushes:
                self._during_flush.clear()

    @contextmanager
    def intent(self, user: str) -> Iterator[_WriteIntent]:
        """Keep an erase visible to a direct write while it prepares work outside the store."""
        intent = _WriteIntent(forgotten=user in self._active_jobs)
        active = self._intents.setdefault(user, set())
        active.add(intent)
        try:
            yield intent
        finally:
            active.remove(intent)
            if not active:
                del self._intents[user]

    async def write(self, user: str, ops: Sequence[tuple[str, Mapping[str, Any]]], *, delayed: bool,
                    intent: _WriteIntent | None = None, fence: LeaseFence | None = None,
                    cleanup: bool = False) -> WriteOutcome:
        if self.batch_nodes is None and fence is None and not cleanup:
            await self.store.write_batch(ops)
            return WriteOutcome.COMMITTED
        finished = asyncio.get_running_loop().create_future()
        writers = self._writers.setdefault(user, set())
        writers.add(finished)
        try:
            hidden = await (self.blocked(user) if delayed else self.hidden(user))
            if hidden or user in self._active_jobs or (intent is not None and intent.forgotten):
                return WriteOutcome.ERASED
            if fence is not None:
                return await fence.write(ops)
            await self.store.write_batch(ops)
            return WriteOutcome.COMMITTED
        finally:
            writers.remove(finished)
            finished.set_result(None)
            if not writers:
                del self._writers[user]

    async def erase(self, scope: Scope, hide_retrievals: Callable[[], None], context: dict, prepare: Callable) -> None:
        """Hide the user before erasing its data in resumable transactions."""
        user = scope.user_id
        self._active_jobs.add(user)
        try:
            def hide():
                if self._flushes:
                    self._during_flush.add(user)
                for intent in self._intents.get(user, ()):
                    intent.forgotten = True
                hide_retrievals()

            job = await self.start_erasure(user, on_start=hide)
            await prepare()
            await self._finish(scope, job, context)
        finally:
            self._active_jobs.remove(user)

    async def start_erasure(self, user: str, *, on_start: Callable[[], None] | None = None) -> dict[str, str]:
        """Write the admission marker and drain peers before deleting any progress."""
        await schema.require_schema_record(self.store)
        job = self._key(user)
        await self.store.write_batch([(Q.FORGET_JOB_START, job)])
        if on_start is not None:
            on_start()
        await self.wait_for_leases(user)
        return job

    async def wait_for_leases(self, user: str) -> None:
        """Local work is already cancelled by the in-process write barrier."""
        while True:
            rows = await self.store.read(Q.FLUSH_USER_LEASES, {"userId": user or None})
            if not any(row["leaseHolder"] not in self._local_holders and row["leaseUntil"] > self.now()
                       for row in rows):
                return
            await asyncio.sleep(0.05)

    async def _finish(self, scope: Scope, job: dict[str, str], context: dict) -> None:
        steps = Q.user_forget_steps()
        params = {**scope.params(), "conversationFound": True, "batchNodes": self.batch_nodes}
        rows = await self.store.read(Q.FORGET_JOB, job)
        start = int(rows[0]["nextStatement"]) if rows else 0
        await self._pass(steps, start, params, job, context)
        while True:
            # Wait for every admitted write for this user, with model calls outside the barrier.
            writers = self._writers.get(scope.user_id)
            if writers:
                await asyncio.wait(tuple(writers))
            if not await self._pass(steps, 0, params, job, context):
                break
        from neo4j_agent_memory.forgetting import completed
        await self.store.write_batch([completed(scope.user_id, context)])

    async def _pass(self, steps: Sequence[Q.ForgetStep], start: int, params: Mapping[str, Any],
                    job: dict[str, str], context: dict) -> bool:
        changed = False
        for index in range(start, len(steps)):
            step = steps[index]
            while True:
                batch = (await self.store.read(step.remaining, params))[0]
                found = bool(batch["n"])
                changed = changed or found
                ops = [(step.bounded, params)]
                if batch.get("refs"):
                    from neo4j_agent_memory.forgetting import record_op
                    ops.append(record_op(batch["refs"], **context))
                await self.store.write_batch(ops)
                if not found:
                    break
            await self.store.write_batch([(Q.FORGET_JOB_ADVANCE, {**job, "nextStatement": index + 1})])
        return changed

    async def reclaim(self, erase: Callable[[Scope], Awaitable[None]]) -> int:
        if self.batch_nodes is None:
            return 0
        finished = 0
        after = None
        while True:
            rows = await self.store.read(Q.FORGET_JOBS_PAGE, {"after": after, "limit": _JOB_PAGE})
            for row in rows:
                after = row["id"]
                await erase(Scope(after[len(_FORGET_PREFIX):]))
            finished += len(rows)
            if len(rows) < _JOB_PAGE:
                return finished
