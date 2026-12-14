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
from neo4j_agent_memory.schema.erasure_records import ERASURE_PREFIX, erasure_id
from neo4j_agent_memory.scope import Scope
from neo4j_agent_memory.stores.base import GraphStore, GuardRefused

if TYPE_CHECKING:
    from neo4j_agent_memory.write.leases import FlushLeases, LeaseFence

_JOB_PAGE = 100
_T = TypeVar("_T")


@dataclass(eq=False)
class _WriteIntent:
    forgotten: bool = False
    prior_erasure: datetime | None = None
    generation: int = 0
    guarded: bool = False


@dataclass(frozen=True)
class EraseJob:
    key: dict[str, str]
    generation: int
    resuming: bool = False
    request: Mapping[str, Any] | None = None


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
        return {"jobId": erasure_id(user)}

    async def hidden(self, user: str, supplied: datetime | None = None) -> bool:
        if user in self._active_jobs:
            return True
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
        rows = await self.store.read(Q.FORGET_JOBS, {})
        return self._active_jobs | self._during_flush | {row["id"][len(ERASURE_PREFIX):] for row in rows}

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

    async def admit(self, user: str, intent: _WriteIntent, supplied: datetime | None, *, guarded: bool) -> bool:
        if intent.forgotten:
            return False
        if not guarded or getattr(self.store, "_write_guarded", None) is None:
            return not await self.hidden(user, supplied)
        intent.guarded = True
        rows = await self.store.read(Q.FORGET_WRITE_ADMISSION, self._key(user))
        row = rows[0] if rows else {}
        intent.prior_erasure = row.get("erasedAt")
        intent.generation = row.get("generation", 0)
        if supplied is not None and intent.prior_erasure is not None and supplied < intent.prior_erasure:
            raise ScopeError("this user was erased; data dated before the erasure is not accepted")
        return not intent.forgotten and row.get("nextStatement") is None

    async def write(self, user: str, ops: Sequence[tuple[str, Mapping[str, Any]]], *, delayed: bool,
                    intent: _WriteIntent | None = None, fence: LeaseFence | None = None) -> WriteOutcome:
        finished = asyncio.get_running_loop().create_future()
        writers = self._writers.setdefault(user, set())
        writers.add(finished)
        try:
            guarded = getattr(self.store, "_write_guarded", None)
            if intent is not None and intent.guarded and guarded is not None:
                if intent.forgotten or user in self._active_jobs:
                    return WriteOutcome.ERASED
                guard = (Q.FORGET_WRITE_GUARD, {**self._key(user), "priorErasure": intent.prior_erasure,
                                               "jobGeneration": intent.generation})
                try:
                    await guarded([guard], ops)
                except GuardRefused:
                    return WriteOutcome.ERASED
                return WriteOutcome.COMMITTED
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

    async def erase(self, user: str, context: dict, hide_retrievals: Callable[[], None],
                    delete: Callable[[EraseJob], Awaitable[None]], *, generation: int | None = None) -> bool:
        """Hide the user before erasing its data in resumable transactions."""
        self._active_jobs.add(user)
        try:
            def hide():
                if self._flushes:
                    self._during_flush.add(user)
                for intent in self._intents.get(user, ()):
                    intent.forgotten = True
                hide_retrievals()

            if generation is None:
                job = await self.start_erasure(user, context, on_start=hide)
            else:
                job = EraseJob(self._key(user), generation, resuming=True)
                if not await self._owns_job(job):
                    return False
                hide()
                await self.wait_for_leases(user)
            try:
                await delete(job)
            except GuardRefused:
                return False
            return True
        finally:
            self._active_jobs.remove(user)

    async def start_erasure(self, user: str, context: dict,
                            *, on_start: Callable[[], None] | None = None) -> EraseJob:
        """Write the admission marker and drain peers before deleting any progress."""
        await schema.require_schema_record(self.store)
        job = self._key(user)
        if context["reason"] != "user_request" or context["by"] is not None:
            statement = Q.FORGET_JOB_START_REQUEST
            params = {**job, "at": context["at"], "reason": context["reason"],
                      "by": context["by"], "byKind": context["by_kind"]}
        else:
            statement, params = Q.FORGET_JOB_START, job
        returning = getattr(self.store, "_write_returning", None)
        request = None
        if returning is None:
            await self.store.write_batch([(statement, params)])
            generation = 0
        else:
            [row] = await returning(statement + (
                " RETURN j.eraseGeneration AS generation, j.eraseRequestedAt AS at, j.eraseRequestedReason AS reason, "
                "j.eraseRequestedBy AS by, j.eraseRequestedByKind AS by_kind"
            ), params)
            generation = row.pop("generation")
            if row["at"] is not None:
                request = row
        if on_start is not None:
            on_start()
        await self.wait_for_leases(user)
        return EraseJob(job, generation, request=request)

    async def _owns_job(self, job: EraseJob) -> bool:
        rows = await self.store.read(Q.FORGET_WRITE_ADMISSION, job.key)
        return bool(rows and rows[0]["nextStatement"] is not None and rows[0]["generation"] == job.generation)

    async def write_erasure(self, job: EraseJob, ops: Sequence[tuple[str, Mapping[str, Any]]]) -> None:
        guarded = getattr(self.store, "_write_guarded", None)
        if guarded is not None:
            await guarded([(Q.FORGET_JOB_GUARD, {**job.key, "jobGeneration": job.generation})], ops)
        else:
            if job.resuming and not await self._owns_job(job):
                raise GuardRefused(0, "superseded")
            await self.store.write_batch(ops)

    async def recover_request(self, user: str, context: dict) -> dict:
        rows = await self.store.read(Q.FORGET_JOB_REQUEST, self._key(user))
        if not rows:
            return context
        request = rows[0]
        return {**context, "at": request["at"], "reason": request["reason"], "by": request["by"],
                "by_kind": request["byKind"]}

    async def wait_for_leases(self, user: str) -> None:
        """Local work is already cancelled by the in-process write barrier."""
        while True:
            rows = await self.store.read(Q.FLUSH_USER_LEASES, {"userId": user or None})
            if not any(row["leaseHolder"] not in self._local_holders and row["leaseUntil"] > self.now()
                       for row in rows):
                return
            await asyncio.sleep(0.05)

    async def drain_writers(self, user: str) -> None:
        writers = self._writers.get(user)
        if writers:
            await asyncio.wait(tuple(writers))

    async def delete_batches(self, scope: Scope, job: EraseJob, context: dict) -> None:
        steps = Q.user_forget_steps()
        params = {**scope.params(), "conversationFound": True, "batchNodes": self.batch_nodes}
        rows = await self.store.read(Q.FORGET_JOB, job.key)
        start = int(rows[0]["nextStatement"]) if rows else 0
        await self._pass(steps, start, params, job, context)
        while True:
            # Wait for every admitted write for this user, with model calls outside the barrier.
            await self.drain_writers(scope.user_id)
            if not await self._pass(steps, 0, params, job, context):
                break
        from neo4j_agent_memory.forgetting import completed
        await self.write_erasure(job, [completed(scope.user_id, context)])

    async def _pass(self, steps: Sequence[Q.ForgetStep], start: int, params: Mapping[str, Any],
                    job: EraseJob, context: dict) -> bool:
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
                await self.write_erasure(job, ops)
                if not found:
                    break
            await self.write_erasure(job, [(Q.FORGET_JOB_ADVANCE, {**job.key, "nextStatement": index + 1})])
        return changed

    async def reclaim(self, erase: Callable[[Scope, int], Awaitable[bool]]) -> int:
        finished = 0
        after = None
        while True:
            rows = await self.store.read(Q.FORGET_JOBS_PAGE, {"after": after, "limit": _JOB_PAGE})
            for row in rows:
                after = row["id"]
                if await erase(Scope(after[len(ERASURE_PREFIX):]), row["generation"]):
                    finished += 1
            if len(rows) < _JOB_PAGE:
                return finished
