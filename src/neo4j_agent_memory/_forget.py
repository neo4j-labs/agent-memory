"""Whole-user erase jobs and admission to a user's reads, writes and flush work."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping, Sequence
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any, TypeVar

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory._write_batch import CommitCondition, WRITE_GUARD_REASONS, WriteOutcome
from neo4j_agent_memory.errors import ConflictError, ScopeError
from neo4j_agent_memory.schema import manager as schema
from neo4j_agent_memory.schema.erasure_records import ERASURE_PREFIX, erasure_id
from neo4j_agent_memory.scope import Scope
from neo4j_agent_memory.stores.base import GraphStore, GuardRefused, write_guarded

if TYPE_CHECKING:
    from neo4j_agent_memory.write.leases import FlushLeases, LeaseFence

_JOB_PAGE = 100
_T = TypeVar("_T")


@dataclass(frozen=True)
class ErasureVersion:
    cutoff: datetime | None = None
    generation: int = 0

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> ErasureVersion:
        return cls(row.get("erasedAt"), row.get("generation", 0))

    def params(self, user: str) -> dict[str, Any]:
        return {"jobId": erasure_id(user), "priorErasure": self.cutoff, "jobGeneration": self.generation}

    def condition(self, user: str) -> CommitCondition:
        return CommitCondition((Q.FORGET_WRITE_GUARD, self.params(user)), WriteOutcome.ERASED)


@dataclass(eq=False)
class _WriteIntent:
    forgotten: bool = False
    version: ErasureVersion | None = None


@dataclass(frozen=True)
class EraseJob:
    key: dict[str, str]
    generation: int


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

    async def version(self, user: str) -> ErasureVersion | None:
        rows = await self.store.read(Q.FORGET_WRITE_ADMISSION, self._key(user))
        row = rows[0] if rows else {}
        if self.interrupted(user) or row.get("nextStatement") is not None:
            return None
        return ErasureVersion.from_row(row)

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
        if not guarded:
            return not await self.hidden(user, supplied)
        rows = await self.store.read(Q.FORGET_WRITE_ADMISSION, self._key(user))
        row = rows[0] if rows else {}
        intent.version = ErasureVersion.from_row(row)
        if supplied is not None and intent.version.cutoff is not None and supplied < intent.version.cutoff:
            raise ScopeError("this user was erased; data dated before the erasure is not accepted")
        return not intent.forgotten and row.get("nextStatement") is None

    async def write(self, user: str, ops: Sequence[tuple[str, Mapping[str, Any]]], *, delayed: bool,
                    intent: _WriteIntent | None = None, fence: LeaseFence | None = None,
                    condition: CommitCondition | None = None) -> WriteOutcome:
        finished = asyncio.get_running_loop().create_future()
        writers = self._writers.setdefault(user, set())
        writers.add(finished)
        try:
            if intent is not None and intent.version is not None:
                if intent.forgotten or user in self._active_jobs:
                    return WriteOutcome.ERASED
                guards = [intent.version.condition(user).op]
                if condition is not None:
                    guards.append(condition.op)
                try:
                    await write_guarded(self.store, guards, ops, reasons=WRITE_GUARD_REASONS)
                except GuardRefused as refusal:
                    if condition is not None and refusal.reason == "changed":
                        return condition.refused
                    return WriteOutcome.ERASED
                return WriteOutcome.COMMITTED
            hidden = await (self.blocked(user) if delayed else self.hidden(user))
            if hidden or user in self._active_jobs or (intent is not None and intent.forgotten):
                return WriteOutcome.ERASED
            if fence is not None:
                return await fence.write(ops, condition)
            if condition is None:
                await self.store.write_batch(ops)
            else:
                try:
                    await write_guarded(self.store, [condition.op], ops, reasons=WRITE_GUARD_REASONS)
                except GuardRefused:
                    return condition.refused
            return WriteOutcome.COMMITTED
        finally:
            writers.remove(finished)
            finished.set_result(None)
            if not writers:
                del self._writers[user]

    async def erase(self, scope: Scope, context: dict, hide_retrievals: Callable[[], None],
                    transaction_ops, level_batches, prepare, *, generation: int | None = None) -> bool:
        """Hide the partition, resume its selected generation, and own completion."""
        from neo4j_agent_memory.forgetting import completed

        user = scope.user_id
        self._active_jobs.add(user)
        try:
            def hide():
                if self._flushes:
                    self._during_flush.add(user)
                for intent in self._intents.get(user, ()):
                    intent.forgotten = True
                hide_retrievals()

            job = (await self.start_erasure(user, context) if generation is None else
                   EraseJob(self._key(user), generation))
            rows = await self.store.read(Q.FORGET_JOB_REQUEST, self._job_params(job))
            if not rows:
                return False
            hide()
            await self.wait_for_leases(user)
            if rows[0]["at"] is None:
                # A legacy job predates saved requests. Never credit the retrying caller.
                await self._open_job(job, dict(context, reason="user_request", by=None, by_kind=None))
                rows = await self.store.read(Q.FORGET_JOB_REQUEST, self._job_params(job))
                if not rows:
                    return False
            deletion = {**context, **rows[0]}
            try:
                if self.batch_nodes is None:
                    await self.drain_writers(user)
                    ops = await transaction_ops(scope, deletion)
                    await self.write_erasure(job, await prepare([*ops, completed(user, deletion)]))
                else:
                    for ops in await level_batches(scope, deletion):
                        await self.write_erasure(job, await prepare(ops))
                    await self.delete_batches(scope, job, deletion)
            except GuardRefused:
                return False
            return True
        finally:
            self._active_jobs.remove(user)

    async def start_erasure(self, user: str, context: dict) -> EraseJob:
        """Open one generation, or join the pending generation seen on admission."""
        await schema.require_schema_record(self.store)
        key = self._key(user)
        rows = await self.store.read(Q.FORGET_WRITE_ADMISSION, key)
        current = rows[0] if rows else {}
        generation = current.get("generation", 0)
        if current.get("nextStatement") is not None:
            return EraseJob(key, generation)
        job = EraseJob(key, generation + 1)
        await self._open_job(job, context)
        return job

    async def _open_job(self, job: EraseJob, context: dict) -> None:
        params = {
            **self._job_params(job), "at": context["at"], "reason": context["reason"],
            "by": context["by"], "byKind": context["by_kind"],
        }
        try:
            await write_guarded(self.store, [(Q.FORGET_PUBLICATION_GUARD, job.key)],
                                [(Q.FORGET_JOB_START_REQUEST, params)], reasons=("publishing",))
        except GuardRefused as refusal:
            raise ConflictError("Slice publication in progress. Retry erasure after publication "
                                "or explicit recovery of a stopped publisher.") from refusal

    @staticmethod
    def _job_params(job: EraseJob) -> dict:
        return {**job.key, "jobGeneration": job.generation}

    async def write_erasure(self, job: EraseJob, ops: Sequence[tuple[str, Mapping[str, Any]]],
                            *, page: int | None = None, advance: int | None = None) -> None:
        params = self._job_params(job)
        guards = [(Q.FORGET_JOB_GUARD, params)]
        if page is not None:
            guards.append((Q.FORGET_JOB_PAGE_GUARD, {**params, "erasePage": page}))
        progress = (Q.FORGET_JOB_ADVANCE, {**job.key, "nextStatement": advance})
        await write_guarded(self.store, guards, [*ops, progress], reasons=WRITE_GUARD_REASONS)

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
                selected_page = await self.store.read(Q.FORGET_JOB_PAGE, self._job_params(job))
                if not selected_page:
                    raise GuardRefused(None, "superseded")
                batch = (await self.store.read(step.remaining, params))[0]
                found = bool(batch["n"])
                selected = {**params, "batchRows": batch["batchRows"]} if step.revisions else params
                ops = []
                if found:
                    ops.append((step.bounded, selected))
                    if batch.get("refs"):
                        from neo4j_agent_memory.forgetting import record_op

                        ops.append(record_op(batch["refs"], **context))
                try:
                    await self.write_erasure(job, ops, page=selected_page[0]["page"],
                                             advance=None if found else index + 1)
                except GuardRefused as refusal:
                    if refusal.reason != "changed":
                        raise
                    continue
                changed |= found
                if not found:
                    break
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
