"""Execution services and reporting shared by stages and the flush scheduler."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial
from typing import TYPE_CHECKING, Any, Callable, Iterator, Mapping, Protocol, Sequence

from neo4j_agent_memory._write_batch import CommitCondition, Op, WriteOutcome
from neo4j_agent_memory.embedding import _embedding_name, embed_texts
from neo4j_agent_memory.errors import ConfigError
from neo4j_agent_memory.model_calls import Usage
from neo4j_agent_memory.models import StageReport
from neo4j_agent_memory.scope import Scope
from neo4j_agent_memory.write import telemetry
from neo4j_agent_memory.write.discovery import FlushSelection
from neo4j_agent_memory.write.failures import Evidence, GuardedEmbedder, scoped
from neo4j_agent_memory.write.flush_budget import FlushBudget, _Sent
from neo4j_agent_memory.write.llm import (
    CachedOutputError, ModelReply, OutputError, UserForgotten, call_structured, metered_call, model_name, stage_llm,
)
from neo4j_agent_memory.write.leases import LeaseFence

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory
    from neo4j_agent_memory.write.runner import WindowStage
    from neo4j_agent_memory.write.windows import ConversationRef

_ABANDONED: ContextVar[Callable[[], bool] | None] = ContextVar("abandoned", default=None)


class StageWriter(Protocol):
    async def __call__(self, ops: Sequence[Op], *, n: int = 1, condition: CommitCondition | None = None) -> WriteOutcome: ...


class StageRun:
    """One stage's view of one flush: its model calls, embeddings and report."""

    def __init__(self, memory: Memory, stage: WindowStage, semaphore: asyncio.Semaphore,
                 selection: FlushSelection | None = None, budget: FlushBudget | None = None, *,
                 writer: StageWriter | None = None) -> None:
        self.memory = memory
        self.stage = stage
        self.semaphore = semaphore
        self.selection = selection or FlushSelection()
        self.budget = budget
        self._writer: ContextVar[StageWriter | None] = ContextVar("stage_writer", default=writer)
        self.model = model_name(memory, stage.model) if stage.calls_model else None
        # The LLM the stage calls: memory.llm, or with a mapping its entry for <stage>.model (ADR 0075).
        self.llm = stage_llm(memory, stage.model) if stage.calls_model else None
        self.windows = 0
        self.model_calls = 0
        # What shows that the stage's model and its embedder work (ADR 0235, `write.failures`).
        self.evidence = Evidence(stage.name, self.model, memory.config.embedding.model)
        self.written: dict[str, int] = {}
        self.dropped: dict[str, int] = {}
        self.failed: list[str] = []
        self.skipped: list[str] = []
        self.notes: list[str] = []
        self.elapsed_seconds: float | None = None
        # Conversations with a cursor of this stage that FLUSH_CONVERSATIONS did not return, with
        # the cursor's user: checked at the end of the flush (`forget_gone`).
        self.unmatched: dict[str, str | None] = {}

    async def claim_user(self, user: str) -> Mapping[str, Any] | None:
        """A per-user claim with its current record, or None when a peer holds it."""
        if self.budget is None:  # an independent run_analysis has its own scheduler
            return {}
        return await self.budget.leases.analysis(self.stage.name, user)

    def checkpoint(self) -> bool:
        """Whether this run's next work unit may start under the shared flush budget."""
        return self.budget is None or self.budget.checkpoint(self)

    def absorb(self, inner: StageRun) -> None:
        """Fold a sub-run into this one: its calls, its evidence, its written counts and the notes
        this run has not got yet (one user's resolution in `write.resolve_structure`)."""
        self.model_calls += inner.model_calls
        self.evidence.absorb(inner.evidence)
        for name, n in inner.written.items():
            self.count(name, n)
        for reason, n in inner.dropped.items():
            self.drop(reason, n)
        self.notes.extend(note for note in inner.notes if note not in self.notes)

    @contextmanager
    def user_work(self, user_id: str, *, abandoned: Callable[[], bool] | None = None) -> Iterator[None]:
        """Bind cancellation to this task and to any model calls it starts."""
        def cancelled() -> bool:
            if self.memory._forget.interrupted(user_id):
                raise UserForgotten(self.stage.name)
            return abandoned is not None and abandoned()

        with scoped(_ABANDONED, cancelled):
            yield

    async def call(self, messages: Sequence[Mapping[str, str]], output: type[Any]) -> ModelReply:
        """One structured-output chat call, cached and ledgered under the stage's name."""
        if self.model is None:
            raise ConfigError(f"stage {self.stage.name} does not call a model")
        sent = _Sent(self.budget)
        return await self._counted(call_structured(self.memory, self.stage.name, self.model, messages, output,
                                                   self.semaphore, _ABANDONED.get(), llm=self.llm, on_sent=sent,
                                                   on_usage=self._usage if self.budget is not None and self.budget.count_tokens else None),
                                   sent)

    async def metered(self, request: Mapping[str, Any], invoke: Callable[[], Any],
                      validate: Callable[[str | None, Any], tuple[Any, str | None]],
                      salvage: Callable[[str | None, Any], Any] | None = None) -> ModelReply:
        """One chat call of any request shape (`write.llm.MeteredLLM`), cached, ledgered
        and counted as `call` is. `salvage` is `metered_call`'s (ADR 0141)."""
        if self.model is None:
            raise ConfigError(f"stage {self.stage.name} does not call a model")
        sent = _Sent(self.budget)
        return await self._counted(metered_call(self.memory, self.stage.name, self.model, request, invoke, validate,
                                                self.semaphore, _ABANDONED.get(), salvage, on_sent=sent,
                                                on_usage=self._usage if self.budget is not None and self.budget.count_tokens else None), sent)

    def _usage(self, usage: Usage) -> None:
        if self.budget is not None:
            self.budget.usage(usage)

    async def _counted(self, call: Any, sent: _Sent) -> ModelReply:
        """A call is made when it got a reply, from the model or the cache, or when its request was
        sent (`metered_call`'s one point of sending): one still waiting for its turn, abandoned or
        refused before it went out is not one."""
        try:
            reply = await call
        except OutputError as error:  # a reply came back, unreadable
            self.model_calls += 1
            if not isinstance(error, CachedOutputError):
                self.evidence.answered_unreadable()  # the model replied; the reply was unreadable
            raise
        except BaseException:
            self.model_calls += sent.done
            raise
        self.model_calls += 1
        if reply.fresh:
            self.evidence.answered()
        return reply

    async def embed(self, texts: Sequence[str | None]) -> list[list[float] | None]:
        """Embeddings for the non-empty texts, None for the rest or without an embedder;
        cached and ledgered under the stage's name. An exception the embedder raises raises
        EmbeddingCallError, a window failure (ADR 0235); a vector of the wrong length
        (EmbeddingLengthError) and an error raised around the call (by `memory.calls`) are
        raised as they are, and stop the flush."""
        memory = self.memory
        if memory.embedder is None:
            return [None] * len(texts)
        wanted = [i for i, text in enumerate(texts) if text]
        config = memory.config.embedding
        # Named for the embedder itself: `embed_texts` would name the guard.
        model = _embedding_name(memory.embedder, config.model, memory.calls)
        guarded = GuardedEmbedder(memory.embedder, self.stage.name, model, config.dimensions,
                                  timeout=config.timeout_seconds)
        vectors = await embed_texts(
            guarded, [texts[i] for i in wanted], config.dimensions, calls=memory.calls, model=model,
            stage=self.stage.name, max_bytes=config.max_input_bytes,
        )
        self.evidence.embedded(guarded.returned)
        out: list[list[float] | None] = [None] * len(texts)
        for i, vector in zip(wanted, vectors):
            out[i] = vector
        return out

    @staticmethod
    def scope(conversation: ConversationRef) -> Scope:
        """The scope items derived from a conversation are written in: its user, or shared."""
        return Scope(conversation.user_id or "", workspace_id=conversation.workspace_id or None)

    def count(self, name: str, n: int = 1) -> None:
        if n:
            self.written[name] = self.written.get(name, 0) + n

    def drop(self, reason: str, n: int = 1) -> None:
        if n:
            self.dropped[reason] = self.dropped.get(reason, 0) + n

    async def admits(self, user: str) -> bool:
        """Check user eligibility before processing any kind of flush work."""
        return not await self.memory._forget.blocked(user)

    def writer_for(self, user: str, *, conversation: str | None = None, sources: tuple[str, ...] = ()) -> StageWriter:
        fence = (self.budget.leases.fence(self.stage.name, user, conversation=conversation, sources=sources)
                 if self.budget is not None else None)
        return partial(self._commit, user, fence)

    async def write_for_user(self, user_id: str, ops: Sequence[tuple[str, Mapping[str, Any]]], *,
                             n: int = 1, conversation: str | None = None,
                             sources: tuple[str, ...] = (),
                             condition: CommitCondition | None = None) -> WriteOutcome:
        """Commit delayed output through the selected work claim."""
        return await self.writer_for(user_id, conversation=conversation, sources=sources)(ops, n=n, condition=condition)

    async def _commit(self, user_id: str, fence: LeaseFence | None, ops: Sequence[tuple[str, Mapping[str, Any]]],
                      *, n: int = 1, condition: CommitCondition | None = None) -> WriteOutcome:
        extra = {"condition": condition} if condition is not None else {}
        outcome = await self.memory._write_for_user(user_id, ops, fence=fence, **extra)
        if outcome is WriteOutcome.SUPERSEDED:
            self.drop("the flush claim was lost", n)
        elif outcome is WriteOutcome.ERASED:
            self.drop("the user is being forgotten", n)
        return outcome

    @contextmanager
    def writing_with(self, writer: StageWriter) -> Iterator[None]:
        """Provide the admitted claim to domain code that can write across graph spaces."""
        with scoped(self._writer, writer):
            yield

    async def write_in_scope(self, scope: Scope, ops: Sequence[tuple[str, Mapping[str, Any]]], *,
                             n: int = 1, condition: CommitCondition | None = None) -> WriteOutcome:
        """Commit scoped operations through their work claim, or the direct caller's scope."""
        writer = self._writer.get()
        if writer is None:
            writer = self.writer_for(scope.user_id)
        return await writer(ops, n=n, condition=condition) if condition is not None else await writer(ops, n=n)

    @contextmanager
    def timed(self) -> Iterator[None]:
        """Charge only this stage's active intervals, even across interleaved passes."""
        started = self.memory._timer()
        try:
            yield
        finally:
            self.elapsed_seconds = (self.elapsed_seconds or 0.0) + (self.memory._timer() - started)

    def fail(self, line: str, error_type: str) -> None:
        """Preserve full report detail, sending only a type or fixed skill failure code to the log."""
        self.failed.append(line)
        if self.budget is not None:
            telemetry.failure(self.stage.name, error_type)

    def fail_user(self, user: str, error: BaseException) -> None:
        kind = type(error).__name__
        self.fail(f"user {user}: {kind}: {error}"[:200], kind)

    def report(self, *, started: float | None = None) -> StageReport:
        """A single uninterrupted step can supply its start instead of accumulating intervals."""
        elapsed = self.elapsed_seconds if started is None else self.memory._timer() - started
        report = StageReport(
            self.stage.name, self.windows, self.model_calls, dict(self.written), dict(self.dropped),
            tuple(self.failed), tuple(self.skipped), tuple(self.notes), elapsed_seconds=elapsed,
        )
        if self.budget is not None and elapsed is not None:
            telemetry.stage_finished(report)
        return report
