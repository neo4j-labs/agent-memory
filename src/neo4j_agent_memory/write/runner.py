"""The resumable stage runner behind `Memory.flush()`.

Progress is kept in the graph, so a flush can stop anywhere and the next one
resumes, and running it twice changes nothing. Each stage has one cursor per
conversation: a `PipelineMeta` node with id `stage:<stage>:<conversationId>` and
workspaceId '' holding the last message, in `(index, id)` order, that the stage
processed or gave up on. A message is pending for a stage when it comes after
that stage's cursor. `Message.extractionStatus` is NAMS's marker and the core
never changes it.

One flush runs passes. A pass runs each enabled stage, in the order distill,
extract, resolve, over every conversation with pending messages, in conversation
id order. A window stage works in rounds: the next `flush.batch_windows` windows
make their model calls concurrently (at most `flush.concurrency` in flight),
then their writes are applied one window at a time in window order, each
window's items and its cursor in one transaction. Tasks never touch the store,
and the write phase runs one window at a time in a fixed order, so what a flush
writes depends on the messages and the model and embedder outputs only, not on
timing.

Failure. A window is tried `flush.attempts` times. A try fails when the model
call raises (after the LLM's own rate-limit retries, which neo4j-graphrag's
handler does), the reply cannot be read as the stage's output, or the embedder
raises (`EmbeddingCallError`, `StageRun.embed`). A window that
fails every try is recorded on its cursor (`failures`, `lastError`), its
conversation is left alone for the rest of the call, and the next flush tries
it again; after `flush.max_failures` failing calls it is given up on: the cursor
moves past it and a line is added to the cursor's `skipped`. Which failures count
towards that, and the evidence records it rests on, is the failure policy
(`write.failures`, ADR 0235): a failure counts only with evidence that the model
works, and a rate limit, an outage, a timeout or a misconfiguration never counts,
so none of these makes the runner skip a window. Once a window has failed every try, the later windows of its
conversation in the same round send no further calls, since their results would
be thrown away. Either way flush() raises `ProcessingError` at the end, after
doing everything else it can. Any
other exception (a store error, a spending limit) stops the flush at once and
writes nothing more; what was already written stays complete.

The stages are `STAGES`, keyed by their configuration section, each module
imported only when its stage is enabled. `distill` and `extract` work in windows.
`resolve` works in units instead (`_unit_pass`): per conversation, the messages
after its cursor and up to `extract`'s, one decision at a time and in a fixed
order (users, then conversations, by id), because each merge changes the next
decision; its cursor moves once the unit is done, and a unit that fails is
recorded and given up on as a window is. `outcome` (ADR 0144) works on items of its
own, traces and conversations, with no cursor (`is_item_stage`): it keeps what it
judged on each item and records a failing item there, under the same policy.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import time
from dataclasses import dataclass, replace
from datetime import datetime
from typing import TYPE_CHECKING, Any, AsyncIterator, Callable, Mapping, NamedTuple, Protocol, Sequence

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.config import WRITE_STAGES, any_analysis_enabled
from neo4j_agent_memory.embedding import _embedding_name, embed_texts
from neo4j_agent_memory.errors import ConfigError, ProcessingError, ScopeError
from neo4j_agent_memory.model_calls import Usage, estimate_tokens
from neo4j_agent_memory.models import FlushResult, StageReport
from neo4j_agent_memory.schema.v1 import STAGE_CURSOR_ID_PREFIX
from neo4j_agent_memory.scope import Scope
from neo4j_agent_memory.write.discovery import FlushSelection, _PassState, discover_scope
from neo4j_agent_memory.write.failures import (
    ERROR_CHARS,
    Evidence,
    Fresh,
    GuardedEmbedder,
    give_up,
    has_stored_evidence,
    scoped,
    write_evidence,
)
from neo4j_agent_memory.write.llm import (
    CachedOutputError,
    ModelCallError,
    ModelReply,
    OutputError,
    WindowAbandoned,
    call_structured,
    metered_call,
    model_name,
    stage_llm,
)
from neo4j_agent_memory.write.windows import ConversationRef, Window, WindowBuilder, WindowMessage, WindowSpec

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory

PAGE = 1000  # pending messages read per query
RETRY_BACKOFF_SECONDS = 0.5  # the wait before try n + 1 is this times 2 ** (n - 1)
SKIPPED_ERROR_CHARS = 200

# Set by a window's task: True once an earlier window of its conversation in the same
# round has failed, so a call not yet sent is not sent (`StageRun.call`).
_ABANDONED: contextvars.ContextVar[Callable[[], bool] | None] = contextvars.ContextVar("abandoned", default=None)

class WindowStage(Protocol):
    """What the runner needs of a stage that works in windows (distill, extract).

    `run` is the window's task: the model call, validation, and the embeddings whose
    need does not depend on the store. It must not touch the store. `write` runs in
    the write phase, one window at a time in order: it may read the store, and
    returns the statements to write before the window's cursor, in one transaction.
    """

    name: str
    model: str | None  # `<stage>.model`; None uses the LLM given to Memory
    prompt: str  # the prompt's name; its text is fixed for that name, so a new text takes a new name
    windows: WindowSpec
    calls_model: bool
    structured_output: bool
    embeds: bool

    async def run(self, run: StageRun, window: Window) -> Any: ...

    async def write(self, run: StageRun, window: Window, output: Any) -> Sequence[tuple[str, Mapping[str, Any]]]: ...


class UnitStage(Protocol):
    """What the runner needs of a stage that works in units (resolve): `units` is True,
    `upstream` names the stage whose cursor ends its range, `begin` makes the notes of
    one flush (reads only), and `resolve_unit` does one unit's work, writing each
    decision as it goes; the runner moves the cursor when it returns."""

    name: str
    model: str | None
    prompt: str
    calls_model: bool
    structured_output: bool
    embeds: bool
    units: bool
    upstream: str

    async def begin(self, run: StageRun) -> None: ...

    async def resolve_unit(self, run: StageRun, unit: Unit, after: tuple[int, str] | None,
                           through: tuple[int, str]) -> None: ...


def _distill(memory: Memory) -> WindowStage:
    from neo4j_agent_memory.write.distill import DistillStage  # imported only when the stage is enabled

    return DistillStage(memory.config.distill, properties=memory.config.extract.properties)


def _extract(memory: Memory) -> WindowStage:
    from neo4j_agent_memory.write.extract import ExtractStage  # imported only when the stage is enabled

    return ExtractStage(memory)


def _resolve(memory: Memory) -> UnitStage:
    from neo4j_agent_memory.write.resolve import ResolveStage  # imported only when the stage is enabled

    return ResolveStage(memory)


def _reconcile(memory: Memory) -> UnitStage:
    from neo4j_agent_memory.write.reconcile import ReconcileStage  # imported only when the stage is enabled

    return ReconcileStage(memory)


def _summarize(memory: Memory) -> UnitStage:
    from neo4j_agent_memory.write.summarize import SummarizeStage  # imported only when the stage is enabled

    return SummarizeStage(memory)


def _outcome(memory: Memory) -> Any:
    from neo4j_agent_memory.write.outcome import OutcomeStage  # imported only when the stage is enabled

    return OutcomeStage(memory)


# Configuration section to stage factory, in run order.
STAGES: dict[str, Callable[[Memory], Any]] = {"distill": _distill, "extract": _extract, "resolve": _resolve,
                                              "reconcile": _reconcile, "summarize": _summarize, "outcome": _outcome}
assert tuple(STAGES) == WRITE_STAGES


def is_unit_stage(stage: Any) -> bool:
    return getattr(stage, "units", False) is True


def is_item_stage(stage: Any) -> bool:
    """A stage that works on items of its own (the outcome stage's traces and conversations, ADR
    0144) rather than on windows or units of messages: it keeps its progress on the items, has no
    cursor, and runs one `item_pass(run, failed_call)` per pass, which returns whether it did work."""
    return getattr(stage, "items", False) is True


def configured_stages(memory: Memory) -> list[WindowStage]:
    """The stages the configuration enables, in run order."""
    return [STAGES[name](memory) for name in WRITE_STAGES if getattr(memory.config, name).enabled]


def _after_pass_steps(memory: Memory) -> list[Any]:
    """The steps the configuration enables after the window stages; nothing is imported for them when none is."""
    if not any_analysis_enabled(memory.config):
        return []
    from neo4j_agent_memory.write.analyse import after_pass_steps

    return after_pass_steps(memory)


def cursor_id(stage: str, conversation_id: str) -> str:
    return f"{STAGE_CURSOR_ID_PREFIX}{stage}:{conversation_id}"


# --- What a stage may use while it runs ------------------------------------------------


class _Sent:
    """Whether one call's request went out: `metered_call` calls it at the point it sends.
    With a `FlushBudget`, the send is what the call and (without a `ModelCaller`) its
    request's estimated tokens are counted at."""

    __slots__ = ("budget", "done")

    def __init__(self, budget: FlushBudget | None = None) -> None:
        self.budget = budget
        self.done = False

    def __call__(self, request: Mapping[str, Any] | None = None) -> None:
        self.done = True
        if self.budget is not None and request is not None:
            self.budget.sent(request)


class FlushBudget:
    """One flush()'s ceilings (`flush.max_model_calls`, `flush.max_input_tokens`,
    `flush.deadline_seconds`): what its chat calls have spent so far, and whether a ceiling
    has been reached. Only fresh chat calls count (a cache hit is not sent, an embedding
    call is not a chat call); with a `ModelCaller` the tokens are what its ledger records
    for them, without one the estimate of each request's text. A ceiling reached makes the
    current flush stop between its work units: no further round, unit, batch or after-pass
    step starts, the work in flight finishes and is written, and the rest waits for the
    next flush(), whose cursors resume where this one stopped."""

    def __init__(self, memory: Memory) -> None:
        self.memory = memory
        self.calls = 0
        self.tokens = 0
        self.count_tokens = memory.config.flush.max_input_tokens is not None
        self.started = time.monotonic()
        self.deferred = False

    def sent(self, request: Mapping[str, Any]) -> None:
        self.calls += 1
        if self.count_tokens and self.memory.calls is None:
            self.tokens += estimate_tokens(json.dumps(request, sort_keys=True))

    def usage(self, usage: Usage) -> None:
        """What a sent call answered with, as the ledger records it (a cache hit never runs)."""
        if self.count_tokens and self.memory.calls is not None:
            self.tokens += usage.input_tokens

    def reached(self) -> str | None:
        """The dotted key of the first ceiling reached, or None."""
        settings = self.memory.config.flush
        if settings.max_model_calls is not None and self.calls >= settings.max_model_calls:
            return "flush.max_model_calls"
        if settings.max_input_tokens is not None and self.tokens >= settings.max_input_tokens:
            return "flush.max_input_tokens"
        if settings.deadline_seconds is not None and time.monotonic() - self.started >= settings.deadline_seconds:
            return "flush.deadline_seconds"
        return None

    def defer(self, run: StageRun, ceiling: str) -> None:
        """Stop the flush after the work in flight: the report of the stage that stopped
        names the ceiling, and `FlushResult.deferred` says so."""
        if self.deferred:
            return
        self.deferred = True
        limit = getattr(self.memory.config.flush, ceiling.removeprefix("flush."))
        run.notes.append(f"{ceiling}={limit} reached; the remaining work is deferred to the next flush")


class StageRun:
    """One stage's view of one flush: its model calls, embeddings and report."""

    def __init__(self, memory: Memory, stage: WindowStage, semaphore: asyncio.Semaphore,
                 selection: FlushSelection | None = None, budget: FlushBudget | None = None) -> None:
        self.memory = memory
        self.stage = stage
        self.semaphore = semaphore
        self.selection = selection or FlushSelection()
        self.budget = budget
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
        # Conversations with a cursor of this stage that FLUSH_CONVERSATIONS did not return, with
        # the cursor's user: checked at the end of the flush (`forget_gone`).
        self.unmatched: dict[str, str | None] = {}

    def absorb(self, inner: StageRun) -> None:
        """Fold a sub-run into this one: its calls, its evidence, its written counts and the notes
        this run has not got yet (one user's resolution in `write.resolve_structure`)."""
        self.model_calls += inner.model_calls
        self.evidence.absorb(inner.evidence)
        for name, n in inner.written.items():
            self.count(name, n)
        self.notes.extend(note for note in inner.notes if note not in self.notes)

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

    def report(self) -> StageReport:
        return StageReport(
            self.stage.name, self.windows, self.model_calls, dict(self.written), dict(self.dropped),
            tuple(self.failed), tuple(self.skipped), tuple(self.notes),
        )


# --- Checks made before anything is read -------------------------------------------------


def check_stages(memory: Memory, stages: Sequence[WindowStage]) -> None:
    """Raise ConfigError for a configuration that cannot run, before any store access."""
    names = [stage.name for stage in stages]
    if len(set(names)) != len(names):
        raise ConfigError(f"two stages share a name: {names}")
    llm = memory.llm
    cache = memory.calls is not None and memory.calls.cache is not None
    for stage in stages:
        if stage.calls_model:
            if llm is None:
                raise ConfigError(f"{stage.name} calls a model, and this Memory has none: pass Memory(..., llm=...)")
            if isinstance(llm, Mapping):  # ADR 0075: the stage runs on the entry its <stage>.model names
                names = ", ".join(repr(name) for name in sorted(llm))
                if not stage.model:
                    raise ConfigError(
                        f"{stage.name}.model is not set, and the LLM given to Memory is a mapping of models ({names}): "
                        f"set {stage.name}.model to the one the stage runs on"
                    )
                if stage.model not in llm:
                    raise ConfigError(f"{stage.name}.model is {stage.model!r}, which is not among the models given to Memory ({names})")
                chosen = llm[stage.model]
            else:
                given = getattr(llm, "model_name", None)
                if stage.model is not None and stage.model != given:
                    raise ConfigError(
                        f"{stage.name}.model is {stage.model!r}, but the LLM given to Memory is {given!r}; "
                        "the stage must run on the model its configuration names"
                    )
                chosen = llm
            if stage.structured_output and getattr(chosen, "supports_structured_output", False) is not True:
                raise ConfigError(f"{stage.name} needs structured output, and {type(chosen).__name__} does not support it")
        check = getattr(stage, "check", None)
        if callable(check):
            check(memory)
        if stage.calls_model and cache and not (stage.model or (isinstance(getattr(llm, "model_name", None), str) and llm.model_name)):
            raise ConfigError(f"set {stage.name}.model or the LLM's model_name to cache its calls: the cache key must name the model")
        if stage.embeds and memory.embedder is not None and cache and memory.config.embedding.model is None:
            raise ConfigError("set embedding.model to cache embeddings: the cache key must name the model")


# --- flush() ----------------------------------------------------------------------------


async def flush(memory: Memory, stages: Sequence[WindowStage] | None = None,
                scope: Scope | None = None) -> FlushResult:
    """Run the stages (by default, those the configuration enables) until nothing is
    pending in `scope` (the whole store when it is None). Raises ProcessingError, after
    finishing what it can, when a window failed or the scope holds messages without an
    index. `Memory.flush()` holds the flush lock."""
    if scope is not None and not isinstance(scope, Scope):
        raise TypeError(f"scope must be a Scope or None, got {type(scope).__name__}")
    budget = FlushBudget(memory)  # the deadline runs from the start of the call
    # The steps after the passes (entity communities and their summaries) run only when the
    # stages are the configuration's.
    after = _after_pass_steps(memory) if stages is None else []
    stages = configured_stages(memory) if stages is None else list(stages)
    if not stages and not after:
        return FlushResult((), 0, 0)
    memory._writable()
    memory._forgotten_during_flush.clear()
    check_stages(memory, [*stages, *after])
    if after:
        from neo4j_agent_memory.write import analyse  # imported only when one of its steps is on

        if scope is None or scope.conversation_id is None:
            await analyse.preflight(memory, after)
    settings = memory.config.flush
    semaphore = asyncio.Semaphore(settings.concurrency)
    selection = FlushSelection(scope)
    runs = [StageRun(memory, stage, semaphore, selection, budget) for stage in stages]
    # A conversation scope is validated even when only after-pass steps are enabled. A user
    # scope needs discovery only when a stage will use its conversations.
    discovered = await discover_scope(memory, scope) if scope is not None and (
        stages or scope.conversation_id is not None) else None
    if stages:
        unindexed_query = Q.UNINDEXED_MESSAGES if scope is None else Q.UNINDEXED_MESSAGES_IN_SCOPE
        unindexed = int((await memory._read(unindexed_query, {} if scope is None else scope.params()))[0]["n"])
    else:
        unindexed = 0
    failed: dict[str, set[str]] = {stage.name: set() for stage in stages}  # conversations left alone for this call
    for run in runs:
        begin = getattr(run.stage, "begin", None)
        if callable(begin):
            await begin(run)
    passes = 0
    first_pass = True
    while runs and passes < settings.max_passes and not budget.deferred:
        state = _PassState(memory, selection, discovered if first_pass else None)
        first_pass = False
        worked = False
        for run in runs:
            if budget.deferred:
                break
            if is_item_stage(run.stage):
                worked = await run.stage.item_pass(run, failed[run.stage.name]) or worked
                continue
            one_pass = _unit_pass if is_unit_stage(run.stage) else _window_pass
            worked = await one_pass(run, failed[run.stage.name], state) or worked
        if not worked:
            break
        passes += 1
        if budget.deferred:
            break
    for run in runs:  # a finishing step after every pass (the user-level summaries)
        if budget.deferred:
            break
        finish = getattr(run.stage, "finish", None)
        if callable(finish):
            try:
                await finish(run)
            except (ModelCallError, OutputError) as error:
                run.failed.append(f"{run.stage.name} finish: {error}"[:ERROR_CHARS])
    await forget_gone(memory, runs)
    await write_evidence(memory._write, [run.evidence for run in runs])
    reports = tuple(run.report() for run in runs)
    if after:
        if scope is not None and scope.conversation_id is not None:
            for step in after:
                run = StageRun(memory, step, semaphore, selection, budget)
                if budget is not None and (ceiling := budget.reached()) is not None:
                    budget.defer(run, ceiling)
                    reports += (run.report(),)
                    break
                run.notes.append(
                    "conversation scope: this per-user after-pass step did no work; "
                    "call flush with a user scope to run it"
                )
                reports += (run.report(),)
        else:
            reports += tuple(await analyse.run_after_pass(memory, after, semaphore, selection=selection, budget=budget))
    result = FlushResult(reports, passes, unindexed, deferred=budget.deferred)
    if not result.complete:
        raise ProcessingError(result)
    return result


def _note_unmatched(run: StageRun, conversations: Sequence[Mapping[str, Any]],
                    cursors: Mapping[str, Mapping[str, Any]]) -> None:
    ids = {row["id"] for row in conversations}
    for conversation_id, cursor in cursors.items():
        if conversation_id is not None and conversation_id not in ids:
            run.unmatched.setdefault(conversation_id, cursor["userId"])


async def forget_gone(memory: Memory, runs: Sequence[StageRun]) -> None:
    """Forget again every conversation a stage cursor names that no longer exists. A flush
    in one Memory can write a window after a forget() from another Memory or process deleted
    its conversation (the flush lock covers one Memory only): the window's statements and its
    cursor then outlive the forget. They are written in one transaction, so the cursor marks
    them, and the next pass of the flush finds it here. Reads nothing while every cursor's
    conversation was returned by FLUSH_CONVERSATIONS."""
    gone: dict[str, str | None] = {}
    for run in runs:
        for conversation_id, user in run.unmatched.items():
            gone.setdefault(conversation_id, user)
    for conversation_id in sorted(gone):
        if int((await memory._read(Q.CONVERSATION_EXISTS, {"conversationId": conversation_id}))[0]["n"]):
            continue  # it exists and holds no indexed message
        scope = Scope(gone[conversation_id] or "", conversation_id=conversation_id)
        if await memory._forgetting(scope):
            continue
        await memory._write(await memory._forget_ops(scope))
        runs[0].notes.append(f"conversation {conversation_id}: deleted while a flush wrote it; "
                             "what was written for it was forgotten again")


@dataclass(frozen=True, slots=True)
class _Cursor:
    conversation: ConversationRef
    position: tuple[int, str] | None  # (throughIndex, throughId); None: from the start
    through_count: int = 0
    failures: int = 0
    last_error: str | None = None
    skipped: tuple[str, ...] = ()


class CursorWrite(NamedTuple):
    """A cursor's write statement, and the time it records (`updatedAt`)."""

    op: tuple[str, dict[str, Any]]
    at: Any


def _cursor_op(memory: Memory, stage: WindowStage, cursor: _Cursor) -> CursorWrite:
    conversation, position = cursor.conversation, cursor.position
    at = memory._now()
    return CursorWrite((
        Q.CURSOR_WRITE,
        {
            "cursorId": cursor_id(stage.name, conversation.id),
            "cursor": {
                "stage": stage.name,
                "conversationId": conversation.id,
                "userId": conversation.user_id,
                "conversationCreatedAt": conversation.created_at,
                "throughIndex": position[0] if position else None,
                "throughId": position[1] if position else None,
                "throughCount": cursor.through_count,
                "prompt": stage.prompt,
                "failures": cursor.failures,
                "lastError": cursor.last_error,
                "skipped": list(cursor.skipped) or None,
                "updatedAt": at,
            },
        },
    ), at)


def _same_time(a: datetime | None, b: datetime | None) -> bool:
    if a is None or b is None:
        return a is b
    return a == b


async def _start(run: StageRun, row: Mapping[str, Any], cursor: Mapping[str, Any] | None) -> _Cursor | None:
    """Where the stage starts in a conversation this pass, or None when nothing is pending."""
    memory, stage = run.memory, run.stage
    conversation = ConversationRef.from_row(row)
    if cursor is not None and (cursor["userId"] != conversation.user_id
                               or not _same_time(cursor["conversationCreatedAt"], conversation.created_at)):
        # Left by an earlier conversation with the same id, deleted while every stage was off.
        run.notes.append(f"conversation {conversation.id}: a {stage.name} cursor of an earlier conversation with this id was ignored")
        cursor = None
    if cursor is None:
        return _Cursor(conversation, None)
    state = _Cursor(conversation, None, 0, int(cursor["failures"] or 0), cursor["lastError"], tuple(cursor["skipped"] or ()))
    if cursor["throughIndex"] is None:
        return state
    position = (cursor["throughIndex"], cursor["throughId"])
    recorded = int(cursor["throughCount"] or 0)
    if row["lastIndex"] <= position[0] and row["messages"] == recorded:
        return None  # nothing after the cursor, and nothing arrived behind it
    params = {"conversationId": conversation.id, "throughIndex": position[0], "throughId": position[1]}
    through = int((await memory._read(Q.MESSAGES_THROUGH_COUNT, params))[0]["n"])
    if through > recorded:
        run.notes.append(
            f"conversation {conversation.id}: {through - recorded} message(s) arrived behind the {stage.name} cursor; "
            "processed again from the start"
        )
        return replace(state, failures=0, last_error=None)
    return replace(state, position=position, through_count=through)


async def _windows(run: StageRun, state: _Cursor) -> AsyncIterator[Window]:
    """One conversation's windows over its pending messages, read a page at a time."""
    memory, stage, spec = run.memory, run.stage, run.stage.windows
    conversation = state.conversation
    after = state.position
    page = await _pending(memory, conversation.id, after)
    if not page:
        return
    lead: list[WindowMessage] = []
    previous: WindowMessage | None = None  # the message before the first pending one, for the skip rule
    if after is not None and (spec.overlap or spec.skip_trivial):
        first = page[0]
        rows = await memory._read(Q.MESSAGES_BEFORE, {
            "conversationId": conversation.id, "beforeIndex": first.index, "beforeId": first.id,
            # With skip_trivial on, at least the one message before; otherwise the overlap alone.
            "limit": max(spec.overlap, 1) if spec.skip_trivial else spec.overlap,
        })
        before = [WindowMessage.from_row(row) for row in rows]
        lead = before[-spec.overlap:] if spec.overlap else []
        previous = before[-1] if spec.skip_trivial and before else None
    builder = WindowBuilder(stage.name, conversation, spec, lead, state.through_count, previous=previous)
    while page:
        for message in page:
            for window in builder.add(message):
                yield window
        if len(page) < PAGE:
            break
        page = await _pending(memory, conversation.id, (page[-1].index, page[-1].id))
    for window in builder.finish():
        yield window


async def _pending(memory: Memory, conversation_id: str, after: tuple[int, str] | None) -> list[WindowMessage]:
    params = {"conversationId": conversation_id, "afterIndex": after[0] if after else None,
              "afterId": after[1] if after else None, "limit": PAGE}
    return [WindowMessage.from_row(row) for row in await memory._read(Q.PENDING_MESSAGES, params)]


@dataclass(frozen=True, slots=True)
class _Done:
    output: Any
    fresh: Fresh  # the window's own fresh answers


@dataclass(frozen=True, slots=True)
class _Failed:
    error: BaseException


_EMPTY = object()  # a range with no target: no model call, the cursor moves past it
_ABANDON = object()  # an earlier window of its conversation failed in this round: not called, not written


async def _attempt(run: StageRun, window: Window, seq: int, failed_at: dict[str, int]) -> Any:
    """Try one window. `seq` is its place in the round; `failed_at` maps a conversation
    to the place of its first window that failed every try in this round. A window
    after such a one would be thrown away in the write phase, so it sends no more calls."""
    if not window.target_ids:
        return _EMPTY
    key = window.conversation.id

    def abandoned() -> bool:
        return failed_at.get(key, seq) < seq

    attempts = run.memory.config.flush.attempts
    error: BaseException | None = None
    with scoped(_ABANDONED, abandoned), run.evidence.window() as fresh:
        for attempt in range(1, attempts + 1):
            if abandoned():
                return _ABANDON
            try:
                return _Done(await run.stage.run(run, window), fresh)
            except WindowAbandoned:
                return _ABANDON
            except (ModelCallError, OutputError) as failure:
                error = failure
                if attempt < attempts:
                    await asyncio.sleep(RETRY_BACKOFF_SECONDS * 2 ** (attempt - 1))
    assert error is not None
    failed_at[key] = min(failed_at.get(key, seq), seq)
    return _Failed(error)


async def _window_pass(run: StageRun, failed_call: set[str], state: _PassState) -> bool:
    """One pass of a window stage over the pass's conversations. True when it did any work."""
    memory, stage = run.memory, run.stage
    settings = memory.config.flush
    conversations = await state.conversations()
    cursors = await state.cursors(stage.name)
    _note_unmatched(run, conversations, cursors)
    states: dict[str, _Cursor] = {}
    blocked: set[str] = set()  # given up on a window in this pass: resumes in the next pass

    async def every_window() -> AsyncIterator[Window]:
        for row in conversations:
            if row["id"] in failed_call:
                continue
            state = await _start(run, row, cursors.get(row["id"]))
            if state is None:
                continue
            states[row["id"]] = state
            async for window in _windows(run, state):
                if row["id"] in failed_call or row["id"] in blocked:
                    break
                yield window

    windows = every_window()
    try:
        return await _rounds(run, windows, states, failed_call, blocked, state)
    finally:
        await windows.aclose()


async def _rounds(run: StageRun, windows: AsyncIterator[Window], states: dict[str, _Cursor],
                  failed_call: set[str], blocked: set[str], pass_state: _PassState) -> bool:
    memory, stage = run.memory, run.stage
    settings = memory.config.flush
    worked = False
    exhausted = False
    while not exhausted:
        batch: list[Window] = []
        while len(batch) < settings.batch_windows:
            try:
                batch.append(await anext(windows))
            except StopAsyncIteration:
                exhausted = True
                break
        if not batch:
            break
        budget = run.budget
        if budget is not None and (ceiling := budget.reached()) is not None:
            budget.defer(run, ceiling)  # the round about to start does not start
            return worked
        failed_at: dict[str, int] = {}
        outcomes = await asyncio.gather(*(_attempt(run, window, seq, failed_at) for seq, window in enumerate(batch)),
                                        return_exceptions=True)
        for outcome in outcomes:
            if isinstance(outcome, BaseException):
                raise outcome
        for window, outcome in zip(batch, outcomes):
            key = window.conversation.id
            if key in failed_call or key in blocked:
                continue  # an earlier window of its conversation failed in this round
            if outcome is _ABANDON:
                raise RuntimeError("an abandoned window follows a failed one of its conversation")
            state = states[key]
            if isinstance(outcome, _Failed):
                worked = True
                states[key] = await _record_failure(run, window, state, outcome.error, failed_call, blocked, pass_state)
                continue
            ops = [] if outcome is _EMPTY else list(await stage.write(run, window, outcome.output))
            moved = replace(state, position=(window.last.index, window.last.id), through_count=window.through_count,
                            failures=0, last_error=None)
            cursor = _cursor_op(memory, stage, moved)
            async with memory._writing_window():
                scope = StageRun.scope(window.conversation)
                if scope.user_id in memory._forgotten_during_flush or await memory._forgetting(scope):
                    run.drop("the user is being forgotten", len(window.target_ids))
                    continue
                worked = True
                await memory._write([*ops, cursor.op])
            pass_state.cursor_written(stage.name, cursor)
            states[key] = moved
            run.count("trivial_targets", window.trivial)  # messages the skip rule showed as context
            if outcome is not _EMPTY:
                run.evidence.written(outcome.fresh, cursor.at)
                run.windows += 1
    return worked


@dataclass(frozen=True, slots=True)
class Unit:
    """A unit stage's range in one conversation: after its cursor, through `last`, the
    upstream stage's cursor. Shaped like a Window for `_record_failure`."""

    conversation: ConversationRef
    first: WindowMessage
    last: WindowMessage
    through_count: int

    def describe(self) -> str:
        return f"{self.first.position} to {self.last.position}"


def _position(message: WindowMessage) -> tuple[int, str]:
    return (message.index if message.index is not None else -1, message.id)


async def _unit_start(run: StageRun, row: Mapping[str, Any], cursor: Mapping[str, Any] | None,
                      end: tuple[int, str]) -> _Cursor | None:
    """Where a unit stage starts in a conversation this pass, or None when its cursor is
    already at the upstream stage's. The stale-cursor and late-arrival checks are a
    window stage's (`_start`)."""
    memory, stage = run.memory, run.stage
    conversation = ConversationRef.from_row(row)
    if cursor is not None and (cursor["userId"] != conversation.user_id
                               or not _same_time(cursor["conversationCreatedAt"], conversation.created_at)):
        run.notes.append(f"conversation {conversation.id}: a {stage.name} cursor of an earlier conversation with this id was ignored")
        cursor = None
    if cursor is None:
        return _Cursor(conversation, None)
    state = _Cursor(conversation, None, 0, int(cursor["failures"] or 0), cursor["lastError"], tuple(cursor["skipped"] or ()))
    if cursor["throughIndex"] is None:
        return state
    position = (cursor["throughIndex"], cursor["throughId"])
    recorded = int(cursor["throughCount"] or 0)
    if position >= end and row["lastIndex"] <= position[0] and row["messages"] == recorded:
        return None
    params = {"conversationId": conversation.id, "throughIndex": position[0], "throughId": position[1]}
    through = int((await memory._read(Q.MESSAGES_THROUGH_COUNT, params))[0]["n"])
    if through > recorded:
        run.notes.append(
            f"conversation {conversation.id}: {through - recorded} message(s) arrived behind the {stage.name} cursor; "
            "processed again from the start"
        )
        return replace(state, failures=0, last_error=None)
    if position >= end:
        return None
    return replace(state, position=position, through_count=through)


def _upstreams(stage: Any) -> tuple[str, ...]:
    """The stages whose cursors end a unit stage's range: `upstreams` when the stage
    declares it (several, or none), else its one `upstream`."""
    if hasattr(stage, "upstreams"):
        return tuple(stage.upstreams)
    return (stage.upstream,)


async def _unit_end(memory: Memory, row: Mapping[str, Any], conversation: ConversationRef,
                    upstream: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> tuple[int, str] | None:
    """Where a unit's range ends: the earliest of the upstream stages' cursors (each must be a
    valid cursor of this conversation), or with no upstream the conversation's last message."""
    if not upstream:
        last = await memory._read(Q.LAST_MESSAGE, {"conversationId": conversation.id})
        return (last[0]["index"], last[0]["id"]) if last else None
    ends = []
    for cursors in upstream.values():
        up = cursors.get(row["id"])
        if (up is None or up["throughIndex"] is None or up["userId"] != conversation.user_id
                or not _same_time(up["conversationCreatedAt"], conversation.created_at)):
            return None  # an upstream stage has not processed it yet
        ends.append((up["throughIndex"], up["throughId"]))
    return min(ends)


async def _unit_pass(run: StageRun, failed_call: set[str], pass_state: _PassState) -> bool:
    """One pass of a unit stage: users in id order (shared last), each user's
    conversations in id order, one unit each, up to the upstream stages' cursors.

    `resolve_unit` returns None (the cursor moves to the range's end), a position
    `(index, id)` within the range (the cursor moves there), True (work was done and the
    cursor stays) or False (nothing to do: no cursor write, and not counted as work)."""
    memory, stage = run.memory, run.stage
    conversations = await pass_state.conversations()
    own = await pass_state.cursors(stage.name)
    _note_unmatched(run, conversations, own)
    upstream = {name: await pass_state.cursors(name) for name in _upstreams(stage)}
    worked = False
    for row in sorted(conversations, key=lambda r: (r["userId"] is None, r["userId"] or "", r["id"])):
        if row["id"] in failed_call:
            continue
        conversation = ConversationRef.from_row(row)
        end = await _unit_end(memory, row, conversation, upstream)
        if end is None:
            continue  # not processed upstream yet: nothing to do
        state = await _unit_start(run, row, own.get(row["id"]), end)
        if state is None:
            continue
        scope = StageRun.scope(conversation)
        if scope.user_id in memory._forgotten_during_flush or await memory._forgetting(scope):
            continue
        after = state.position
        first = [WindowMessage.from_row(r) for r in await memory._read(Q.PENDING_MESSAGES, {
            "conversationId": conversation.id, "afterIndex": after[0] if after else None,
            "afterId": after[1] if after else None, "limit": 1})]
        if not first or _position(first[0]) > end:
            continue
        params = {"conversationId": conversation.id, "throughIndex": end[0], "throughId": end[1]}
        through = int((await memory._read(Q.MESSAGES_THROUGH_COUNT, params))[0]["n"])
        unit = Unit(conversation, first[0], WindowMessage(end[1], end[0], "", "", None), through)
        budget = run.budget
        if budget is not None and (ceiling := budget.reached()) is not None:
            budget.defer(run, ceiling)  # this unit, and every later one, waits for the next flush
            return worked
        try:
            with run.evidence.window() as fresh:
                done = await stage.resolve_unit(run, unit, state.position, end)
        except (ModelCallError, OutputError) as error:
            worked = True
            await _record_failure(run, unit, state, error, failed_call, set(), pass_state)
            continue
        if done is False:
            continue  # nothing to do in this conversation: no cursor write, no work
        worked = True
        run.windows += 1
        if done is True:
            continue  # work done; the cursor stays where it is
        if done is not None:
            position = (done[0], done[1])
            params = {"conversationId": conversation.id, "throughIndex": position[0], "throughId": position[1]}
            count = int((await memory._read(Q.MESSAGES_THROUGH_COUNT, params))[0]["n"])
            moved = replace(state, position=position, through_count=count, failures=0, last_error=None)
        else:
            moved = replace(state, position=end, through_count=through, failures=0, last_error=None)
        cursor = _cursor_op(memory, stage, moved)
        await memory._write([cursor.op])
        pass_state.cursor_written(stage.name, cursor)
        run.evidence.written(fresh, cursor.at)
    return worked


async def _record_failure(run: StageRun, window: Window | Unit, state: _Cursor, error: BaseException,
                          failed_call: set[str], blocked: set[str], pass_state: _PassState) -> _Cursor:
    memory, stage = run.memory, run.stage
    message = str(error)
    # A window comes closer to being given up on only when the failure is its own (`write.failures`):
    # with a previous failure, the store's evidence since then is asked for too.
    cursor_key = cursor_id(stage.name, window.conversation.id)
    stored = (lambda source: has_stored_evidence(memory._read, source, cursor_key)) if state.last_error is not None else None
    verdict = await run.evidence.assess(error, stored)
    line = verdict.line(f"conversation {window.conversation.id}, messages {window.describe()}: {message}")
    run.failed.append(line)
    failures, skip = give_up(verdict, state.failures, memory.config.flush.max_failures)
    if skip:
        skipped = f"{window.describe()}: {message[:SKIPPED_ERROR_CHARS]}"
        moved = replace(state, position=(window.last.index, window.last.id), through_count=window.through_count,
                        failures=0, last_error=message[:ERROR_CHARS], skipped=(*state.skipped, skipped))
        run.skipped.append(line)
        blocked.add(window.conversation.id)
    else:
        moved = replace(state, failures=failures, last_error=message[:ERROR_CHARS])
        failed_call.add(window.conversation.id)
    cursor = _cursor_op(memory, stage, moved)
    scope = StageRun.scope(window.conversation)
    async with memory._writing_window():
        if scope.user_id not in memory._forgotten_during_flush and not await memory._forgetting(scope):
            await memory._write([cursor.op])
    pass_state.cursor_written(stage.name, cursor)
    return moved


# --- Internal entries: not public verbs -------------------------------------------------


def _stage(memory: Memory, stage: str | WindowStage) -> WindowStage:
    if not isinstance(stage, str):
        return stage
    if stage not in STAGES:
        raise ConfigError(f"no stage named {stage!r}; the stages are {list(STAGES)}")
    return STAGES[stage](memory)


async def reset_stage(memory: Memory, stage: str, scope: Scope) -> int:
    """Delete a stage's cursors in the scope (one conversation, or all of the user's),
    so the next flush() processes those conversations from the start. Returns how
    many were deleted. For tests and operators."""
    memory._writable()
    await memory._refuse_forgetting(scope)
    params = {**scope.params(), "stage": stage}
    found = int((await memory._read(Q.CURSORS_IN_SCOPE, params))[0]["n"])
    if found:
        await memory._write([(Q.CURSORS_RESET, params)])
    return found


async def run_stage(memory: Memory, stage: str | WindowStage, scope: Scope, message_ids: Sequence[str]) -> StageReport:
    """Run one stage over the given messages of one conversation, as one window, for
    a caller that keeps its own record of progress (NAMS's worker). The messages are
    the targets whatever their role; the `overlap` messages before the first are lead
    context and unlisted messages between them in-range context, in the conversation's
    own order. Writes what flush() would, with the same ids; reads and writes no cursor
    and never changes `extractionStatus`. A failure raises; the caller retries."""
    chosen = _stage(memory, stage)
    if is_item_stage(chosen):
        raise ConfigError(f"the {chosen.name} stage judges traces and conversations, not given messages: flush() runs it")
    memory._writable()
    await memory._refuse_forgetting(scope)
    check_stages(memory, [chosen])
    if scope.conversation_id is None:
        raise ScopeError("run_stage needs a Scope with a conversation_id")
    wanted = list(dict.fromkeys(message_ids))
    if not wanted:
        raise ValueError("run_stage needs at least one message id")
    rows = await memory._read(Q.STAGE_CONVERSATION, scope.params())
    if not rows:
        raise ScopeError(f"no conversation {scope.conversation_id} in this scope")
    conversation = ConversationRef.from_row(rows[0])
    messages = [WindowMessage.from_row(row) for row in await memory._read(Q.CONVERSATION_MESSAGES, scope.params())]
    where = {message.id: i for i, message in enumerate(messages)}
    missing = [i for i in wanted if i not in where]
    if missing:
        raise ScopeError(f"messages {missing} are not in conversation {scope.conversation_id} in this scope")
    run = StageRun(memory, chosen, asyncio.Semaphore(memory.config.flush.concurrency))
    with run.evidence.window() as fresh:
        if is_unit_stage(chosen):  # resolve: the entities those messages mention, as one unit
            await chosen.resolve_messages(run, StageRun.scope(conversation), wanted)
        else:
            first, last = min(where[i] for i in wanted), max(where[i] for i in wanted)
            spec = chosen.windows
            lead = messages[max(0, first - spec.overlap):first] if spec.overlap else []
            window = Window(chosen.name, conversation, tuple(lead), tuple(messages[first:last + 1]), frozenset(wanted), spec)
            output = await chosen.run(run, window)
            ops = list(await chosen.write(run, window, output))
            if ops:
                await memory._write(ops)
    if fresh.any:  # evidence that the model (or the embedder) works, recorded as flush() records it
        run.evidence.written(fresh, memory._now())
        await write_evidence(memory._write, [run.evidence])
    run.windows = 1
    return run.report()
