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
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, AsyncIterator, Awaitable, Callable, Mapping, Protocol, Sequence

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory._write_batch import Op, WriteOutcome
from neo4j_agent_memory.config import WRITE_STAGES, any_analysis_enabled
from neo4j_agent_memory.errors import ConfigError, ProcessingError, ScopeError
from neo4j_agent_memory.models import FlushResult, StageReport
from neo4j_agent_memory.scope import Scope
from neo4j_agent_memory.write.cursors import (
    CursorWrite,
    _Cursor,
    _cursor_op,
    failed_cursor,
    _same_time,
    _start,
    _unit_start,
    cursor_id,
)
from neo4j_agent_memory.write.discovery import FlushSelection, _PassState, discover_scope
from neo4j_agent_memory.write.failures import (
    ERROR_CHARS,
    Fresh,
    write_evidence,
    give_up,
    has_stored_evidence,
)
from neo4j_agent_memory.write.flush_budget import FlushBudget
from neo4j_agent_memory.write.llm import ModelCallError, OutputError, UserForgotten, WindowAbandoned
from neo4j_agent_memory.write.stage_run import StageRun
from neo4j_agent_memory.write.windows import ConversationRef, Window, WindowBuilder, WindowMessage, WindowSpec

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory

PAGE = 1000  # pending messages read per query
RETRY_BACKOFF_SECONDS = 0.5  # the wait before try n + 1 is this times 2 ** (n - 1)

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
    return [STAGES[name](memory) for name in WRITE_STAGES
            if getattr(memory.config, name).enabled or (name == "outcome" and memory.config.outcome.runs)]


def _after_pass_steps(memory: Memory) -> list[Any]:
    """The steps the configuration enables after the window stages; nothing is imported for them when none is."""
    if not any_analysis_enabled(memory.config):
        return []
    from neo4j_agent_memory.write.analyse import after_pass_steps

    return after_pass_steps(memory)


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
    budget = FlushBudget(memory)
    async with memory._forget.flush(budget.leases):
        try:
            return await _flush(memory, budget, stages, scope)
        finally:
            await budget.leases.release()


async def _flush(memory: Memory, budget: FlushBudget, stages: Sequence[WindowStage] | None = None,
                 scope: Scope | None = None) -> FlushResult:
    if scope is not None and not isinstance(scope, Scope):
        raise TypeError(f"scope must be a Scope or None, got {type(scope).__name__}")
    # The steps after the passes (entity communities and their summaries) run only when the
    # stages are the configuration's.
    after = _after_pass_steps(memory) if stages is None else []
    curate = stages is None and memory.config.curation.enabled and not memory.config.local.enabled
    stages = configured_stages(memory) if stages is None else list(stages)
    if not stages and not after and not curate:
        return FlushResult((), 0, 0)
    memory._writable()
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
        unindexed_query = selection.query(Q.UNINDEXED_MESSAGES, Q.UNINDEXED_MESSAGES_IN_SCOPE)
        unindexed = int((await memory._read(unindexed_query, selection.params()))[0]["n"])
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
    await write_evidence(memory._write_metadata, [run.evidence for run in runs])
    reports = tuple(run.report() for run in runs)
    if after:
        if scope is not None and scope.conversation_id is not None:
            for step in after:
                run = StageRun(memory, step, semaphore, selection, budget)
                if not run.checkpoint():
                    reports += (run.report(),)
                    break
                run.notes.append(
                    "conversation scope: this per-user after-pass step did no work; "
                    "call flush with a user scope to run it"
                )
                reports += (run.report(),)
        else:
            reports += tuple(await analyse.run_after_pass(memory, after, semaphore, selection=selection, budget=budget))
    held = tuple(budget.leases.held)
    if curate and not held and not budget.deferred:
        from neo4j_agent_memory.write.curation import execute

        reports += (await execute(memory, scope, budget),)
    result = FlushResult(reports, passes, unindexed, deferred=budget.deferred or bool(held), held=held)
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
        if await memory._forget.hidden(scope.user_id):
            continue
        if await memory._write_for_user(scope.user_id, await memory._forget_transaction_ops(scope)):
            runs[0].notes.append(f"conversation {conversation_id}: deleted while a flush wrote it; "
                                 "what was written for it was forgotten again")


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


async def _pending(memory: Memory, conversation_id: str, after: tuple[int, str] | None,
                   through: tuple[int, str] | None = None) -> list[WindowMessage]:
    params = {"conversationId": conversation_id, "afterIndex": after[0] if after else None,
              "afterId": after[1] if after else None, "limit": PAGE}
    query = Q.PENDING_MESSAGES
    if through is not None:
        params.update(throughIndex=through[0], throughId=through[1])
        query = Q.PENDING_MESSAGES_THROUGH
    return [WindowMessage.from_row(row) for row in await memory._read(query, params)]


@dataclass(frozen=True, slots=True)
class _Done:
    output: Any
    fresh: Fresh  # the window's own fresh answers


@dataclass(frozen=True, slots=True)
class _Failed:
    error: BaseException


_EMPTY = object()  # a range with no target: no model call, the cursor moves past it
_ABANDON = object()  # an earlier window of this conversation failed in the round
_FORGOTTEN = object()


async def _attempt(run: StageRun, window: Window, seq: int, failed_at: dict[str, int]) -> Any:
    """Try one window. `seq` is its place in the round; `failed_at` maps a conversation
    to the place of its first window that failed every try in this round. A window
    after such a one would be thrown away in the write phase, so it sends no more calls."""
    if not window.target_ids:
        return _EMPTY
    user = window.conversation.user_id or ""
    key = window.conversation.id

    def abandoned() -> bool:
        return failed_at.get(key, seq) < seq

    attempts = run.memory.config.flush.attempts
    error: BaseException | None = None
    with run.user_work(user, abandoned=abandoned), run.evidence.window() as fresh:
        for attempt in range(1, attempts + 1):
            if run.memory._forget.interrupted(user):
                return _FORGOTTEN
            if abandoned():
                return _ABANDON
            try:
                return _Done(await run.stage.run(run, window), fresh)
            except UserForgotten:
                return _FORGOTTEN
            except WindowAbandoned:
                return _ABANDON
            except (ModelCallError, OutputError) as failure:
                error = failure
                if attempt < attempts:
                    await asyncio.sleep(RETRY_BACKOFF_SECONDS * 2 ** (attempt - 1))
    assert error is not None
    failed_at[key] = min(failed_at.get(key, seq), seq)
    return _Failed(error)


async def _record_failure(run: StageRun, window: Window | Unit, state: _Cursor, error: BaseException,
                          failed_call: set[str], blocked: set[str], pass_state: _PassState) -> _Cursor:
    """Record the failure and change the pass state when its cursor commits."""
    stage, memory = run.stage, run.memory
    conversation = window.conversation
    cursor_key = cursor_id(stage.name, conversation.id)
    stored = (lambda source: has_stored_evidence(memory._read, source, cursor_key)) if state.last_error is not None else None
    verdict = await run.evidence.assess(error, stored)
    message = str(error)
    failures, skip = give_up(verdict, state.failures, memory.config.flush.max_failures)
    moved = failed_cursor(state, window, message, failures, skip)
    if skip and state.unit_state is not None:
        moved = replace(moved, unit_state=None)
    cursor = _cursor_op(memory, stage, moved)
    if skip and state.unit_state is not None:
        cursor.op[1]["cursor"]["unitState"] = None
    if not await run.write_for_user(run.scope(conversation).user_id, [cursor.op], conversation=conversation.id):
        return state
    pass_state.cursor_written(stage.name, cursor)
    line = verdict.line(f"conversation {conversation.id}, messages {window.describe()}: {message}")
    run.failed.append(line)
    if skip:
        run.skipped.append(line)
        blocked.add(conversation.id)
    else:
        failed_call.add(conversation.id)
    return moved


def _caught_up(row: Mapping[str, Any], cursor: Mapping[str, Any] | None,
               end: tuple[int, str] | None = None) -> bool:
    """No work to claim. A count change may hide a late arrival behind the cursor."""
    return (cursor is not None and cursor["throughIndex"] is not None and cursor.get("unitState") is None
            and cursor["userId"] == row["userId"]
            and _same_time(cursor["conversationCreatedAt"], row.get("createdAt"))
            and row["messages"] == cursor["throughCount"]
            and row["lastIndex"] <= cursor["throughIndex"]
            and (end is None or (cursor["throughIndex"], cursor["throughId"]) >= end))


async def _window_pass(run: StageRun, failed_call: set[str], state: _PassState) -> bool:
    """One pass of a window stage over the pass's conversations. True when it did any work."""
    stage = run.stage
    assert run.budget is not None
    leases = run.budget.leases
    conversations = await state.conversations()
    cursors = await state.cursors(stage.name)
    _note_unmatched(run, conversations, cursors)
    states: dict[str, _Cursor] = {}
    blocked: set[str] = set()  # given up on a window in this pass: resumes in the next pass

    async def every_window() -> AsyncIterator[Window]:
        for row in conversations:
            if row["id"] in failed_call or _caught_up(row, cursors.get(row["id"])):
                continue
            cursor = await leases.conversation(stage.name, row)
            if cursor is None:
                continue
            state = await _start(run, row, cursor)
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
        if not run.checkpoint():  # the round about to start does not start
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
            if outcome is _FORGOTTEN:
                run.drop("the user is being forgotten", len(window.target_ids))
                continue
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
            scope = StageRun.scope(window.conversation)
            from neo4j_agent_memory.errors import QuotaError

            try:
                if not await run.write_for_user(scope.user_id, [*ops, cursor.op], n=len(window.target_ids), conversation=key):
                    continue
            except QuotaError as error:
                # Keep the cursor and model-failure counter unchanged for a retry tomorrow.
                failed_call.add(key)
                run.failed.append(f"{key}: QuotaError: {error}")
                continue
            worked = True
            pass_state.cursor_written(stage.name, cursor)
            states[key] = moved
            run.count("trivial_targets", window.trivial)  # messages the skip rule showed as context
            if outcome is not _EMPTY:
                run.evidence.written(outcome.fresh, cursor.at)
                run.windows += 1
    return worked


@dataclass(frozen=True, slots=True)
class UnitProgress:
    position: tuple[int, str] | None
    state: str | None = None
    through_count: int | None = None


@dataclass(frozen=True, slots=True)
class Unit:
    """A unit stage's range in one conversation: after its cursor, through `last`, the
    upstream stage's cursor. Shaped like a Window for `_record_failure`."""

    conversation: ConversationRef
    first: WindowMessage
    last: WindowMessage
    through_count: int
    state: str | None = None
    commit: Callable[[Sequence[Op], UnitProgress], Awaitable[WriteOutcome]] | None = None
    after_count: int = 0

    def describe(self) -> str:
        return f"{self.first.position} to {self.last.position}"


def _position(message: WindowMessage) -> tuple[int, str]:
    return (message.index if message.index is not None else -1, message.id)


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
    assert run.budget is not None
    leases = run.budget.leases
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
        if end is None or _caught_up(row, own.get(row["id"]), end):
            continue
        cursor = await leases.conversation(stage.name, row)
        if cursor is None:
            continue
        state = await _unit_start(run, row, cursor, end)
        if state is None:
            continue
        scope = StageRun.scope(conversation)
        if not await run.admits(scope.user_id):
            continue
        after = state.position
        first = [WindowMessage.from_row(r) for r in await memory._read(Q.PENDING_MESSAGES, {
            "conversationId": conversation.id, "afterIndex": after[0] if after else None,
            "afterId": after[1] if after else None, "limit": 1})]
        if (not first or _position(first[0]) > end) and state.unit_state is None:
            continue
        params = {"conversationId": conversation.id, "throughIndex": end[0], "throughId": end[1]}
        through = int((await memory._read(Q.MESSAGES_THROUGH_COUNT, params))[0]["n"])
        writer = run.writer_for(scope.user_id, conversation=conversation.id)
        committed = False

        async def commit(ops: Sequence[Op], progress: UnitProgress) -> WriteOutcome:
            nonlocal state, committed, worked
            position = progress.position
            count = progress.through_count
            if count is None:
                if position != state.position:
                    raise ValueError("Advancing a unit requires its processed message count")
                count = state.through_count
            moved = replace(state, position=position, through_count=count, failures=0, last_error=None,
                            unit_state=progress.state)
            cursor = _cursor_op(memory, stage, moved)
            cursor.op[1]["cursor"]["unitState"] = progress.state
            outcome = await writer([*ops, cursor.op])
            if outcome:
                worked |= position != state.position
                state = moved
                committed = True
                pass_state.cursor_written(stage.name, cursor)
                run.evidence.written(fresh, cursor.at)
            return outcome

        last = WindowMessage(end[1], end[0], "", "", None)
        unit = Unit(conversation, first[0] if first else last, last, through, state.unit_state, commit,
                    after_count=state.through_count)
        if not run.checkpoint():  # this unit, and every later one, waits for the next flush
            return worked
        try:
            with run.user_work(scope.user_id), run.writing_with(writer), run.evidence.window() as fresh:
                done = await stage.resolve_unit(run, unit, state.position, end)
        except UserForgotten:
            run.drop("the user is being forgotten")
            continue
        except (ModelCallError, OutputError) as error:
            worked = True
            await _record_failure(run, unit, state, error, failed_call, set(), pass_state)
            continue
        if committed:
            if done is not False:
                worked = True
                run.windows += 1
            continue
        if done is False:
            continue  # nothing to do in this conversation: no cursor write, no work
        worked = True
        if done is True:
            run.windows += 1
            continue  # work done; the cursor stays where it is
        if done is not None:
            position = (done[0], done[1])
            params = {"conversationId": conversation.id, "throughIndex": position[0], "throughId": position[1]}
            count = int((await memory._read(Q.MESSAGES_THROUGH_COUNT, params))[0]["n"])
            moved = replace(state, position=position, through_count=count, failures=0, last_error=None)
        else:
            moved = replace(state, position=end, through_count=through, failures=0, last_error=None)
        cursor = _cursor_op(memory, stage, moved)
        if not await writer([cursor.op]):
            continue
        run.windows += 1
        pass_state.cursor_written(stage.name, cursor)
        run.evidence.written(fresh, cursor.at)
    return worked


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
    async with memory._scoped_write(scope) as commit:
        params = {**scope.params(), "stage": stage}
        found = int((await memory._read(Q.CURSORS_IN_SCOPE, params))[0]["n"])
        if found:
            await commit([(Q.CURSORS_RESET, params)])
        return found


async def run_stage(memory: Memory, stage: str | WindowStage, scope: Scope, message_ids: Sequence[str]) -> StageReport:
    """Run one stage over the given messages of one conversation, as one window, for
    a caller that keeps its own record of progress (NAMS's worker). The messages are
    the targets whatever their role; the `overlap` messages before the first are lead
    context and unlisted messages between them in-range context, in the conversation's
    own order. Writes what flush() would, with the same ids; reads and writes no cursor
    and never changes `extractionStatus`. A failure raises; the caller retries."""
    scope._check_write(memory.config)
    async with memory._forget.flush():
        chosen = _stage(memory, stage)
        memory._check_agent_stages(chosen.name)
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
        written = True
        try:
            with run.user_work(scope.user_id), run.evidence.window() as fresh:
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
                        written = bool(await run.write_for_user(scope.user_id, ops, n=len(wanted)))
        except UserForgotten:
            run.drop("the user is being forgotten", len(wanted))
            return run.report()
        if fresh.any and written:  # evidence that the model (or the embedder) works, recorded as flush() records it
            run.evidence.written(fresh, memory._now())
            await write_evidence(memory._write_metadata, [run.evidence])
        run.windows = int(written)
        return run.report()
