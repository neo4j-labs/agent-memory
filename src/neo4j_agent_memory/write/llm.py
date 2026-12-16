"""Every chat call a write stage makes goes through `call_structured`.

The call is `await memory.llm.ainvoke(messages, response_format=<pydantic class>)`,
neo4j-graphrag's LLMInterfaceV2 call with structured output. Nothing else is
passed: temperature, output ceilings and provider settings are the LLM's own
`model_params`, set by whoever built it, and so are rate limits and their
retries (neo4j-graphrag's `RateLimitHandler` on the LLM). The core adds no
rate-limit retry of its own; it bounds load with `flush.concurrency` and tries
a failed window again `flush.attempts` times (`write.runner`).

With `memory.calls`, the call goes through the core's `ModelCaller` as kind
"chat", under the stage's name and the model's name, so the call cache serves a
repeat and the usage ledger records it. The cache request carries the LLM's
JSON-serialisable `model_params` at its top level: a change of temperature is a
different request, and a spending gate finds the output ceiling
(`max_completion_tokens`, `max_tokens`, `max_output_tokens`) there to reserve a
call's worst case before sending it.

neo4j-graphrag's `LLMMessage` is a TypedDict, so plain dicts are passed and
`neo4j_graphrag.types` (which imports `neo4j`) is never imported.

`memory.llm` is one LLM or, under ADR 0075, a mapping from model names to LLMs.
With a mapping, each stage calls the entry its `<stage>.model` names
(`stage_llm`), and that name is the one its calls are cached and ledgered under.
With one LLM, every stage calls it, under its configured model or the LLM's own
name (`model_name`).
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Iterable, Mapping, Sequence, TypeVar

from neo4j_agent_memory.errors import ConfigError
from neo4j_agent_memory.model_calls import (
    _NO_CALL, Usage, _cache_get, _cache_set, _possibly_billed, cache_key, estimate_tokens,
)

T = TypeVar("T")

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory

# Keys of the request the core builds itself; an LLM parameter of the same name is left out.
_REQUEST_KEYS = frozenset({"model", "messages", "response_format", "input", "system_instruction"})

# Added to a request's cache key for a reply accepted only by `metered_call`'s `salvage`
# (ADR 0141), so that a call without `salvage` never reads it.
SALVAGE_MARK = ".salvaged"


class ModelCallError(Exception):
    """The LLM's call raised (after the LLM's own rate-limit retries). A window
    failure, which the runner retries and records; anything else a stage raises
    stops the flush. `possibly_billed` is passed on from the LLM's error, so a
    spending gate around the call can tell whether to count it. The LLM's error is
    the cause (`__cause__`), whether or not this one is raised `from` it."""

    what = "call"  # what failed, as the message names it

    def __init__(self, stage: str, model: str, error: BaseException) -> None:
        self.error = error
        self.possibly_billed = _possibly_billed(error)
        super().__init__(f"{stage} {self.what} to {model} failed: {type(error).__name__}: {error}")
        self.__cause__ = error


class EmbeddingCallError(ModelCallError):
    """The embedder raised inside a write stage (`write.failures.GuardedEmbedder`). A window
    failure like a failed model call: the window is tried again, recorded and isolated to its
    conversation, and the rest of the flush goes on. An error raised around the call (by the call
    wrapper, a spending limit say) is not one."""

    what = "embedding call"


class OutputError(Exception):
    """A model reply that cannot be read as the stage's output model. A window failure.

    An LLM may also raise an exception with `unusable_reply = True` to say that the model
    answered but the reply cannot be used: it was cut at the output ceiling, refused or
    filtered. The stage then gets an OutputError with the same text instead of a
    ModelCallError, just as it would if the LLM had returned the cut text and it failed
    to parse (`metered_call`; ADR 0136)."""


class CachedOutputError(OutputError):
    """An OutputError for a cached reply that no longer validates: no model answered it, so it is
    no evidence that the model works (`write.failures`)."""

    def __init__(self, error: str) -> None:
        super().__init__(f"{error} (a cached reply)")


CallFailure = ModelCallError | OutputError  # what a stage records against an item instead of raising


async def with_retries(call: Callable[[], Awaitable[T]], attempts: int, backoff: float,
                       on_failure: Callable[[CallFailure], None] | None = None) -> T:
    """`call()` tried up to `attempts` times (`flush.attempts`): after a ModelCallError or OutputError,
    `on_failure` sees it and the next try waits `backoff * 2 ** (n - 1)` seconds; the last failure
    is raised. Any other exception propagates at once."""
    for attempt in range(1, attempts + 1):
        try:
            return await call()
        except (ModelCallError, OutputError) as failure:
            if on_failure is not None:
                on_failure(failure)
            if attempt == attempts:
                raise
            await asyncio.sleep(backoff * 2 ** (attempt - 1))
    raise ValueError("attempts must be positive")


async def gather_calls(calls: Iterable[Awaitable[T]]) -> list[T | CallFailure]:
    """Run a batch of model calls together and return, in order, each call's result or the
    ModelCallError or OutputError it raised. Any other exception is a fault, not an item's failure:
    once every call has finished, the first such in batch order is raised and nothing is returned."""
    outcomes = await asyncio.gather(*calls, return_exceptions=True)
    for outcome in outcomes:
        if isinstance(outcome, BaseException) and not isinstance(outcome, CallFailure):
            raise outcome
    return outcomes  # type: ignore[return-value]


class WindowAbandoned(Exception):
    """A call not sent because an earlier window of its conversation failed in the
    same round, so its result would be thrown away (`write.runner`). It reached no
    model, so a spending gate counts nothing for it."""

    possibly_billed = False

    def __init__(self, stage: str) -> None:
        super().__init__(f"{stage}: call not sent, an earlier window of its conversation failed")


class UserForgotten(WindowAbandoned):
    """A queued request whose user was erased before dispatch."""

    def __init__(self, stage: str) -> None:
        Exception.__init__(self, f"{stage}: call not sent, the user is being forgotten")


@dataclass(frozen=True, slots=True)
class ModelReply:
    content: str
    usage: Usage | None
    value: Any = None  # the reply validated as the call's output model
    fresh: bool = False  # the model answered this call (not the cache)


def llm_params(llm: Any) -> dict[str, Any]:
    """The LLM's `model_params` that can be part of a cache key: JSON-serialisable
    values, without `response_format` or a key the request sets itself."""
    params = getattr(llm, "model_params", None)
    if not isinstance(params, Mapping):
        return {}
    out: dict[str, Any] = {}
    for key, value in params.items():
        if not isinstance(key, str) or key in _REQUEST_KEYS:
            continue
        try:
            json.dumps(value)
        except (TypeError, ValueError):
            continue
        out[key] = value
    return out


def stage_llm(memory: Memory, configured: str | None) -> Any:
    """The LLM a stage calls: `memory.llm` when it is one LLM; with a mapping (ADR 0075),
    the entry `configured` (the stage's `<stage>.model`) names. `write.runner.check_stages`
    refuses a missing name first; this repeats the check."""
    llm = memory.llm
    if not isinstance(llm, Mapping):
        return llm
    if not configured or configured not in llm:
        raise ConfigError(f"no LLM for the model {configured!r} among the models given to Memory ({_names(llm)})")
    return llm[configured]


def _names(llm: Mapping[str, Any]) -> str:
    return ", ".join(repr(name) for name in sorted(llm))


def model_name(memory: Memory, configured: str | None) -> str:
    """The name a stage's calls are cached and ledgered under: the configured model,
    else the LLM's `model_name`, else its class name (refused when there is a cache).
    With a mapping of LLMs the configured model is required: it is the entry's key."""
    if configured:
        return configured
    if isinstance(memory.llm, Mapping):
        raise ConfigError(f"a stage's model must be named when the LLM given to Memory is a mapping ({_names(memory.llm)})")
    name = getattr(memory.llm, "model_name", None)
    return name if isinstance(name, str) and name else type(memory.llm).__name__


def _usage_dict(usage: Any) -> dict[str, int] | None:
    if usage is None:
        return None
    request, response = getattr(usage, "request_tokens", None), getattr(usage, "response_tokens", None)
    if isinstance(request, int) and isinstance(response, int):
        return {"input_tokens": request, "output_tokens": response}
    return None


def reply_usage(request: Mapping[str, Any], result: Mapping[str, Any]) -> Usage:
    """What a call used, from a fresh or a cached result: the provider's counts,
    or an estimate when it reported none."""
    reported = result.get("usage")
    if isinstance(reported, Mapping):
        return Usage(int(reported["input_tokens"]), int(reported["output_tokens"]), None, False)
    return Usage(estimate_tokens(json.dumps(request, sort_keys=True)), estimate_tokens(result.get("content") or ""), None, True)


async def call_structured(
    memory: Memory,
    stage: str,
    model: str,
    messages: Sequence[Mapping[str, str]],
    output: type[Any],
    semaphore: asyncio.Semaphore,
    abandoned: Callable[[], bool] | None = None,
    *,
    llm: Any = None,
    on_sent: Callable[[Mapping[str, Any]], None] | None = None,
    on_usage: Callable[[Usage], None] | None = None,
) -> ModelReply:
    """One structured-output chat call: `messages` are the instructions, then the
    varying input. `llm` is the stage's LLM (`stage_llm`); without it, `memory.llm`,
    which must then be one LLM. `output` is a pydantic model class. Returns the reply text, its
    usage and the validated `output` instance; a cache hit returns the cached text.

    The reply is validated as `output` before the call cache sees it. A reply that
    is not valid is recorded in the ledger with its usage (it was billed) but never
    cached (the cache stores no `None` result, `ModelCaller.call`), and raises
    OutputError: a retry, and a later flush, ask the model again instead of being
    served the same unreadable reply.

    `abandoned()`, checked once the call holds the semaphore and before anything is
    sent, says that the window's result would be thrown away; the call then raises
    WindowAbandoned, which reaches no model and costs nothing.

    `on_sent(request)` runs at the one point of sending (a cache hit never calls it);
    `on_usage(usage)` runs when a sent call came back, before its reply is read, with
    what the ledger will record for it. They carry a `FlushBudget`'s counts."""
    if llm is None:
        llm = memory.llm
        if isinstance(llm, Mapping):
            raise ConfigError(f"{stage}: the LLM given to Memory is a mapping of models; the call must name its entry")
    sent = [dict(message) for message in messages]
    request = {"model": model, "messages": sent, "response_format": output.model_json_schema(), **llm_params(llm)}
    return await metered_call(
        memory, stage, model, request, lambda: llm.ainvoke(sent, response_format=output),
        lambda content, reply: _validate(output, content, reply, stage), semaphore, abandoned, on_sent=on_sent,
        on_usage=on_usage,
    )


async def metered_call(
    memory: Memory,
    stage: str,
    model: str,
    request: Mapping[str, Any],
    invoke: Callable[[], Any],
    validate: Callable[[str | None, Any], tuple[Any, str | None]],
    semaphore: asyncio.Semaphore,
    abandoned: Callable[[], bool] | None = None,
    salvage: Callable[[str | None, Any], Any] | None = None,
    *,
    on_sent: Callable[[Mapping[str, Any]], None] | None = None,
    on_usage: Callable[[Usage], None] | None = None,
) -> ModelReply:
    """One chat call through `memory.calls` as `call_structured` makes it, for any
    request shape: `invoke()` makes the call, `validate(content, reply)` returns
    (the value, None) or (None, why it is unreadable), and an unreadable reply is
    ledgered, never cached, and raises OutputError. So does an LLM error marked
    `unusable_reply` (see OutputError), once the call metering has recorded it as the
    ModelCallError it is; any other LLM error raises ModelCallError.

    `salvage(content, reply)`, when given, is asked about a reply `validate` refuses and
    returns the value to use instead, or None, and then the reply is refused as without
    it (ADR 0141). A reply accepted only by `salvage` is cached apart from ordinary
    replies, under the request's key with `SALVAGE_MARK` added, and never under the
    request's own key, so a call without `salvage` never meets it: a reply the strict
    reader rejects is never served to a strict call. A call with `salvage` reads the
    request's key first and that key second. The request is the same either way, and
    without `salvage` nothing here differs from before it existed."""
    fresh: list[tuple[dict[str, Any], Any, str | None, bool]] = []  # (result, value, error, salvaged) of a reply the model just gave

    def read(content: str | None, reply: Any) -> tuple[Any, str | None, bool]:
        value, error = validate(content, reply)
        if error is not None and salvage is not None:
            rescued = salvage(content, reply)
            if rescued is not None:
                return rescued, None, True
        return value, error, False

    async def run() -> dict[str, Any] | None:
        # The call `memory.calls` is running: not sent while it waits for the semaphore, so a
        # call cancelled in the queue is no failed request; sent once it goes to the model.
        call = memory.calls.ledger._in_flight() if memory.calls is not None else _NO_CALL
        call.waiting()
        async with semaphore:  # bounds calls that reach the model, not cache hits
            if abandoned is not None and abandoned():
                raise WindowAbandoned(stage)
            # The one point where the call is sent: the ledger's lifecycle and the caller's count
            # (`on_sent`, StageRun's `model_calls`) both follow it.
            call.sent()
            if on_sent is not None:
                on_sent(request)
            timeout = memory.config.flush.call_timeout_seconds
            try:
                if timeout is None:
                    reply = await invoke()
                else:  # each try separately: the next try gets the whole timeout again
                    async with asyncio.timeout(timeout):
                        reply = await invoke()
            except Exception as error:  # noqa: BLE001 - every LLM failure is a window failure
                raise ModelCallError(stage, model, error) from error
        content = getattr(reply, "content", None)
        result = {"content": content if isinstance(content, str) else None,
                  "usage": _usage_dict(getattr(reply, "usage", None))}
        if on_usage is not None:  # the request was sent and answered: what it spent, a timeout aside
            on_usage(reply_usage(request, result))
        value, error, salvaged = read(result["content"], reply)
        fresh.append((result, value, error, salvaged))
        # None: ledgered, not cached under the request's key (a salvaged reply is cached apart, below)
        return None if error is not None or salvaged else result

    def used(result: dict[str, Any] | None) -> Usage:
        return reply_usage(request, result if result is not None else fresh[-1][0])

    cache = memory.calls.cache if memory.calls is not None else None
    key = cache_key("chat", model, request) if salvage is not None and cache is not None else None
    if key is not None and await _cache_get(cache, key) is None:
        hit = await _cache_get(cache, key + SALVAGE_MARK)
        if hit is not None:  # served as ModelCaller serves a hit on the request's key
            memory.calls.ledger.record(stage, model, None, cached=True)
            reply = hit if isinstance(hit, Mapping) else {"content": None}
            value, error, _ = read(reply.get("content"), hit)
            if error is not None:
                raise CachedOutputError(error)
            return ModelReply(reply["content"], used(reply), value, False)
    try:
        if memory.calls is None:
            result = await run()
        else:
            result = await memory.calls.call("chat", model, request, run, stage=stage, usage=used)
    except ModelCallError as failure:
        # Mapped only here, after the call metering has seen the ModelCallError itself, so
        # what it records for the call (and whether it counts it as billed) is the same either way.
        if getattr(failure.error, "unusable_reply", False) is True:
            raise OutputError(str(failure)) from failure
        raise
    if fresh:
        reply, value, error, salvaged = fresh[-1]
        if error is not None:
            raise OutputError(error)
        if salvaged and key is not None:
            await _cache_set(cache, key + SALVAGE_MARK, reply)
    else:  # a cache hit: validated again, so an entry cached under an older rule cannot pass unread
        reply = result if isinstance(result, Mapping) else {"content": None}
        value, error, _ = read(reply.get("content"), result)
        if error is not None:
            raise CachedOutputError(error)
    return ModelReply(reply["content"], used(reply), value, bool(fresh))


class MeteredLLM:
    """neo4j-graphrag's LLM shape over the stage's LLM (`run.llm`), for a neo4j-graphrag component that
    makes its own calls (the ontology extraction's `LLMEntityRelationExtractor`, which reads only
    `.content` from the reply). Every call goes through `metered_call` under the
    stage's name, with the flush's semaphore, so it is cached and ledgered like any
    other stage call. `validate(content)` returns None or why the reply is unreadable:
    the component's own parse rules, checked before the cache sees the reply.

    `repair(content, response_format)`, when given, is asked about a reply `validate`
    refuses: it returns the text the component is given instead, or None, and then the
    reply is refused as without it. It is `metered_call`'s `salvage`: the cache keeps the
    model's own reply under a key of its own, which only a call with `repair` reads, and
    repairs it again when it is served (ADR 0141). Without `repair` nothing here differs
    from before it existed."""

    def __init__(self, run: Any, validate: Callable[[str, Any], str | None],
                 repair: Callable[[str, Any], str | None] | None = None) -> None:
        self._run = run  # write.stage_run.StageRun
        self._validate = validate
        self._repair = repair
        llm = run.llm  # the stage's LLM: memory.llm, or its mapping's entry for <stage>.model
        self._llm = llm
        self.model_name = run.model  # with a mapping, the entry's key, which the cache and ledger carry
        self.model_params = getattr(llm, "model_params", None)
        self.supports_structured_output = getattr(llm, "supports_structured_output", False) is True

    async def ainvoke(self, input: Any, message_history: Any = None, system_instruction: Any = None,
                      response_format: Any = None, **kwargs: Any) -> ModelReply:
        if message_history:
            raise ValueError("MeteredLLM takes no message history")
        if kwargs:
            raise ValueError(f"MeteredLLM takes no further arguments, got {sorted(kwargs)}")
        if hasattr(response_format, "model_json_schema"):
            schema = response_format.model_json_schema()
        else:
            schema = response_format
        sent = [dict(m) for m in input] if isinstance(input, list) else input
        request = {"model": self.model_name, "input": sent, "system_instruction": system_instruction,
                   "response_format": schema, **llm_params(self._llm)}
        llm = self._llm

        def invoke() -> Any:
            arguments: dict[str, Any] = {}
            if system_instruction is not None:
                arguments["system_instruction"] = system_instruction
            if response_format is not None:
                arguments["response_format"] = response_format
            return llm.ainvoke(input, **arguments)

        def validate(content: str | None, reply: Any) -> tuple[Any, str | None]:
            if content is None:
                return None, f"{self._run.stage.name}: the reply has no text content ({type(reply).__name__})"
            error = self._validate(content, response_format)
            return (None, error) if error is not None else (content, None)

        repair = self._repair
        if repair is None:
            return await self._run.metered(request, invoke, validate)

        def salvage(content: str | None, reply: Any) -> str | None:
            return repair(content, response_format) if content is not None else None

        reply = await self._run.metered(request, invoke, validate, salvage)
        if isinstance(reply.value, str) and reply.value != reply.content:
            reply = replace(reply, content=reply.value)  # the repaired text, for the component to parse
        return reply


def _validate(output: type[Any], content: str | None, reply: Any, stage: str) -> tuple[Any, str | None]:
    """(the reply as an `output` instance, None), or (None, why it is not one)."""
    if content is None:
        return None, f"{stage}: the reply has no text content ({type(reply).__name__})"
    from pydantic import ValidationError

    try:
        return output.model_validate_json(content), None
    except ValidationError as error:
        return None, f"{stage}: the reply is not a valid {output.__name__}: {str(error)[:300]}"


def parse(output: type[Any], reply: ModelReply, stage: str) -> Any:
    """The reply as an instance of `output`, or OutputError. `call_structured` has
    already validated it; this returns that instance."""
    if isinstance(reply.value, output):
        return reply.value
    value, error = _validate(output, reply.content, reply, stage)
    if error is not None:
        raise OutputError(error)
    return value
