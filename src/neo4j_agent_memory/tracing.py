"""Recording an agent's run as a reasoning trace (ADR 0111).

    from neo4j_agent_memory import Scope
    from neo4j_agent_memory.tracing import traced, tool

    @tool
    async def get_weather(city: str) -> dict: ...

    @traced(memory, scope=lambda question, *, user, conversation: Scope(user, conversation))
    async def answer(question: str, *, user: str, conversation: str) -> str:
        weather = await get_weather("Lisbon")
        return f"It is {weather['summary']} in Lisbon."

One call of `answer` opens a trace (its task: the first string argument), records one
step with one tool call for each call of a `tool`-wrapped function made while it runs,
and completes the trace with the returned text as its outcome, or with the exception
and `success=False` when it raises (the exception is re-raised unchanged). Only calls of
functions wrapped with `tool` are recorded (`tool.all([f, g])` wraps several in one
line); the agent's own reasoning and model calls are not seen. A failure to record is
logged as a warning, once per run, and the function's result or exception goes through
unchanged; `traced(..., strict=True)` raises it instead.

What is stored: each recorded call's arguments and result, as JSON, up to
`PAYLOAD_CHARS` characters each, readable later through the trace, the tool statistics
and (with `context.traces` on) a context. Secrets or personal data passed to a tool are
therefore stored; `tool(..., record_arguments=False, record_result=False)` leaves them
out for that tool.

Tool calls are buffered while the function runs and written when it ends, in the order
the calls started; an unbounded number of calls in one run is held in memory until then.
A tool called on a thread that did not copy the run's context (`contextvars`) is not
recorded. Uses only the four trace calls of `MemoryAPI.reasoning` or
`SyncMemoryAPI.reasoning` (`neo4j_agent_memory.api`), so it works over the core's
`Memory`, a `SyncMemory`, or any implementation of the protocol. `__init__.py` does not
import this module.
"""

from __future__ import annotations

import asyncio
import contextvars
import dataclasses
import functools
import inspect
import itertools
import json
import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping, TypeVar

from neo4j_agent_memory.api import _require_async, _require_sync
from neo4j_agent_memory.context import clip
from neo4j_agent_memory.models import ToolCallStatus
from neo4j_agent_memory.scope import Scope

__all__ = ["ActiveTrace", "PAYLOAD_CHARS", "current_trace", "tool", "traced"]

F = TypeVar("F", bound=Callable[..., Any])

logger = logging.getLogger("neo4j_agent_memory.tracing")

# Size guards chosen without measurement; module constants, not configuration values.
PAYLOAD_CHARS = 8000  # JSON characters of one call's arguments, or of its result
_OUTCOME_CHARS = 500


@dataclass(frozen=True, slots=True)
class ActiveTrace:
    """The trace of the run the caller is inside."""

    trace_id: str
    scope: Scope


@dataclass(frozen=True, slots=True)
class _Returned:
    """A tool call that returned: its result, JSON-safe (None when the result is not recorded)."""

    result: Any


@dataclass(frozen=True, slots=True)
class _Raised:
    """A tool call that raised: how it ended (never success) and the exception, described."""

    status: ToolCallStatus
    error: str


@dataclass(frozen=True, slots=True)
class _Started:
    """A tool call under way: its place in the run, its arguments and when it started."""

    seq: int
    arguments: Any
    at: float


@dataclass(frozen=True, slots=True)
class _Call:
    seq: int
    name: str
    arguments: Any
    duration_ms: int
    outcome: _Returned | _Raised

    def recorded(self) -> dict[str, Any]:
        """`record_tool_call`'s keyword arguments for the call's end."""
        if isinstance(self.outcome, _Returned):
            return {"result": self.outcome.result, "status": ToolCallStatus.SUCCESS, "error": None,
                    "duration_ms": self.duration_ms}
        return {"result": None, "status": self.outcome.status, "error": self.outcome.error,
                "duration_ms": self.duration_ms}


class _Run:
    def __init__(self, trace_id: str, scope: Scope) -> None:
        self.trace_id = trace_id
        self.scope = scope
        self._lock = threading.Lock()  # a sync agent may run tools in threads that copied its context
        self._seq = itertools.count()
        self._calls: list[_Call] = []

    def next_seq(self) -> int:
        with self._lock:
            return next(self._seq)

    def add(self, call: _Call) -> None:
        with self._lock:
            self._calls.append(call)

    def calls(self) -> list[_Call]:
        with self._lock:
            return sorted(self._calls, key=lambda call: call.seq)


_RUN: contextvars.ContextVar[_Run | None] = contextvars.ContextVar("neo4j_agent_memory_traced_run", default=None)


def current_trace() -> ActiveTrace | None:
    """The trace of the `traced` run the caller is inside, or None outside any."""
    run = _RUN.get()
    return ActiveTrace(run.trace_id, run.scope) if run is not None else None


# --- Payloads -------------------------------------------------------------------------


def _convert(value: Any, depth: int = 0) -> Any:
    if depth > 32:
        return repr(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return {str(key): _convert(item, depth + 1) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_convert(item, depth + 1) for item in value]
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        try:
            return _convert(dump(mode="json"), depth + 1)
        except Exception:  # noqa: BLE001 - fall through to repr
            pass
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        try:
            return _convert(dataclasses.asdict(value), depth + 1)
        except Exception:  # noqa: BLE001 - fall through to repr
            pass
    return repr(value)


def _jsonable(value: Any) -> Any:
    """A JSON-safe form of `value`, cut to PAYLOAD_CHARS characters of JSON text."""
    try:
        text = json.dumps(value, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError):
        value = _convert(value)
        text = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return clip(text, PAYLOAD_CHARS) if len(text) > PAYLOAD_CHARS else value


def _bound_arguments(signature: inspect.Signature | None, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> Any:
    if signature is not None:
        try:
            bound = signature.bind(*args, **kwargs)
        except TypeError:
            pass
        else:
            arguments = dict(bound.arguments)
            first = next(iter(signature.parameters), None)
            if first in ("self", "cls"):
                arguments.pop(first, None)
            return _jsonable(arguments)
    return _jsonable({"args": list(args), "kwargs": dict(kwargs)})


def _status(error: BaseException) -> ToolCallStatus:
    if isinstance(error, asyncio.CancelledError):
        return ToolCallStatus.CANCELLED
    if isinstance(error, TimeoutError):  # asyncio.TimeoutError is the built-in on 3.11+
        return ToolCallStatus.TIMEOUT
    return ToolCallStatus.ERROR


def _describe(error: BaseException, limit: int = _OUTCOME_CHARS) -> str:
    return clip(f"{type(error).__name__}: {error}", limit)


def _raised(error: BaseException) -> _Raised:
    return _Raised(_status(error), _describe(error))


# --- tool ------------------------------------------------------------------------------


def tool(
    fn: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    record_arguments: bool = True,
    record_result: bool = True,
) -> Any:
    """Mark a function as one of the agent's tools: `@tool` or `@tool(name="...")`.

    Called inside a `traced` run, each call is recorded on the run's trace (its name,
    arguments, result, status, duration and error); called outside any run, it is the
    plain function. Its result or exception is returned or raised unchanged.
    `record_arguments=False` stores `{}` for the arguments and `record_result=False`
    stores `null` for the result, for a tool whose payloads should not be kept."""

    def decorate(func: Callable[..., Any]) -> Callable[..., Any]:
        if not callable(func):
            raise TypeError(f"tool wraps a function, got {type(func).__name__}")
        tool_name = name or getattr(func, "__name__", None) or type(func).__name__
        if not isinstance(tool_name, str) or not tool_name:
            raise ValueError("a tool needs a non-empty name")
        try:
            signature: inspect.Signature | None = inspect.signature(func)
        except (TypeError, ValueError):
            signature = None

        def begin(run: _Run, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> _Started:
            arguments = _bound_arguments(signature, args, kwargs) if record_arguments else {}
            return _Started(run.next_seq(), arguments, time.perf_counter())

        def returned(result: Any) -> _Returned:
            return _Returned(_jsonable(result) if record_result else None)

        def end(run: _Run, started: _Started, outcome: _Returned | _Raised) -> None:
            duration = round((time.perf_counter() - started.at) * 1000)
            run.add(_Call(started.seq, tool_name, started.arguments, duration, outcome))

        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_tool(*args: Any, **kwargs: Any) -> Any:
                run = _RUN.get()
                if run is None:
                    return await func(*args, **kwargs)
                started = begin(run, args, kwargs)
                try:
                    result = await func(*args, **kwargs)
                except BaseException as error:
                    end(run, started, _raised(error))
                    raise
                end(run, started, returned(result))
                return result

            return async_tool

        @functools.wraps(func)
        def sync_tool(*args: Any, **kwargs: Any) -> Any:
            run = _RUN.get()
            if run is None:
                return func(*args, **kwargs)
            started = begin(run, args, kwargs)
            try:
                result = func(*args, **kwargs)
            except BaseException as error:
                end(run, started, _raised(error))
                raise
            end(run, started, returned(result))
            return result

        return sync_tool

    return decorate(fn) if fn is not None else decorate


def _tool_all(fns: Any, *, record_arguments: bool = True, record_result: bool = True) -> list[Callable[..., Any]]:
    """`tool` for each of a list of functions, with the same options: one line for many
    tools (ADR 0111). Each keeps its own `__name__` as its name."""
    if callable(fns) or isinstance(fns, (str, bytes)):
        raise TypeError("tool.all wraps a list of functions; for one function use tool")
    return [tool(fn, record_arguments=record_arguments, record_result=record_result) for fn in fns]


tool.all = _tool_all  # type: ignore[attr-defined]


# --- traced ----------------------------------------------------------------------------


def traced(
    memory: Any,
    scope: Scope | Callable[..., Scope],
    *,
    task: str | Callable[..., str] | None = None,
    outcome: Callable[[Any], str | None] | None = None,
    success: Callable[[Any], bool | None] | None = None,
    strict: bool = False,
) -> Callable[[F], F]:
    """Record each call of the decorated function as one reasoning trace.

    - `memory`: an async memory (the core's `Memory`) for a coroutine function, a
      synchronous one (`neo4j_agent_memory.sync.SyncMemory`) for a plain function.
    - `scope`: a `Scope` with a `conversation_id`, or a function of the call's arguments
      that returns one.
    - `task`: the trace's task, or a function of the call's arguments; by default the
      first positional argument when it is a non-empty string, else the function's name.
    - `outcome` and `success`: functions of the return value. By default the outcome is
      the return value when it is a string (cut to 500 characters), and success is left
      unrecorded: returning is not taken to mean the task succeeded. When the function
      raises, the outcome is the exception and success is False.
    - `strict=False` (the default): a failure to record
      is logged at WARNING on `neo4j_agent_memory.tracing`, once per run and naming the
      trace (or, when it could not be opened, the task and the function), and the
      function's result or exception goes through unchanged. With `strict=True` it raises,
      before the function runs when the trace cannot be opened, after it when the trace
      cannot be closed (the function's own exception, when it raised, is raised with a
      note instead), so a result is lost rather than a trace.

    The function's arguments and return value are not stored by the decorator itself
    (only the task and outcome text); the calls of `tool`-wrapped functions are, as
    `tool` says.
    """
    if not isinstance(scope, Scope) and not callable(scope):
        raise TypeError(f"scope must be a Scope or a function returning one, got {type(scope).__name__}")
    if task is not None and not isinstance(task, str) and not callable(task):
        raise TypeError(f"task must be a string, a function returning one, or None, got {type(task).__name__}")

    def decorate(fn: F) -> F:
        if inspect.isgeneratorfunction(fn) or inspect.isasyncgenfunction(fn):
            raise TypeError("traced does not record generator functions")
        if not callable(fn):
            raise TypeError(f"traced wraps a function, got {type(fn).__name__}")
        is_async = inspect.iscoroutinefunction(fn)
        if is_async:
            _require_async(memory, "traced, for a coroutine function,")
        else:
            _require_sync(memory, "traced, for a plain function,")

        def opening(args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> tuple[Scope, str]:
            chosen = scope(*args, **kwargs) if not isinstance(scope, Scope) else scope
            if not isinstance(chosen, Scope):
                raise TypeError(f"traced's scope function must return a Scope, got {type(chosen).__name__}")
            if chosen.conversation_id is None:
                raise ValueError("traced records a trace in a conversation: give a Scope with a conversation_id")
            if isinstance(task, str):
                text = task
            elif task is not None:
                text = task(*args, **kwargs)
            elif args and isinstance(args[0], str) and args[0].strip():
                text = args[0]
            else:
                text = getattr(fn, "__qualname__", None) or getattr(fn, "__name__", "agent run")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"traced's task must be a non-empty string, got {text!r}")
            return chosen, text

        def ending(result: Any, error: BaseException | None) -> tuple[str | None, bool | None]:
            if error is not None:
                return _describe(error), False
            told = outcome(result) if outcome is not None else (clip(result, _OUTCOME_CHARS) if isinstance(result, str) else None)
            return told, (success(result) if success is not None else None)

        def failed(stage: str, run: _Run | None, failure: Exception, error: BaseException | None, text: str = "") -> None:
            """A recording failure: logged when lenient (once per run: a run that could not
            be opened is not closed); noted on the function's own exception, or raised, when strict."""
            where = (f" (trace {run.trace_id})" if run is not None
                     else f" (task {clip(text, 80)!r} of {getattr(fn, '__qualname__', fn)})")
            if not strict:
                logger.warning("recording the trace failed while %s%s: %s: %s",
                               stage, where, type(failure).__name__, failure)
                return
            if error is not None:
                error.add_note(f"recording the trace failed: {type(failure).__name__}: {failure}")
                return
            raise failure

        if is_async:

            @functools.wraps(fn)
            async def async_run(*args: Any, **kwargs: Any) -> Any:
                chosen, text = opening(args, kwargs)
                reasoning = memory.reasoning
                try:
                    trace = await reasoning.start_trace(chosen, text)
                except Exception as failure:
                    failed("opening it", None, failure, None, text)
                    token = _RUN.set(None)  # nothing recorded, not even on an outer run
                    try:
                        return await fn(*args, **kwargs)
                    finally:
                        _RUN.reset(token)
                run = _Run(trace.id, chosen)
                token = _RUN.set(run)
                try:
                    result = await fn(*args, **kwargs)
                except BaseException as error:
                    _RUN.reset(token)
                    await close_async(reasoning, run, None, error)
                    raise
                _RUN.reset(token)
                await close_async(reasoning, run, result, None)
                return result

            async def close_async(reasoning: Any, run: _Run, result: Any, error: BaseException | None) -> None:
                try:
                    told, succeeded = ending(result, error)
                    for call in run.calls():
                        step = await reasoning.add_step(run.scope, run.trace_id)
                        await reasoning.record_tool_call(run.scope, step.id, call.name, call.arguments, **call.recorded())
                    await reasoning.complete_trace(run.scope, run.trace_id, outcome=told, success=succeeded)
                except Exception as failure:
                    failed("closing it", run, failure, error)

            return async_run  # type: ignore[return-value]

        @functools.wraps(fn)
        def sync_run(*args: Any, **kwargs: Any) -> Any:
            chosen, text = opening(args, kwargs)
            reasoning = memory.reasoning
            try:
                trace = reasoning.start_trace(chosen, text)
            except Exception as failure:
                failed("opening it", None, failure, None, text)
                token = _RUN.set(None)
                try:
                    return fn(*args, **kwargs)
                finally:
                    _RUN.reset(token)
            run = _Run(trace.id, chosen)
            token = _RUN.set(run)
            try:
                result = fn(*args, **kwargs)
            except BaseException as error:
                _RUN.reset(token)
                close_sync(reasoning, run, None, error)
                raise
            _RUN.reset(token)
            close_sync(reasoning, run, result, None)
            return result

        def close_sync(reasoning: Any, run: _Run, result: Any, error: BaseException | None) -> None:
            try:
                told, succeeded = ending(result, error)
                for call in run.calls():
                    step = reasoning.add_step(run.scope, run.trace_id)
                    reasoning.record_tool_call(run.scope, step.id, call.name, call.arguments, **call.recorded())
                reasoning.complete_trace(run.scope, run.trace_id, outcome=told, success=succeeded)
            except Exception as failure:
                failed("closing it", run, failure, error)

        return sync_run  # type: ignore[return-value]

    return decorate
