"""One wrapper for every model call, with a pluggable cache and a usage ledger.

DESIGN.md section 11: embedder and LLM calls go through `ModelCaller`, so an
unchanged component re-runs for free and identically, and the ledger can say
what each stage and model cost. Embedding calls and LLM calls both go through
`ModelCaller.call`, each with its own `kind`.

The cache key is the SHA-256 of the canonical JSON of (kind, model, request).
Requests and cached results must be JSON-serialisable; anything else raises
`TypeError` rather than being stringified, because a lossy key would return a
wrong cached answer. A result of `None` is never cached.
"""

from __future__ import annotations

import asyncio
import contextlib
import enum
import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterator, Mapping, Protocol, Sequence, TypeVar, runtime_checkable

from neo4j_agent_memory._file_io import file_call
from neo4j_agent_memory.errors import ConfigError

T = TypeVar("T")


def cache_key(kind: str, model: str, request: Mapping[str, Any]) -> str:
    """The cache key of a request: stable across processes and dict orderings."""
    canonical = json.dumps({"kind": kind, "model": model, "request": request}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


# --- Caches --------------------------------------------------------------------------


_CacheValue = str | int | float | bool | Sequence["_CacheValue | None"] | Mapping[str, "_CacheValue | None"]
_Value = TypeVar("_Value", bound=_CacheValue)


@runtime_checkable
class Cache(Protocol[_Value]):
    """Synchronous JSON cache. ModelCaller runs both operations on workers.

    A top-level None means a miss. Nested JSON nulls are ordinary data.
    """

    def get(self, key: str) -> _Value | None: ...

    def set(self, key: str, value: _Value) -> None: ...


class MemoryCache:
    """A dict. Values are stored as JSON text, so a hit is a copy the caller may mutate."""

    def __init__(self) -> None:
        self._entries: dict[str, str] = {}

    def get(self, key: str) -> _CacheValue | None:
        text = self._entries.get(key)
        return None if text is None else json.loads(text)

    def set(self, key: str, value: _CacheValue) -> None:
        self._entries[key] = json.dumps(value)

    def __len__(self) -> int:
        return len(self._entries)


class FileCache:
    """One JSON file per key under a directory, written atomically, so a cache
    survives restarts and can be shared between runs and processes."""

    def __init__(self, directory: str | os.PathLike[str]) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.directory / key[:2] / f"{key}.json"

    def get(self, key: str) -> _CacheValue | None:
        try:
            text = self._path(key).read_text()
        except FileNotFoundError:
            return None
        return json.loads(text)  # a corrupt entry raises: it is never read as a miss

    def set(self, key: str, value: _CacheValue) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(value)
        handle, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with os.fdopen(handle, "w") as out:
                out.write(text)
            os.replace(temporary, path)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise

    def __len__(self) -> int:
        return sum(1 for _ in self.directory.glob("*/*.json"))


async def _cache_get(cache: Cache[_Value], key: str) -> _Value | None:
    return await file_call(cache.get, key)


async def _cache_set(cache: Cache[_Value], key: str, value: _Value) -> None:
    await file_call(cache.set, key, value)


# --- Usage ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Usage:
    """What one request used. `cost` in dollars, or None when unknown."""

    input_tokens: int = 0
    output_tokens: int = 0
    cost: float | None = None
    # True when the token counts are the caller's estimate, not the provider's.
    estimated: bool = False


@dataclass(frozen=True, slots=True)
class Price:
    """Dollars per million tokens."""

    input_per_million: float = 0.0
    output_per_million: float = 0.0

    def cost(self, usage: Usage) -> float:
        return (usage.input_tokens * self.input_per_million + usage.output_tokens * self.output_per_million) / 1e6


@dataclass(slots=True)
class LedgerRow:
    """One stage and model's calls. Each call is in exactly one of `requests`, `cache_hits` and
    `failed_requests`, or in none (a call refused before it was sent).

    `requests`: calls recorded with their usage, the ones that returned and, for a caller that
    settles a failed call itself (a spending gate counting its worst case), the failures it
    records. `cache_hits`: calls answered from the cache. `failed_requests`: calls sent to the
    model or the embedder that raised (an error, a timeout, a cancelled call) and that nothing
    recorded during the call; they add no tokens or cost, which are not known. A call is taken as
    sent unless something says otherwise (`_Call`). Not counted at all: a call whose exception says it
    never reached the model (`possibly_billed` false, ADR 0136), such as one a spending limit refused,
    and one of the library's own calls still waiting for its turn when it failed.
    `unpriced_requests` and `estimated_requests` are parts of `requests`."""

    stage: str
    model: str
    requests: int = 0  # calls recorded with their usage
    cache_hits: int = 0  # calls answered from the cache; they add no tokens or cost
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float = 0.0
    unpriced_requests: int = 0  # requests whose cost was unknown and is not in `cost`
    estimated_requests: int = 0  # requests whose token counts are estimates
    failed_requests: int = 0  # calls sent that raised, which nothing recorded; no tokens or cost


# The counters of a LedgerRow: every field but the two that name it.
_COUNTERS = tuple(f.name for f in fields(LedgerRow) if f.name not in ("stage", "model"))


class _Lifecycle(enum.Enum):
    """What became of one call's request while `ModelCaller.call` ran it."""

    NOT_SENT = "not sent"  # waiting for its turn (the library's own chat calls, before they send)
    SENT = "sent"  # handed to the model or the embedder: a failure from here may have been billed
    SETTLED = "settled"  # recorded in the ledger while it ran (a spending gate's worst case, say)


class _Call:
    """One call in flight through `ModelCaller.call`. A caller's own `run` says nothing and is taken
    as sent; the library's chat run says it is waiting, then that it is sent; a ledger record made
    while the call runs settles it. `ModelCaller.call` asks `failed_request` when the run raises."""

    __slots__ = ("state",)

    def __init__(self) -> None:
        self.state = _Lifecycle.SENT

    def waiting(self) -> None:
        self.state = _Lifecycle.NOT_SENT

    def sent(self) -> None:
        self.state = _Lifecycle.SENT

    def settled(self) -> None:
        self.state = _Lifecycle.SETTLED

    def failed_request(self, error: BaseException) -> bool:
        """Whether the call, failing with `error`, is a failed request: it was sent, nothing settled
        it, and its exception does not say it never reached the model (ADR 0136)."""
        return self.state is _Lifecycle.SENT and _possibly_billed(error)


class _NoCall(_Call):
    """No call in flight: what `UsageLedger._in_flight` gives when nothing runs a call in this
    task, and the library's chat run uses without a `ModelCaller`. Its transitions record nothing,
    since there is nothing to record them on."""

    __slots__ = ()

    def waiting(self) -> None:
        pass

    def sent(self) -> None:
        pass

    def settled(self) -> None:
        pass


_NO_CALL = _NoCall()


class UsageLedger:
    """Requests, tokens and cost by stage and model.

    While `ModelCaller.call` runs a call it registers the call here, by the asyncio task running
    it (`_in_flight`): the one place both the run and a wrapper's ledger record can reach, since
    `ModelCaller.call` hands its run no argument. A record made in that task settles the call; a
    call made inside another's run, in the same task, is registered until it ends, and the outer
    call again after. A limit: a record made in a task the run spawns does not settle the call, so a
    wrapper that settles a failed call from such a task has it counted again as a failed request."""

    def __init__(self) -> None:
        self._rows: dict[tuple[str, str], LedgerRow] = {}
        self._calls: dict[asyncio.Task[Any], _Call] = {}  # the calls `ModelCaller.call` is running, by task

    @contextlib.contextmanager
    def _running(self) -> Iterator[_Call]:
        """Register a new call for the current asyncio task while `ModelCaller.call` runs it; a call
        made inside another's run, in the same task, is registered until it ends, then the outer
        call again."""
        call = _Call()
        task = asyncio.current_task()
        outer = self._calls.get(task)
        self._calls[task] = call
        try:
            yield call
        finally:
            if outer is None:
                self._calls.pop(task, None)
            else:
                self._calls[task] = outer

    def _in_flight(self) -> _Call:
        """The call `ModelCaller.call` is running in the current asyncio task through this ledger,
        or `_NO_CALL` when there is none (outside a task, as in a metering proxy's own thread)."""
        try:
            task = asyncio.current_task()
        except RuntimeError:
            return _NO_CALL
        return self._calls.get(task, _NO_CALL)

    def record(self, stage: str, model: str, usage: Usage | None, *, cached: bool = False) -> None:
        self._in_flight().settled()
        row = self._rows.setdefault((stage, model), LedgerRow(stage, model))
        if cached:
            row.cache_hits += 1
            return
        row.requests += 1
        if usage is None:
            row.unpriced_requests += 1
            return
        row.input_tokens += usage.input_tokens
        row.output_tokens += usage.output_tokens
        row.estimated_requests += usage.estimated
        if usage.cost is None:
            row.unpriced_requests += 1
        else:
            row.cost += usage.cost

    def record_failure(self, stage: str, model: str) -> None:
        """Count one call that raised after it may have reached the model (`failed_requests`)."""
        self._rows.setdefault((stage, model), LedgerRow(stage, model)).failed_requests += 1

    def rows(self) -> list[LedgerRow]:
        return sorted((LedgerRow(**asdict(r)) for r in self._rows.values()), key=lambda r: (r.stage, r.model))

    def by_stage(self) -> dict[str, LedgerRow]:
        return self._sum(lambda r: r.stage, lambda stage: LedgerRow(stage, "*"))

    def by_model(self) -> dict[str, LedgerRow]:
        return self._sum(lambda r: r.model, lambda model: LedgerRow("*", model))

    def total(self) -> LedgerRow:
        into = LedgerRow("*", "*")
        for row in self.rows():
            _add(into, row)
        return into

    def _sum(self, group: Callable[[LedgerRow], str], new: Callable[[str], LedgerRow]) -> dict[str, LedgerRow]:
        out: dict[str, LedgerRow] = {}
        for row in self.rows():
            _add(out.setdefault(group(row), new(group(row))), row)
        return out

    def to_dicts(self) -> list[dict[str, Any]]:
        """The rows as dicts. `failed_requests` appears only in a row that has any, so a ledger with
        no failed call keeps the shape that readers of ledgers without that key expect."""
        out = []
        for row in self.rows():
            item = asdict(row)
            if not item["failed_requests"]:
                del item["failed_requests"]
            out.append(item)
        return out


def _add(into: LedgerRow, row: LedgerRow) -> None:
    for name in _COUNTERS:
        setattr(into, name, getattr(into, name) + getattr(row, name))


# --- The wrapper ---------------------------------------------------------------------


def _possibly_billed(error: BaseException) -> bool:
    """Whether a failed call may have been billed, as its exception says (ADR 0136): true unless the
    exception has a false `possibly_billed`."""
    return bool(getattr(error, "possibly_billed", True))


class ModelCaller:
    """Runs model calls through the cache and records them in the ledger.

    `prices` maps a model name to its `Price`; a request to a model with no
    price, and no cost from its `usage` function, is counted as unpriced rather
    than as free.
    """

    def __init__(
        self,
        cache: Cache | None = None,
        ledger: UsageLedger | None = None,
        prices: Mapping[str, Price] | None = None,
    ) -> None:
        if cache is not None and not isinstance(cache, Cache):
            raise ConfigError(f"cache must have get and set, got {type(cache).__name__}")
        self.cache = cache
        self.ledger = ledger if ledger is not None else UsageLedger()
        self.prices = dict(prices or {})

    async def call(
        self,
        kind: str,
        model: str,
        request: Mapping[str, Any],
        run: Callable[[], Awaitable[T]],
        *,
        stage: str,
        usage: Callable[[T], Usage] | None = None,
    ) -> T:
        """Return the cached result for this request, or `await run()`, cache and record it.

        `usage(result)` reports what the call used; without it the request is
        recorded with no tokens and counted as unpriced. A `None` result is
        recorded but never cached: `run` returns None for a reply it was billed
        for and cannot use, so the next call asks again (`write.llm`).

        A call whose `run` raises is counted in `failed_requests`, with no usage, and
        the exception is raised again (a cancelled call too), while its `_Call` is sent:
        not when a ledger record settled it as it ran (a spending gate that counts a failed
        call's worst case as a request does), nor while it was still waiting for its turn,
        nor when its exception says it never reached the model (`possibly_billed`). A call
        whose `usage` function raises after it returned is recorded as a request with no
        usage, since it was sent. See `LedgerRow`.
        """
        key = cache_key(kind, model, request)
        if self.cache is not None:
            hit = await _cache_get(self.cache, key)
            if hit is not None:
                self.ledger.record(stage, model, None, cached=True)
                return hit
        with self.ledger._running() as call:
            try:
                result = await run()
            except BaseException as error:
                if call.failed_request(error):
                    self.ledger.record_failure(stage, model)
                raise
        try:
            used = usage(result) if usage is not None else None
        except BaseException:
            self.ledger.record(stage, model, None)  # it was sent: a request with no known usage
            raise
        if used is not None and used.cost is None and model in self.prices:
            used = Usage(used.input_tokens, used.output_tokens, self.prices[model].cost(used), used.estimated)
        self.ledger.record(stage, model, used)
        if self.cache is not None and result is not None:
            await _cache_set(self.cache, key, result)
        return result


def estimate_tokens(text: str) -> int:
    """About four characters a token. Embedders report no usage, so this is an estimate."""
    return (len(text) + 3) // 4
