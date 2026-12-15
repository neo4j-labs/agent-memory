"""The sync facade over the async `Memory` (DESIGN.md section 9; ADR 0109).

    from neo4j_agent_memory import Memory, Scope
    from neo4j_agent_memory.stores import RelateStore
    from neo4j_agent_memory.sync import SyncMemory

    with SyncMemory(Memory(RelateStore("./memory.rl"))) as memory:
        memory.setup()
        memory.remember(Scope("u1", conversation_id="c1"), [{"role": "user", "content": "Hello"}])
        print(memory.context("What did I say?", Scope("u1")).text)

`neo4j_agent_memory/__init__.py` does not import this module. It imports only the
standard library and core modules the package loads already.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import functools
import inspect
import threading
from typing import Any, Awaitable, Callable, Mapping, Sequence, TypeVar

from neo4j_agent_memory.api import _session
from neo4j_agent_memory.errors import StoreError
from neo4j_agent_memory.scope import SessionContext
from neo4j_agent_memory.search import DEFAULT_KINDS
from neo4j_agent_memory.session import _WORKBENCH

__all__ = ["SyncMemory", "SyncMemorySession"]

T = TypeVar("T")

# `retention` (ADR 0114) is wrapped like the others; making its namespace reads no retention
# code (each method imports it when called).
_NAMESPACES = ("short_term", "long_term", "reasoning", "retention")
_MEMORY_NAMESPACES = (*_NAMESPACES, *_WORKBENCH, "slices", "outbox")


def _is_async(fn: Any) -> bool:
    return inspect.iscoroutinefunction(fn) or inspect.iscoroutinefunction(getattr(fn, "__func__", None))


class SyncMemory:
    """A memory for callers with no event loop: every call of the wrapped async memory,
    synchronous, with the same parameters and results.

    `memory` is anything with the `MemoryAPI` shape (`neo4j_agent_memory.api`): the
    core's `Memory`, or a hosted SDK's async client. The facade owns one event loop on
    one daemon thread (`nam-sync-loop`) for its life, and runs every call there, so a
    `Neo4jStore`'s driver connections and `Memory`'s flush lock all see one loop.

    - Many threads may call one facade at once; their calls interleave on its loop.
    - A call from a thread that has a running event loop of its own (a notebook cell)
      blocks that thread until the result is ready. Async code should await the async
      memory instead.
    - A call from the facade's own loop thread raises RuntimeError: it would wait forever.
    - With `timeout`, a call that does not finish in time raises TimeoutError; the call
      may still complete (a write already handed to the store may commit).
    - Embedded Relate: `RelateStore` runs every statement on its own owner thread and is
      the store file's single writer; open one `RelateStore` per file per process. The
      facade opens no store and adds no thread that touches the connection.
    - Neo4j: build the store with `Neo4jStore.connect(...)`. A store over a driver that
      has already been used on another event loop is not supported.
    - Once wrapped, use the memory only through the facade: awaiting `facade.memory`
      directly on another loop would run it there (a second flush lock, and on Neo4j
      the wrong loop).
    - `close()` (or leaving a `with` block) closes the wrapped memory when `owns_memory`
      is true, stops the loop and joins its thread. Close it: no `atexit` handler is
      registered. A child process made by `fork()` must open its own store and facade.
    """

    def __init__(self, memory: Any, *, timeout: float | None = None, owns_memory: bool = True) -> None:
        if timeout is not None and (isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0):
            raise ValueError(f"timeout must be a positive number of seconds or None, got {timeout!r}")
        self._memory = memory
        self._timeout = timeout
        self._owns_memory = owns_memory
        self._closed = False
        self._close_lock = threading.Lock()
        self._loop = asyncio.new_event_loop()
        started = threading.Event()

        def run() -> None:
            self._loop.call_soon(started.set)
            self._loop.run_forever()

        self._thread = threading.Thread(target=run, name="nam-sync-loop", daemon=True)
        self._thread.start()
        started.wait()
        self._thread_id = self._thread.ident
        # Real attributes, not __getattr__ results: isinstance() against a runtime-checkable
        # protocol does not see __getattr__ members on Python 3.12 and later.
        config = getattr(memory, "config", None)
        namespaces = _NAMESPACES
        if getattr(getattr(config, "agents", None), "enabled", False):
            namespaces = (*namespaces, *_WORKBENCH, "slices")
        else:
            namespaces = (*namespaces, "review")
        if (getattr(getattr(config, "local", None), "enabled", False)
                and getattr(getattr(config, "outbox", None), "enabled", False)):
            namespaces = (*namespaces, "outbox")
        for name in namespaces:
            if name == "curation" and not memory.config.curation.enabled:
                continue
            target = getattr(memory, name, None)
            if target is not None:
                setattr(self, name, _SyncNamespace(target, self))

    # --- The top-level verbs, with Memory's signatures ----------------------------------

    def session(self, context: SessionContext) -> SyncMemorySession:
        return SyncMemorySession(self._call(_session, self._memory, context), self)

    def setup(self) -> Any:
        return self._call(self._memory.setup)

    def reset(self) -> None:
        return self._call(self._memory.reset)

    def remember(self, scope: Any, messages: Sequence[Mapping[str, Any]]) -> Any:
        return self._call(self._memory.remember, scope, messages)

    def flush(self, scope: Any = None) -> Any:
        return self._call(self._memory.flush, scope)

    def search(
        self,
        query: str,
        scope: Any,
        *,
        kinds: Sequence[str] = DEFAULT_KINDS,
        k: int = 10,
        threshold: float | None = None,
    ) -> Any:
        return self._call(self._memory.search, query, scope, kinds=kinds, k=k, threshold=threshold)

    def lookup(self, scope: Any, identifier: str, *, rev: str | None = None, origin: str | None = None) -> Any:
        return self._call(self._memory.lookup, scope, identifier, rev=rev, origin=origin)

    def context(self, query: str, scope: Any, token_budget: int | None = None) -> Any:
        return self._call(self._memory.context, query, scope, token_budget)

    def learn(self, scope: Any) -> Any:
        return self._call(self._memory.learn, scope)

    def recall_procedures(self, task: str, scope: Any, k: int = 3, char_budget: int | None = None) -> Any:
        return self._call(self._memory.recall_procedures, task, scope, k, char_budget)

    def recall_traces(self, task: str, scope: Any, k: int = 3, char_budget: int | None = None) -> Any:
        # ADR 0143.
        return self._call(self._memory.recall_traces, task, scope, k, char_budget)

    def counts(self, scope: Any) -> Any:
        return self._call(self._memory.counts, scope)

    def wipe(self, scope: Any, *, keep_workbench: bool = True) -> int:
        return self._call(self._memory.wipe, scope, keep_workbench=keep_workbench)

    def forget_memory(self, scope: Any, identifier: str, *, reason: str, rev: str | None = None,
                      by: str | None = None) -> None:
        return self._call(self._memory.forget_memory, scope, identifier, reason=reason, rev=rev, by=by)

    def forget(self, scope: Any, *, reason: str = "user_request", by: str | None = None) -> None:
        return self._call(self._memory.forget, scope, reason=reason, by=by)

    # --- Lifecycle ---------------------------------------------------------------------

    @property
    def memory(self) -> Any:
        """The wrapped memory. Use it only through this facade, or through `_arun` from
        another loop: awaiting it directly on another loop runs it on that loop."""
        return self._memory

    @property
    def closed(self) -> bool:
        return self._closed

    def close(self) -> None:
        """Close the wrapped memory (when `owns_memory`), stop the loop and join its thread.
        A second call does nothing."""
        with self._close_lock:
            if self._closed:
                return
            if threading.get_ident() == self._thread_id:
                raise RuntimeError("SyncMemory.close() was called from its own event loop thread")
            try:
                close = getattr(self._memory, "close", None) if self._owns_memory else None
                if close is not None:
                    self._call(close)
            finally:
                self._closed = True
                try:
                    asyncio.run_coroutine_threadsafe(self._loop.shutdown_asyncgens(), self._loop).result()
                finally:
                    self._loop.call_soon_threadsafe(self._loop.stop)
                    self._thread.join()
                    self._loop.close()

    def __enter__(self) -> SyncMemory:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __getattr__(self, name: str) -> Any:
        # Only for names the class and the instance do not define: the wrapped object's
        # other attributes (config, store, read_only), coroutine methods made synchronous.
        if name.startswith("_") or "_memory" not in self.__dict__:
            # Also before the constructor has set _memory (copy, unpickle, a failed __init__).
            raise AttributeError(name)
        return _wrap(getattr(self.__dict__["_memory"], name), self, namespace=name in _MEMORY_NAMESPACES)

    def __repr__(self) -> str:
        state = "closed" if self._closed else "open"
        return f"<SyncMemory over {type(self._memory).__name__} ({state})>"

    # --- The bridge ------------------------------------------------------------------

    def _call(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        if self._closed:
            raise StoreError("SyncMemory is closed")
        if threading.get_ident() == self._thread_id:
            raise RuntimeError(
                "SyncMemory was called from its own event loop thread; await the async memory there instead"
            )
        future = asyncio.run_coroutine_threadsafe(_invoke(fn, args, kwargs), self._loop)
        done, _ = concurrent.futures.wait([future], timeout=self._timeout)
        if not done:
            future.cancel()
            raise TimeoutError(f"memory call did not finish within {self._timeout} s; it may still complete")
        return future.result()

    async def _arun(self, fn: Callable[..., Awaitable[T]], *args: Any, **kwargs: Any) -> T:
        """Await `fn(...)` on the facade's loop from any loop: for async components (the
        neo4j-graphrag KG writer and resolver) handed a SyncMemory. Private."""
        if self._closed:
            raise StoreError("SyncMemory is closed")
        if asyncio.get_running_loop() is self._loop:
            return await _invoke(fn, args, kwargs)
        return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(_invoke(fn, args, kwargs), self._loop))


async def _invoke(fn: Callable[..., Any], args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> Any:
    """Call `fn` on the loop thread, inside the running loop, and await what it returns."""
    result = fn(*args, **kwargs)
    if inspect.isawaitable(result):
        result = await result
    return result


def _sync_method(fn: Callable[..., Any], facade: SyncMemory) -> Callable[..., Any]:
    @functools.wraps(fn)
    def call(*args: Any, **kwargs: Any) -> Any:
        return facade._call(fn, *args, **kwargs)

    return call


def _wrap(attr: Any, facade: SyncMemory, *, namespace: bool = False) -> Any:
    if namespace:
        return _SyncNamespace(attr, facade)
    return _sync_method(attr, facade) if _is_async(attr) else attr


class _SyncNamespace:
    """A namespace of the wrapped memory (`short_term`, `long_term`, `reasoning`, `retention`) whose
    coroutine methods are synchronous. The methods are made at construction, as real
    attributes, so runtime protocol checks see them."""

    _namespace_attrs: tuple[str, ...] = ()

    def __init__(self, target: Any, facade: SyncMemory) -> None:
        self.__dict__["_target"] = target
        self.__dict__["_facade"] = facade
        for name in dir(target):
            # Optional namespaces such as session.slices check their switch on access.
            # Discover coroutine methods without evaluating unrelated properties.
            if name.startswith("_") or isinstance(inspect.getattr_static(target, name, None), property):
                continue
            attr = getattr(target, name, None)
            if _is_async(attr):
                self.__dict__[name] = _sync_method(attr, facade)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_") or "_target" not in self.__dict__:
            raise AttributeError(name)
        return _wrap(getattr(self.__dict__["_target"], name), self.__dict__["_facade"],
                     namespace=name in self._namespace_attrs)

    def __repr__(self) -> str:
        return f"<sync {type(self.__dict__['_target']).__name__}>"


class SyncMemorySession(_SyncNamespace):
    """A delegated view that shares its owner's loop and lifecycle."""

    _namespace_attrs = ("slices",)

    def __init__(self, session: Any, facade: SyncMemory) -> None:
        super().__init__(session, facade)
        for name in (*_NAMESPACES, *_WORKBENCH):
            if name in _NAMESPACES or name in vars(session):
                setattr(self, name, _SyncNamespace(getattr(session, name), facade))
        self._user_reads = _SyncNamespace(session._user_reads, facade)
        self._context = session._context
        self._scope = session._scope
