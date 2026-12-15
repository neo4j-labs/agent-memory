"""RelateStore: an embedded relate-db store, with no server.

A relate-db connection is synchronous, thread-affine and the store's single
writer, so every call runs on one owner thread and is awaited from asyncio.
Where `sys.platform` is "emscripten" (Pyodide), which cannot start a thread, the
owner is the caller's own thread instead: each call runs to its end when it is
submitted, blocking the event loop until it returns (`_owner_executor`, the one place
the two differ). Each write is its own
short transaction. A failed write is retried only when the engine marks the error
retryable.

With `read_only=True` the file is opened with relate-db's read-only open
(ADR 0226): a missing file is an error and nothing is created, the engine refuses any
write sent through `read()`, and `write()` and `write_batch()` raise ReadOnlyError
before anything is sent. relate-db 1.2.0 refuses a read-only open while a writable
connection holds the file ("storage locked"), and the other way round; read-only
opens of one file can be held together.

Each of the query module's scoped statements is bound to its equality form for the parameters
it is sent with before it runs (`_scope_filter.text_to_run`, in `_execute`), so a scoped read can
use the `userId` and `conversationId` indexes. Any other statement, a caller's own Cypher
included, runs exactly as sent.
"""

from __future__ import annotations

import asyncio
import os
import sys
import threading
import weakref
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from contextlib import suppress
from typing import Any, Callable, Mapping, NamedTuple, Sequence, TypeVar

from neo4j_agent_memory._scope_filter import text_to_run
from neo4j_agent_memory.errors import ReadOnlyError, StoreError
from neo4j_agent_memory.stores.base import FULLTEXT_CLAUSES, require_guard, to_native

T = TypeVar("T")

RETRY_ATTEMPTS = 5
RETRY_BACKOFF_SECONDS = 0.05

_open_stores: weakref.WeakSet[RelateStore] = weakref.WeakSet()
_stores_lock = threading.Lock()
_exit_registered = False


def _track(store: RelateStore) -> None:
    global _exit_registered
    with _stores_lock:
        if not _exit_registered:
            # Ordinary atexit runs after ThreadPoolExecutor joins its workers. CPython runs
            # these hooks in reverse order, so register after importing ThreadPoolExecutor.
            threading._register_atexit(_close_at_exit)
            _exit_registered = True
        _open_stores.add(store)


def _close_at_exit() -> None:
    with _stores_lock:
        stores = list(_open_stores)
    for store in stores:
        # One failed close must not prevent the other closes or the pool's own exit hook.
        with suppress(BaseException):
            if store._begin_close():
                with store._owner:
                    store._owner.submit(store._close_connection).result()


class _Opening(NamedTuple):
    """A store's connect, submitted to its owner before the connection exists: what both
    constructors start from (the constructor waiting on `connection`, `open()` awaiting it)."""

    path: str
    read_only: bool
    owner: Executor
    connection: Future[Any]

    @classmethod
    def start(cls, path: str | os.PathLike[str], read_only: bool) -> _Opening:
        import relate

        path, read_only = os.fspath(path), bool(read_only)
        owner = _owner_executor()
        return cls(path, read_only, owner, owner.submit(relate.connect, path, read_only=read_only))  # relate-db >= 1.2


class _Broken(NamedTuple):
    """Why a broken store refuses every call: the refusal's text after the store's path, and the
    error that broke it, which the refusal is raised from."""

    reason: str
    error: BaseException


class RelateStore:
    """One relate-db store file.

    From async code use `await RelateStore.open(path)`, which opens the file
    (and runs any recovery) on the owner thread, without blocking the event loop
    where the owner is a thread of its own. The constructor does the same work
    synchronously, for callers outside an event loop.
    """


    def __init__(self, path: str | os.PathLike[str], *, read_only: bool = False) -> None:
        opening = _Opening.start(path, read_only)
        try:
            conn = opening.connection.result()
        except BaseException:
            opening.owner.shutdown(wait=True)
            raise
        self._adopt(opening, conn)

    @classmethod
    async def open(cls, path: str | os.PathLike[str], *, read_only: bool = False) -> RelateStore:
        opening = _Opening.start(path, read_only)
        try:
            conn = await asyncio.wrap_future(opening.connection)
        except BaseException:
            # Opening failed, or was cancelled before the connection reached this task (while
            # `relate.connect` ran, or after it returned): the owner thread closes any connection
            # it made, then stops. Only a connect still running is not waited for on the loop.
            opening.owner.submit(_close_if_opened, opening.connection)
            opening.owner.shutdown(wait=opening.connection.done())
            raise
        store = cls.__new__(cls)
        store._adopt(opening, conn)
        return store

    def _adopt(self, opening: _Opening, conn: Any) -> None:
        """Every field, once the connection is open: the one initialiser both constructors end in."""
        self._path = opening.path
        self._read_only = opening.read_only
        self._owner = opening.owner
        self._conn = conn
        self._closed = False
        # Set on the owner thread when a batch leaves the connection unusable; every later call
        # refuses, and only close() still runs.
        self._broken: _Broken | None = None
        _track(self)

    @property
    def path(self) -> str:
        return self._path

    @property
    def read_only(self) -> bool:
        return self._read_only

    def fulltext_limits(self, properties: int) -> tuple[int, int]:
        """The most terms, and the most distinct terms, one fulltext query may hold over an
        index of `properties` properties (ADR 0245; the `GraphStore` member of ADR 0253). Relate counts
        every term, repeats included, against 1,024 clauses, whatever the index covers."""
        return FULLTEXT_CLAUSES, FULLTEXT_CLAUSES

    async def read(self, cypher: str, params: Mapping[str, Any]) -> list[dict[str, Any]]:
        def work() -> list[dict[str, Any]]:
            return [to_native(row.data()) for row in self._execute(cypher, params)]

        return await self._retrying(work)

    async def _write_returning(self, cypher: str, params: Mapping[str, Any]) -> list[dict[str, Any]]:
        """An atomic flush claim, including the cursor read in that statement."""
        self._refuse_if_read_only()
        return await self.read(cypher, params)

    async def write(self, cypher: str, params: Mapping[str, Any]) -> None:
        self._refuse_if_read_only()

        def work() -> None:
            self._execute(cypher, params)

        await self._retrying(work)

    async def write_batch(self, ops: Sequence[tuple[str, Mapping[str, Any]]]) -> None:
        await self._write_guarded((), ops)

    async def write_guarded(self, guards: Sequence[tuple[str, Mapping[str, Any]]],
                            ops: Sequence[tuple[str, Mapping[str, Any]]]) -> None:
        """Check each guard and commit the batch in the same transaction."""
        await self._write_guarded(guards, ops)

    async def _write_guarded(self, guards: Sequence[tuple[str, Mapping[str, Any]]],
                             ops: Sequence[tuple[str, Mapping[str, Any]]]) -> None:
        self._refuse_if_read_only()
        ops = list(ops)

        def work() -> None:
            conn = self._conn
            conn.autocommit = False
            try:
                for index, (cypher, params) in enumerate(guards):
                    require_guard(index, [row.data() for row in self._execute(cypher, params)])
                for cypher, params in ops:
                    self._execute(cypher, params)
                conn.commit()
            except BaseException as error:
                self._roll_back(conn)
                failure = self._restore_autocommit(conn)
                if failure is not None:
                    error.add_note(f"RelateStore {self._path}: the connection could not then be returned to "
                                   f"autocommit ({type(failure).__name__}: {failure}); every later call is refused")
                raise
            # The batch is committed. If returning to autocommit fails, say so without hiding that
            # fact: the caller must not send the batch again, and the broken store refuses later calls.
            failure = self._restore_autocommit(conn)
            if failure is not None:
                raise StoreError(
                    f"RelateStore {self._path}: the batch was committed, but the connection could not be returned "
                    "to autocommit; close the store and open it again", committed=True,
                ) from failure

        await self._retrying(work)

    def _execute(self, cypher: str, params: Mapping[str, Any]) -> Any:
        """The one place the store runs a statement (on the owner thread): one of the query
        module's scoped statements as bound for its parameters, anything else as sent."""
        return self._conn.execute(text_to_run(cypher, params), dict(params))

    def _roll_back(self, conn: Any) -> None:
        """Ends a failed batch's transaction. A rollback that fails breaks the store: the
        connection is closed, which discards the open transaction rather than falling through to
        autocommit with it, and every later call refuses."""
        try:
            conn.rollback()
        except BaseException as error:
            self._broken = _Broken("the connection was closed after a failed rollback; open the store again", error)
            conn.close()
            raise

    def _restore_autocommit(self, conn: Any) -> BaseException | None:
        """Returns the connection to autocommit after a batch, committed or rolled back. If that
        fails, the store is broken: a statement sent next would run in a transaction never
        committed, so every later call refuses instead. Returns the failure, or None."""
        try:
            conn.autocommit = True
        except BaseException as failure:
            self._broken = _Broken("the connection could not be returned to autocommit; close the store and open it "
                                   "again", failure)
            return failure
        return None

    async def close(self) -> None:
        if self._begin_close():
            with self._owner:
                await asyncio.wrap_future(self._owner.submit(self._close_connection))

    def _begin_close(self) -> bool:
        """Only the first closer submits the close and shuts down the owner."""
        with _stores_lock:
            if self._closed:
                return False
            self._closed = True
            _open_stores.discard(self)
            return True

    def _close_connection(self) -> None:
        """On the owner thread: closes the connection, a broken store's too, unless a failed
        rollback has closed it already."""
        if not self._conn.closed:
            self._conn.close()

    def _refuse_if_read_only(self) -> None:
        if self._read_only:
            raise ReadOnlyError(f"RelateStore {self._path} is open read-only")

    async def _retrying(self, work: Callable[[], T]) -> T:
        delay = RETRY_BACKOFF_SECONDS
        for attempt in range(1, RETRY_ATTEMPTS + 1):
            if self._closed:
                raise StoreError(f"RelateStore {self._path} is closed")
            if self._broken is not None:
                raise StoreError(f"RelateStore {self._path}: {self._broken.reason}") from self._broken.error
            try:
                return await asyncio.wrap_future(self._owner.submit(work))
            except Exception as error:
                # A call that broke the store is not retried: its own error is what the caller gets.
                if not _is_retryable(error) or self._broken is not None or attempt == RETRY_ATTEMPTS:
                    raise
            await asyncio.sleep(delay)
            delay *= 2
        raise AssertionError("unreachable")


def _is_retryable(error: Exception) -> bool:
    """Whether the retry loop tries a failed call again: only when the error carries
    `retryable is True`. relate-db sets `retryable` on every error it raises (`relate.Error`), true
    exactly when retrying the transaction can succeed; a connection standing in for relate-db's
    marks its errors the same way. Any other error, the library's own included, is raised at once."""
    return getattr(error, "retryable", None) is True


def _close_if_opened(future: Future[Any]) -> None:
    """On the owner thread, after `relate.connect` has returned: closes the connection it opened
    for an `open()` that was abandoned."""
    if not future.cancelled() and future.exception() is None:
        future.result().close()


def _owner_executor() -> Executor:
    """Where the store runs every call on its connection, read when the store is constructed: one
    owner thread of its own; or, where `sys.platform` is "emscripten" (Pyodide), which cannot start
    a thread, the caller's thread, which is then the connection's only thread and so its owner."""
    if sys.platform == "emscripten":
        return _InlineExecutor()
    return ThreadPoolExecutor(max_workers=1, thread_name_prefix="relate-store")


class _InlineExecutor(Executor):
    """Runs each call on the thread that submits it, to its end before `submit` returns, and hands
    back its finished future, so the store awaits it as it awaits the owner thread's. Like a
    thread pool, it keeps the call's error, any `BaseException`, in the future. `shutdown` is
    `Executor`'s, which does nothing: there is no thread to stop. Calls take turns only because
    none of the store's calls submits another: a call submitted from inside a running one would
    run at once, inside it, where a thread pool would queue it."""

    def submit(self, fn: Callable[..., T], /, *args: Any, **kwargs: Any) -> Future[T]:
        future: Future[T] = Future()
        future.set_running_or_notify_cancel()
        try:
            result = fn(*args, **kwargs)
        except BaseException as error:
            future.set_exception(error)
        else:
            future.set_result(result)
        return future
