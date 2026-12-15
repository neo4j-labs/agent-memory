"""The Relate store: opening, concurrency, autocommit failures and the query limits it reports."""

from __future__ import annotations

import asyncio
import concurrent.futures
import gc
import subprocess
import sys
import threading
import time
import weakref
from typing import Any, Callable, NamedTuple

import pytest
from relate import OperationalError
from relate.connection import Connection

from neo4j_agent_memory import Memory, ReadOnlyError, Scope, StoreError
from neo4j_agent_memory._scope_filter import in_user, scoped
from neo4j_agent_memory.stores import RelateStore


class _Conflict(Exception):
    def __init__(self, retryable: bool) -> None:
        super().__init__("write-write conflict" if retryable else "constraint violated")
        self.retryable = retryable


class _Opened:
    """What a patched relate.connect returns in place of a connection: records the thread that
    closes it."""

    def __init__(self) -> None:
        self.closed = threading.Event()
        self.closed_on: int | None = None

    def close(self) -> None:
        self.closed_on = threading.get_ident()
        self.closed.set()


class _AutocommitFails(Connection):
    """A relate-db connection whose next return to autocommit raises `restore_fails`, once."""

    restore_fails: BaseException | None = None

    @Connection.autocommit.setter
    def autocommit(self, value: bool) -> None:
        if value and self.restore_fails is not None:
            failure, self.restore_fails = self.restore_fails, None
            raise failure
        Connection.autocommit.fset(self, value)


def _restore_fails(store: RelateStore, failure: BaseException) -> None:
    store._conn.__class__ = _AutocommitFails
    store._conn.restore_fails = failure


# --- The two constructors, and the platform ----------------------------------------------------


async def via_open(path, **options) -> RelateStore:
    return await RelateStore.open(path, **options)


async def via_constructor(path, **options) -> RelateStore:
    return RelateStore(path, **options)


BOTH_CONSTRUCTORS = pytest.mark.parametrize("construct", [via_open, via_constructor], ids=["open", "constructor"])


class Platform(NamedTuple):
    name: str
    inline: bool  # whether the store's calls run on the caller's thread


def _cannot_start(thread: threading.Thread) -> None:
    raise RuntimeError("can't start new thread")


def _simulate_pyodide(monkeypatch) -> None:
    """For the whole test, as under Pyodide: `sys.platform` is "emscripten", and starting a thread
    raises as it does there, so a store that started one would fail the test."""
    monkeypatch.setattr(sys, "platform", "emscripten")
    monkeypatch.setattr(threading.Thread, "start", _cannot_start)


@pytest.fixture
def pyodide(monkeypatch) -> None:
    _simulate_pyodide(monkeypatch)


@pytest.fixture(params=[Platform("native", inline=False), Platform("pyodide", inline=True)], ids=lambda p: p.name)
def platform(request, monkeypatch) -> Platform:
    if request.param.inline:
        _simulate_pyodide(monkeypatch)
    return request.param


def _threads() -> set[threading.Thread]:
    return set(threading.enumerate())


# --- What the store sends to relate-db ---------------------------------------------------------


class Call(NamedTuple):
    name: str  # the connection's method, or "connect"
    thread: int
    args: tuple[Any, ...]


class RelateCalls:
    """Each call a store makes on relate-db, in order, with the thread it ran on."""

    def __init__(self) -> None:
        self.calls: list[Call] = []

    def names(self) -> list[str]:
        return [call.name for call in self.calls]

    def threads(self) -> set[int]:
        return {call.thread for call in self.calls}

    def recording(self, name: str, call: Callable[..., Any]) -> Callable[..., Any]:
        def recorded(*args, **kwargs):
            self.calls.append(Call(name, threading.get_ident(), args))
            return call(*args, **kwargs)

        return recorded


class Conflicts:
    """Makes the next `pending` statements fail, before they reach the engine, with an error the
    engine marks retryable."""

    def __init__(self) -> None:
        self.pending = 0

    def failing(self, execute: Callable[..., Any]) -> Callable[..., Any]:
        def execute_or_conflict(*args, **kwargs):
            if self.pending:
                self.pending -= 1
                raise _Conflict(retryable=True)
            return execute(*args, **kwargs)

        return execute_or_conflict


@pytest.fixture
def conflicts() -> Conflicts:
    return Conflicts()


@pytest.fixture
def relate_calls(monkeypatch, conflicts) -> RelateCalls:
    import relate

    calls = RelateCalls()
    real_connect = relate.connect

    def connect(*args, **kwargs):
        conn = calls.recording("connect", real_connect)(*args, **kwargs)
        conn.execute = calls.recording("execute", conflicts.failing(conn.execute))
        for name in ("commit", "rollback", "close"):
            setattr(conn, name, calls.recording(name, getattr(conn, name)))
        return conn

    monkeypatch.setattr(relate, "connect", connect)
    return calls


# --- On both platforms -------------------------------------------------------------------------


@pytest.mark.parametrize("action", ["explicit", "uncaught", "normal"])
def test_relate_process_exit(tmp_path, action):
    """Keep two stores alive through interpreter shutdown, after the event loop has stopped."""
    script = """
import asyncio, atexit, sys, threading
from neo4j_agent_memory.stores import RelateStore

first = RelateStore(sys.argv[1])
second = asyncio.run(RelateStore.open(sys.argv[2]))
asyncio.run(first.write("CREATE (:Probe)", {}))

owner = first._owner.submit(threading.get_ident).result()
close = first._close_connection
def record_close():
    close()
    print("closed on owner", threading.get_ident() == owner)
first._close_connection = record_close

@atexit.register
def report():
    print("both closed", all(s._closed and s._conn.closed for s in (first, second)))

if sys.argv[3] == "explicit":
    asyncio.run(first.close())
    asyncio.run(second.close())
elif sys.argv[3] == "uncaught":
    raise RuntimeError("script failed")
"""
    result = subprocess.run(
        [sys.executable, "-c", script, tmp_path / "first.rl", tmp_path / "second.rl", action],
        capture_output=True, text=True, timeout=30,
    )
    if action == "uncaught":
        assert result.returncode == 1, result.stderr
        assert result.stderr.rstrip().endswith("RuntimeError: script failed"), result.stderr
        assert "panic" not in result.stderr.lower(), result.stderr
    else:
        assert result.returncode == 0 and not result.stderr, result.stderr
    assert result.stdout.splitlines() == ["closed on owner True", "both closed True"]


def test_relate_exit_hook_does_not_keep_a_store_alive(tmp_path):
    store = RelateStore(tmp_path / "weak.rl")
    ref = weakref.ref(store)
    del store
    gc.collect()
    assert ref() is None


async def test_relate_writer_locks_the_file_until_close(tmp_path, platform):
    path = tmp_path / "locked.rl"
    store = await RelateStore.open(path)
    try:
        await store.write("CREATE (:Probe {id: 'kept'})", {})
        with pytest.raises(OperationalError, match="storage locked"):
            await RelateStore.open(path)
    finally:
        await store.close()
    assert await _probe_ids(path) == ["kept"]


async def test_relate_retries_only_errors_the_engine_marks_retryable(tmp_path, platform):
    store = RelateStore(tmp_path / "retry.rl")
    try:
        calls = []

        def flaky():
            calls.append(1)
            if len(calls) < 3:
                raise _Conflict(retryable=True)
            return "done"

        assert await store._retrying(flaky) == "done" and len(calls) == 3

        calls.clear()

        def broken():
            calls.append(1)
            raise _Conflict(retryable=False)

        with pytest.raises(_Conflict):
            await store._retrying(broken)
        assert len(calls) == 1
    finally:
        await store.close()


async def test_relate_a_failed_rollback_closes_the_store(tmp_path, platform):
    store = await RelateStore.open(tmp_path / "rollback.rl")
    conn = store._conn
    closes = []
    real_close = conn.close

    def failing_rollback():
        raise RuntimeError("rollback failed")

    def counting_close():
        closes.append(threading.get_ident())
        real_close()

    conn.rollback = failing_rollback
    conn.close = counting_close
    try:
        with pytest.raises(RuntimeError, match="rollback failed"):
            await store.write_batch([("MERGE (n:Probe {id: 'a'})", {}), ("MATCH (n RETURN n", {})])
        assert conn.closed and len(closes) == 1
        assert (closes[0] == threading.get_ident()) is platform.inline
        # Later calls fail with the library's error, not the engine's closed-connection error.
        with pytest.raises(StoreError, match="failed rollback") as raised:
            await store.read("RETURN 1 AS x", {})
        assert isinstance(raised.value.__cause__, RuntimeError)
        with pytest.raises(StoreError, match="failed rollback"):
            await store.write("MERGE (n:Probe {id: 'b'})", {})
    finally:
        await store.close()
    assert len(closes) == 1  # close() does not close the connection a second time
    # Nothing from the failed batch was committed.
    reopened = await RelateStore.open(tmp_path / "rollback.rl")
    try:
        assert (await reopened.read("MATCH (n:Probe) RETURN count(n) AS n", {}))[0]["n"] == 0
    finally:
        await reopened.close()


@BOTH_CONSTRUCTORS
async def test_relate_open_failure_raises_and_leaves_no_owner_thread(tmp_path, monkeypatch, platform, construct):
    import relate

    connected_on = []

    def broken_connect(*args, **kwargs):
        connected_on.append(threading.get_ident())
        raise OSError("cannot open")

    monkeypatch.setattr(relate, "connect", broken_connect)
    before = _threads()
    with pytest.raises(OSError, match="cannot open"):
        await construct(tmp_path / "broken.rl")
    assert _threads() <= before
    assert len(connected_on) == 1 and (connected_on[0] == threading.get_ident()) is platform.inline


async def test_relate_open_cancelled_after_connecting_closes_the_connection(tmp_path, monkeypatch, platform):
    """`open()` cancelled after relate.connect has returned but before the connection reached the
    awaiting task: the connection is closed, by the owning thread (natively, which then stops) or on
    the caller's thread (inline)."""
    import relate

    opened = _Opened()

    def undelivered(future):  # waits for the connection to be made, then never hands it over
        concurrent.futures.wait([future])
        return asyncio.get_running_loop().create_future()

    with monkeypatch.context() as patch:
        patch.setattr(relate, "connect", lambda *args, **kwargs: opened)
        patch.setattr(asyncio, "wrap_future", undelivered)
        task = asyncio.create_task(RelateStore.open(tmp_path / "made.rl"))
        await asyncio.sleep(0)  # the task runs up to its wait for the connection
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert opened.closed.is_set()  # natively, shut down with waiting: the close has run
    assert (opened.closed_on == threading.get_ident()) is platform.inline


async def _probe_ids(path) -> list[str]:
    store = await RelateStore.open(path)
    try:
        return [row["id"] for row in await store.read("MATCH (n:Probe) RETURN n.id AS id ORDER BY id", {})]
    finally:
        await store.close()


async def test_relate_a_committed_batch_whose_autocommit_cannot_be_restored_raises_committed_and_breaks_the_store(
        tmp_path, platform):
    """The caller can tell that the batch was committed, so it is not applied again even when the
    failure is marked retryable; every later call refuses, so no later write is acknowledged and lost."""
    store = await RelateStore.open(tmp_path / "committed.rl")
    _restore_fails(store, _Conflict(retryable=True))
    try:
        with pytest.raises(StoreError, match="the batch was committed.*could not be returned to autocommit") as raised:
            await store.write_batch([("CREATE (:Probe {id: 'b'})", {})])
        assert raised.value.committed is True and isinstance(raised.value.__cause__, _Conflict)
        with pytest.raises(StoreError, match="could not be returned to autocommit; close the store") as refused:
            await store.write("CREATE (:Probe {id: 'w'})", {})
        assert refused.value.committed is False and isinstance(refused.value.__cause__, _Conflict)
        with pytest.raises(StoreError, match="could not be returned to autocommit"):
            await store.read("RETURN 1 AS x", {})
    finally:
        await store.close()
    assert store._conn.closed  # close() closes a broken store's connection
    assert await _probe_ids(tmp_path / "committed.rl") == ["b"]


async def test_memory_passes_on_a_committed_store_error_and_the_messages_are_stored(tmp_path):
    """remember() does not turn the committed write into a retry or a
    successful return; the same StoreError reaches its caller, and reopening proves the write stored."""
    store = await RelateStore.open(tmp_path / "remember-committed.rl")
    memory = Memory(store)
    await memory.setup()
    _restore_fails(store, _Conflict(retryable=True))
    try:
        with pytest.raises(StoreError, match="the batch was committed") as raised:
            await memory.remember(Scope("u1", conversation_id="c1"), [
                {"id": "m1", "role": "user", "content": "stored before the failure"},
            ])
        assert raised.value.committed is True
    finally:
        await memory.close()
    reopened = await RelateStore.open(tmp_path / "remember-committed.rl")
    try:
        assert await reopened.read("MATCH (m:Message {id: 'm1'}) RETURN m.content AS content", {}) == [
            {"content": "stored before the failure"},
        ]
    finally:
        await reopened.close()


async def test_relate_a_rolled_back_batch_whose_autocommit_cannot_be_restored_raises_its_own_error(tmp_path,
                                                                                                   platform):
    """The caller sees the batch's own error, not the autocommit failure, with a note saying the
    store is broken; it is not retried; every later call refuses."""
    store = await RelateStore.open(tmp_path / "rolled-back.rl")
    _restore_fails(store, _Conflict(retryable=True))
    try:
        with pytest.raises(Exception, match="(?i)syntax|invalid|mismatched|expected") as raised:
            await store.write_batch([("CREATE (:Probe {id: 'x'})", {}), ("MATCH (n RETURN n", {})])
        assert not isinstance(raised.value, (StoreError, _Conflict))
        assert any("could not then be returned to autocommit" in note for note in raised.value.__notes__)
        with pytest.raises(StoreError, match="could not be returned to autocommit"):
            await store.write("CREATE (:Probe {id: 'w'})", {})
    finally:
        await store.close()
    assert store._conn.closed
    assert await _probe_ids(tmp_path / "rolled-back.rl") == []


# --- Natively: one owner thread ----------------------------------------------------------------


async def test_relate_open_does_not_block_the_event_loop(tmp_path, monkeypatch):
    import relate

    real_connect = relate.connect

    def slow_connect(*args, **kwargs):
        time.sleep(0.3)  # a long file open and recovery
        return real_connect(*args, **kwargs)

    monkeypatch.setattr(relate, "connect", slow_connect)
    ticks = 0

    async def ticker():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    task = asyncio.create_task(ticker())
    try:
        store = await RelateStore.open(tmp_path / "slow.rl")
    finally:
        task.cancel()
    try:
        assert ticks >= 10
        assert await store.read("RETURN 1 AS x", {}) == [{"x": 1}]
    finally:
        await store.close()


async def test_relate_open_cancelled_while_connecting_does_not_wait_and_closes_what_opens(tmp_path, monkeypatch):
    """`open()` cancelled while relate.connect still runs returns to the event loop at once; the
    owner thread then closes the connection that connect opens, and stops. (Inline, connect has
    finished before a cancel can arrive.)"""
    import relate

    release, opened = threading.Event(), _Opened()

    def slow_connect(*args, **kwargs):
        release.wait(5)
        return opened

    monkeypatch.setattr(relate, "connect", slow_connect)
    task = asyncio.create_task(RelateStore.open(tmp_path / "slow.rl"))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 1)  # does not wait for connect
    assert not opened.closed.is_set()
    release.set()
    assert await asyncio.to_thread(opened.closed.wait, 5)


async def test_relate_runs_every_call_on_one_owner_thread(tmp_path):
    store = RelateStore(tmp_path / "owner.rl")
    try:
        seen = set()

        def where():
            seen.add(threading.get_ident())

        await asyncio.gather(*(store._retrying(where) for _ in range(10)))
        assert len(seen) == 1 and threading.get_ident() not in seen
    finally:
        await store.close()


# --- Where no thread can be started: the caller's thread ---------------------------------------


@BOTH_CONSTRUCTORS
async def test_relate_on_pyodide_runs_every_call_on_the_callers_thread(tmp_path, pyodide, relate_calls, conflicts,
                                                                       construct):
    """The store opens, reads, writes, runs batches, retries and closes on the caller's own thread,
    one call at a time, with the same statements; it starts no thread (which would raise)."""
    store = await construct(tmp_path / "pyodide.rl")
    await store.write("MERGE (n:Probe {id: 'a', userId: 'u1'})", {})
    await store.write_batch([("MERGE (n:Probe {id: 'b', userId: 'u1'})", {}), ("MERGE (n:Probe {id: 'c'})", {})])
    with pytest.raises(Exception, match="(?i)syntax|invalid|mismatched|expected"):
        await store.write_batch([("MERGE (n:Probe {id: 'd'})", {}), ("MATCH (n RETURN n", {})])
    conflicts.pending = 2
    await store.write("MERGE (n:Probe {id: 'e'})", {})
    await asyncio.gather(*(store.write("MERGE (n:Probe {id: $id})", {"id": f"g{i}"}) for i in range(3)))
    mine = scoped(f"MATCH (n:Probe) WHERE {in_user('n')} RETURN n.id AS id ORDER BY id")
    assert await store.read(mine, {"userId": "u1"}) == [{"id": "a"}, {"id": "b"}]
    await store.close()
    with pytest.raises(StoreError, match="is closed"):
        await store.read("RETURN 1 AS x", {})
    await store.close()  # closing twice is harmless

    assert relate_calls.names() == [
        "connect",
        "execute",  # write
        "execute", "execute", "commit", "commit",  # a batch; relate-db commits again on returning to autocommit
        "execute", "execute", "rollback", "commit",  # a batch that fails at its second statement
        "execute", "execute", "execute",  # a write retried twice
        "execute", "execute", "execute",  # three writes gathered
        "execute",  # the scoped read, bound for its parameters
        "close",
    ]
    assert relate_calls.calls[-2].args[0] == "MATCH (n:Probe) WHERE (n.userId = $userId) RETURN n.id AS id ORDER BY id"
    assert relate_calls.threads() == {threading.get_ident()}
    reopened = await RelateStore.open(tmp_path / "pyodide.rl")
    try:
        found = await reopened.read("MATCH (n:Probe) RETURN n.id AS id ORDER BY id", {})
        assert found == [{"id": "a"}, {"id": "b"}, {"id": "c"}, {"id": "e"},
                         {"id": "g0"}, {"id": "g1"}, {"id": "g2"}]  # nothing of the failed batch
    finally:
        await reopened.close()


@BOTH_CONSTRUCTORS
async def test_relate_on_pyodide_a_read_only_open_refuses_writes_on_the_callers_thread(tmp_path, pyodide,
                                                                                       relate_calls, construct):
    path = tmp_path / "read-only.rl"
    writer = await RelateStore.open(path)
    await writer.write("MERGE (n:Probe {id: 'a'})", {})
    await writer.close()
    relate_calls.calls.clear()

    store = await construct(path, read_only=True)
    assert store.read_only is True and store.fulltext_limits(2) == (1024, 1024)
    with pytest.raises(ReadOnlyError):
        await store.write("MERGE (n:Probe {id: 'b'})", {})
    with pytest.raises(ReadOnlyError):
        await store.write_batch([("MERGE (n:Probe {id: 'b'})", {})])
    with pytest.raises(Exception) as refused:  # the engine refuses a write sent through read()
        await store.read("CREATE (n:Probe {id: 'c'}) RETURN n.id AS id", {})
    assert not isinstance(refused.value, (StoreError, ReadOnlyError))
    assert await store.read("MATCH (n:Probe) RETURN n.id AS id", {}) == [{"id": "a"}]
    await store.close()

    # The refused writes sent nothing; the engine's refusal was sent and failed.
    assert relate_calls.names() == ["connect", "execute", "execute", "close"]
    assert relate_calls.threads() == {threading.get_ident()}
