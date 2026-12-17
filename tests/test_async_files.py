"""A file operation can wait for an async peer without blocking the loop."""

import asyncio
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from neo4j_agent_memory.model_calls import FileCache, ModelCaller
from neo4j_agent_memory.stores import RelateStore
from neo4j_agent_memory.write.llm import SALVAGE_MARK, metered_call
from support.sync_cases import cache, server, session


def slow_call(monkeypatch, owner, name):
    """Make each call wait for another task on this loop. Inline I/O would time out."""
    loop = asyncio.get_running_loop()
    original = getattr(owner, name)
    seen = []

    async def peer(key):
        seen.append(key)

    def slow(key, *args, **kwargs):
        asyncio.run_coroutine_threadsafe(peer(key), loop).result(timeout=5)
        return original(key, *args, **kwargs)

    monkeypatch.setattr(owner, name, slow)
    return seen


@pytest.mark.parametrize("salvage", [False, True])
@pytest.mark.parametrize("custom", [False, True], ids=["built-in", "custom"])
async def test_file_cache_allows_async_peer(config, tmp_path, monkeypatch, salvage, custom):
    files = FileCache(tmp_path / "cache")
    if custom:  # Only the two synchronous Cache methods are required.
        files = SimpleNamespace(get=files.get, set=files.set)
    reads = slow_call(monkeypatch, files, "get")
    writes = slow_call(monkeypatch, files, "set")
    memory = SimpleNamespace(config=config, calls=ModelCaller(files))

    async def invoke():
        assert fresh, "the second request should hit the cache"
        return SimpleNamespace(content="reply")

    def validate(content, reply):
        return (None, "needs repair") if salvage else (content, None)

    def repair(content, reply):
        return "repaired"

    for fresh in (True, False):
        reply = await metered_call(memory, "extract", "model", {}, invoke, validate, asyncio.Semaphore(1),
                                   salvage=repair if salvage else None)
        assert reply.fresh is fresh
        assert reply.value == ("repaired" if salvage else "reply")
    [key] = writes
    assert key.endswith(SALVAGE_MARK) is salvage
    assert reads.count(key) == 2


async def test_apply_allows_async_peer(cache, config, tmp_path, monkeypatch):
    memory = await server(await RelateStore.open(tmp_path / "source.rl"), config)
    path = tmp_path / "slice"
    try:
        info = await session(memory).slices.export(path=path, users=["sam"])
        with monkeypatch.context() as patch:
            opened = slow_call(patch, Path, "open")
            assert await cache.slices.apply(path) == info
            assert path in opened
        assert not path.exists()
    finally:
        await memory.close()


_REMOVAL = ["cleanup", "removed"]


def _transfer(calls):
    return ["open", "opened"] + ["work", "finished"] * calls + ["close", "closed"]


def _file_cases(completed):
    """Expected outcome and handle events, before the caller's cleanup."""
    return [
        pytest.param("open", 1, asyncio.CancelledError, _transfer(0), id="open-1"),
        pytest.param("open", 2, asyncio.CancelledError, _transfer(0), id="open-2"),
        pytest.param("work", 2, asyncio.CancelledError, _transfer(1), id="work-2"),
        pytest.param("close", 1, asyncio.CancelledError, completed, id="close-1"),
        pytest.param("close", 2, asyncio.CancelledError, completed, id="close-2"),
        pytest.param("cleanup", 2, asyncio.CancelledError, completed, id="cleanup-2"),
        pytest.param("error", 0, OSError, ["error"], id="error-0"),
        pytest.param("error", 2, OSError, ["error"], id="error-2"),
        pytest.param("success", 0, None, completed, id="success-0"),
    ]


def _watch_file(patch, opener, cleanup, when, cancellations):
    """Hold the actual worker at one boundary and observe file use through removal."""
    loop = asyncio.get_running_loop()
    loop_thread = threading.current_thread()
    entered, resume = asyncio.Event(), threading.Event()
    original_open, original_cleanup = getattr(*opener), getattr(*cleanup)
    handles, events, reads = [], [], []
    failure = OSError("open failed")

    def pause(step):
        assert threading.current_thread() is not loop_thread
        events.append(step)
        if step == when and cancellations:
            loop.call_soon_threadsafe(entered.set)
            assert resume.wait(timeout=10)

    def acquire(path, mode):
        if when == "error":
            pause("error")
            raise failure
        file = original_open(path, mode)
        handles.append(file)
        close = file.close
        io = file.read if mode == "rb" else file.write

        def work(value):
            pause("work")
            if mode == "rb":
                reads.append(value)
            result = io(value)
            events.append("finished")
            return result

        def release():
            pause("close")
            close()
            events.append("closed")

        patch.setattr(file, "read" if mode == "rb" else "write", work)
        patch.setattr(file, "close", release)
        pause("open")
        events.append("opened")
        return file

    def remove(*args, **kwargs):
        pause("cleanup")
        result = original_cleanup(*args, **kwargs)
        events.append("removed")
        return result

    async def cancel_at_worker(task):
        await asyncio.wait_for(entered.wait(), timeout=10)
        for _ in range(cancellations):
            assert task.cancel()
            # Deliver each cancellation before the next one or the worker's release.
            tick = loop.create_future()
            loop.call_soon(tick.set_result, None)
            await tick
            assert not task.done() and events[-1] == when

    patch.setattr(*opener, acquire)
    patch.setattr(*cleanup, remove)
    return SimpleNamespace(handles=handles, events=events, reads=reads, failure=failure,
                           cancel=cancel_at_worker, resume=resume.set)


async def _exercise_file(monkeypatch, operation, opener, cleanup, when, cancellations, error):
    with monkeypatch.context() as patch:
        watch = _watch_file(patch, opener, cleanup, when, cancellations)
        task = asyncio.create_task(operation)
        try:
            if cancellations:
                await watch.cancel(task)
        finally:
            watch.resume()
            if error is None:
                await task
            else:
                with pytest.raises(error) as exc:
                    await task
                if error is OSError:
                    assert exc.value is watch.failure
    return watch


def _assert_file(watch, expected):
    assert watch.events == expected
    if "opened" in expected:
        [file] = watch.handles
        assert file.closed
    else:
        assert not watch.handles


# An empty graph writes only the snapshot header.
@pytest.mark.parametrize("when,cancellations,error,events", _file_cases(_transfer(1)))
@pytest.mark.parametrize("existing", [False, True])
async def test_snapshot_file_ownership(tmp_path, config, monkeypatch, existing, when, cancellations, error, events):
    from neo4j_agent_memory import snapshot

    memory = await server(await RelateStore.open(tmp_path / "store.rl"), config)
    target = tmp_path / "snapshot"
    partial = tmp_path / "snapshot.partial"
    if existing:
        target.write_bytes(b"previous")
    replace = snapshot.os.replace
    published = []

    def publish(source, destination):
        assert (source, destination) == (partial, target)
        assert target.read_bytes() == b"previous" if existing else not target.exists()
        if when == "cleanup":
            raise OSError("force partial cleanup")
        published.append(source.read_bytes())
        replace(source, destination)

    monkeypatch.setattr(snapshot.os, "replace", publish)
    try:
        watch = await _exercise_file(monkeypatch, snapshot.snapshot_graph(memory.store, target),
                                     (snapshot, "_private"), (Path, "unlink"), when, cancellations, error)
        assert not partial.exists()
        if error is None:
            _assert_file(watch, events)
            assert published == [target.read_bytes()] and snapshot.FORMAT.encode() in published[0]
        else:
            _assert_file(watch, events + _REMOVAL)
            assert not published
            assert target.read_bytes() == b"previous" if existing else not target.exists()
    finally:
        await memory.close()


async def test_stream_export_failure(monkeypatch):
    from neo4j_agent_memory import reference_server
    from neo4j_agent_memory.remote import PullRequest
    from neo4j_agent_memory.slices import SliceBudget

    created = slow_call(monkeypatch, reference_server.TemporaryDirectory, "__init__")
    removed = slow_call(monkeypatch, reference_server.TemporaryDirectory, "cleanup")
    failure = OSError("export failed")

    async def export(path, **kwargs):
        await asyncio.to_thread(path.write_bytes, b"partial")
        raise failure

    source = SimpleNamespace(slices=SimpleNamespace(export=export))
    with pytest.raises(OSError) as exc:
        await reference_server._pull(source, PullRequest(), SliceBudget(1, 100), {})
    assert exc.value is failure
    [directory] = created
    assert removed == [directory] and not Path(directory.name).exists()


async def _stream_response():
    from neo4j_agent_memory import reference_server
    from neo4j_agent_memory.remote import PullRequest
    from neo4j_agent_memory.slices import SliceBudget

    data = b"x" * (2 * 65536) + b"tail"
    paths, audit = [], {}

    async def export(path, **kwargs):
        paths.append(path)
        await asyncio.to_thread(path.write_bytes, data)
        return SimpleNamespace(nodes=3, relationships=2, withdrawn=("gone",))

    source = SimpleNamespace(slices=SimpleNamespace(export=export))
    response = await reference_server._pull(source, PullRequest(), SliceBudget(3, len(data)), audit)
    assert audit == {"nodes": 3, "relationships": 2, "withdrawn": 1}
    [path] = paths
    return response, path, data


# Three body chunks followed by the EOF read.
@pytest.mark.parametrize("when,cancellations,error,events", _file_cases(_transfer(4)))
async def test_stream_file_ownership(monkeypatch, when, cancellations, error, events):
    from neo4j_agent_memory import reference_server

    response, path, data = await _stream_response()
    messages = []

    async def send(message):
        messages.append(message)

    # ASGI 2.3 propagates an opener's OSError without translating it to ClientDisconnect.
    scope = {"type": "http", "asgi": {"spec_version": "2.3"}}
    watch = await _exercise_file(monkeypatch, response(scope, asyncio.Event().wait, send), (Path, "open"),
                                 (reference_server.TemporaryDirectory, "cleanup"), when, cancellations, error)
    _assert_file(watch, events + _REMOVAL)
    assert not path.parent.exists()
    if error is None:
        start, *body, end = messages
        assert start["type"] == "http.response.start" and start["status"] == 200
        assert dict(start["headers"])[b"content-type"] == b"application/x-ndjson"
        assert all(m["type"] == "http.response.body" and m["more_body"] for m in body)
        assert end == {"type": "http.response.body", "body": b"", "more_body": False}
        chunks = [m["body"] for m in body]
        assert watch.reads == [65536] * 4
        assert [len(chunk) for chunk in chunks] == [65536, 65536, 4]
        assert b"".join(chunks) == data


@pytest.mark.parametrize("phase", ["start", "body"])
@pytest.mark.parametrize("stop", ["cancel", "disconnect", "send_error", "recancel"])
async def test_stream_send_ownership(monkeypatch, phase, stop):
    from starlette.requests import ClientDisconnect

    from neo4j_agent_memory import reference_server

    response, path, data = await _stream_response()
    sending, disconnect, fail = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def send(message):
        if message["type"] == "http.response." + phase:
            if phase == "body":
                assert message["body"] == data[:65536] and message["more_body"]
            sending.set()
            await fail.wait()
            raise OSError("send failed")

    async def receive():
        await disconnect.wait()
        return {"type": "http.disconnect"}

    # Starlette listens for disconnects before ASGI 2.4 and catches failed sends from 2.4.
    version = "2.3" if stop == "disconnect" else "2.4"
    scope = {"type": "http", "asgi": {"spec_version": version}}
    with monkeypatch.context() as patch:
        watch = _watch_file(patch, (Path, "open"), (reference_server.TemporaryDirectory, "cleanup"),
                            "cleanup", 2 if stop == "recancel" else 0)
        task = asyncio.create_task(response(scope, receive, send))
        await asyncio.wait_for(sending.wait(), timeout=10)
        if stop == "disconnect":
            disconnect.set()
            await task
        elif stop == "send_error":
            fail.set()
            with pytest.raises(ClientDisconnect):
                await task
        else:
            assert task.cancel()
            try:
                if stop == "recancel":
                    await watch.cancel(task)
            finally:
                watch.resume()
                with pytest.raises(asyncio.CancelledError):
                    await task

        # Retain the response and its suspended (or unstarted) iterator through these checks.
        assert not path.parent.exists(), (watch.events, [f.closed for f in watch.handles])
        if phase == "start":
            _assert_file(watch, _REMOVAL)
        else:
            _assert_file(watch, _transfer(1) + _REMOVAL)
            assert watch.reads == [65536]
        assert response.status_code == 200
