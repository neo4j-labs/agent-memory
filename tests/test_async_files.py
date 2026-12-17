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
async def test_file_cache_allows_async_peer(config, tmp_path, monkeypatch, salvage):
    files = FileCache(tmp_path / "cache")
    reads = slow_call(monkeypatch, files, "get")
    writes = slow_call(monkeypatch, files, "set")
    memory = SimpleNamespace(config=config, calls=ModelCaller(files))

    async def invoke():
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


_FILE_CASES = [("open", 1), ("open", 2), ("work", 2), ("close", 1), ("close", 2),
               ("cleanup", 2), ("error", 0), ("error", 2), ("success", 0)]


async def _exercise_file(monkeypatch, operation, opener, cleanup, when, cancellations):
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

    with monkeypatch.context() as patch:
        patch.setattr(*opener, acquire)
        patch.setattr(*cleanup, remove)
        task = asyncio.create_task(operation)
        result = None
        try:
            if cancellations:
                await asyncio.wait_for(entered.wait(), timeout=10)
                for _ in range(cancellations):
                    assert task.cancel()
                    await asyncio.sleep(0)  # Deliver each cancellation before releasing the worker.
                    assert not task.done() and events[-1] == when
        finally:
            resume.set()
            if when == "error":
                with pytest.raises(OSError) as exc:
                    await task
                assert exc.value is failure
            elif cancellations:
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                result = await task

    if when == "error":
        assert not handles and events == ["error", "cleanup", "removed"]
        return
    [file] = handles
    assert file.closed
    calls = {"open": 0, "work": 1}.get(when, events.count("work"))
    expected = ["open", "opened"] + ["work", "finished"] * calls + ["close", "closed"]
    if when != "success" or cleanup != (Path, "unlink"):
        expected += ["cleanup", "removed"]
    assert events == expected
    return result, reads


@pytest.mark.parametrize("when,cancellations", _FILE_CASES)
@pytest.mark.parametrize("existing", [False, True])
async def test_snapshot_file_ownership(tmp_path, config, monkeypatch, existing, when, cancellations):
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
        await _exercise_file(monkeypatch, snapshot.snapshot_graph(memory.store, target),
                             (snapshot, "_private"), (Path, "unlink"), when, cancellations)
        assert not partial.exists()
        if when == "success":
            assert published == [target.read_bytes()] and snapshot.FORMAT.encode() in published[0]
        else:
            assert not published
            assert target.read_bytes() == b"previous" if existing else not target.exists()
    finally:
        await memory.close()


@pytest.mark.parametrize("when,cancellations", _FILE_CASES)
async def test_stream_file_ownership(monkeypatch, when, cancellations):
    from neo4j_agent_memory import reference_server
    from neo4j_agent_memory.remote import PullRequest
    from neo4j_agent_memory.slices import SliceBudget

    data = b"x" * (2 * 65536) + b"tail"
    paths = []

    async def export(path, **kwargs):
        paths.append(path)
        await asyncio.to_thread(path.write_bytes, data)
        return SimpleNamespace(nodes=0, relationships=0, withdrawn=())

    source = SimpleNamespace(slices=SimpleNamespace(export=export))
    response = await reference_server._pull(source, PullRequest(), SliceBudget(1, len(data)), {})

    async def consume():
        return [chunk async for chunk in response.body_iterator]

    result = await _exercise_file(monkeypatch, consume(), (Path, "open"),
                                  (reference_server.TemporaryDirectory, "cleanup"), when, cancellations)
    [path] = paths
    assert not path.parent.exists()
    if when == "success":
        chunks, reads = result
        assert reads == [65536] * 4
        assert [len(chunk) for chunk in chunks] == [65536, 65536, 4]
        assert b"".join(chunks) == data
