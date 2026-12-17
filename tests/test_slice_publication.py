"""Publish named slices under erasure guards and join workers before releasing them."""

import asyncio
import os
from types import SimpleNamespace

import pytest

from neo4j_agent_memory import (
    ConflictError, Grant, Memory, Principal, ReadOnlyError, Scope, StoreError, VisibilityError,
    _slice_export, _slice_format, _slice_queries as S, queries as Q,
)
from neo4j_agent_memory._slice_format import read
from neo4j_agent_memory.slices import SliceBudget, read_info
from neo4j_agent_memory.spaces import grants_user_agent
from support.recording import RecordingStore
from support.scale_metrics import MeteredStore
from support.sync_cases import A, NOW, local_cache, server, session


async def test_user_erasure_during_selection_never_publishes_stale_bytes(store, config, tmp_path, monkeypatch):
    from neo4j_agent_memory._slice_export import _Selection

    memory = await server(store, config.with_values({"forget.batch_nodes": 10}))
    await memory.remember(A, [{"role": "user", "content": "private text"}])
    select = _Selection.select

    async def erase_before_publish(selection, **kwargs):
        await select(selection, **kwargs)
        assert any(label == "Message" for label, _ in selection.nodes)
        # A batched job can finish between two reads of the same export.
        await memory.forget(Scope("sam"))

    monkeypatch.setattr(_Selection, "select", erase_before_publish)
    path = tmp_path / "interrupted"
    with pytest.raises(VisibilityError, match="erasure"):
        await session(memory).slices.export(path=path, users=["sam"])
    assert not path.exists()


async def _sam_job(store):
    rows = await store.read(Q.FORGET_WRITE_ADMISSION, {"jobId": "forget:sam"})
    return rows[0] if rows else None


def _before_encoding(patch, store, path, checkpoint):
    loop = asyncio.get_running_loop()
    encode = _slice_format.encoded

    def encode_header(row):
        if row.get("format") == _slice_format.FORMAT:
            asyncio.run_coroutine_threadsafe(checkpoint(), loop).result(timeout=90)
        return encode(row)

    patch.setattr(_slice_format, "encoded", encode_header)


def _after_selection(patch, store, path, checkpoint):
    select = _slice_export._Selection.select

    async def pause_selection(selection, **kwargs):
        records = await select(selection, **kwargs)
        assert "synthetic secret" in repr(records)
        await checkpoint()
        return records

    patch.setattr(_slice_export._Selection, "select", pause_selection)


@pytest.fixture
async def erasure_export(store, config, tmp_path):
    source = await server(store, config)
    peer = await server(store, config.with_values({"forget.batch_nodes": 2}))
    return source, peer, tmp_path / "out" / "slice"


async def _refused_export(source, path, monkeypatch, intercept, previous, erase):
    if previous is not None:
        path.parent.mkdir()
        path.write_bytes(previous)
    await source.remember(A, [{"role": "user", "content": "synthetic secret"}])
    entered = False

    async def intervene():
        nonlocal entered
        assert not entered and source._flush_lock().locked() and source._forget._flushes
        entered = True
        await erase()

    export = session(source).slices.export
    with monkeypatch.context() as patch:
        intercept(patch, source.store, path, intervene)
        with pytest.raises(VisibilityError, match="erasure"):
            await export(users=["sam"], path=path)
    assert entered
    assert (path.read_bytes() if path.exists() else None) == previous
    assert not path.parent.exists() or set(path.parent.iterdir()) <= {path}
    return export


async def _assert_successful_retry(source, export, path, config, tmp_path):
    await source.remember(A, [{"role": "user", "content": "fresh text"}])
    info = await export(users=["sam"], path=path)
    assert read_info(path) == info and info.erasures == 1
    assert read(path)[0]["version"] == 1
    text = path.read_text()
    assert "fresh text" in text and "synthetic secret" not in text
    assert "generation" not in text.lower() and "publishers" not in text
    cache = await local_cache(config, tmp_path / "retry.rl")
    try:
        assert await cache.slices.apply(path) == info
    finally:
        await cache.close()


@pytest.mark.parametrize("intercept,previous,prior_generation", [
    pytest.param(_before_encoding, b"previous\x00file", 0, id="encoding"),
    pytest.param(_after_selection, None, 1, id="selection"),
])
async def test_peer_erasure_prevents_publication(
    erasure_export, config, tmp_path, monkeypatch, intercept, previous, prior_generation,
):
    source, peer, path = erasure_export
    assert await _sam_job(peer.store) is None
    if prior_generation:
        await peer.forget(Scope("sam"))
        assert await _sam_job(peer.store) == dict(erasedAt=NOW, generation=prior_generation, nextStatement=None)

    async def erase():
        await peer.forget(Scope("sam"))
        assert await _sam_job(peer.store) == dict(erasedAt=NOW, generation=prior_generation + 1, nextStatement=None)

    export = await _refused_export(source, path, monkeypatch, intercept, previous, erase)
    await _assert_successful_retry(source, export, path, config, tmp_path)


async def test_pending_peer_erasure_blocks_retry_until_completion(erasure_export, config, tmp_path, monkeypatch):
    source, peer, path = erasure_export
    assert await _sam_job(peer.store) is None

    async def start():
        await peer._forget.start_erasure("sam", dict(at=NOW, reason="user_request", by=None, by_kind=None))
        assert await _sam_job(peer.store) == dict(erasedAt=None, generation=1, nextStatement=0)

    export = await _refused_export(source, path, monkeypatch, _before_encoding, b"previous\x00file", start)
    with pytest.raises(VisibilityError, match="pending"):
        await export(users=["sam"], path=path)
    await peer.forget(Scope("sam"))
    await _assert_successful_retry(source, export, path, config, tmp_path)


async def _publishers(store, user="sam"):
    rows = await store.read("MATCH (p:PipelineMeta {id:$id, workspaceId:''}) RETURN p.publishers AS tokens",
                            {"id": "publishing:forget:" + user})
    return rows[0]["tokens"] if rows else []


async def test_publication_precedes_peer_admission(store, config, tmp_path, monkeypatch):
    source = await server(MeteredStore(store), config)
    ordinary = await server(store, config)
    wrapped = await server(RecordingStore(store), config.with_values({"forget.batch_nodes": None}))
    await source.remember(A, [{"role": "user", "content": "published first"}])
    loop = asyncio.get_running_loop()
    path = tmp_path / "out" / "slice"
    calls = []

    async def attempt(token):
        assert source._flush_lock().locked() and source._forget._flushes
        for peer, user in ((ordinary, "lee"), (wrapped, "sam")):
            assert await _publishers(store, user) == [token]
            with pytest.raises(ConflictError, match="Retry erasure"):
                await peer.forget(Scope(user))
            assert not await store.read(Q.FORGET_WRITE_ADMISSION, {"jobId": "forget:" + user})
        await wrapped.forget(Scope("unrelated"))
        assert await store.read(Q.FORGET_WRITE_ADMISSION, {"jobId": "forget:unrelated"})
        # A second publisher can register and release without clearing ours.
        await session(ordinary).slices.export(users=["sam"], path=tmp_path / "second")
        assert await _publishers(store) == [token]

    def replace(temp, target):
        if target == path:
            assert temp.stat().st_mode & 0o777 == 0o600 and not path.exists()
            assert "published first" in temp.read_text()
            calls.append(read_info(temp).slice_id)
            asyncio.run_coroutine_threadsafe(attempt(calls[-1]), loop).result(timeout=90)
        return os.replace(temp, target)

    monkeypatch.setattr(_slice_export, "os", SimpleNamespace(replace=replace))
    grants = grants_user_agent("sam", "desk") + (Grant("user:lee", "write"),)
    info = await source.slices.export("desk", principal=Principal("desk", "agent"), grants=grants,
                                      users=["lee", "sam", "sam"], path=path)
    assert calls == [info.slice_id] and read_info(path) == info and info.users == ("lee", "sam")
    assert list(path.parent.iterdir()) == [path]
    assert not await _publishers(store) and not await _publishers(store, "lee")
    await ordinary.forget(Scope("sam"))
    assert await _sam_job(store) == dict(erasedAt=NOW, generation=1, nextStatement=None)


@pytest.fixture
async def publication(store, config, tmp_path):
    source = await server(store, config)
    path = tmp_path / "out" / "slice"
    path.parent.mkdir()
    path.write_bytes(b"previous")
    yield source, path
    assert not source._flush_lock().locked() and not source._forget._flushes
    assert not await _publishers(store) and list(path.parent.iterdir()) == [path]


def _before_replace(patch, store, path, checkpoint):
    loop = asyncio.get_running_loop()

    def replace(temp, target):
        assert target == path
        asyncio.run_coroutine_threadsafe(checkpoint(), loop).result(timeout=90)
        os.replace(temp, target)

    patch.setattr(_slice_export, "os", SimpleNamespace(replace=replace))


def _after_registration(patch, store, path, checkpoint):
    guarded = store.write_guarded

    async def register(guards, ops):
        await guarded(guards, ops)
        if ops[0][0] == S.MARK:
            await checkpoint()

    patch.setattr(store, "write_guarded", register)


def _before_release(patch, store, path, checkpoint):
    batch = store.write_batch

    async def release(ops):
        if ops[0][0] == S.RELEASE:
            assert read_info(path).complete
            await checkpoint()
        await batch(ops)

    patch.setattr(store, "write_batch", release)


@pytest.mark.parametrize("intercept,marked", [
    pytest.param(_before_encoding, False, id="write_error"),
    pytest.param(_before_replace, True, id="replace_error"),
])
async def test_publication_io_failure(publication, store, monkeypatch, intercept, marked):
    source, path = publication
    failure = OSError("publication failed")

    async def fail():
        assert bool(await _publishers(store)) is marked
        raise failure

    intercept(monkeypatch, store, path, fail)
    with pytest.raises(OSError) as exc:
        await session(source).slices.export(users=["sam"], path=path)
    assert exc.value is failure
    assert path.read_bytes() == b"previous"


@pytest.mark.parametrize("intercept,marked,published", [
    pytest.param(_before_encoding, False, False, id="encode"),
    pytest.param(_after_registration, True, False, id="register"),
    pytest.param(_before_replace, True, True, id="replace"),
    pytest.param(_before_release, True, True, id="release"),
])
async def test_publication_joins_workers(publication, store, config, monkeypatch, intercept, marked, published):
    source, path = publication
    peer = await server(store, config)
    loop = asyncio.get_running_loop()
    entered, resume = asyncio.Event(), asyncio.Event()

    async def pause():
        assert not entered.is_set()
        entered.set()
        await resume.wait()

    intercept(monkeypatch, store, path, pause)
    task = asyncio.create_task(session(source).slices.export(users=["sam"], path=path))
    try:
        await asyncio.wait_for(entered.wait(), timeout=30)
        for _ in range(2):
            assert task.cancel()
            # A loop barrier lets the task receive each cancellation separately.
            tick = loop.create_future()
            loop.call_soon(tick.set_result, None)
            await tick
            assert not task.done() and source._flush_lock().locked() and source._forget._flushes
        assert bool(await _publishers(store)) is marked
        if marked:
            with pytest.raises(ConflictError):
                await peer.forget(Scope("sam"))
    finally:
        resume.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    if published:
        assert read_info(path).complete
    else:
        assert path.read_bytes() == b"previous"


async def _assert_stranded_marker(memory, error, token, tmp_path):
    from neo4j_agent_memory import engine
    from neo4j_agent_memory.snapshot import snapshot_graph

    assert token in error.__notes__[0]
    assert await engine.reclaim(memory) == 0
    snapshot = tmp_path / "snapshot"
    await snapshot_graph(memory.store, snapshot)
    assert token not in snapshot.read_text()


async def _assert_marker_recovery(memory, token):
    store = memory.store
    jobs = [{"id": "forget:sam"}]
    await store.write(S.RELEASE, {"jobs": jobs, "token": "wrong"})
    assert await _publishers(store) == [token]
    with pytest.raises(ConflictError):
        await memory.forget(Scope("sam"))
    # Publisher and worker have both stopped. Only its token can be removed.
    await store.write(S.RELEASE, {"jobs": jobs, "token": token})
    await memory.forget(Scope("sam"))
    assert not await _publishers(store) and (await _sam_job(store))["generation"] == 1


async def test_stranded_marker_after_lost_acknowledgement_survives_reset(store, config, tmp_path, monkeypatch):
    memory = await server(store, config)
    path = tmp_path / "out" / "slice"

    async def lose_acknowledgement():
        raise StoreError("commit acknowledgement lost", committed=True)

    with monkeypatch.context() as patch:
        _after_registration(patch, store, path, lose_acknowledgement)
        with pytest.raises(StoreError, match="commit acknowledgement lost") as exc:
            await session(memory).slices.export(path=path, users=["sam"])
    [token] = await _publishers(store)
    assert exc.value.committed and not list(path.parent.iterdir())
    await _assert_stranded_marker(memory, exc.value, token, tmp_path)
    await memory.reset()
    await memory.setup()
    await _assert_marker_recovery(memory, token)


async def test_stranded_marker_after_failed_release_survives_wipe(store, config, tmp_path, monkeypatch):
    memory = await server(store, config)
    path = tmp_path / "out" / "slice"

    async def fail_release():
        raise StoreError("failed to release marker")

    with monkeypatch.context() as patch:
        _before_release(patch, store, path, fail_release)
        with pytest.raises(StoreError, match="failed to release marker") as exc:
            await session(memory).slices.export(path=path, users=["sam"])
    [token] = await _publishers(store)
    assert read_info(path).slice_id == token and list(path.parent.iterdir()) == [path]
    await _assert_stranded_marker(memory, exc.value, token, tmp_path)
    await memory.wipe(Scope.workspace(), keep_workbench=False)
    await _assert_marker_recovery(memory, token)


@pytest.mark.parametrize("change", ["origin", "last_chunk"])
async def test_publication_validates_all_guards_before_marking(store, config, tmp_path, monkeypatch, change):
    memory = await server(store, config)
    peer = await server(store, config)
    guarded = store.write_guarded
    path = tmp_path / "out" / "slice"
    users = [f"u{i}" for i in range(1000)] + ["sam"]

    async def intervene(guards, ops):
        if ops[0][0] == S.MARK:
            assert [len(p["jobs"]) for _, p in guards[1:]] == [1000, 1]
            if change == "origin":
                await store.write("MATCH (o:PipelineMeta {id:'store', workspaceId:''}) DELETE o", {})
            else:
                await peer._forget.start_erasure("sam", dict(at=NOW, reason="user_request", by=None, by_kind=None))
        await guarded(guards, ops)

    monkeypatch.setattr(store, "write_guarded", intervene)
    grants = grants_user_agent("sam", "desk") + (Grant("user:*", "write"),)
    with pytest.raises(VisibilityError):
        await session(memory, grants).slices.export(path=path, users=users, budget=SliceBudget(0, 0))
    assert not list(path.parent.iterdir())
    assert not await _publishers(store, users[0]) and not await _publishers(store)


async def test_named_export_requires_writable_guarded_store(store, config, tmp_path):
    source = await server(store, config)
    wrapped = MeteredStore(store)
    wrapped.read_only = True
    path = tmp_path / "out" / "slice"
    for memory, error in (
        (Memory(store, config=source.config, read_only=True), ReadOnlyError),
        (Memory(wrapped, config=source.config), ReadOnlyError),
        (Memory(RecordingStore(store), config=source.config), StoreError),
    ):
        await memory.setup()
        with pytest.raises(error):
            await session(memory).slices.export(path=path, users=["sam"])
        assert not path.parent.exists()
        result = await session(memory).slices.export(path=tmp_path / "unnamed")
        assert result.complete and not result.users
