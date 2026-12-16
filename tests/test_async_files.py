"""A file operation can wait for an async peer without blocking the loop."""

import asyncio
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
