"""The server can be either engine. The local one is always embedded Relate."""

from datetime import timedelta

import pytest

from neo4j_agent_memory import LocalStoreError, Memory
from neo4j_agent_memory.stores.relate_store import RelateStore
from neo4j_agent_memory.slices import record
from test_slices_export import NOW, seed, server, session


@pytest.fixture
async def cache(config, tmp_path):
    store = await RelateStore.open(tmp_path / "local.rl")
    memory = Memory(store, config=config.with_values({"agents.enabled": True, "local.enabled": True}), clock=lambda: NOW)
    await memory.setup()
    try:
        yield memory
    finally:
        await memory.close()


async def test_refresh(store, cache, config, tmp_path):
    now = NOW
    memory = await server(store, config, clock=lambda: now)
    entity = await seed(memory)
    path = tmp_path / "pull"
    info = await session(memory).slices.export(users=["sam"], path=path)
    content = path.read_bytes()
    assert await cache.slices.apply(path) == info
    assert not path.exists()
    assert (await record(cache))["origin"] == memory.origin != cache.origin
    path.write_bytes(content)
    with pytest.raises(LocalStoreError):
        await cache.slices.apply(path)
    assert path.exists()
    now += timedelta(minutes=1)
    await session(memory).slices.export(path=path)
    await cache.slices.apply(path)
    assert not await cache.store.read("MATCH (n:Message) RETURN n.id", {})
    assert await cache.store.read("MATCH (n:Entity) RETURN n.id AS id", {}) == [{"id": entity.id}]
