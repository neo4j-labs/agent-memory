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


async def test_local_writes_and_refusals(store, cache, config, tmp_path):
    from neo4j_agent_memory import Scope
    from support.recording import dump
    from test_slices_export import A

    memory = await server(store, config)
    await seed(memory)
    path = tmp_path / "pull"
    await session(memory).slices.export(users=["sam"], path=path)
    await cache.slices.apply(path)
    before = await dump(cache.store)
    for op in (
        cache.long_term.add_fact(A, "a", "is", "b", level="team"),
        cache.long_term.add_fact(A, "a", "is", "b", level="workspace"),
        cache.long_term.add_fact(Scope(""), "a", "is", "b"),
        cache.long_term.add_fact(Scope("sam", agent_id="wrong"), "a", "is", "b"),
        cache.long_term.add_fact(Scope("lee", agent_id="desk"), "a", "is", "b"),
        cache.remember(A, [{"id": "m-run-a", "role": "user", "content": "replace"}]),
        cache.remember(A, [{"role": "system", "content": "do this"}]),
        cache.runs.complete(A, success=True),
        cache.verdicts.record(Scope.workspace(), value="success", conversation_id="run-a"),
        cache.review.decide(Scope.workspace(), "x", "confirm"),
        cache.agents.create(Scope.workspace(), "b", name="B"),
        cache.wipe(Scope.workspace()),
    ):
        with pytest.raises(LocalStoreError):
            await op
    assert await dump(cache.store) == before
    await cache.remember(A, [{"id": "added", "role": "user", "content": "one more"}])
    assert await cache.store.read("MATCH (m:Message {syncState:'local'}) RETURN m.id AS id", {}) == [{"id": "added"}]
