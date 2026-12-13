"""Relate expiration tests use a controlled clock and never sleep."""

from datetime import timedelta

import pytest

from neo4j_agent_memory import LocalStoreError, Memory, Scope
from neo4j_agent_memory.slices import record
from support.recording import dump
from test_journal import Peer, RUN, offline, send
from test_slices_export import NOW, session


async def test_reopen_purges_acknowledged_and_keeps_ledger(offline, tmp_path):
    cache, source = offline
    await send(cache, "remember", messages=[dict(role="user", content="private")])
    assert (await cache.outbox.push(Peer(source, "applied"))).applied == 1
    await cache.store.write_batch([
        ("CREATE (:Withdrawal {id:'keep-w'}) CREATE (:PipelineMeta {id:'forget:former',workspaceId:''}) "
         "CREATE (:Tombstone {id:'keep-t'}) CREATE (:Statement {id:'derived',identifier:'id-derived',syncState:'derived'})", {}),
    ])
    then = NOW + timedelta(days=7)
    fresh = Memory(cache.store, config=cache.config, clock=lambda: then)
    before = await dump(cache.store)
    then -= timedelta(microseconds=1)
    await fresh.setup()
    assert await dump(cache.store) == before
    then += timedelta(microseconds=1)
    await fresh.setup()
    assert (await record(fresh))["expired"]
    assert not await fresh.store.read("MATCH (n) WHERE n:JournalEntry OR n.syncState IS NOT NULL RETURN n.id", {})
    for label, key in (("Tombstone","keep-t"), ("Withdrawal","keep-w"), ("PipelineMeta","forget:former")):
        assert await fresh.store.read(f"MATCH (t:{label} {{id:$id}}) RETURN t.id", {"id":key})
    for fn in (fresh.context("open", RUN), fresh.lookup(RUN, "x"), fresh.counts(RUN),
               fresh.search("museum", RUN), fresh.short_term.get_conversation(RUN),
               fresh.remember(RUN, [{"role":"user", "content":"no"}])):
        with pytest.raises(LocalStoreError, match="expired"):
            await fn
    source._clock = lambda: then
    path = tmp_path / "fresh"
    await session(source).slices.export(users=["sam"], path=path)
    await fresh.slices.apply(path)
    assert not (await record(fresh)).get("expired")
    assert (await fresh.search("museum", Scope("sam", agent_id="desk"), kinds=["fact"])).hits


async def test_first_read_retries_interrupted_transaction(offline, monkeypatch):
    cache, _ = offline
    now = NOW + timedelta(days=8)
    fresh = Memory(cache.store, config=cache.config, clock=lambda: now)
    before = await dump(cache.store)
    write = fresh.store.write_batch

    async def interrupted(ops):
        await write([*ops[:-1], ("CREATE (:TestFault {id:$missing})", {}), ops[-1]])

    monkeypatch.setattr(fresh.store, "write_batch", interrupted)
    with pytest.raises(Exception, match="missing"):
        await fresh.search("museum", RUN)
    assert await dump(cache.store) == before
    monkeypatch.setattr(fresh.store, "write_batch", write)
    with pytest.raises(LocalStoreError, match="expired"):
        await fresh.search("museum", RUN)
    assert (await record(fresh))["expired"]
    assert not await cache.store.read("MATCH (n {syncState:'pulled'}) RETURN n.id", {})

