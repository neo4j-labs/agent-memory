"""Recovering the same store must keep the cache deadline and delivery history."""

from contextlib import asynccontextmanager
from datetime import timedelta

import pytest

from neo4j_agent_memory import LocalStoreError, Memory, Scope, SnapshotError, forgetting, keys
from neo4j_agent_memory.outbox import apply, entries
from neo4j_agent_memory.remote import Ack
from neo4j_agent_memory.slices import record
from neo4j_agent_memory.snapshot import restore_graph, snapshot_graph
from neo4j_agent_memory.stores import RelateStore
from support.recording import RecordingStore, dump
from support.sync_cases import RUN, pair
from support.sync_cases import AGENT, GRANTS, event
from support.sync_cases import NOW, server


@asynccontextmanager
async def recovered(memory, path, clock):
    await snapshot_graph(memory.store, path)
    target = Memory(await RelateStore.open(path.with_suffix(".rl")), config=memory.config, clock=clock)
    try:
        await target.setup()
        await restore_graph(target.store, path)
        await target.setup()
        assert target.origin == memory.origin
        yield target
    finally:
        await target.close()


async def test_cache_recovers_access_expiry_and_journal_order(pair, tmp_path, monkeypatch):
    from neo4j_agent_memory import snapshot

    monkeypatch.setattr(snapshot, "BATCH", 1)
    cache, source, peer = pair
    await source.short_term.add_message(RUN, "assistant", "Welcome")
    await cache.slices.pull(peer, users=["sam"])
    await cache.short_term.add_message(RUN, "user", "Delivered")
    # The first journal entry goes away, but its number must never be reused.
    info = await cache.slices.pull(peer, users=["sam"])
    await cache.short_term.add_message(RUN, "user", "Pending")
    [pending] = await entries(cache, ["pending"])
    assert pending.seq == 2
    now = info.issued_at + timedelta(minutes=1)
    async with recovered(cache, tmp_path / "cache-backup.jsonl", lambda: now) as restored:
        assert await record(restored) == await record(cache)
        run = await restored.short_term.get_conversation(RUN)
        assert [m.content for m in run.messages] == ["Welcome", "Delivered", "Pending"]
        with pytest.raises(LocalStoreError):
            await restored.short_term.add_message(Scope("lee", "other", agent_id="desk"), "user", "forbidden")
        await restored.short_term.add_message(RUN, "user", "More")
        first, second = await entries(restored, ["pending"])
        assert first == pending and second.seq == 3
        now = info.expires_at
        with pytest.raises(LocalStoreError, match="expired"):
            await restored.short_term.get_conversation(RUN)
        assert (await record(restored))["expired"]
        assert not await restored.store.read("MATCH (n {syncState:'pulled'}) RETURN n.id", {})
        assert await entries(restored, ["pending"]) == [first, second]
        # A persisted expiration must survive recovery even if the new clock is behind.
        async with recovered(restored, tmp_path / "expired.jsonl", lambda: info.issued_at) as expired:
            with pytest.raises(LocalStoreError, match="expired"):
                await expired.short_term.get_conversation(RUN)


async def test_server_recovers_only_durable_receipts_and_refuses_changed_replays(store, config, tmp_path):
    memory = await server(store, config)
    request = event(1)
    assert await apply(memory, AGENT, GRANTS, [request]) == [Ack(request.id, "applied")]
    query = ("MATCH (p:PipelineMeta) WHERE p.id STARTS WITH 'replay:' "
             "RETURN properties(p) AS receipt")
    [expected] = await store.read(query, {})
    assert set(expected["receipt"]) == {"id", "workspaceId", "digest"}
    # Do not copy extra properties, an unrelated workspace's records or live claims.
    await store.write("MATCH (p:PipelineMeta) WHERE p.id STARTS WITH 'replay:' "
                      "SET p.payload='private-payload', p.leaseHolder='running', p.leaseUntil=$until "
                      "CREATE (:PipelineMeta {id:'replay:other', workspaceId:'other', digest:'outside'})",
                      {"until": NOW + timedelta(minutes=1)})
    path = tmp_path / "server.jsonl"
    async with recovered(memory, path, lambda: NOW) as restored:
        assert await restored.store.read(query, {}) == [expected]
        assert not any(key in path.read_text() for key in ("private-payload", "leaseHolder", "leaseUntil", "outside"))
        before = await dump(restored.store)
        assert await apply(restored, AGENT, GRANTS, [request]) == [Ack(request.id, "duplicate")]
        changed = event(1, content="altered")
        assert await apply(restored, AGENT, GRANTS, [changed]) == [Ack(request.id, "rejected", "invalid")]
        assert await dump(restored.store) == before


@pytest.mark.parametrize("kind", ["tombstone", "withdrawal"])
async def test_cache_with_server_deletion_records_is_refused_before_restore_writes(pair, tmp_path, kind):
    cache, source, peer = pair
    if kind == "tombstone":
        fact = await source.long_term.add_fact(RUN, "Museum", "opens", "daily")
        await source.forget_memory(RUN, fact.identifier, reason="user_request")
    else:
        await forgetting.write_withdrawal(source, identifier=keys.new_identifier(), rev=keys.new_rev(), space="org:")
    info = await cache.slices.pull(peer, users=["sam"])
    assert (info.tombstones if kind == "tombstone" else info.withdrawals) == 1
    assert info.origin == source.origin != cache.origin
    await cache.short_term.add_message(RUN, "user", "Pending local work")
    path = tmp_path / "mixed-origins.jsonl"
    await snapshot_graph(cache.store, path)

    target = Memory(await RelateStore.open(tmp_path / "target.rl"), config=cache.config, clock=lambda: NOW)
    try:
        await target.setup()
        before = await dump(target.store)
        observed = RecordingStore(target.store)
        with pytest.raises(SnapshotError, match="different store origin"):
            await restore_graph(observed, path)
        assert all(call[0] == "read" for call in observed.calls)
        assert await dump(target.store) == before
    finally:
        await target.close()
