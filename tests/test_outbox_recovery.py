"""Delivery can fail after commit. Local forget and refresh must still be recoverable."""

from datetime import timedelta

import pytest

from neo4j_agent_memory import LocalStoreError, Memory, NotFoundError
from neo4j_agent_memory.outbox import entries
from neo4j_agent_memory.slices import record
from neo4j_agent_memory.stores import RelateStore
from support.sync_cases import RUN, pair
from support.sync_cases import NOW


async def test_forget_after_lost_create_reply_survives_restart(pair, tmp_path):
    cache, server, peer = pair
    await cache.slices.pull(peer, users=["sam"])
    item = await cache.long_term.add_fact(RUN, "Museum", "opens", "weekends")
    peer.lose_response = True
    with pytest.raises(ConnectionError):
        await cache.outbox.push(peer)
    assert await server.lookup(RUN, item.identifier)
    await cache.close()
    reopened = Memory(await RelateStore.open(tmp_path / "cache.rl"), config=cache.config, clock=server._clock)
    try:
        await reopened.setup()
        await reopened.forget_memory(RUN, item.identifier, reason="user_request")
        [pending] = await entries(reopened, ["pending"])
        assert pending.op == "forget_memory" and pending.args["identifier"] == item.identifier
        assert "weekends" not in str(pending.args)
        assert await reopened.store.read(
            "MATCH (t:Tombstone) RETURN t.provisionalEntry AS entry", {}) == [{"entry": pending.id}]
        peer.lose_response = False
        info = await reopened.slices.pull(peer, users=["sam"])
        assert info.push_report.applied == 1
        assert not await entries(reopened, ["pending", "applied", "duplicate"])
        for memory in (reopened, server):
            with pytest.raises(NotFoundError):
                await memory.lookup(RUN, item.identifier)
    finally:
        await reopened.close()


async def test_forgetting_a_possibly_delivered_edit_keeps_the_original_child_payload(pair):
    cache, server, peer = pair
    await cache.slices.pull(peer, users=["sam"])
    first = await cache.reasoning.record_decision(RUN, chosen="erase this")
    second = await cache.reasoning.record_decision(RUN, decision_id=first.id, chosen="retain this")
    _, child = await entries(cache, ["pending"])
    peer.lose_response = True
    with pytest.raises(ConnectionError):
        await cache.outbox.push(peer)
    await cache.forget_memory(RUN, first.identifier, rev=first.rev, reason="error")
    surviving, delete = await entries(cache, ["pending"])
    assert surviving == child and delete.op == "forget_memory"
    peer.lose_response = False
    result = await cache.slices.pull(peer, users=["sam"])
    assert (result.push_report.duplicate, result.push_report.applied) == (1, 1)
    [head] = await server.lookup(RUN, second.identifier)
    assert head.rev == second.rev and head.item.chosen == "retain this"
    with pytest.raises(NotFoundError):
        await server.lookup(RUN, first.identifier, rev=first.rev)


async def test_discard_blocked_forget_after_lost_create_reply_removes_only_provisional_record(pair):
    cache, server, peer = pair
    await cache.slices.pull(peer, users=["sam"])
    item = await cache.long_term.add_fact(RUN, "Clinic", "opens", "noon")
    peer.lose_response = True
    with pytest.raises(ConnectionError):
        await cache.outbox.push(peer)
    await cache.short_term.add_message(RUN, "user", "before forget")
    await cache.forget_memory(RUN, item.identifier, reason="error")
    await cache.store.write("CREATE (:Tombstone {id:'known', identifier:'other'})", {})
    peer.lose_response = False
    grants, peer.grants = peer.grants, ()
    first, deletion = (await cache.outbox.push(peer)).failures
    assert (deletion.op, deletion.state) == ("forget_memory", "blocked")
    assert await cache.store.read(
        "MATCH (t:Tombstone {provisionalEntry:$entry}) RETURN t.identifier AS id",
        {"entry": deletion.id}) == [{"id": item.identifier}]
    await cache.outbox.discard([deletion.id])
    assert await cache.store.read("MATCH (t:Tombstone) RETURN t.id AS id", {}) == [{"id": "known"}]
    assert await server.lookup(RUN, item.identifier)
    await cache.outbox.discard([first.id])
    peer.grants = grants
    await cache.slices.pull(peer, users=["sam"])
    assert (await cache.lookup(RUN, item.identifier))[0].origin == server.origin


async def test_failed_delivery_does_not_resend_erased_text_when_server_never_committed(pair, monkeypatch):
    cache, server, peer = pair
    await cache.slices.pull(peer, users=["sam"])
    item = await cache.long_term.add_fact(RUN, "Clinic", "opens", "private")

    async def fail(batch):
        [e] = batch
        assert "deliveryUncertain" not in str(e.to_dict())
        assert await cache.store.read(
            "MATCH (j:JournalEntry {id:$id}) RETURN j.deliveryUncertain AS uncertain",
            {"id": e.id}) == [{"uncertain": True}]
        raise ConnectionError("request lost")

    with monkeypatch.context() as patch:
        patch.setattr(peer, "push", fail)
        with pytest.raises(ConnectionError):
            await cache.outbox.push(peer)
    await cache.forget_memory(RUN, item.identifier, reason="error")
    [pending] = await entries(cache, ["pending"])
    assert pending.op == "forget_memory" and "private" not in str(pending.args)
    [failure] = (await cache.slices.pull(peer, users=["sam"])).push_report.failures
    assert failure.error == "unknown_identifier"
    assert not await server.store.read("MATCH (s:Statement) RETURN s.id", {})


@pytest.mark.parametrize("first", ["rejected", "retry", "discard"])
async def test_expired_outbox_protects_payloads_but_preserves_recovery_by_id(pair, first):
    cache, server, peer = pair
    await cache.slices.pull(peer, users=["sam"])
    await cache.short_term.add_message(RUN, "user", "private")
    grants = peer.grants
    peer.grants = ()
    [failure] = (await cache.outbox.push(peer)).failures
    cache._clock = server._clock = lambda: NOW + timedelta(days=9)
    peer.grants = grants
    if first == "rejected":
        with pytest.raises(LocalStoreError, match="expired"):
            await cache.outbox.rejected()
    else:
        await getattr(cache.outbox, first)([failure.id])
    assert (await record(cache))["expired"]
    assert not await cache.store.read("MATCH (m:Message) RETURN m.id", {})
    if first == "rejected":
        await cache.outbox.retry([failure.id])
    with pytest.raises(LocalStoreError, match="expired"):
        await cache.outbox.rejected()
    report = (await cache.slices.pull(peer, users=["sam"])).push_report
    assert report.applied == (0 if first == "discard" else 1)
    assert not await cache.outbox.rejected()
