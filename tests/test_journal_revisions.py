"""Forgetting an unsent decision edit must not lose its surviving descendants."""

import pytest

from neo4j_agent_memory import NotFoundError
from neo4j_agent_memory.outbox import entries
from support.recording import dump
from support.sync_cases import RUN, pair


@pytest.mark.parametrize("prefix", ["none", "pending", "acknowledged"])
async def test_forget_pending_earlier_revision_preserves_the_unsent_head(pair, prefix):
    cache, server, remote = pair
    await cache.slices.pull(remote, users=["sam"])
    keep = None
    if prefix != "none":
        keep = await cache.reasoning.record_decision(RUN, decision_id="route", chosen="bus")
        if prefix == "acknowledged":
            assert (await cache.outbox.push(remote)).applied == 1
    forgotten = await cache.reasoning.record_decision(RUN, decision_id="route", chosen="private option")
    child = await cache.reasoning.record_decision(RUN, decision_id="route", chosen="ferry")
    latest = await cache.reasoning.record_decision(RUN, decision_id="route", chosen="rail")
    before = await entries(cache, ["pending"])

    await cache.forget_memory(RUN, forgotten.identifier, rev=forgotten.rev, reason="user_request")
    pending = await entries(cache, ["pending"])
    assert [(e.id, e.seq) for e in pending] == [(e.id, e.seq) for e in before if e.args["rev"] != forgotten.rev]
    assert pending[-2].args["parentRevs"] == ([keep.rev] if keep else [])
    assert pending[-1].args["parentRevs"] == [child.rev]
    assert "private option" not in str(await dump(cache.store))
    assert await cache.store.read(
        "MATCH (t:Tombstone) RETURN t.rev AS rev, t.provisionalEntry AS entry", {}
    ) == [{"rev": forgotten.rev, "entry": None}]
    [local] = await cache.lookup(RUN, latest.identifier)
    assert local.rev == latest.rev and local.item.chosen == "rail"
    report = await cache.outbox.push(remote)
    assert report.applied == len(pending), report.failures
    [held] = await server.lookup(RUN, latest.identifier)
    assert held.rev == latest.rev and held.item.chosen == "rail"
    [earlier] = await server.lookup(RUN, child.identifier, rev=child.rev)
    assert earlier.parent_revs == ((keep.rev,) if keep else ())
    assert "private option" not in str(await dump(server.store))
    with pytest.raises(NotFoundError):
        await server.lookup(RUN, forgotten.identifier, rev=forgotten.rev)


async def test_forget_earlier_revision_then_entire_pending_decision(pair):
    cache, server, remote = pair
    await cache.slices.pull(remote, users=["sam"])
    first = await cache.reasoning.record_decision(RUN, chosen="old")
    second = await cache.reasoning.record_decision(RUN, decision_id=first.id, chosen="new")
    await cache.forget_memory(RUN, first.identifier, rev=first.rev, reason="error")
    [surviving] = await entries(cache, ["pending"])
    assert surviving.args["rev"] == second.rev and surviving.args["parentRevs"] == []
    [local] = await cache.lookup(RUN, first.identifier)
    assert local.rev == second.rev and local.parent_revs == ()
    await cache.forget_memory(RUN, first.identifier, reason="error")
    assert not await entries(cache, ["pending"])
    assert not (await cache.outbox.push(remote)).applied
    assert not await server.store.read("MATCH (n:Decision) RETURN n.id", {})


async def test_forget_delivered_earlier_revision_still_reaches_server(pair):
    cache, server, remote = pair
    await cache.slices.pull(remote, users=["sam"])
    first = await cache.reasoning.record_decision(RUN, chosen="old")
    assert (await cache.outbox.push(remote)).applied == 1
    second = await cache.reasoning.record_decision(RUN, decision_id=first.id, chosen="new")
    await cache.forget_memory(RUN, first.identifier, rev=first.rev, reason="error")
    pending = await entries(cache, ["pending"])
    assert [entry.op for entry in pending] == ["reasoning.record_decision", "forget_memory"]
    assert pending[0].args["parentRevs"] == [first.rev]
    assert (await cache.outbox.push(remote)).applied == 2
    [head] = await server.lookup(RUN, first.identifier)
    assert head.rev == second.rev and head.item.chosen == "new"
    with pytest.raises(NotFoundError):
        await server.lookup(RUN, first.identifier, rev=first.rev)


async def test_local_revision_and_journal_change_roll_back_together(pair, monkeypatch):
    cache, _, remote = pair
    await cache.slices.pull(remote, users=["sam"])
    first = await cache.reasoning.record_decision(RUN, chosen="old")
    await cache.reasoning.record_decision(RUN, decision_id=first.id, chosen="new")
    before = await dump(cache.store)
    write = cache.store.write_batch

    async def fail(batch):
        assert any("j.createdHere=" in query for query, _ in batch)
        await write([*batch, ("CREATE (:JournalFault {x:$missing})", {})])

    monkeypatch.setattr(cache.store, "write_batch", fail)
    with pytest.raises(Exception, match="missing"):
        await cache.forget_memory(RUN, first.identifier, rev=first.rev, reason="error")
    assert await dump(cache.store) == before
