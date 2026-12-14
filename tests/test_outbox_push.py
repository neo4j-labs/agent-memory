"""End-to-end journal delivery with both server engines and an embedded client."""

from datetime import timedelta

import pytest

from neo4j_agent_memory import Grant, NotFoundError
from neo4j_agent_memory.outbox import entries
from neo4j_agent_memory.spaces import grants_user_agent
from support.sync_cases import NOW
from support.sync_cases import RUN, pair

async def test_pull_delivers_and_retries_a_lost_reply(pair):
    cache, source, peer = pair
    await cache.slices.pull(peer, users=["sam"])
    await cache.remember(RUN, [dict(role="user", content="Book an afternoon tour")])
    peer.lose_response = True
    with pytest.raises(ConnectionError):
        await cache.slices.pull(peer, users=["sam"])
    assert peer.calls == ["pull", "identify", "push"]
    assert len(await entries(cache, ["pending"])) == 1
    peer.lose_response = False
    info = await cache.slices.pull(peer, users=["sam"])
    assert info.push_report.duplicate == 1
    assert peer.calls[-3:] == ["identify", "push", "pull"]
    assert not await entries(cache, ["pending","duplicate","applied"])
    for memory in (source, cache):
        [message] = (await memory.short_term.get_conversation(RUN)).messages
        assert message.content == "Book an afternoon tour"


async def test_rejected_delete_cancels_only_its_provisional_record(pair):
    cache, source, peer = pair
    fact = await source.long_term.add_fact(RUN, "Museum", "opens", "daily")
    await cache.slices.pull(peer, users=["sam"])
    other = await cache.long_term.add_fact(RUN, "Another", "is", "local")
    await cache.forget_memory(RUN, other.identifier, reason="error")
    await cache.forget_memory(RUN, fact.identifier, reason="user_request")
    peer.grants = tuple(g for g in peer.grants if g.permission != "forget")
    result = await cache.outbox.push(peer)
    assert result.rejected == 1 and result.failures[0].error == "forbidden"
    with pytest.raises(NotFoundError):
        await cache.lookup(RUN, fact.identifier)
    assert await source.lookup(RUN, fact.identifier)
    assert await cache.store.read("MATCH (t:Tombstone) RETURN t.identifier AS id", {}) == [{"id":other.identifier}]
    info = await cache.slices.pull(peer, users=["sam"])
    assert not info.push_report.failures
    [restored] = await cache.lookup(RUN, fact.identifier)
    assert restored.origin == source.origin
    assert (await cache.outbox.rejected())[0].op == "forget_memory"


@pytest.mark.parametrize("batch_size", [1, 500])
async def test_quarantined_dependency_chain_can_be_retried(pair, batch_size):
    cache, source, peer = pair
    await cache.slices.pull(peer, users=["sam"])
    cache.config = cache.config.with_values({"outbox.batch": batch_size})
    await cache.short_term.add_message(RUN,"user","Tour schedule")
    await cache.short_term.add_message(RUN,"assistant","Afternoon")
    peer.grants = (Grant("user:sam", "read"),)
    result = await cache.outbox.push(peer)
    assert result.rejected == result.blocked == 1
    assert not (await cache.search("Tour", RUN, kinds=["message"])).hits
    assert not await source.short_term.get_conversation(RUN)
    await cache.outbox.retry([e.id for e in result.failures])
    peer.grants = grants_user_agent("sam", "desk")
    assert (await cache.outbox.push(peer)).applied == 2
    for memory in (source, cache):
        assert [m.content for m in (await memory.short_term.get_conversation(RUN)).messages] == [
            "Tour schedule", "Afternoon"]



@pytest.mark.parametrize("with_message", [False, True])
async def test_complete_without_start_keeps_original_time_after_delay(pair, with_message):
    cache, source, peer = pair
    await cache.slices.pull(peer, users=["sam"])
    if with_message:
        await cache.remember(RUN, [dict(role="user", content="last minute")])
    local = await cache.runs.complete(RUN, success=True)
    source._clock = lambda: NOW + timedelta(days=1)
    assert (await cache.outbox.push(peer)).applied == 1 + int(with_message)
    saved = await source.runs.get(RUN)
    assert (saved.started_at, saved.completed_at) == (local.started_at, local.completed_at)


async def test_push_resolves_influenced_entity(pair):
    cache, source, peer = pair
    entity = await source.long_term.add_entity(RUN, "Botanic gardens", "Place")
    await cache.slices.pull(peer, users=["sam"])
    trace = await cache.reasoning.start_trace(RUN, task="book")
    step = await cache.reasoning.add_step(RUN, trace.id, action="visit", influenced=[entity.id])
    assert (await cache.outbox.push(peer)).applied == 2
    assert await source.store.read(
        "MATCH (s:AgentStep {id:$step})--(e:Entity {id:$entity}) RETURN e.id AS id",
        {"step": step.id, "entity": entity.id})
