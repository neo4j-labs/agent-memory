"""An unsuccessful append must not hide or delete the parent run and its accepted history."""

from datetime import timedelta

import pytest

from neo4j_agent_memory import Grant
from neo4j_agent_memory.outbox import entries
from neo4j_agent_memory.slices import pinned
from support.sync_cases import RUN, pair


@pytest.mark.parametrize("retry", [False, True])
async def test_rejected_completion_keeps_the_accepted_trace_and_steps(pair, retry):
    cache, source, peer = pair
    await cache.slices.pull(peer, users=["sam"])
    trace = await cache.reasoning.start_trace(RUN, task="plan")
    step = await cache.reasoning.add_step(RUN, trace.id, action="think")
    assert (await cache.outbox.push(peer)).applied == 2
    completion = await cache.reasoning.complete_trace(RUN, trace.id, outcome="private", success=True)
    grants = peer.grants
    peer.grants = ()
    [failed] = (await cache.outbox.push(peer)).failures
    assert failed.state == "rejected"
    peer.grants = grants
    query = ("MATCH (t:ReasoningTrace)-[:HAS_STEP]->(s:AgentStep) RETURN t.id AS id, s.id AS step, "
             "t.completedAt AS end, t.outcome AS result, t.success AS success")
    original = [{"id": trace.id, "step": step.id, "end": None, "result": None, "success": None}]
    assert await cache.store.read(query, {}) == await source.store.read(query, {}) == original
    if retry:
        await cache.outbox.retry([failed.id])
        assert (await cache.outbox.push(peer)).applied == 1
        original[0].update(end=completion.completed_at, result="private", success=True)
    else:
        await cache.outbox.discard([failed.id])
    assert await cache.store.read(query, {}) == await source.store.read(query, {}) == original


async def _reject_append(cache, peer):
    await cache.slices.pull(peer, users=["sam"])
    await cache.short_term.add_message(RUN, "user", "first", message_id="accepted")
    assert (await cache.outbox.push(peer)).applied == 1
    await cache.short_term.add_message(RUN, "assistant", "second", message_id="rejected")
    grants = peer.grants
    peer.grants = (Grant("user:sam", "read"),)
    report = await cache.outbox.push(peer)
    peer.grants = grants
    assert report.rejected == 1
    [entry] = report.failures
    assert entry.error == "forbidden"
    return entry


async def _messages(memory):
    run = await memory.short_term.get_conversation(RUN)
    assert run is not None
    return [message.id for message in run.messages]


async def test_discard_only_removes_the_rejected_append(pair):
    cache, source, peer = pair
    entry = await _reject_append(cache, peer)
    assert await _messages(cache) == ["accepted"]
    await cache.outbox.discard([entry.id])
    assert await _messages(cache) == await _messages(source) == ["accepted"]
    assert not await cache.store.read("MATCH (m:Message {id:'rejected'}) RETURN m.id", {})
    assert not await cache.store.read("MATCH (t:Tombstone) RETURN t.id", {})
    await cache.slices.pull(peer, users=["sam"])
    assert await _messages(cache) == ["accepted"]
    assert not await entries(cache, ["applied", "rejected"])


@pytest.mark.parametrize("omit_run", [False, True])
async def test_retry_restores_links_after_refreshing_the_accepted_parent(pair, omit_run):
    cache, source, peer = pair
    entry = await _reject_append(cache, peer)
    if omit_run:
        await cache.slices.pull(peer)
        assert not await cache.short_term.get_conversation(RUN)
        assert RUN.conversation_id in await pinned(cache)
    await cache.slices.pull(peer, users=["sam"])
    assert await _messages(cache) == ["accepted"]
    assert await cache.outbox.rejected() == [entry]
    assert not await entries(cache, ["applied"])
    await cache.outbox.retry([entry.id])
    assert await _messages(cache) == ["accepted"]
    assert (await cache.outbox.push(peer)).applied == 1
    assert await _messages(cache) == await _messages(source) == ["accepted", "rejected"]
    await cache.slices.pull(peer, users=["sam"])
    assert await _messages(cache) == ["accepted", "rejected"]


@pytest.mark.parametrize("retry", [False, True])
@pytest.mark.parametrize("refresh", [False, True])
async def test_rejected_run_update_preserves_accepted_fields_and_children(pair, retry, refresh):
    cache, source, peer = pair
    await cache.slices.pull(peer, users=["sam"])
    await cache.runs.start(RUN, task="initial", kind="visit", subject="museum")
    await cache.short_term.add_message(RUN, "user", "first", message_id="accepted")
    assert (await cache.outbox.push(peer)).applied == 2
    initial = await cache.runs.get(RUN)
    updated = await cache.runs.complete(RUN, task="  updated  ", outcome="revised", success=True)
    assert updated.completed_at and updated.task == "updated"

    grants = peer.grants
    peer.grants = (Grant("user:sam", "read"),)
    result = await cache.outbox.push(peer)
    peer.grants = grants
    [failed] = result.failures
    assert (await cache.runs.get(RUN)) == initial
    if refresh:
        await cache.slices.pull(peer, users=["sam"])
    if retry:
        await cache.outbox.retry([failed.id])
        assert await cache.runs.get(RUN) == initial
        assert (await cache.outbox.push(peer)).applied == 1
        expected = updated
    else:
        await cache.outbox.discard([failed.id])
        expected = initial
    assert await cache.runs.get(RUN) == expected
    assert await source.runs.get(RUN) == expected
    await cache.slices.pull(peer, users=["sam"])
    assert await cache.runs.get(RUN) == expected


async def test_accepted_start_in_same_batch_and_rejected_replacement(pair):
    cache, source, peer = pair
    await cache.slices.pull(peer, users=["sam"])
    initial = await cache.runs.start(RUN, task="initial", kind="visit", subject="museum")
    # A shifted local clock can give a replacement an earlier start than
    # the server already accepted, which is rejected at replay.
    await cache.runs.start(RUN, task="replacement", kind="other", subject="art",
                           started_at=initial.started_at - timedelta(seconds=5))
    await cache.runs.complete(RUN, outcome="blocked", success=False)
    report = await cache.outbox.push(peer)
    assert (report.applied, report.rejected, report.blocked) == (1, 1, 1)
    assert await cache.runs.get(RUN) == await source.runs.get(RUN) == initial
    await cache.outbox.discard([e.id for e in report.failures])
    assert await cache.runs.get(RUN) == initial


async def test_partial_delivery_keeps_the_pending_completion(pair, monkeypatch):
    cache, source, peer = pair
    cache.config = cache.config.with_values({"outbox.batch": 1})
    await cache.slices.pull(peer, users=["sam"])
    initial = await cache.runs.start(RUN, task="initial", kind="visit")
    final = await cache.runs.complete(RUN, task="revised", outcome="done", success=True)
    push = peer.push

    async def interrupted(batch):
        if batch[0].op == "runs.complete":
            raise ConnectionError("offline")
        return await push(batch)

    monkeypatch.setattr(peer, "push", interrupted)
    with pytest.raises(ConnectionError):
        await cache.outbox.push(peer)
    assert await cache.runs.get(RUN) == final
    assert await source.runs.get(RUN) == initial
    monkeypatch.setattr(peer, "push", push)
    assert (await cache.outbox.push(peer)).applied == 1
    assert await cache.runs.get(RUN) == await source.runs.get(RUN) == final
