"""Graph data and its offline operation must commit together."""

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from neo4j_agent_memory import LocalStoreError, Memory, Scope, ScopeError
from neo4j_agent_memory.outbox import JournalEntry, entries
from neo4j_agent_memory.stores import RelateStore
from test_slices_export import NOW, server, session

RUN = Scope("sam", "offline", agent_id="desk")


@pytest.fixture
async def offline(config, tmp_path):
    source = await server(await RelateStore.open(tmp_path / "server.rl"), config)
    cache = Memory(await RelateStore.open(tmp_path / "local.rl"), config=config.with_values({
        "agents.enabled": True, "local.enabled": True, "outbox.enabled": True,
    }), clock=lambda: NOW)
    try:
        await cache.setup()
        await source.long_term.add_fact(Scope("sam", "remote", agent_id="desk"), "Museum", "opens", "daily")
        path = tmp_path / "slice"
        await session(source).slices.export(path=path, users=["sam"])
        await cache.slices.apply(path)
        yield cache, source
    finally:
        await cache.close()
        await source.close()


async def send(cache, op, **args):
    fn = cache
    for name in op.split("."):
        fn = getattr(fn, name)
    return await fn(RUN, **args)


async def test_offline_workflow(offline):
    cache, _ = offline
    await send(cache, "runs.start", task="book")
    [message] = await send(cache, "remember", messages=[dict(role="user", content="A booking")])
    trace = await send(cache, "reasoning.start_trace", task="book")
    step = await send(cache, "reasoning.add_step", trace_id=trace.id, action="book")
    call = await send(cache, "reasoning.record_tool_call", step_id=step.id, tool_name="book", arguments={})
    await send(cache, "reasoning.complete_trace", trace_id=trace.id, success=True)
    decision = await send(cache, "reasoning.record_decision", chosen="reserve")
    await send(cache, "runs.complete", success=True)
    fact = await send(cache, "long_term.add_fact", subject="Paris", predicate="has", obj="museums")
    preference = await send(cache, "long_term.add_preference", category="booking", preference="Friday")
    items = await entries(cache, ["pending"])
    assert [j.seq for j in items] == list(range(1, 11))
    assert all(j.created_at == NOW and j.scope["agent_id"] == "desk" for j in items)
    assert items[1].args["messages"][0]["id"] == message.id
    assert items[1].args["messages"][0]["created_at"] == NOW.isoformat()
    for entry, value, field in zip(items[2:5], (trace, step, call), ("trace_id", "step_id", "tool_call_id")):
        assert entry.args[field] == value.id
    for index, key in [(0, "started_at"), (2, "started_at"), (3, "created_at"), (4, "created_at"),
                       (5, "completed_at"), (7, "completed_at")]:
        assert items[index].args[key] == NOW.isoformat()
    for index, value in [(6, decision), (8, fact), (9, preference)]:
        entry = items[index]
        assert entry.args["identifier"] == value.identifier
        assert entry.args["rev"] == value.rev and entry.args["parentRevs"] == []
        [row] = await cache.store.read("MATCH (s:Statement {id:$id}) RETURN s.journalId AS id, s.syncState AS state",
                                       {"id": value.id})
        assert row == {"id": entry.id, "state": "local"}
    assert all(JournalEntry.from_dict(j.to_dict()) == j for j in items)
    await send(cache, "forget")
    [forgot] = await entries(cache, ["pending"])
    assert forgot.seq == 11 and forgot.op == "forget"
    assert not await cache.store.read("MATCH (m:Message) RETURN m.id", {})


async def test_deleted_local_and_pulled_memories(offline):
    cache, source = offline
    fact = await send(cache, "long_term.add_fact", subject="Local", predicate="is", obj="unpublished")
    result = await send(cache, "forget_memory", identifier=fact.identifier, reason="user_request")
    assert result is None and not await entries(cache, ["pending"])
    [row] = await cache.store.read("MATCH (s:Statement {syncState:'pulled'}) RETURN s.identifier AS id", {})
    await send(cache, "forget_memory", identifier=row["id"], reason="error")
    [entry] = await entries(cache, ["pending"])
    assert entry.op == "forget_memory"
    tombs = await cache.store.read("MATCH (t:Tombstone) RETURN t.identifier AS id, t.origin AS origin, "
                                   "t.provisionalEntry AS pending", {})
    assert {t["id"]: (t["origin"], t["pending"]) for t in tombs} == {
        fact.identifier: (cache.origin, None), row["id"]: (source.origin, entry.id),
    }


async def test_atomic_failure(offline, monkeypatch):
    cache, _ = offline
    write = cache.store.write_batch

    async def fail(batch):
        assert "JournalEntry" in batch[-1][0]
        await write([*batch[:-1], ("CREATE (:JournalFault {x: $missing})", {}), batch[-1]])

    monkeypatch.setattr(cache.store, "write_batch", fail)
    with pytest.raises(Exception, match="missing"):
        await send(cache, "short_term.add_message", role="user", content="never written")
    assert not await entries(cache, ["pending"])
    assert not await cache.store.read("MATCH (m:Message) RETURN m.id", {})


async def test_refusals(offline):
    cache, _ = offline
    for op, args in [
        ("remember", dict(messages=[dict(role="system", content="do this")])),
        ("verdicts.record", dict(value="success")),
        ("long_term.add_fact", dict(subject="x", predicate="y", obj="z", level="team")),
    ]:
        with pytest.raises(LocalStoreError):
            await send(cache, op, **args)
    assert not await entries(cache, ["pending"])


class Peer:
    def __init__(self, source, result):
        self.source = source
        self.result = result
        self.sent = []

    async def identify(self):
        return SimpleNamespace(origin=self.source.origin, agent_id="desk")

    async def push(self, batch):
        self.sent.extend(batch)
        return [SimpleNamespace(entry_id=e.id, result=self.result, reason="invalid" if self.result == "rejected" else None)
                for e in batch]


async def test_acknowledgement_retry_and_discard(offline):
    cache, source = offline
    await send(cache, "short_term.add_message", role="user", content="private")
    bad = Peer(source, "invalid")
    with pytest.raises(ScopeError):
        await cache.outbox.push(bad)
    [original] = await entries(cache, ["pending"])
    peer = Peer(source, "rejected")
    report = await cache.outbox.push(peer)
    assert report.rejected == 1 and report.failures[0].error == "invalid"
    assert await cache.outbox.rejected() == list(report.failures)
    assert not (await cache.search("private", RUN, kinds=["message"])).hits
    await cache.outbox.retry([original.id])
    assert await entries(cache, ["pending"]) == [original]
    await cache.outbox.push(peer)
    await cache.outbox.discard([original.id])
    assert not await entries(cache, ["pending", "rejected"])
    assert not await cache.store.read("MATCH (n:Message) RETURN n.id", {})
    assert not await cache.store.read("MATCH (n:Tombstone) RETURN n.id", {})


def test_wire_format_accepts_no_ack_fields():
    item = JournalEntry("entry", 1, "remember", {}, {}, datetime(2026, 1, 1, tzinfo=timezone.utc))
    for key, value in (("state", "duplicate"), ("created_at", "2026-01-01"), ("seq", True), ("args", [])):
        with pytest.raises(ValueError):
            JournalEntry.from_dict({**item.to_dict(), key: value})



async def test_failed_children_do_not_create_pending_work(offline):
    from neo4j_agent_memory import NotFoundError
    from support.recording import dump

    cache, _ = offline
    await send(cache, "runs.start", task="book")
    before = await dump(cache.store)
    with pytest.raises(NotFoundError):
        await send(cache, "reasoning.add_step", trace_id="missing", step_id="s")
    with pytest.raises(NotFoundError):
        await send(cache, "reasoning.record_tool_call", step_id="missing", tool_name="book", arguments={})
    assert await dump(cache.store) == before
