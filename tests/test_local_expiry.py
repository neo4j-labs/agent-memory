"""Relate expiration tests use a controlled clock and never sleep."""

from datetime import timedelta

import pytest

from neo4j_agent_memory import LocalStoreError, Memory, Scope
from neo4j_agent_memory.slices import record
from support.recording import dump
from test_journal import Peer, RUN, offline, send
from support.sync_cases import NOW, session


@pytest.mark.parametrize("state", ["pending", "rejected", "blocked"])
async def test_expiry_removes_personal_nodes_but_keeps_unresolved_operations(offline, tmp_path, state):
    from neo4j_agent_memory import NotFoundError
    from neo4j_agent_memory.outbox import entries

    cache, source = offline
    await cache.remember(RUN, [{"id": "unresolved", "role": "user", "content": "private message"}])
    personal = await cache.long_term.add_preference(RUN, "tour", "private preference")
    other = await cache.long_term.add_fact(RUN, "Museum", "opens", "daily", level="agent")
    if state != "pending":
        await cache.outbox.push(Peer(source, state))
    unpushed = await entries(cache, [state])
    assert len(unpushed) == 3
    saved = await dump(source.store)
    then = NOW + timedelta(days=7)
    fresh = Memory(cache.store, config=cache.config, clock=lambda: then)
    with pytest.raises(LocalStoreError, match="expired"):
        await fresh.search("Museum", RUN)
    assert not await cache.store.read(
        "MATCH (n) WHERE n.syncState IN ['derived','pulled'] OR n.space STARTS WITH 'user:' "
        "OR n.priorSpace STARTS WITH 'user:' OR n.id IN $ids OR n:Tombstone RETURN n.id",
        {"ids": [RUN.conversation_id, "unresolved", personal.id]})
    assert await entries(cache, [state]) == unpushed
    assert await cache.store.read("MATCH (n {syncState:'local'}) RETURN n.id AS id, n.space AS space", {}) == [
        {"id": other.id, "space": "agent:desk" if state == "pending" else "quarantine:"}]
    assert await dump(source.store) == saved
    source._clock = lambda: then
    path = tmp_path / "fresh"
    await session(source).slices.export(users=["sam"], path=path)
    await fresh.slices.apply(path)
    if state == "pending":
        assert await fresh.lookup(RUN, other.identifier)
    else:
        with pytest.raises(NotFoundError):
            await fresh.lookup(RUN, other.identifier)
    assert await entries(cache, [state]) == unpushed


@pytest.mark.parametrize("journal", [True, False])
@pytest.mark.parametrize("eviction", ["open", "refresh", "erase"])
async def test_local_history_expires_with_its_owner(offline, tmp_path, journal, eviction):
    from neo4j_agent_memory.outbox import entries

    cache, source = offline
    now = NOW
    local = Memory(cache.store, config=cache.config.with_values({"outbox.enabled": journal}), clock=lambda: now)
    await local.setup()
    for level in ("personal", "agent"):
        first = await local.reasoning.record_decision(RUN, chosen="old " + level, level=level)
        await local.reasoning.record_decision(RUN, decision_id=first.id, chosen="new " + level, level=level)
    history = "MATCH (r:MemoryRevision) RETURN r.chosen AS text ORDER BY text"
    assert await cache.store.read(history, {}) == [{"text": "old agent"}, {"text": "old personal"}]
    now += timedelta(minutes=5) if eviction == "erase" else timedelta(days=8)
    if eviction == "open":
        await local.setup()
    else:
        source._clock = lambda: now
        if eviction == "erase":
            await source.forget(Scope("sam"))
        path = tmp_path / "refresh"
        await session(source).slices.export(users=["sam"], path=path)
        await local.slices.apply(path)
    assert await cache.store.read(history, {}) == ([] if eviction == "erase" else [{"text": "old agent"}])
    assert len(await entries(cache, ["pending"])) == (4 if journal and eviction != "erase" else 0)


async def test_incoming_authoritative_forget_survives_discard_of_blocked_forget(offline, tmp_path):
    cache, source = offline
    [row] = await cache.store.read("MATCH (s:Statement) RETURN s.identifier AS id", {})
    await cache.forget_memory(RUN, row["id"], reason="error")
    [entry] = (await cache.outbox.push(Peer(source, "blocked"))).failures
    assert await cache.store.read("MATCH (t:Tombstone) RETURN t.provisionalEntry AS id", {}) == [{"id": entry.id}]
    then = NOW + timedelta(days=8)
    fresh = Memory(cache.store, config=cache.config, clock=lambda: then)
    await fresh.setup()
    assert await cache.store.read("MATCH (t:Tombstone) RETURN t.provisionalEntry AS id", {}) == [{"id": entry.id}]
    source._clock = lambda: then
    await source.forget_memory(RUN, row["id"], reason="legal")
    path = tmp_path / "fresh"
    await session(source).slices.export(users=["sam"], path=path)
    await fresh.slices.apply(path)
    await fresh.outbox.discard([entry.id])
    assert await fresh.store.read("MATCH (t:Tombstone) RETURN t.identifier AS id, t.provisionalEntry AS entry",
                                  {}) == [{"id": row["id"], "entry": None}]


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


async def test_paged_expiry_retries_after_a_high_degree_edge_page(offline, monkeypatch):
    from neo4j_agent_memory import StoreError, _slice_batches as batch
    from neo4j_agent_memory.outbox import entries

    cache, _ = offline
    await cache.short_term.add_message(RUN, "user", "pending")
    pending = await entries(cache, ["pending"])
    await cache.store.write(
        "MATCH (c:Conversation {id:$id}) UNWIND $ids AS id "
        "CREATE (c)-[:HAS_OBSERVATION]->(:Observation {id:id, syncState:'derived'}) "
        "CREATE (c)-[:HAS_MESSAGE]->(:Message {id:id, syncState:'pulled'})",
        {"id": RUN.conversation_id, "ids": [f"item-{i}" for i in range(7)]})
    monkeypatch.setattr(batch, "MAX_ROWS", 2)
    clock = lambda: NOW + timedelta(days=8)
    expired = Memory(cache.store, config=cache.config, clock=clock)
    commit = expired.store.write_batch
    pages = 0

    async def interrupt(ops):
        nonlocal pages
        [(query, params)] = ops
        assert "DETACH DELETE" not in query
        if "DELETE" in query:
            assert params["limit"] <= 2
        await commit(ops)
        if "DISTINCT r" in query:
            pages += 1
            if pages == 1:
                raise StoreError("interrupted", committed=True)

    monkeypatch.setattr(expired.store, "write_batch", interrupt)
    with pytest.raises(StoreError, match="interrupted"):
        await expired.counts(RUN)
    with pytest.raises(LocalStoreError, match="expired"):
        await expired.counts(RUN)
    assert pages >= 4
    assert await entries(cache, ["pending"]) == pending
    assert (await record(cache))["expired"]
    assert not await cache.store.read("MATCH (n) WHERE n.syncState IS NOT NULL RETURN n.id", {})
