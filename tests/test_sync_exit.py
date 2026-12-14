"""Real HTTP round trips between a local Relate file and the two reference server backends."""

from datetime import timedelta
from itertools import count
from shutil import which

import pytest

from neo4j_agent_memory import (
    Grant,
    LocalStoreError,
    Memory,
    NotFoundError,
    Principal,
    Scope,
    SessionContext,
    keys,
)
from neo4j_agent_memory.outbox import entries
from neo4j_agent_memory.reference_server import create_app
from neo4j_agent_memory.remote import Ack, PullRequest
from neo4j_agent_memory.stores import RelateStore
from support.recording import dump
from support.slice_scenarios import assert_reissued_refused
from support.sync_cases import A, NOW

from support.sync_http import (
    GRANTS,
    Clock,
    client,
    distilling_sync,
    scripted,
    sync,
    write_tokens,
)


async def _flush(memory, monkeypatch):
    # Give the two distillers the same fresh identities. Compare every derived field, including stamps.
    with monkeypatch.context() as patch:
        for name in ("new_identifier", "new_rev", "new_id"):
            patch.setattr(keys, name, lambda n=name, seq=count(): keys.derived_id(n, str(next(seq))))
        await memory.flush()
    graph = await dump(memory.store)
    # The source's origin and the replay receipts are store metadata, outside the scenario graph.
    graph["nodes"] = [n for n in graph["nodes"] if "PipelineMeta" not in n["labels"] or
                      not (n["props"]["id"] == "store" or n["props"]["id"].startswith("replay:"))]
    assert any("Fact" in n["labels"] for n in graph["nodes"])
    return graph


async def test_same_server_graph_as_online_including_actual_run_times(distilling_sync, tmp_path, monkeypatch):
    server, local, remote, clock = distilling_sync.server, distilling_sync.local, distilling_sync.remote, distilling_sync.clock
    await local.slices.pull(remote, users=["sam", "lee"])
    await local.runs.start(A, task="visit")
    clock.now += timedelta(minutes=5)
    message = {"id": "msg", "role": "user", "content": "Acme is open"}
    await local.remember(A, [message])
    clock.now += timedelta(minutes=30)
    run = await local.runs.complete(A, success=True)
    assert run.duration_ms == 35 * 60 * 1000
    clock.now += timedelta(days=1)
    assert (await local.outbox.push(remote)).applied == 3
    replayed = await _flush(server, monkeypatch)
    online = Memory(await RelateStore.open(tmp_path / "online.rl"), config=server.config, llm=scripted(), clock=clock)
    try:
        await online.setup()
        session = online.session(SessionContext(A.conversation_id, "sam", "desk", online.origin,
                                                Principal("desk", "agent"), GRANTS, "red"))
        await session.runs.start(task="visit", started_at=NOW)
        await session.remember([dict(message, created_at=NOW + timedelta(minutes=5))])
        await session.runs.complete(success=True, completed_at=NOW + timedelta(minutes=35))
        assert replayed == await _flush(online, monkeypatch)
        days = await server.runs.daily(Scope.workspace(), 2, "UTC", agent_id="desk")
        assert [day.runs for day in days] == [1, 0]
        assert days == await online.runs.daily(Scope.workspace(), 2, "UTC", agent_id="desk")
    finally:
        await online.close()
    await local.slices.pull(remote, users=["sam", "lee"])
    pulled = await local.runs.get(A)
    assert pulled.started_at == NOW and pulled.completed_at == NOW + timedelta(minutes=35)
    assert pulled.duration_ms == run.duration_ms
    assert await local.store.read("MATCH (f:Fact) RETURN f.syncState AS state", {}) == [{"state": "pulled"}]


async def test_idempotent_push(sync):
    await sync.local.slices.pull(sync.remote, users=["sam"])
    await sync.local.remember(A, [{"role": "user", "content": "one"}])
    batch = await entries(sync.local, ["pending"])
    assert (await sync.local.outbox.push(sync.remote)).applied == len(batch) == 1
    before = await dump(sync.server.store)
    assert await sync.remote.push(batch) == [Ack(batch[0].id, "duplicate")]
    assert await dump(sync.server.store) == before


async def test_removed_grant_quarantines_only_that_users_writes(sync):
    await sync.local.slices.pull(sync.remote, users=["sam", "lee"])
    write_tokens(sync.path, [grant for grant in GRANTS if grant.space != "user:sam"])
    await sync.local.remember(A, [{"id": "private", "role": "user", "content": "restricted"}])
    lee = Scope("lee", "another", agent_id="desk")
    await sync.local.remember(lee, [{"id": "permitted", "role": "user", "content": "unaffected"}])
    report = await sync.local.outbox.push(sync.remote)
    assert report.applied == report.rejected == 1
    assert report.failures[0].error == "forbidden"
    assert await sync.local.outbox.rejected() == list(report.failures)
    assert await sync.server.store.read("MATCH (m:Message) RETURN m.id AS id", {}) == [{"id": "permitted"}]
    assert await sync.local.store.read(
        "MATCH (m:Message {space:'quarantine:'}) RETURN m.id AS id", {}) == [{"id": "private"}]
    assert not (await sync.local.search("restricted", A, kinds=["message"])).hits

    # Restoring the grant alone cannot send the rejected item. Retry it explicitly.
    write_tokens(sync.path)
    assert (await sync.local.outbox.push(sync.remote)).applied == 0
    await sync.local.outbox.retry([report.failures[0].id])
    sync.clock.now += timedelta(minutes=1)
    refreshed = await sync.local.slices.pull(sync.remote, users=["sam", "lee"])
    assert refreshed.push_report.applied == 1
    assert not await sync.local.outbox.rejected()
    for memory in (sync.server, sync.local):
        assert await memory.store.read("MATCH (m:Message) RETURN m.id AS id ORDER BY id", {}) == [
            {"id": "permitted"}, {"id": "private"}]
        run = await memory.short_term.get_conversation(A)
        assert [message.content for message in run.messages] == ["restricted"]


async def _prepare_conflict(sync, monkeypatch):
    local, server = sync.local, sync.server
    await local.slices.pull(sync.remote, users=["sam"])
    original = await local.reasoning.record_decision(A, chosen="train", level="agent")
    # Recreate the previously delivered parent on the server. The first push
    # acknowledges this copy without turning the locally editable node into a pulled one.
    with monkeypatch.context() as patch:
        patch.setattr(keys, "new_identifier", lambda: original.identifier)
        patch.setattr(keys, "new_rev", lambda: original.rev)
        await server.reasoning.record_decision(A, chosen="train", decision_id=original.id, level="agent")
    assert (await local.outbox.push(sync.remote)).duplicate == 1

    sync.clock.now += timedelta(minutes=1)
    child = await local.reasoning.record_decision(A, chosen="ferry", decision_id=original.id, level="agent")
    [entry] = await entries(local, ["pending"])
    assert entry.args["parentRevs"] == [original.rev] and entry.args["rev"] == child.rev
    winner = await server.reasoning.record_decision(A, chosen="bus", decision_id=original.id, level="agent")
    assert len({original.rev, child.rev, winner.rev}) == 3
    before = await dump(server.store)
    return original, child, entry, winner, before


async def _check_conflict(sync, report, original, entry, winner, before):
    local, server = sync.local, sync.server
    assert report.rejected == 1
    [failure] = report.failures
    assert (failure.id, failure.error) == (entry.id, "conflict")
    assert await local.outbox.rejected() == [failure]
    assert await dump(server.store) == before
    [head] = await server.lookup(A, original.identifier)
    assert head.rev == winner.rev and head.item.chosen == "bus" and head.conflict is None
    return failure


async def _check_discard_and_refresh(sync, original, winner, before):
    local, server = sync.local, sync.server
    assert not await local.store.read("MATCH (t:Tombstone) RETURN t.id", {})
    assert await dump(server.store) == before
    sync.clock.now += timedelta(minutes=1)
    await local.slices.pull(sync.remote, users=["sam"])
    [pulled] = await local.lookup(A, original.identifier)
    assert (pulled.origin, pulled.rev, pulled.item.chosen) == (server.origin, winner.rev, "bus")


async def test_conflicting_push_quarantines_the_local_edit(sync, monkeypatch):
    local = sync.local
    original, child, entry, winner, before = await _prepare_conflict(sync, monkeypatch)
    report = await local.outbox.push(sync.remote)
    await _check_conflict(sync, report, original, entry, winner, before)
    assert await local.store.read(
        "MATCH (s:Statement {identifier:$id, space:'quarantine:'}) RETURN s.rev AS rev",
        {"id": original.identifier}) == [{"rev": child.rev}]
    with pytest.raises(NotFoundError):
        await local.lookup(A, original.identifier)
    await local.outbox.discard([entry.id])
    await _check_discard_and_refresh(sync, original, winner, before)


async def test_conflicting_pull_installs_the_server_head(sync, monkeypatch):
    local = sync.local
    original, _, entry, winner, before = await _prepare_conflict(sync, monkeypatch)
    report = (await local.slices.pull(sync.remote, users=["sam"])).push_report
    failure = await _check_conflict(sync, report, original, entry, winner, before)
    [observed] = await local.lookup(A, original.identifier)
    assert observed.rev == winner.rev and observed.item.chosen == "bus"
    assert failure.args["chosen"] == "ferry"
    assert not await local.store.read("MATCH (r:MemoryRevision {rev:$rev}) RETURN r.id", {"rev": original.rev})
    await local.outbox.discard([entry.id])
    assert (await local.lookup(A, original.identifier))[0].rev == winner.rev
    await _check_discard_and_refresh(sync, original, winner, before)


async def test_agent_forget_without_grant_is_provisional(sync):
    fact = await sync.server.long_term.add_fact(A, "Clinic", "opens", "Friday", level="agent")
    await sync.local.slices.pull(sync.remote, users=["sam"])
    assert await sync.local.lookup(A, fact.identifier)
    await sync.local.forget_memory(A, fact.identifier, reason="error")
    with pytest.raises(NotFoundError):
        await sync.local.lookup(A, fact.identifier)
    assert await sync.local.store.read(
        "MATCH (t:Tombstone) WHERE t.provisionalEntry IS NOT NULL RETURN t.identifier AS id", {}) == [
            {"id": fact.identifier}]
    report = await sync.local.outbox.push(sync.remote)
    assert report.rejected == 1 and report.failures[0].error == "forbidden"
    assert not await sync.local.store.read("MATCH (t:Tombstone) RETURN t.id", {})
    assert await sync.server.lookup(A, fact.identifier)
    sync.clock.now += timedelta(minutes=1)
    await sync.local.slices.pull(sync.remote, users=["sam"])
    assert (await sync.local.lookup(A, fact.identifier))[0].item.rev == fact.rev


async def test_expiry_keeps_pending_forget_until_authorized_push(sync):
    from neo4j_agent_memory import forgetting

    server, local = sync.server, sync.local
    fact = await server.long_term.add_fact(A, "Clinic", "opens", "Monday", level="agent")
    write_tokens(sync.path, [*GRANTS, Grant("agent:desk", "forget")])
    async with client(create_app(server, sync.path)) as authorized:
        info = await local.slices.pull(authorized, users=["sam"])
        await local.forget_memory(A, fact.identifier, reason="error")
        [entry] = await entries(local, ["pending"])
        before = await dump(server.store)
        sync.clock.now = info.expires_at + timedelta(seconds=1)
        with pytest.raises(LocalStoreError, match="expired"):
            await local.lookup(A, fact.identifier)
        assert await entries(local, ["pending"]) == [entry]
        assert await local.store.read(
            "MATCH (t:Tombstone) RETURN t.identifier AS id, t.provisionalEntry AS entry, t.origin AS origin",
            {}) == [{"id": fact.identifier, "entry": entry.id, "origin": server.origin}]
        assert await dump(server.store) == before
        fresh = await local.slices.pull(authorized, users=["sam"])
        assert fresh.push_report.applied == fresh.tombstones == 1
        assert not await entries(local, ["pending", "applied", "rejected"])
        after = await dump(server.store)
        assert await authorized.push([entry]) == [Ack(entry.id, "duplicate")]
        assert await dump(server.store) == after
    for memory in (server, local):
        with pytest.raises(NotFoundError):
            await memory.lookup(A, fact.identifier)
        assert await forgetting.forgotten(memory, [(fact.identifier, None)]) == {(fact.identifier, None)}
    assert not await local.store.read("MATCH (t:Tombstone) WHERE t.provisionalEntry IS NOT NULL RETURN t.id", {})


async def test_erasure_survives_stale_push_slice_and_snapshot(sync, tmp_path):
    from neo4j_agent_memory import forgetting
    from neo4j_agent_memory.slices import SliceBudget
    from neo4j_agent_memory.snapshot import restore_graph, snapshot_graph

    server, local = sync.server, sync.local
    lee = Scope("lee", "related", agent_id="desk")
    original = await server.long_term.add_entity(lee, "Acme", "organization")
    survivor = await server.long_term.add_entity(lee, "Museum", "organization")
    await server.remember(A, [{"id": "old", "role": "user", "content": "old text"}])
    users = ("sam", "lee")
    old_slice, old_snapshot = tmp_path / "old.jsonl", tmp_path / "before.jsonl"
    await sync.remote.pull(PullRequest(users), old_slice)
    # Isolate the two kinds of deletion so either check failing would be observable.
    old_entities, old_messages = tmp_path / "entities", tmp_path / "messages"
    await sync.remote.pull(PullRequest(("lee",)), old_entities)
    await sync.remote.pull(PullRequest(("sam",), budget=SliceBudget(0, 0)), old_messages)
    await snapshot_graph(server.store, old_snapshot)
    await local.slices.pull(sync.remote, users=users)
    assert await local.lookup(lee, original.identifier)
    await local.long_term.add_relationship(lee, original.id, survivor.id, "OWNS")
    await local.remember(Scope("sam", "later", agent_id="desk"),
                         [{"id": "stale", "role": "user", "content": "stale text"}])
    sync.clock.now += timedelta(minutes=4)
    await server.forget_memory(lee, original.identifier, reason="error")
    await server.forget(Scope("sam"))
    before = await dump(server.store)
    report = await local.outbox.push(sync.remote)
    assert report.rejected == 2
    assert [(e.op, e.error) for e in report.failures] == [
        ("long_term.add_relationship", "forgotten"), ("remember", "forgotten")]
    assert await dump(server.store) == before

    async def check(memory):
        assert not await memory.store.read("MATCH (m:Message) RETURN m.id", {})
        assert not await memory.store.read("MATCH (c:Conversation {userId:'sam'}) RETURN c.id", {})
        assert await memory.store.read("MATCH (e:Entity) RETURN e.identifier AS id", {}) == [
            {"id": survivor.identifier}]
        with pytest.raises(NotFoundError):
            await memory.lookup(lee, original.identifier)
        assert await forgetting.erasures(memory, ["sam"]) == {"sam": sync.clock.now}
        assert await forgetting.forgotten(memory, [(original.identifier, None)]) == {(original.identifier, None)}

    await check(server)
    await local.slices.pull(sync.remote, users=users)
    await check(local)
    assert "stale text" not in str(await dump(local.store))
    before = await dump(local.store)
    with pytest.raises(LocalStoreError):
        await local.slices.apply(old_slice)
    assert await dump(local.store) == before
    restored = Memory(await RelateStore.open(tmp_path / "restored.rl"), config=server.config)
    try:
        await restored.setup()
        await restore_graph(restored.store, old_snapshot, forgotten=server.store)
        await restored.setup()
        await check(restored)
    finally:
        await restored.close()
    await assert_reissued_refused(sync.local, sync.clock, old_entities, "tombstoned memory")
    await assert_reissued_refused(sync.local, sync.clock, old_messages, "node predates erasure")


async def test_expired_cache_purges_and_pushes_pending_work_before_refresh(sync, tmp_path):
    from neo4j_agent_memory.slices import record

    fact = await sync.server.long_term.add_fact(A, "Clinic", "opens", "Friday", level="agent")
    path = tmp_path / "expiry.rl"
    local = Memory(await RelateStore.open(path), clock=sync.clock, config=sync.local.config)
    try:
        await local.setup()
        info = await local.slices.pull(sync.remote, users=["sam"])
        assert await local.lookup(A, fact.identifier)
        await local.remember(Scope("sam", "sent", agent_id="desk"),
                             [{"id": "accepted", "role": "user", "content": "first"}])
        assert (await local.outbox.push(sync.remote)).applied == 1
        await local.remember(Scope("sam", "unsent", agent_id="desk"),
                             [{"id": "pending", "role": "user", "content": "second"}])
        pending = await entries(local, ["pending"])
        assert len(pending) == 1 and len(await entries(local, ["applied"])) == 1
    finally:
        await local.close()
    before = await dump(sync.server.store)
    sync.clock.now = info.expires_at + timedelta(seconds=1)
    local = Memory(await RelateStore.open(path), clock=sync.clock, config=sync.local.config)
    try:
        await local.setup()
        assert (await record(local))["expired"]
        assert not await local.store.read(
            "MATCH (n) WHERE n.syncState IN ['pulled','derived'] OR n.id IN ['accepted','sent'] RETURN n.id", {})
        assert await entries(local, ["applied", "pending"]) == pending
        with pytest.raises(LocalStoreError, match="expired"):
            await local.lookup(A, fact.identifier)
        assert await dump(sync.server.store) == before
        fresh = await local.slices.pull(sync.remote, users=["sam"])
        assert fresh.push_report.applied == 1 and not (await record(local)).get("expired")
        assert await local.lookup(A, fact.identifier)
        assert await local.store.read(
            "MATCH (m:Message {syncState:'pulled'}) RETURN m.id AS id ORDER BY id", {}) == [
                {"id": "accepted"}, {"id": "pending"}]
    finally:
        await local.close()


@pytest.mark.parametrize("days", [30, 31])
async def test_refresh_reports_the_age_limit_for_offline_work(sync, days):
    local, server, clock = sync.local, sync.server, sync.clock
    source = await server.long_term.add_fact(A, "Clinic", "opens", "Friday", level="agent")
    await local.slices.pull(sync.remote, users=["sam"])
    fact = await local.long_term.add_fact(A, "Museum", "opens", "Monday", level="agent")
    await local.remember(Scope("sam", "separate", agent_id="desk"),
                         [{"id": "offline", "role": "user", "content": "Visit the museum"}])
    pending = await entries(local, ["pending"])
    assert len(pending) == 2
    before = await dump(server.store)
    clock.now += timedelta(days=days)
    # Pull is the first call on the expired cache. It must still push both journal entries.
    report = (await local.slices.pull(sync.remote, users=["sam"])).push_report
    assert await local.lookup(A, source.identifier)
    if days == 30:
        assert report.applied == 2 and not report.failures
        assert not await entries(local, ["pending", "applied", "rejected", "blocked"])
        for memory in (local, server):
            assert await memory.lookup(A, fact.identifier)
            assert await memory.store.read("MATCH (m:Message {id:'offline'}) RETURN m.id", {})
        return

    assert report.rejected == 2 and report.applied == report.blocked == 0
    assert [(e.id, e.created_at, e.error) for e in report.failures] == [(e.id, NOW, "invalid") for e in pending]
    assert await local.outbox.rejected() == list(report.failures)
    assert await dump(server.store) == before
    # The personal node expired. The rejected agent fact stays hidden for review.
    assert not await local.store.read("MATCH (m:Message {id:'offline'}) RETURN m.id", {})
    assert await local.store.read(
        "MATCH (s:Statement {space:'quarantine:'}) RETURN s.identifier AS id, s.priorSpace AS prior", {}) == [
            {"id": fact.identifier, "prior": "agent:desk"}]
    with pytest.raises(NotFoundError):
        await local.lookup(A, fact.identifier)


# Same optional standalone CLI and disposable Neo4j requirements as the direct state-merge tests.
if which("relate"):
    async def test_neo4j_cli_after_real_pull_and_local_writes(neo4j_store, config, tmp_path):
        from support.cli_recipe import push_recipe

        config = config.with_values({"agents.enabled": True})
        server = Memory(neo4j_store, config=config, clock=Clock())
        await server.setup()
        source = await server.long_term.add_fact(A, "Server", "has", "source", level="agent")
        path = tmp_path / "tokens.toml"
        write_tokens(path)
        local = Memory(await RelateStore.open(tmp_path / "work.rl"), clock=Clock(),
                       config=config.with_values({"local.enabled": True, "outbox.enabled": True}))
        try:
            await local.setup()
            async with client(create_app(server, path)) as remote:
                await local.slices.pull(remote, users=["sam"])
            assert await local.lookup(A, source.identifier)
            scope = Scope("sam", "offline", agent_id="desk")
            fact = await local.long_term.add_fact(scope, "Local", "has", "copy", level="personal")
            assert len(await entries(local, ["pending"])) == 1
        finally:
            await local.close()

        before = await dump(neo4j_store)
        await push_recipe(neo4j_store, tmp_path)
        once = await dump(neo4j_store)
        new = [n for n in once["nodes"] if n not in before["nodes"]]
        assert len(new) == 1 and all(n in once["nodes"] for n in before["nodes"])
        props = new[0]["props"]
        assert (props["id"], props["identifier"], props["rev"], props["space"]) == (
            fact.id, fact.identifier, fact.rev, "user:sam")
        assert once["relationships"] == before["relationships"]
        await push_recipe(neo4j_store, tmp_path)
        assert await dump(neo4j_store) == once


async def test_agent_fact_keeps_identity_and_adopts_server_origin(sync):
    server, local = sync.server, sync.local
    await local.slices.pull(sync.remote, users=["sam", "lee"])
    fact = await local.long_term.add_fact(A, "Clinic", "opens", "Monday", level="agent")
    [initial] = await local.lookup(A, fact.identifier, rev=fact.rev)
    assert initial.item == fact and initial.origin == local.origin != server.origin
    [entry] = await entries(local, ["pending"])
    assert entry.args["identifier"] == fact.identifier and entry.args["rev"] == fact.rev

    assert (await local.outbox.push(sync.remote)).applied == 1
    [accepted] = await server.lookup(A, fact.identifier)
    assert accepted.item == fact and accepted.rev == fact.rev
    assert accepted.origin == server.origin and accepted.space == "agent:desk"
    assert accepted.provenance.principal == Principal("desk", "agent")
    before = await dump(server.store)
    assert await sync.remote.push([entry]) == [Ack(entry.id, "duplicate")]
    assert await dump(server.store) == before

    sync.clock.now += timedelta(minutes=1)
    await local.slices.pull(sync.remote, users=["sam", "lee"])
    assert not await entries(local, ["pending", "applied"])
    assert await local.lookup(A, fact.identifier, origin=server.origin, rev=fact.rev) == [accepted]
    with pytest.raises(NotFoundError):
        await local.lookup(A, fact.identifier, origin=local.origin)
    for memory in (local, server):
        with pytest.raises(NotFoundError):
            await memory.lookup(Scope("lee", "another", agent_id="desk"), fact.identifier)
