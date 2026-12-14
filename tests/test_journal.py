"""Graph data and its offline operation must commit together."""

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from neo4j_agent_memory import LocalStoreError, Memory, Scope, ScopeError
from neo4j_agent_memory.outbox import JournalEntry, entries
from neo4j_agent_memory.stores import RelateStore
from support.sync_cases import NOW, server, session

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
    now = NOW.isoformat()
    expected = [
        ("runs.start", {"started_at": now}, None),
        ("remember", {"messages": [{"id": message.id, "created_at": now, "role": "user", "content": "A booking"}]}, None),
        ("reasoning.start_trace", {"trace_id": trace.id, "started_at": now}, None),
        ("reasoning.add_step", {"step_id": step.id, "created_at": now}, None),
        ("reasoning.record_tool_call", {"tool_call_id": call.id, "created_at": now}, None),
        ("reasoning.complete_trace", {"completed_at": now}, None),
        ("reasoning.record_decision", {}, decision),
        ("runs.complete", {"completed_at": now}, None),
        ("long_term.add_fact", {}, fact),
        ("long_term.add_preference", {}, preference),
    ]
    assert [(j.seq, j.op) for j in items] == [(seq, op) for seq, (op, _, _) in enumerate(expected, 1)]
    assert all(j.created_at == NOW and j.scope["agent_id"] == "desk" for j in items)
    for entry, (_, fields, statement) in zip(items, expected, strict=True):
        assert {key: entry.args[key] for key in fields} == fields
        if statement is not None:
            assert entry.args["identifier"] == statement.identifier
            assert entry.args["rev"] == statement.rev and entry.args["parentRevs"] == []
            [row] = await cache.store.read(
                "MATCH (s:Statement {id:$id}) RETURN s.journalId AS id, s.syncState AS state", {"id": statement.id},
            )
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
        ("remember", dict(messages=[dict(role="user", content="numeric id", id=13)])),
        ("short_term.add_messages", dict(messages=[dict(role="user", content="boolean id", id=True)])),
        ("short_term.add_message", dict(role="user", content="numeric id", message_id=3.5)),
        ("verdicts.record", dict(value="success")),
        ("long_term.add_fact", dict(subject="x", predicate="y", obj="z", level="team")),
    ]:
        with pytest.raises(LocalStoreError):
            await send(cache, op, **args)
    assert not await entries(cache, ["pending"])


async def test_entity_and_relationship_identity_recorded_in_same_transaction(offline):
    cache, _ = offline
    museum = await cache.long_term.add_entity(RUN, "Museum", "organization", description="Daily tours")
    city = await cache.long_term.add_entity(RUN, "Paris", "location", description="Capital")
    edge = await cache.long_term.add_relationship(RUN, museum.id, city.id, "LOCATED_IN", properties={"floor": 2})
    assert "journalId" not in edge.properties and "syncState" not in edge.properties
    assert edge.properties["floor"] == 2
    assert await cache.long_term.get_related_entities(RUN, museum.id) == [city]
    with pytest.raises(LocalStoreError):
        await cache.long_term.add_relationship(RUN, city.id, museum.id, "NEAR", properties={"journalId": "bad"})
    first, second, third = await entries(cache, ["pending"])
    for entry, entity in ((first, museum), (second, city)):
        assert entry.op == "long_term.add_entity"
        assert (entry.args["identifier"], entry.args["rev"], entry.args["parentRevs"]) == (
            entity.identifier, entity.rev, [])
        [row] = await cache.store.read(
            "MATCH (c:EntityContribution)-[:CONTRIBUTES_TO]->(e:Entity {id:$id}) "
            "RETURN e.journalId AS owner, c.journalId AS contribution, e.syncState AS state, c.agentId AS agent",
            {"id": entity.id})
        assert row == dict(owner=entry.id, contribution=entry.id, state="local", agent="desk")
    assert third.op == "long_term.add_relationship"
    assert third.args["references"] == {museum.id: museum.identifier, city.id: city.identifier}
    assert await cache.store.read("MATCH ()-[r:LOCATED_IN {id:$id}]->() RETURN r.journalId AS owner",
                                  {"id": edge.id}) == [{"owner": third.id}]


async def test_offline_entity_and_contribution_roll_back_on_journal_failure(offline, monkeypatch):
    from support.recording import dump

    cache, _ = offline
    original = await dump(cache.store)
    write = cache.store.write_batch

    async def fail(batch):
        assert "JournalEntry" in batch[-1][0]
        await write([*batch[:-1], ("CREATE (:JournalFault {x: $missing})", {}), batch[-1]])

    monkeypatch.setattr(cache.store, "write_batch", fail)
    with pytest.raises(Exception, match="missing"):
        await cache.long_term.add_entity(RUN, "Museum", "organization")
    assert await dump(cache.store) == original


async def test_pending_edge_between_pulled_entities_is_pinned_and_survives_refresh(offline, tmp_path):
    from datetime import timedelta
    from neo4j_agent_memory.slices import SliceBudget, pinned
    from support.recording import dump

    cache, source = offline
    museum = await source.long_term.add_entity(RUN, "Museum", "organization")
    city = await source.long_term.add_entity(RUN, "Paris", "location")
    await source.long_term.add_relationship(RUN, city.id, museum.id, "SERVES")
    path = tmp_path / "slice"
    now = NOW + timedelta(hours=1)
    source._clock = lambda: now
    await session(source).slices.export(path=path, users=["sam"])
    await cache.slices.apply(path)
    before = await dump(cache.store)
    with pytest.raises(LocalStoreError):
        await cache.long_term.add_entity(RUN, "MUSEUM", "organization", description="replacement")
    with pytest.raises(LocalStoreError):
        await cache.long_term.add_relationship(RUN, city.id, museum.id, "SERVES")
    assert await dump(cache.store) == before
    edge = await cache.long_term.add_relationship(RUN, museum.id, city.id, "LOCATED_IN")
    [entry] = await entries(cache, ["pending"])
    assert set(await pinned(cache)) == {museum.id, city.id}
    now += timedelta(hours=1)
    await session(source).slices.export(path=path, users=["sam"], pinned=await pinned(cache),
                                        budget=SliceBudget(0, 0))
    await cache.slices.apply(path)
    assert await cache.store.read(
        "MATCH (s:Entity)-[r:LOCATED_IN]->(t:Entity) RETURN s.id AS src, t.id AS dst, "
        "r.journalId AS entry, r.id AS id", {}) == [
            {"src": museum.id, "dst": city.id, "entry": entry.id, "id": edge.id}]
    assert await cache.long_term.get_related_entities(RUN, museum.id, relationship_type="LOCATED_IN") == [city]
    assert await entries(cache, ["pending"]) == [entry]


async def test_local_session_scopes_and_start_trace(offline, tmp_path):
    from datetime import timedelta
    from neo4j_agent_memory import Grant, Principal, SessionContext, VisibilityError
    from neo4j_agent_memory.spaces import grants_user_agent
    from support.recording import dump

    cache, source = offline

    def bound(user="sam", agent="desk", grants=None):
        return cache.session(SessionContext("visit", user, agent, cache.origin, Principal(agent, "agent"),
                                            grants if grants is not None else grants_user_agent(user, agent)))

    before = await dump(cache.store)
    with pytest.raises(VisibilityError):
        await bound(grants=(Grant("org:", "read"),)).remember([{"role": "user", "content": "denied"}])
    with pytest.raises(VisibilityError):
        await bound(grants=(Grant("user:lee", "read"),)).search("museum")
    for client in (bound("lee"), bound(agent="other")):
        with pytest.raises(LocalStoreError):
            await client.search("museum")
        with pytest.raises(LocalStoreError):
            await client.remember([{"role": "user", "content": "denied"}])
    with pytest.raises(LocalStoreError):
        await cache.forget(Scope("sam", agent_id="desk"))
    assert await dump(cache.store) == before

    client = bound()
    await client.remember([{"role": "user", "content": "Find the museum"}])
    trace = await client.reasoning.start_trace("Find the museum")
    message, start = await entries(cache, ["pending"])
    assert message.scope["user_id"] == "sam" and start.scope["agent_id"] == "desk"
    assert start.args["trace_id"] == trace.id and start.scope["conversation_id"] == "visit"
    assert not {"session_id", "principal", "grants"} & start.args.keys()

    # Reuse the original session after the server stops carrying its user.
    source._clock = lambda: NOW + timedelta(hours=1)
    path = tmp_path / "refresh"
    await session(source).slices.export(path=path)
    await cache.slices.apply(path)
    with pytest.raises(LocalStoreError):
        await client.short_term.get_conversation()
    with pytest.raises(LocalStoreError):
        await client.remember([{"role": "user", "content": "no longer included"}])
    assert await entries(cache, ["pending"]) == [message, start]


async def test_agent_wide_session_can_read_its_pulled_registry_and_ontology(offline, tmp_path):
    from datetime import timedelta
    from neo4j_agent_memory import VisibilityError
    from neo4j_agent_memory.spaces import grants_agent_wide
    from neo4j_agent_memory.write.graphrag_extract import schema_text

    cache, source = offline
    workspace = Scope.workspace()
    await source.agents.create(workspace, "desk", name="Desk", criteria=["Helpful"])
    ontology = await source.ontologies.create(workspace, "travel", name="Travel",
                                              schema=schema_text("general"), source="test")
    await source.ontologies.assign(workspace, "desk", ontology.latest_revision.id)
    source._clock = lambda: NOW + timedelta(hours=1)
    path = tmp_path / "refresh"
    wide = grants_agent_wide("desk")
    await session(source, wide).slices.export(path=path)
    await cache.slices.apply(path)

    client = session(cache, wide)
    assert (await client.agents.get("desk")).name == "Desk"
    assert (await client.agents.criteria("desk")).criteria == ("Helpful",)
    assert (await client.ontologies.get("travel")).latest_revision.id == ontology.latest_revision.id
    restricted = session(cache)
    with pytest.raises(VisibilityError):
        await restricted.agents.get("desk")
    with pytest.raises(VisibilityError):
        await restricted.agents.criteria("desk")
    with pytest.raises(VisibilityError):
        await restricted.ontologies.get("travel")


async def test_local_session_wildcards_do_not_read_pending_users_outside_slice(offline, tmp_path):
    from datetime import timedelta
    from neo4j_agent_memory import Grant, Principal, SessionContext

    cache, source = offline
    value = await cache.long_term.add_fact(RUN, "Secret", "opens", "Friday")
    grants = (Grant("user:*", "read"), Grant("agent:*", "read"))
    tool = cache.session(SessionContext("admin", "", "desk", cache.origin, Principal("editor", "human"), grants))
    assert await tool.lookup(value.identifier)
    source._clock = lambda: NOW + timedelta(hours=1)
    path = tmp_path / "refresh"
    await session(source).slices.export(path=path)
    await cache.slices.apply(path)
    from neo4j_agent_memory import NotFoundError

    with pytest.raises(NotFoundError):
        await tool.lookup(value.identifier)
    assert not (await tool.search("Secret", kinds=["fact"])).hits


class Peer:
    def __init__(self, source, result):
        self.source = source
        self.result = result
        self.sent = []

    async def identify(self):
        return SimpleNamespace(origin=self.source.origin, agent_id="desk")

    async def push(self, batch):
        self.sent.extend(batch)
        reason = {"rejected": "invalid", "blocked": "dependency"}.get(self.result)
        return [SimpleNamespace(entry_id=e.id, result=self.result, reason=reason) for e in batch]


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
