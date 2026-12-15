"""Sync and replay rows of #506. Each request uses one of two disjoint personal grants."""

from dataclasses import replace
from datetime import timedelta
from hashlib import sha256
import json

import httpx
import pytest

from neo4j_agent_memory import (
    ConfigError, Grant, LocalStoreError, Memory, NotFoundError, RemoteError, Scope,
    SessionContext, StoreError, keys, migrate,
)
from neo4j_agent_memory._slice_format import read
from neo4j_agent_memory.outbox import PushReport, entries
from neo4j_agent_memory.reference_server import create_app
from neo4j_agent_memory.remote import MAX_JOURNAL_ENTRIES, MAX_REQUEST_BYTES, Ack, PullRequest
from neo4j_agent_memory.slices import SliceBudget
from protocol_doubles import UnitEmbedder
from support.recording import dump, unchanged
from support.schema_stores import make_version_1_store
from support.sync_cases import A, AGENT, NOW, RUN, cache, event, local_cache, server
from support.sync_http import OTHER, TOKEN, client, sync, token_record
from test_replay_memory import fact


B = Scope("lee", "run-b", agent_id="other", team_id="blue")
DESK = (Grant("org:", "read"), Grant("agent:desk", "write"), Grant("team:red", "read"),
        Grant("user:sam", "write"))
OTHER_RECORD = token_record(OTHER, "other", (
    Grant("org:", "read"), Grant("agent:other", "write"), Grant("team:blue", "read"),
    Grant("user:lee", "write")), team="blue")
TOKENS = token_record(TOKEN, "desk", DESK, team="red") + OTHER_RECORD


@pytest.fixture
def desk(sync):
    # The standard sync fixture additionally grants desk access to Lee.
    sync.path.write_text(TOKENS)
    return sync


@pytest.fixture
async def http(desk):
    # Use raw HTTP for envelope and size checks the typed client would stop locally.
    app = create_app(desk.server, desk.path)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://testserver/v1/",
                                 headers={"Authorization": "Bearer " + TOKEN}) as raw:
        yield raw


async def test_token_selection_and_tombstones(desk, http, tmp_path):
    source = desk.server
    source.embedder = UnitEmbedder(source.config.embedding.dimensions)
    await source.long_term.add_entity(A, "tokShared", "organization")
    tokens = {"tokShared", "tokEve", "tokRemoved", "tokActor"}
    allowed, removed = {}, {}
    for scope in (A, B):
        user, agent, team = scope.user_id, scope.agent_id, scope.team_id
        own = {f"tok{user}", f"tok{agent}", f"tok{team}"}
        allowed[user] = own | {"tokShared"}
        tokens.update(own)
        await source.remember(scope, [{"id": user, "role": "user", "content": f"tok{user}"}])
        await source.long_term.add_fact(scope, "Agent", "has", f"tok{agent}", level="agent")
        await source.long_term.add_fact(scope, "Team", "has", f"tok{team}", level="team")
        old = await source.long_term.add_preference(scope, "visit", "tokRemoved")
        await source.forget_memory(scope, old.identifier, reason="error", by="tokActor")
        removed[user] = old.identifier
    # A run must match both the selected user and the authenticated agent.
    for user, agent in (("sam", "other"), ("lee", "desk")):
        private = f"tokCross{user}"
        tokens.add(private)
        await source.remember(Scope(user, private, agent_id=agent), [{"role": "user", "content": private}])
    await source.long_term.add_preference(Scope("eve", agent_id="desk"), "visit", "tokEve")

    path = tmp_path / "download"
    async with client(create_app(source, desk.path), OTHER) as other, \
            await local_cache(source.config, tmp_path / "other.rl", clock=desk.clock) as second:
        for scope, remote, local in [(A, desk.remote, desk.local), (B, other, second)]:
            user = scope.user_id
            for vectors in (False, True):
                desk.clock.now += timedelta(seconds=1)
                info = await remote.pull(PullRequest([user], personal_vectors=vectors), path)
                assert info.agent_id == scope.agent_id
                assert info.spaces == ("org:", "agent:" + scope.agent_id, "team:" + scope.team_id, "user:" + user)
                _, rows = read(path)
                [tombstone] = [r for r in rows if r["t"] == "tombstone"]
                assert tombstone["identifier"] == removed[user]
                assert set(tombstone) == {"t", "identifier", "origin", "rev", "reason", "at"}
                [message] = [r["props"] for r in rows if "Message" in r.get("labels", ())]
                assert message["id"] == user
                assert ("embedding" in message) is vectors
                if vectors:
                    assert message["embedding"] == source.embedder.embed_query(message["content"])
                wire = path.read_text()
                assert await local.slices.apply(path) == info
                for view in (wire, str(await dump(local.store))):
                    assert {t for t in tokens if t in view} == allowed[user]

    response = await http.post("slices", json={"agent_id": "other", "users": ["sam"]})
    assert response.status_code == 200
    assert json.loads(response.content.splitlines()[0])["agent"] == "desk"
    assert {t for t in tokens if t in response.text} == allowed["sam"]
    async with unchanged(source.store):
        assert (await http.post("slices", json={"users": ["eve"]})).status_code == 403


async def test_local_write_boundaries(desk):
    local = desk.local
    await local.slices.pull(desk.remote, users=["sam"])
    await local.remember(RUN, [{"role": "user", "content": "tokPending"}])
    for call in (
        lambda: local.remember(Scope("eve", "e", agent_id="desk"), [{"role": "user", "content": "eve"}]),
        lambda: local.remember(Scope("sam", "c", agent_id="other"), [{"role": "user", "content": "other"}]),
        lambda: local.long_term.add_fact(A, "a", "b", "c", level="team"),
        lambda: local.long_term.add_fact(A, "a", "b", "c", level="workspace"),
        lambda: local.remember(A, [{"role": "system", "content": "system"}]),
        lambda: local.verdicts.record(RUN, value="success"),
        lambda: local.forget(Scope("sam", agent_id="desk")),
    ):
        async with unchanged(local.store):
            with pytest.raises(LocalStoreError):
                await call()
    async with unchanged(local.store):
        with pytest.raises(ConfigError):
            await local.curation.promote(Scope.workspace(), ["team-item"])


async def test_delivery_receipts_and_rejected_preference_forget(desk, monkeypatch):
    source, local, remote = desk.server, desk.local, desk.remote
    pref = await source.long_term.add_preference(A, "color", "tokGreen")
    await local.slices.pull(remote, users=["sam"])
    await local.remember(RUN, [{"role": "user", "content": "tokOffline"}])
    item = await local.long_term.add_fact(RUN, "City", "is", "tokParis", level="agent")
    batch = await entries(local, ["pending"])
    assert len(batch) == 2
    assert await local.outbox.push(remote) == PushReport(applied=2)
    [head] = await source.lookup(RUN, item.identifier)
    assert head.provenance.principal == AGENT and head.item.text == "City is tokParis"
    async with unchanged(source.store):
        assert await remote.push(batch) == [Ack(e.id, "duplicate") for e in batch]

    await local.forget_memory(A, pref.identifier, reason="error")
    async with unchanged(local.store):
        with pytest.raises(NotFoundError):
            await local.lookup(A, pref.identifier)
    [delete] = await entries(local, ["pending"])
    async with unchanged(source.store):
        report = await local.outbox.push(remote)
        [failure] = report.failures
        assert report == PushReport(rejected=1, failures=(failure,))
        assert (failure.id, failure.state, failure.error) == (delete.id, "rejected", "forbidden")
    desk.clock.now += timedelta(seconds=1)
    await local.slices.pull(remote, users=["sam"])
    assert (await local.lookup(A, pref.identifier))[0].item == pref

    await local.remember(RUN, [{"role": "user", "content": "tokLostReply"}])
    [sent] = await entries(local, ["pending"])
    push = remote.push

    async def lose_reply(batch):
        assert await push(batch) == [Ack(sent.id, "applied")]
        raise ConnectionError("reply lost")

    with monkeypatch.context() as patch:
        patch.setattr(remote, "push", lose_reply)
        with pytest.raises(ConnectionError, match="reply lost"):
            await local.outbox.push(remote)
    assert await entries(local, ["pending"]) == [sent]
    async with unchanged(source.store):
        assert await local.outbox.push(remote) == PushReport(duplicate=1)
    assert [m.content for m in (await source.short_term.get_conversation(RUN)).messages] == [
        "tokOffline", "tokLostReply"]
    assert not await entries(local, ["pending"])


async def test_forbidden_replay_scopes_and_operations(desk):
    # Hold the user constant so a mismatched conversation fails on agent ownership alone.
    foreign = Scope("sam", "foreign", agent_id="other")
    await desk.server.runs.start(foreign, task="tokOtherRun")
    message = event(1)
    for scope in (dict(user_id="lee"), dict(agent_id="other"), dict(team_id="blue"),
                  dict(workspace_id="w"), dict(conversation_id="foreign")):
        entry = replace(message, scope={**message.scope, **scope})
        async with unchanged(desk.server.store):
            assert await desk.remote.push([entry]) == [Ack("1", "rejected", "forbidden")], scope
    delete = event(1, "forget_memory", identifier=keys.new_identifier(), reason="error")
    for entry in (
        fact(level="workspace"), fact(level="team"),
        event(1, "verdicts.record", value="success"), event(1, "review.decide", decision="promote"),
        event(1, "curation.promote", ids=["item"]),
        event(1, "runs.complete", cid="foreign", completed_at=NOW.isoformat(), success=True),
        event(1, "forget", cid=None), event(1, "forget", cid="foreign"),
        replace(delete, scope=dict(delete.scope, user_id="lee")),
    ):
        async with unchanged(desk.server.store):
            assert await desk.remote.push([entry]) == [Ack("1", "rejected", "forbidden")], entry


async def test_invalid_journal_data(desk, http):
    message = event(1).to_dict()
    malformed = [
        dict(message, scope=dict(message["scope"], space="org:")),
        dict(message, extra="forged"),
        *(event(1, **{key: "forged"}).to_dict() for key in (*keys.STAMP_PROPERTIES, "space", "by")),
        fact(level="unknown").to_dict(),
        event(1, role="system").to_dict(),
    ]
    for time in (NOW + timedelta(seconds=301), NOW - timedelta(days=31), NOW.replace(tzinfo=None)):
        malformed.extend([dict(message, created_at=time.isoformat()), event(1, created_at=time.isoformat()).to_dict()])
    for body in malformed:
        async with unchanged(desk.server.store):
            response = await http.post("journal", json=[body])
            assert response.status_code == 200
            assert response.json() == [Ack("1", "rejected", "invalid").to_dict()], body


async def test_hidden_and_missing_identifiers(desk):
    source = desk.server
    hidden = await source.long_term.add_fact(B, "Other", "has", "tokSecret", level="agent")
    visible = await source.long_term.add_fact(A, "Desk", "has", "tokOld", level="agent")
    await source.forget_memory(A, visible.identifier, reason="error")
    async with unchanged(source.store):
        assert await desk.remote.push([fact(identifier=visible.identifier)]) == [Ack("1", "rejected", "forgotten")]
    for state in ("held", "removed", "missing"):
        if state == "removed":
            await source.forget_memory(B, hidden.identifier, reason="error")
        identifier = keys.new_identifier() if state == "missing" else hidden.identifier
        if state != "missing":
            async with unchanged(source.store):
                assert await desk.remote.push([fact(identifier=identifier)]) == [Ack("1", "duplicate")]
        for probe in (fact(identifier=identifier, parentRevs=[hidden.rev]),
                      event(1, "forget_memory", identifier=identifier, reason="error")):
            async with unchanged(source.store):
                assert await desk.remote.push([probe]) == [Ack("1", "rejected", "unknown_identifier")], state


async def test_relationship_fields_online_and_pushed(desk):
    source = desk.server
    actor = source.session(SessionContext(A.conversation_id, "sam", "desk", source.origin, AGENT, DESK, "red"))
    a = await source.long_term.add_entity(A, "Branch", "organization")
    b = await source.long_term.add_entity(A, "Main", "organization")
    for key in sorted(keys.RESERVED_RELATIONSHIP_PROPERTIES):
        properties = {key: ["other"] if key == "sourceMessages" else "other"}
        async with unchanged(source.store):
            with pytest.raises(ValueError, match=key):
                await actor.long_term.add_relationship(a.id, b.id, "KNOWS", properties=properties)
        entry = event(1, "long_term.add_relationship", source_id=a.id, target_id=b.id, relationship_type="KNOWS",
                      properties=properties, references={a.id: a.identifier, b.id: b.identifier})
        async with unchanged(source.store):
            assert await desk.remote.push([entry]) == [Ack("1", "rejected", "invalid")], key


async def test_journal_request_limits(desk, http):
    # Use the real limits, separately. Both bodies otherwise carry valid desk operations.
    async with unchanged(desk.server.store):
        message = event(1, content="x" * (MAX_REQUEST_BYTES + 1))
        assert (await http.post("journal", json=[message.to_dict()])).status_code == 413
    async with unchanged(desk.server.store):
        batch = [event(i).to_dict() for i in range(1, MAX_JOURNAL_ENTRIES + 2)]
        assert len(json.dumps(batch).encode()) < MAX_REQUEST_BYTES
        assert (await http.post("journal", json=batch)).status_code == 413


async def test_bad_token_configuration(desk):
    for old, new in [('team = "red"', 'team = "*"'), ('permission = "write"', 'permission = "admin"')]:
        desk.path.write_text(TOKENS.replace(old, new))
        async with unchanged(desk.server.store):
            with pytest.raises(ConfigError) as error:
                create_app(desk.server, desk.path)
            assert TOKEN not in str(error.value) and sha256(TOKEN.encode()).hexdigest() not in str(error.value)


async def test_token_rotation_preserves_unsent_work(desk):
    local, source, remote = desk.local, desk.server, desk.remote
    await local.slices.pull(remote, users=["sam"])
    [message] = await local.remember(A, [{"role": "user", "content": "tokQueued"}])
    [pending] = await entries(local, ["pending"])
    restricted = [g for g in DESK if g.space != "user:sam"]
    desk.path.write_text(token_record(TOKEN, "desk", restricted, team="red") + OTHER_RECORD)
    async with unchanged(source.store):
        result = await local.outbox.push(remote)
        [failure] = result.failures
        assert result == PushReport(rejected=1, failures=(failure,))
        assert (failure.id, failure.state, failure.error) == (pending.id, "rejected", "forbidden")
    assert await local.outbox.rejected() == [failure]
    assert await local.store.read("MATCH (m:Message {space:'quarantine:'}) RETURN m.id AS id", {}) == [
        {"id": message.id}]
    desk.path.write_text(TOKENS)
    async with unchanged(source.store):
        assert await local.outbox.push(remote) == PushReport()
    await local.outbox.retry([pending.id])
    assert await local.outbox.push(remote) == PushReport(applied=1)
    assert not await local.outbox.rejected()
    assert [m.content for m in (await source.short_term.get_conversation(A)).messages] == ["tokQueued"]

    await local.remember(RUN, [{"role": "user", "content": "tokUnsent"}])
    [unsent] = await entries(local, ["pending"])
    for file, status in ((OTHER_RECORD, 401), ("[[tokens", 503)):
        desk.path.write_text(file)
        async with unchanged(source.store), unchanged(local.store):
            with pytest.raises(RemoteError) as error:
                await local.outbox.push(remote)
            assert error.value.status == status
            assert await entries(local, ["pending"]) == [unsent]
    desk.path.write_text(TOKENS)
    assert await local.outbox.push(remote) == PushReport(applied=1)
    assert [m.content for m in (await source.short_term.get_conversation(RUN)).messages] == ["tokUnsent"]


async def test_expired_search_keeps_pending_journal(desk):
    local = desk.local
    await desk.server.long_term.add_fact(A, "Shop", "has", "tokPulled", level="agent")
    info = await local.slices.pull(desk.remote, users=["sam"])
    assert "tokPulled" in str(await dump(local.store))
    await local.remember(RUN, [{"role": "user", "content": "tokPersonal"}])
    pending = await entries(local, ["pending"])
    assert len(pending) == 1
    desk.clock.now = info.expires_at + timedelta(seconds=1)
    # Setup performs the required purge. The refused read itself must change nothing.
    await local.setup()
    async with unchanged(local.store), unchanged(desk.server.store):
        with pytest.raises(LocalStoreError, match="expired"):
            await local.search("tokPulled", A)
    assert not await local.store.read(
        "MATCH (n) WHERE n.syncState IN ['pulled', 'derived'] OR n.space STARTS WITH 'user:' "
        "OR n.priorSpace STARTS WITH 'user:' RETURN n.id", {})
    assert await entries(local, ["pending"]) == pending
    assert (await local.slices.pull(desk.remote, users=["sam"])).push_report == PushReport(applied=1)
    assert [m.content for m in (await desk.server.short_term.get_conversation(RUN)).messages] == ["tokPersonal"]


async def test_clamped_pull_of_migrated_statements(store, cache, config, tmp_path):
    # The public writer only creates schema-v2 statements with an identifier and space.
    await make_version_1_store(store)
    await store.write(
        "UNWIND $facts AS f CREATE (:Statement:Fact {id:f, subject:'Shop', predicate:'has', object:f, "
        "text:'Shop has ' + f, saidAt:$now})", {"facts": ["tokFirst", "tokLast"], "now": NOW})
    await migrate(store, config)
    source = await server(store, config.with_values({"slices.max_items": 3, "slices.max_bytes": 100_000}))
    tokens = tmp_path / "tokens.toml"
    tokens.write_text(TOKENS)
    path = tmp_path / "download"
    async with client(create_app(source, tokens)) as remote:
        info = await remote.pull(PullRequest(["sam"], budget=SliceBudget(10**9, 10**12)), path)
    header, rows = read(path)
    assert header["budget"] == {"max_items": 3, "max_bytes": 100_000}
    # Acme and its alias occupy two slots ahead of the two equally recent legacy facts.
    assert header["budgetedNodes"] == 3 and header["budgetedBytes"] <= 100_000
    [selected] = [row["props"] for row in rows if "Fact" in row.get("labels", ())]
    assert selected["id"] == "tokFirst" and "curated" not in selected
    wire = path.read_text()
    assert await cache.slices.apply(path) == info
    for view in (wire, str(await dump(cache.store))):
        assert "tokFirst" in view and "Acme" in view
        assert "tokLast" not in view and "Robert" not in view and "Bob runs Acme" not in view
    assert (await cache.lookup(A, selected["identifier"])) == await source.lookup(A, selected["identifier"])


async def test_interrupted_full_width_pull(store, config, tmp_path, monkeypatch):
    # The default-limit stress cases live in test_slices_apply. Force a page boundary
    # here to interrupt apply after the first vector from each HTTP server.
    from neo4j_agent_memory import _slice_batches

    cfg = config.with_values({"agents.enabled": True, "embedding.dimensions": 1536})
    now = NOW
    source = Memory(store, UnitEmbedder(1536), cfg, clock=lambda: now)
    await source.setup()
    text = ["tokOne", "tokTwo", "tokThree"]
    tokens = tmp_path / "tokens.toml"
    tokens.write_text(TOKENS)
    path = tmp_path / "download"
    async with client(create_app(source, tokens)) as remote, \
            await local_cache(cfg, tmp_path / "offline.rl", outbox=True) as local:
        await local.slices.pull(remote, users=["sam"])
        await local.remember(RUN, [{"role": "user", "content": "tokPending"}])
        [pending] = await entries(local, ["pending"])
        now += timedelta(minutes=1)
        await source.remember(A, [{"role": "user", "content": t} for t in text])
        info = await remote.pull(PullRequest(["sam"], personal_vectors=True), path)
        monkeypatch.setattr(_slice_batches, "MAX_BYTES", 10_000)
        commit = local.store.write_batch

        async def interrupt(ops):
            await commit(ops)
            if any("embedding" in row.get("props", {}) for _, p in ops for row in p.get("rows", [])):
                raise StoreError("interrupted", committed=True)

        with monkeypatch.context() as patch:
            patch.setattr(local.store, "write_batch", interrupt)
            with pytest.raises(StoreError, match="interrupted"):
                await local.slices.apply(path)
        assert path.exists()
        assert await entries(local, ["pending"]) == [pending]
        pulled = "MATCH (m:Message {syncState:'pulled'}) RETURN "
        assert await local.store.read(pulled + "count(m) AS n", {}) == [{"n": 1}]
        async with unchanged(local.store):
            with pytest.raises(LocalStoreError, match="unfinished"):
                await local.short_term.get_conversation(A)
        assert await local.slices.apply(path) == info and not path.exists()
        assert [m.content for m in (await local.short_term.get_conversation(A)).messages] == text
        assert await local.store.read(pulled + "DISTINCT size(m.embedding) AS n", {}) == [{"n": 1536}]
        assert await entries(local, ["pending"]) == [pending]
