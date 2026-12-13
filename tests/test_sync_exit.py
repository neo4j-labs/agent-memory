"""Real HTTP round trips between a local Relate file and the two reference server backends."""

from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from hashlib import sha256
from itertools import count
from pathlib import Path
from shutil import which

import httpx
import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from neo4j_agent_memory import (
    Grant, LocalStoreError, Memory, NotFoundError, Principal, RemoteError, Scope, SessionContext, keys,
)
from neo4j_agent_memory._slice_format import read
from neo4j_agent_memory.nams import NamsRemote
from neo4j_agent_memory.outbox import entries
from neo4j_agent_memory.reference_server import create_app
from neo4j_agent_memory.remote import Ack, PullRequest
from neo4j_agent_memory.spaces import grants_team_writer
from neo4j_agent_memory.stores import RelateStore
from support.recording import dump
from test_replay import event
from test_slices_export import A, NOW, seed
from test_slices_hostile import HOSTILE_CASES, _payload, _tamper
from write_fakes import ScriptedLLM, item, items_reply

TOKEN = "desk-example"
OTHER = "other-example"
GRANTS = (Grant("org:", "read"), Grant("agent:desk", "write"), Grant("team:red", "read"),
          Grant("user:sam", "write"), Grant("user:lee", "write"))


def _token(key, agent, grants, *, team=None):
    lines = ["[[tokens]]", f'hash = "sha256:{sha256(key.encode()).hexdigest()}"',
             f'principal = {{ id = "{agent}", kind = "agent" }}']
    if team:
        lines.append(f'team = "{team}"')
    lines.append("grants = [")
    lines.extend(f'  {{ space = "{g.space}", permission = "{g.permission}" }},' for g in grants)
    return "\n".join([*lines, "]", ""])


def _tokens(path, grants=GRANTS):
    other = (Grant("org:", "read"), Grant("agent:other", "write"), Grant("user:sam", "write"))
    path.write_text(_token(TOKEN, "desk", grants, team="red") + _token(OTHER, "other", other))


def client(app, token=TOKEN):
    return NamsRemote(endpoint="http://testserver", api_key=token, transport=httpx.ASGITransport(app))


@dataclass
class Clock:
    now: datetime = NOW

    def __call__(self):
        return self.now


@dataclass
class Sync:
    server: Memory
    local: Memory
    remote: NamsRemote
    clock: Clock
    path: Path


def scripted():
    return ScriptedLLM(items_reply(item("fact", 1, "Acme is open", subject="Acme", predicate="is",
                                       object="open", about_speaker=False)))


@pytest.fixture
async def sync(store, config, tmp_path):
    clock = Clock()
    config = config.with_values({"agents.enabled": True})
    server = Memory(store, config=config.with_values({"distill.enabled": True, "distill.prompt": "distill-v3"}), llm=scripted(), clock=clock)
    await server.setup()
    local = Memory(await RelateStore.open(tmp_path / "cache.rl"), clock=clock,
                   config=config.with_values({"local.enabled": True, "outbox.enabled": True}))
    try:
        await local.setup()
        path = tmp_path / "tokens.toml"
        _tokens(path)
        async with client(create_app(server, path)) as remote:
            yield Sync(server, local, remote, clock, path)
    finally:
        await local.close()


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


async def test_same_server_graph_as_online_including_actual_run_times(sync, tmp_path, monkeypatch):
    server, local, remote, clock = sync.server, sync.local, sync.remote, sync.clock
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


async def test_forged_verdict_and_system_message(sync):
    before = await dump(sync.server.store)
    for entry, reason in ((event(1, "verdicts.record", value="success"), "forbidden"),
                          (event(1, role="system"), "invalid")):
        assert await sync.remote.push([entry]) == [Ack(entry.id, "rejected", reason)]
        assert await dump(sync.server.store) == before


async def test_forged_scope_writer_and_level(sync):
    before = await dump(sync.server.store)
    entry = event(1)
    for bad, reason in [
        (replace(entry, scope=dict(entry.scope, space="org:")), "invalid"),
        (replace(entry, scope=dict(entry.scope, agent_id="other")), "forbidden"),
        (event(1, by="forged"), "invalid"),
        (event(1, principalKind="human"), "invalid"),
        (event(1, origin=sync.local.origin), "invalid"),
        (event(1, "long_term.add_fact", level="workspace"), "forbidden"),
        (event(1, "long_term.add_fact", level="team"), "forbidden"),
    ]:
        assert await sync.remote.push([bad]) == [Ack(bad.id, "rejected", reason)]
        assert await dump(sync.server.store) == before


async def test_hostile_slices_rejected_before_any_mutation(sync, tmp_path):
    from neo4j_agent_memory.slices import SliceBudget

    await seed(sync.server)
    await sync.local.slices.pull(sync.remote, users=["sam"])
    before = await dump(sync.local.store)
    sync.clock.now += timedelta(minutes=2)
    target = tmp_path / "valid.jsonl"
    await sync.remote.pull(PullRequest(("sam",)), target)
    original = read(target)

    async def hostile(request):
        return Response(body, media_type="application/x-ndjson")

    info = await sync.remote.identify()

    async def metadata(request):
        return JSONResponse(info.to_dict())

    app = Starlette(routes=[Route("/v1/meta", metadata), Route("/v1/slices", hostile, methods=["POST"])])
    async with client(app) as remote:
        # A one-byte change in whitespace preserves the JSON but invalidates the digest.
        lines = target.read_bytes().splitlines(keepends=True)
        for body in (b"".join(lines[:-1]), lines[0] + b" " + b"".join(lines[1:])):
            with pytest.raises(RemoteError):
                await sync.local.slices.pull(remote, users=["sam"])
            assert await dump(sync.local.store) == before
        for group in HOSTILE_CASES:
            for case in group:
                header, records = deepcopy(original)
                _tamper(case, header, records)
                body = _payload(header, records)
                with pytest.raises((RemoteError, LocalStoreError)):
                    await sync.local.slices.pull(remote, users=["sam"])
                assert await dump(sync.local.store) == before, case
        # A well-formed response for a *different request* must also be refused.
        for changes in [
            {"users": ["sam", "lee"], "spaces": [*original[0]["spaces"], "user:lee"]},
            {"personalVectors": True},
            {"budgetedNodes": 0, "budgetedBytes": 0},
        ]:
            body = _payload(dict(original[0], **changes), original[1])
            with pytest.raises(LocalStoreError):
                await sync.local.slices.pull(remote, users=["sam"])
            assert await dump(sync.local.store) == before
        body = target.read_bytes()
        with pytest.raises(LocalStoreError, match="requested budget"):
            await sync.local.slices.pull(remote, users=["sam"], budget=SliceBudget(0, 0))
        assert await dump(sync.local.store) == before
        # A valid file through the very same endpoint must apply, ruling out transport-only failures.
        assert (await sync.local.slices.pull(remote, users=["sam"])).slice_id == original[0]["sliceId"]


async def test_tokens_never_share_agent_records(sync, tmp_path):
    await seed(sync.server)
    async with client(create_app(sync.server, sync.path), OTHER) as other:
        for remote, agent, allowed, denied in [(sync.remote, "desk", "run-a", "run-c"),
                                                (other, "other", "run-c", "run-a")]:
            file = tmp_path / agent
            info = await remote.pull(PullRequest(("sam",)), file)
            assert info.agent_id == agent
            assert {s for s in info.spaces if s.startswith("agent:")} == {"agent:" + agent}
            _, rows = read(file)
            assert {r["key"] for r in rows if "Message" in r.get("labels", [])} == {"m-" + allowed}
            assert "fact for " + allowed in file.read_text()
            assert "fact for " + denied not in file.read_text()


async def test_pull_ignores_agent_id_in_body(sync, tmp_path):
    # A hand-written request can send fields absent from a normal client.
    class ForgedRequest(PullRequest):
        def to_dict(self):
            return dict(super().to_dict(), agent_id="other")

    await seed(sync.server)
    file = tmp_path / "forged"
    info = await sync.remote.pull(ForgedRequest(("sam",)), file)
    assert info.agent_id == "desk" and "agent:desk" in info.spaces
    assert "agent:other" not in info.spaces
    assert "fact for run-a" in file.read_text() and "fact for run-c" not in file.read_text()


async def test_team_read_grant_and_no_local_team_writes(sync, tmp_path):
    writer = sync.server.session(SessionContext("team-write", "sam", "desk", sync.server.origin,
                                                Principal("editor", "human"), grants_team_writer("red"), "red"))
    team = await writer.long_term.add_fact("Team", "meets", "Monday", level="team")
    info = await sync.local.slices.pull(sync.remote, users=["sam"])
    assert "team:red" in info.spaces
    assert (await sync.local.lookup(A, team.identifier))[0].item.id == team.id
    async with client(create_app(sync.server, sync.path), OTHER) as other:
        file = tmp_path / "other"
        info = await other.pull(PullRequest(("sam",)), file)
        assert "team:red" not in info.spaces
        assert team.identifier not in file.read_text() and "Monday" not in file.read_text()
    before = await dump(sync.local.store)
    with pytest.raises(LocalStoreError):
        await sync.local.long_term.add_fact(A, "Team", "meets", "Tuesday", level="team")
    assert not await entries(sync.local, ["pending"])
    assert await dump(sync.local.store) == before


async def _refuse_reissued(sync, path, reason):
    # Give a previously valid body a fresh timestamp to exercise the cache's
    # own deletion records independently of the older-slice check.
    before = await dump(sync.local.store)
    sync.clock.now += timedelta(minutes=1)
    header, rows = read(path)
    path.write_bytes(_payload(dict(header, issuedAt=sync.clock.now), rows))
    with pytest.raises(LocalStoreError, match=reason):
        await sync.local.slices.apply(path)
    assert await dump(sync.local.store) == before


@pytest.mark.parametrize("author", ["desk", "other"])
async def test_team_demotion_withdraws_only_the_published_revision(sync, tmp_path, author):
    from neo4j_agent_memory import engine
    from test_curation_exit import reviewer

    local, remote, clock = sync.local, sync.remote, sync.clock
    memory = Memory(sync.server.store, config=sync.server.config.with_values({"curation.enabled": True}),
                    clock=clock)
    await memory.setup()
    scope = Scope("sam", "team-source", agent_id=author)
    fact = await memory.long_term.add_fact(scope, "Team", "meets", "Friday", level="agent")
    await engine.run_stage(memory, "curation", Scope.workspace())
    [proposal] = await memory.review.pending(Scope.workspace(), kind="promotion")
    session = reviewer(memory, team="red")
    await session.review.decide(proposal.id, "promote", level="team")
    await local.slices.pull(remote, users=["sam"])
    [published] = await local.lookup(A, fact.identifier)
    assert published.space == "team:red" and published.rev != fact.rev
    old = tmp_path / "published"
    await remote.pull(PullRequest(("sam",)), old)

    clock.now += timedelta(minutes=1)
    assert await session.curation.demote([fact.id], reason="Schedule changed") == 1
    [restored] = await memory.lookup(scope, fact.identifier)
    assert restored.space == "agent:" + author and restored.rev not in (fact.rev, published.rev)
    info = await local.slices.pull(remote, users=["sam"])
    assert "team:red" in info.spaces and info.withdrawals == 1 and info.tombstones == 0
    assert await local.store.read(
        "MATCH (w:Withdrawal) RETURN w.identifier AS id, w.rev AS rev, w.space AS space, "
        "w.origin AS origin, w.withdrawnBy AS actor", {}) == [
            {"id": fact.identifier, "rev": published.rev, "space": "team:red", "origin": memory.origin, "actor": None}]
    assert not await local.store.read("MATCH (s:Statement {space:'team:red'}) RETURN s.id", {})
    if author == "desk":
        [own] = await local.lookup(A, fact.identifier)
        assert (own.space, own.rev) == (restored.space, restored.rev)
    else:
        with pytest.raises(NotFoundError):
            await local.lookup(A, fact.identifier)
    async with client(create_app(sync.server, sync.path), OTHER) as other:
        info = await other.pull(PullRequest(("sam",)), tmp_path / "outside")
        assert "team:red" not in info.spaces and info.withdrawals == 0

    await _refuse_reissued(sync, old, "withdrawn memory")


async def test_removed_grant_quarantines_only_that_users_writes(sync):
    await sync.local.slices.pull(sync.remote, users=["sam", "lee"])
    _tokens(sync.path, [grant for grant in GRANTS if grant.space != "user:sam"])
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
    _tokens(sync.path)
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


@pytest.mark.parametrize("pull", [False, True], ids=["push", "pull"])
async def test_conflicting_revision_quarantines_local_edit_and_preserves_one_server_head(sync, monkeypatch, pull):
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
    if pull:
        report = (await local.slices.pull(sync.remote, users=["sam"])).push_report
    else:
        report = await local.outbox.push(sync.remote)
    assert report.rejected == 1
    [failure] = report.failures
    assert (failure.id, failure.error) == (entry.id, "conflict")
    assert await local.outbox.rejected() == [failure]
    assert await dump(server.store) == before
    [head] = await server.lookup(A, original.identifier)
    assert head.rev == winner.rev and head.item.chosen == "bus" and head.conflict is None
    if pull:
        [observed] = await local.lookup(A, original.identifier)
        assert observed.rev == winner.rev and observed.item.chosen == "bus"
        assert failure.args["chosen"] == "ferry"
        assert not await local.store.read("MATCH (r:MemoryRevision {rev:$rev}) RETURN r.id", {"rev": original.rev})
    else:
        assert await local.store.read(
            "MATCH (s:Statement {identifier:$id, space:'quarantine:'}) RETURN s.rev AS rev",
            {"id": original.identifier}) == [{"rev": child.rev}]
        with pytest.raises(NotFoundError):
            await local.lookup(A, original.identifier)
    await local.outbox.discard([entry.id])
    if pull:
        assert (await local.lookup(A, original.identifier))[0].rev == winner.rev
    assert not await local.store.read("MATCH (t:Tombstone) RETURN t.id", {})
    assert await dump(server.store) == before
    sync.clock.now += timedelta(minutes=1)
    await local.slices.pull(sync.remote, users=["sam"])
    [pulled] = await local.lookup(A, original.identifier)
    assert (pulled.origin, pulled.rev, pulled.item.chosen) == (server.origin, winner.rev, "bus")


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
    _tokens(sync.path, [*GRANTS, Grant("agent:desk", "forget")])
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


async def test_only_visible_tombstones_without_space_or_actor(sync, tmp_path):
    visible = set()
    hidden = set()
    for scope, level, expected in [
        (A, "agent", visible), (A, "personal", visible),
        (A, "team", visible),
        (Scope("sam", "hidden", agent_id="other"), "agent", hidden),
        (Scope("sam", "elsewhere", agent_id="desk", team_id="blue"), "team", hidden),
        (Scope("lee", "another", agent_id="desk"), "personal", hidden),
    ]:
        fact = await sync.server.long_term.add_fact(scope, "Clinic", "opens", "Friday", level=level)
        expected.add(fact.identifier)
        await sync.server.forget_memory(scope, fact.identifier, reason="error", by="private-actor")
    file = tmp_path / "redacted"
    info = await sync.remote.pull(PullRequest(("sam",)), file)
    assert info.tombstones == 3
    deleted = [r for r in read(file)[1] if r["t"] == "tombstone"]
    assert {t["identifier"] for t in deleted} == visible
    assert all(set(t) == {"t", "identifier", "origin", "reason", "at", "rev"} for t in deleted)
    assert all(value not in file.read_text() for value in [*hidden, "private-actor"])
    await sync.local.slices.pull(sync.remote, users=["sam"])
    assert await sync.local.store.read(
        "MATCH (t:Tombstone) RETURN t.identifier AS id, t.space AS space, t.forgottenBy AS actor ORDER BY id",
        {}) == [{"id": i, "space": None, "actor": None} for i in sorted(visible)]


async def test_workspace_unpublish_removes_skill_and_retains_withdrawal_across_pulls(sync):
    from test_skills_namespace import finish, run, setup

    # Use the scripted skill stage against the reference server's own store.
    author = await setup(sync.server.store, sync.server.config)
    agent, workspace = Scope.agent("other"), Scope.workspace()
    for cid in ("first", "second"):
        await run(author, cid, agent="other")
    sid = await finish(author, agent, await author.skills.distill(agent))
    await sync.server.skills.publish(workspace, sid, audience="workspace")
    [row] = await sync.server.store.read("MATCH (s:Skill {id:$id}) RETURN s.identifier AS id", {"id": sid})
    await sync.local.slices.pull(sync.remote, users=["sam"])
    [promoted] = await sync.local.lookup(A, row["id"])
    assert (promoted.space, promoted.origin) == ("org:", sync.server.origin)

    sync.clock.now += timedelta(minutes=1)
    await sync.server.skills.unpublish(workspace, sid, by="private-actor")
    for _ in range(2):
        sync.clock.now += timedelta(minutes=1)
        info = await sync.local.slices.pull(sync.remote, users=["sam"])
        assert info.withdrawals == 1 and info.tombstones == 0
        with pytest.raises(NotFoundError):
            await sync.local.lookup(A, promoted.identifier)
        assert not await sync.local.store.read("MATCH (s:Skill) RETURN s.id", {})
        assert await sync.local.store.read(
            "MATCH (w:Withdrawal) RETURN w.identifier AS id, w.rev AS rev, w.origin AS origin, "
            "w.space AS space, w.withdrawnBy AS actor", {}) == [
                {"id": promoted.identifier, "rev": promoted.rev, "origin": sync.server.origin,
                 "space": "org:", "actor": None}]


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
    await _refuse_reissued(sync, old_entities, "tombstoned memory")
    await _refuse_reissued(sync, old_messages, "node predates erasure")


async def test_zero_budget_keeps_a_pin_until_the_server_withdraws_it(sync, tmp_path):
    from neo4j_agent_memory.slices import SliceBudget

    entity = await sync.server.long_term.add_entity(A, "Acme", "organization")
    unpinned = await sync.server.long_term.add_entity(A, "Bakery", "organization")
    # Keep the decision local through refresh: an acknowledged write would already belong to the server.
    local = Memory(await RelateStore.open(tmp_path / "pins.rl"), clock=sync.clock,
                   config=sync.local.config.with_values({"outbox.enabled": False}))
    try:
        await local.setup()
        await local.slices.pull(sync.remote, users=["sam"])
        assert await local.lookup(A, unpinned.identifier)
        decision = await local.reasoning.record_decision(A, chosen="visit", entities=[entity.id], level="agent")
        sync.clock.now += timedelta(minutes=1)
        budget = SliceBudget(0, 0)
        info = await local.slices.pull(sync.remote, users=["sam"], budget=budget)
        assert not info.withdrawn
        with pytest.raises(NotFoundError):
            await local.lookup(A, unpinned.identifier)
        assert await local.lookup(A, decision.identifier)
        assert await local.store.read(
            "MATCH (d:Statement {id:$id})-[:ABOUT]->(e:Entity) RETURN d.space AS space, e.id AS id",
            {"id": decision.id}) == [{"space": "agent:desk", "id": entity.id}]
        sync.clock.now += timedelta(minutes=1)
        await sync.server.forget_memory(A, entity.identifier, reason="error")
        info = await local.slices.pull(sync.remote, users=["sam"], budget=budget)
        assert info.withdrawn == (entity.id,)
        assert await local.store.read("MATCH (d:Statement {id:$id}) RETURN d.space AS space",
                                      {"id": decision.id}) == [{"space": "quarantine:"}]
        with pytest.raises(NotFoundError):
            await local.lookup(A, decision.identifier)
    finally:
        await local.close()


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
        _tokens(path)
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


@pytest.mark.parametrize("erase", [True, False], ids=["remove", "demote"])
async def test_scored_workspace_fact_leaves_an_unrelated_agents_slice(sync, erase):
    from test_curation_proposals import W, evidence, scripted as curator

    memory = await curator(sync.server.store, sync.server.config, clock=sync.clock,
                           extra={"curation.promote_at": 0.6})
    await evidence(memory, "sam", "a", verdict="success")
    await evidence(memory, "lee", "b", verdict="success")
    await memory.flush()
    [row] = await memory.store.read(
        "MATCH (p:Proposal {status:'promoted', rule:'score'})-[:PROPOSES]->(s:Statement {space:'org:'}) "
        "RETURN s.id AS id, s.identifier AS identifier, p.score AS score", {})
    assert row["score"] == pytest.approx(0.68)
    identifier = row["identifier"]
    await sync.local.slices.pull(sync.remote, users=["sam"])
    [published] = await sync.local.lookup(A, identifier)
    assert published.space == "org:" and published.origin == sync.server.origin
    if erase:
        await memory.curation.remove(W, [row["id"]])
    else:
        await memory.curation.demote(W, [row["id"]], reason="New evidence")
        [restored] = await memory.lookup(W, identifier)
        assert restored.space == "agent:a"
    sync.clock.now += timedelta(minutes=2)
    info = await sync.local.slices.pull(sync.remote, users=["sam"])
    if erase:
        assert info.tombstones == 1
    else:
        assert info.withdrawals == 1
        assert await sync.local.store.read(
            "MATCH (w:Withdrawal {identifier:$id}) RETURN w.space AS space, w.rev AS rev",
            {"id": identifier}) == [{"space": "org:", "rev": published.rev}]
    with pytest.raises(NotFoundError):
        await sync.local.lookup(A, identifier)
