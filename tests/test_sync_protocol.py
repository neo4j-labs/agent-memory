"""Real HTTP round trips between a local Relate file and the two reference server backends."""

from copy import deepcopy
from dataclasses import replace
from datetime import timedelta

import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from neo4j_agent_memory import LocalStoreError, Principal, RemoteError, SessionContext
from neo4j_agent_memory._slice_format import read
from neo4j_agent_memory.outbox import entries
from neo4j_agent_memory.reference_server import create_app
from neo4j_agent_memory.remote import Ack, PullRequest
from neo4j_agent_memory.spaces import grants_team_writer
from support.recording import dump
from support.sync_cases import event
from support.sync_cases import A, seed
from support.hostile_slices import HOSTILE_MUTATIONS, payload, tamper

from support.sync_http import OTHER, client, sync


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
        for case in HOSTILE_MUTATIONS:
            header, records = deepcopy(original)
            tamper(case, header, records)
            body = payload(header, records)
            with pytest.raises((RemoteError, LocalStoreError)):
                await sync.local.slices.pull(remote, users=["sam"])
            assert await dump(sync.local.store) == before, case
        # A well-formed response for a *different request* must also be refused.
        for changes in [
            {"users": ["sam", "lee"], "spaces": [*original[0]["spaces"], "user:lee"]},
            {"personalVectors": True},
            {"budgetedNodes": 0, "budgetedBytes": 0},
        ]:
            body = payload(dict(original[0], **changes), original[1])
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
