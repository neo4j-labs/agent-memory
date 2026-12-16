"""Exercise the reference ASGI application in process, on both supported stores."""

from datetime import datetime, timezone
import hashlib
import json
import logging
import subprocess
import sys

import httpx
import pytest

from neo4j_agent_memory import ConfigError, Grant, Principal, RemoteError, keys, outbox
from neo4j_agent_memory.nams import NamsRemote
from neo4j_agent_memory.reference_server import create_app
from neo4j_agent_memory.remote import API_REVISION, LIBRARY_VERSION, VERSION_HEADER, Ack, PullRequest
from neo4j_agent_memory.schema.manager import CURRENT_VERSION
from neo4j_agent_memory.slices import SliceBudget
from support.recording import dump
from support.sync_cases import SCOPE, cache, event, seed, server

URL = "http://testserver"
TOKEN = "example-only"
AUTH = {"Authorization": "Bearer " + TOKEN}
DIGEST = "sha256:" + hashlib.sha256(TOKEN.encode()).hexdigest()
FILE = f"""
[[tokens]]
hash = "{DIGEST}"
principal = {{ id = "desk", kind = "agent" }}
team = "red"
grants = [
    {{ space = "org:", permission = "read" }},
    {{ space = "agent:desk", permission = "write" }},
    {{ space = "team:red", permission = "read" }},
    {{ space = "user:sam", permission = "write" }},
    {{ space = "user:lee", permission = "read", part = "runs" }},
    {{ space = "user:*", permission = "read", part = "numbers" }},
]
"""


INVALID_BINDINGS = [
    (f'{field} = "{value}"', f'{field} = "{bad}"')
    for field, value in (("id", "desk"), ("team", "red"))
    for bad in ("", "   ", "*", "partial*")
]


def _file(tmp_path, text=FILE):
    path = tmp_path / "tokens.toml"
    path.write_text(text)
    return path


def _entry(i=1):
    return outbox.JournalEntry(f"entry-{i}", i, "remember", {"user_id": "sam"}, {},
                               datetime(2026, 12, 10, tzinfo=timezone.utc))


async def test_oversized_requests_are_rejected_before_replay(store, config, tmp_path, monkeypatch):
    from neo4j_agent_memory import reference_server

    memory = await server(store, config)
    app = create_app(memory, _file(tmp_path))
    monkeypatch.setattr(reference_server, "MAX_REQUEST_BYTES", 512)
    monkeypatch.setattr(reference_server, "MAX_JOURNAL_ENTRIES", 1)

    async def chunks():
        yield b"[" + b" " * 256
        yield b" " * 256 + b"]"

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url=URL, headers=AUTH) as client:
        assert (await client.post("/v1/journal", content=chunks())).status_code == 413
        assert (await client.post("/v1/journal", json=[_entry().to_dict(), _entry(2).to_dict()])).status_code == 413
    assert not await memory.store.read("MATCH (p:PipelineMeta) WHERE p.id STARTS WITH 'replay:' RETURN p.id", {})


async def test_failed_replay_still_audits_request_users(store, config, tmp_path, monkeypatch, caplog):
    memory = await server(store, config)
    app = create_app(memory, _file(tmp_path))

    async def fail(*args):
        raise RuntimeError("injected store failure")

    monkeypatch.setattr("neo4j_agent_memory._replay._one", fail)
    caplog.set_level(logging.INFO, logger="neo4j_agent_memory.reference_server")
    data = [_entry().to_dict(), {**_entry(2).to_dict(), "scope": {"user_id": "lee"}}]
    transport = httpx.ASGITransport(app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url=URL, headers=AUTH) as client:
        assert (await client.post("/v1/journal", json=data)).status_code == 500
    [audit] = [json.loads(row.message) for row in caplog.records if row.name == "neo4j_agent_memory.reference_server"]
    assert audit["entries"] == 2 and audit["users"] == ["lee", "sam"]


async def test_meta_binding_and_only_three_routes(store, config, tmp_path):
    memory = await server(store, config)
    app = create_app(memory, _file(tmp_path))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url=URL, headers=AUTH) as client:
        response = await client.get("/v1/meta")
        assert response.status_code == 200 and response.headers[VERSION_HEADER] == LIBRARY_VERSION
        assert response.json() == {
            "agent_id": "desk", "users": ["sam"], "library_version": LIBRARY_VERSION,
            "api_revision": API_REVISION, "origin": memory.origin, "schema_version": CURRENT_VERSION,
            "embedding_model": config.embedding.model, "embedding_dimensions": config.embedding.dimensions,
        }
        assert (await client.get("/v1/meta/")).status_code == 404
        assert (await client.post("/v1/meta")).status_code == 405
        assert (await client.head("/v1/meta")).status_code == 405
        assert (await client.get("/v1/slices")).status_code == 405
        assert (await client.get("/v1/journal")).status_code == 405
        assert (await client.get("/v1/conversations")).status_code == 404
    wildcards = FILE.replace("user:sam", "user:*").replace("agent:desk", "agent:*").replace("team:red", "team:*")
    path = _file(tmp_path, wildcards)
    app = create_app(memory, path)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url=URL, headers=AUTH) as client:
        assert (await client.get("/v1/meta")).json()["users"] == ["*"]


async def test_metadata_uses_the_recorded_embedding_model_after_reopen(store, config, tmp_path):
    from neo4j_agent_memory import Memory
    from neo4j_agent_memory.stores import RelateStore
    from support.sync_cases import NOW

    await server(store, config)
    memory = await server(store, config.with_values({"embedding.model": None}))
    app = create_app(memory, _file(tmp_path))
    async with NamsRemote(URL, TOKEN, transport=httpx.ASGITransport(app)) as remote:
        meta = await remote.identify()
        assert meta.embedding_model == config.embedding.model
        assert meta.embedding_dimensions == config.embedding.dimensions
        # A cache initialized from /meta must accept the schema in the slice header.
        local_config = memory.config.with_values({
            "local.enabled": True, "embedding.model": meta.embedding_model,
            "embedding.dimensions": meta.embedding_dimensions,
        })
        local = Memory(await RelateStore.open(tmp_path / "cache.rl"), config=local_config, clock=lambda: NOW)
        try:
            await local.setup()
            info = await local.slices.pull(remote, users=["sam"])
            assert info.origin == meta.origin
        finally:
            await local.close()


async def test_slice_request_uses_only_token_identity(store, config, tmp_path):
    memory = await server(store, config)
    app = create_app(memory, _file(tmp_path))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url=URL, headers=AUTH) as client:
        response = await client.post("/v1/slices", json={"agent_id": "other", "users": ["sam"]})
        assert response.status_code == 200
        header = json.loads(response.content.splitlines()[0])
        assert header["agent"] == "desk"
        assert header["spaces"] == ["org:", "agent:desk", "team:red", "user:sam"]
        refused = await client.post("/v1/slices", json={"agent_id": "other", "users": ["lee"]})
        assert refused.status_code == 403


async def test_remote_workspace_budget(store, config, tmp_path, caplog, cache):
    memory = await server(store, config.with_values({"slices.max_items": 5, "slices.max_bytes": 100_000}))
    for i in range(6):
        await memory.long_term.add_entity(SCOPE, f"Company {i}", "organization")
    app = create_app(memory, _file(tmp_path))
    caplog.set_level(logging.INFO, logger="neo4j_agent_memory.reference_server")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url=URL, headers=AUTH) as client:
        for request, items, size, count in [
            ({"max_items": 10**12, "max_bytes": 10**15}, 5, 100_000, 5),
            ({"max_items": 3, "max_bytes": 50_000}, 3, 50_000, 3),
            (None, 5, 100_000, 5),
            ({"max_items": 6, "max_bytes": 1}, 5, 1, 0),
            ({"max_items": 3, "max_bytes": 200_000}, 3, 100_000, 3),
        ]:
            caplog.clear()
            body = {"users": ["sam"]}
            if request is not None:
                body["budget"] = request
            response = await client.post("/v1/slices", json=body)
            assert response.status_code == 200
            header = json.loads(response.content.splitlines()[0])
            assert header["budget"] == {"max_items": items, "max_bytes": size}
            assert header["budgetedNodes"] == count and header["budgetedBytes"] <= size
            [audit] = [json.loads(r.message) for r in caplog.records if r.name == "neo4j_agent_memory.reference_server"]
            assert audit["budget"] == header["budget"]
            assert audit["users"] == ["sam"] and audit["nodes"] == count

    async with NamsRemote(URL, TOKEN, transport=httpx.ASGITransport(app)) as remote:
        info = await cache.slices.pull(remote, users=["sam"], budget=SliceBudget(10**12, 10**15))
        assert info.nodes == 5


async def test_remote_byte_ceiling_applies_before_selection(store, config, tmp_path, cache):
    memory = await server(store, config.with_values({"slices.max_bytes": 1}))
    await memory.long_term.add_entity(SCOPE, "Acme", "organization")
    app = create_app(memory, _file(tmp_path))
    async with NamsRemote(URL, TOKEN, transport=httpx.ASGITransport(app)) as remote:
        info = await cache.slices.pull(remote, users=["sam"], budget=SliceBudget(3, 100_000))
        assert info.nodes == 0


async def test_unauthenticated_and_unbound_requests_do_not_touch_the_store(store, config, tmp_path, monkeypatch, caplog):
    def unexpected(*args, **kwargs):
        pytest.fail("the server should have refused the request before calling the store or replay")

    memory = await server(store, config)
    app = create_app(memory, _file(tmp_path))
    monkeypatch.setattr(store, "read", unexpected)
    monkeypatch.setattr(memory, "_read", unexpected)
    monkeypatch.setattr(memory, "_write_metadata", unexpected)
    monkeypatch.setattr(outbox, "apply", unexpected)
    caplog.set_level(logging.INFO)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url=URL) as client:
        for method, route in [("GET", "meta"), ("POST", "slices"), ("POST", "journal")]:
            for headers in ({}, {"Authorization": "Basic " + TOKEN}, {"Authorization": "Bearer unknown"},
                            [("Authorization", "Bearer " + TOKEN)] * 2):
                response = await client.request(method, "/v1/" + route, headers=headers)
                assert response.status_code == 401 and response.headers["www-authenticate"] == "Bearer"
                assert TOKEN not in response.text
        for body in ({"users": ["lee"]}, {"users": ["sam", "lee"]}):
            assert (await client.post("/v1/slices", headers=AUTH, json=body)).status_code == 403
        for body in ({"agent_id": "other", "space": "org:"}, {"users": "sam"}, {"pinned": ["*"]}, [], {"budget": False}):
            assert (await client.post("/v1/slices", headers=AUTH, json=body)).status_code == 400
        assert (await client.post("/v1/slices", headers=AUTH, content=b"{")).status_code == 400
        entry = _entry().to_dict()
        for body in ({}, [dict(entry, id="")], [_entry(2).to_dict(), entry], [entry, entry]):
            assert (await client.post("/v1/journal", headers=AUTH, json=body)).status_code == 400
    assert TOKEN not in caplog.text and DIGEST not in caplog.text


async def test_bad_token_file_is_refused_at_start_without_secrets(store, config, tmp_path):
    memory = await server(store, config)
    for old, new in [
        *INVALID_BINDINGS, (DIGEST, TOKEN), ("team:red", "team:"),
        ('kind = "agent"', 'kind = "human"'), ('permission = "write"', 'permission = "magic"'),
        ('space = "user:lee"', 'space = "org:"'), ("team = ", "unexpected = "),
    ]:
        with pytest.raises(ConfigError, match="position 1") as exc:
            create_app(memory, _file(tmp_path, FILE.replace(old, new)))
        assert TOKEN not in str(exc.value) and DIGEST not in str(exc.value)
    with pytest.raises(ConfigError, match="position 2"):
        create_app(memory, _file(tmp_path, FILE + FILE))
    with pytest.raises(ConfigError, match="TOML") as exc:
        create_app(memory, _file(tmp_path, TOKEN + "?!"))
    assert TOKEN not in str(exc.value)


async def test_nams_remote_through_reference_server(store, config, tmp_path, caplog, monkeypatch):
    memory = await server(store, config)
    entity = await seed(memory)
    path = tmp_path / "slice"
    contexts = []
    bind = memory.session

    def session(context):
        contexts.append(context)
        return bind(context)

    monkeypatch.setattr(memory, "session", session)
    app = create_app(memory, _file(tmp_path))
    expected = [Ack("entry-1", "applied"), Ack("entry-2", "rejected", "forbidden")]

    async def replay(workspace, principal, grants, batch, *, team_id):
        assert workspace is memory and principal == Principal("desk", "agent") and team_id == "red"
        assert Grant("user:sam", "write") in grants and Grant("user:sam", "forget") not in grants
        assert Grant("user:*", "read", "numbers") in grants
        assert [raw for raw, _ in batch.items] == [_entry().to_dict(), _entry(2).to_dict()]
        assert batch.users == ("sam",)
        return expected

    monkeypatch.setattr("neo4j_agent_memory._replay.replay", replay)
    caplog.set_level(logging.INFO, logger="neo4j_agent_memory.reference_server")
    async with NamsRemote(URL, TOKEN, transport=httpx.ASGITransport(app)) as remote:
        meta = await remote.identify()
        assert meta.origin == memory.origin and meta.users == ("sam",)
        request = PullRequest(["sam"], pinned=[entity.id, "m-run-b", "gone"], budget=SliceBudget(0, 0))
        info = await remote.pull(request, path)
        assert info.origin == meta.origin and info.agent_id == meta.agent_id == "desk"
        assert info.spaces == ("org:", "agent:desk", "team:red", "user:sam")
        assert info.withdrawn == ("m-run-b", "gone")
        assert entity.id in path.read_text() and "team:blue" not in path.read_text()
        assert await remote.push([_entry(), _entry(2)]) == expected
    assert contexts and all(c.agent_id == "desk" and c.user_id == "" and c.team_id == "red"
                            and c.origin == memory.origin for c in contexts)
    assert len(contexts) == 1  # Only slice selection needs a complete session.
    logs = [json.loads(r.message) for r in caplog.records if r.name == "neo4j_agent_memory.reference_server"]
    assert [row["operation"] for row in logs] == ["pull", "push"]
    assert all(row["agent"] == "desk" and row["users"] == ["sam"] and row["time"] for row in logs)
    assert logs[0]["nodes"] == info.nodes and logs[0]["relationships"] == info.relationships
    assert logs[1]["entries"] == 2 and logs[1]["acks"] == {"applied": 1, "rejected": 1}
    assert TOKEN not in caplog.text and DIGEST not in caplog.text


async def test_slice_grants_are_checked_by_the_session(store, config, tmp_path):
    memory = await server(store, config)
    app = create_app(memory, _file(tmp_path, FILE.replace("agent:desk", "agent:other")))
    async with NamsRemote(URL, TOKEN, transport=httpx.ASGITransport(app)) as remote:
        with pytest.raises(RemoteError) as exc:
            await remote.pull(PullRequest(["sam"]), tmp_path / "out")
        assert exc.value.status == 403
    assert not (tmp_path / "out").exists()


def test_server_is_optional():
    script = """
import sys
import neo4j_agent_memory
assert 'uvicorn' not in sys.modules and 'starlette' not in sys.modules
sys.modules['uvicorn'] = None
try:
    import neo4j_agent_memory.reference_server
except ImportError as exc:
    assert 'neo4j-agent-memory[server]' in str(exc)
else:
    raise AssertionError('imported without the server extra')
"""
    subprocess.run([sys.executable, "-c", script], check=True)


async def test_documented_token_file_and_start_command(tmp_path, monkeypatch):
    """Check the docs' TOML and CLI arguments and serve a disposable store without opening a port."""
    from pathlib import Path
    import shlex

    from neo4j_agent_memory import reference_server

    examples = Path(__file__).resolve().parents[1] / "docs/modules/ROOT/examples/run-reference-server"
    text = (examples / "tokens.sh").read_text().split("<<EOF\n", 1)[1].split("\nEOF", 1)[0]
    _file(tmp_path, text.replace("$digest", DIGEST.removeprefix("sha256:")))
    monkeypatch.chdir(tmp_path)
    argv = shlex.split((examples / "start.sh").read_text())
    assert argv[:3] == ["python", "-m", "neo4j_agent_memory.reference_server"]
    monkeypatch.setattr(sys, "argv", argv[2:])
    served = []

    async def serve(instance):
        assert instance.config.host == "127.0.0.1" and instance.config.port == 8000
        async with NamsRemote(URL, TOKEN, transport=httpx.ASGITransport(instance.config.app)) as client:
            meta = await client.identify()
            assert meta.users == ("sam",) and meta.agent_id == "desk"
            served.append(meta.origin)

    monkeypatch.setattr(reference_server.uvicorn.Server, "serve", serve)
    # main() owns the loop and runs until the server returns.
    import asyncio
    await asyncio.to_thread(reference_server.main)
    assert len(served) == 1 and served[0].startswith("store:")


async def test_journal_replay_uses_token_identity_and_permissions(store, config, tmp_path):
    from dataclasses import replace
    from support.sync_cases import SCOPE, event

    memory = await server(store, config)
    fact = await memory.long_term.add_fact(SCOPE, "Museum", "opens", "daily")
    delete = event(1, "forget_memory", identifier=fact.identifier, reason="user_request")
    valid = event(2, cid="allowed")
    agent = event(3, cid="other-agent")
    user = event(4, cid="other-user")
    app = create_app(memory, _file(tmp_path))
    async with NamsRemote(URL, TOKEN, transport=httpx.ASGITransport(app)) as remote:
        replies = await remote.push([
            delete, valid, replace(agent, scope=dict(agent.scope, agent_id="other")),
            replace(user, scope=dict(user.scope, user_id="lee")),
        ])
        assert replies == [Ack("1", "rejected", "forbidden"), Ack("2", "applied"),
                           Ack("3", "rejected", "forbidden"), Ack("4", "rejected", "forbidden")]
        assert await remote.push([valid]) == [Ack("2", "duplicate")]
    assert await memory.lookup(SCOPE, fact.identifier)
    rows = await store.read("MATCH (m:Message) RETURN m.id AS id, m.agentId AS agent", {})
    assert rows == [{"id": "m2", "agent": "desk"}]

    async with httpx.AsyncClient(base_url=URL, headers=AUTH, transport=httpx.ASGITransport(app)) as http:
        response = await http.post("/v1/journal", json=[
            dict(event(5).to_dict(), origin="injected"), dict(event(6, cid="independent").to_dict(), state="applied"), valid.to_dict(),
        ])
        assert response.status_code == 400  # out-of-order, refuse the whole batch
        response = await http.post("/v1/journal", json=[
            valid.to_dict(), dict(event(5).to_dict(), origin="injected"), dict(event(6, cid="independent").to_dict(), state="applied"),
            event(7).to_dict(),
        ])
        assert response.json() == [Ack("2", "duplicate").to_dict(), Ack("5", "rejected", "invalid").to_dict(),
                                   Ack("6", "rejected", "invalid").to_dict(), Ack("7", "blocked", "blocked").to_dict()]


async def test_removed_token_keeps_local_work_and_removed_grant_rejects_it(store, config, tmp_path):
    from neo4j_agent_memory import Memory
    from neo4j_agent_memory.stores import RelateStore
    from test_journal import RUN
    from support.sync_cases import NOW

    memory = await server(store, config)
    path = _file(tmp_path)
    app = create_app(memory, path)
    cache = Memory(await RelateStore.open(tmp_path / "cache.rl"), config=config.with_values({
        "local.enabled": True, "outbox.enabled": True, "agents.enabled": True,
    }), clock=lambda: NOW)
    try:
        await cache.setup()
        async with NamsRemote(URL, TOKEN, transport=httpx.ASGITransport(app)) as remote:
            await cache.slices.pull(remote, users=["sam"])
        await cache.remember(RUN, [{"role": "user", "content": "a local note"}])
        [pending] = await outbox.entries(cache, ["pending"])
        _file(tmp_path, "")
        async with NamsRemote(URL, TOKEN, transport=httpx.ASGITransport(app)) as remote:
            with pytest.raises(RemoteError) as exc:
                await cache.outbox.push(remote)
            assert exc.value.status == 401
            with pytest.raises(RemoteError) as exc:
                await remote.push([pending])
            assert exc.value.status == 401
        assert await outbox.entries(cache, ["pending"]) == [pending]
        _file(tmp_path, FILE.replace("user:sam", "user:alex").replace("team:red", "team:blue"))
        async with NamsRemote(URL, TOKEN, transport=httpx.ASGITransport(app)) as remote:
            assert (await remote.identify()).users == ("alex",)
            report = await cache.outbox.push(remote)
            assert report.rejected == 1
            [rejected] = await cache.outbox.rejected()
            assert rejected.id == pending.id and rejected.error == "forbidden"
            info = await remote.pull(PullRequest(), tmp_path / "new-slice")
            assert "team:red" not in info.spaces and "team:blue" in info.spaces
        assert not await store.read("MATCH (m:Message) RETURN m.id AS id", {})
    finally:
        await cache.close()


async def test_invalid_token_reload_fails_closed_until_repaired(store, config, tmp_path, caplog):
    memory = await server(store, config)
    path = _file(tmp_path)
    app = create_app(memory, path)
    async with httpx.AsyncClient(base_url=URL, headers=AUTH, transport=httpx.ASGITransport(app)) as client:
        assert (await client.get("/v1/meta")).status_code == 200
        bad_bindings = [FILE.replace(old, new) for old, new in INVALID_BINDINGS]
        for replacement in (None, TOKEN + "?!", FILE + FILE, *bad_bindings):
            if replacement is None:
                path.unlink()
            else:
                path.write_text(replacement)
            for method, route in [("GET", "meta"), ("POST", "slices"), ("POST", "journal")]:
                reply = await client.request(method, "/v1/" + route)
                assert reply.status_code == 503
                assert TOKEN not in reply.text and DIGEST not in reply.text
        path.write_text("")
        assert (await client.get("/v1/meta")).status_code == 401
        path.write_text(FILE)
        assert (await client.get("/v1/meta")).status_code == 200
    assert TOKEN not in caplog.text and DIGEST not in caplog.text


async def test_journal_rejects_relationship_provenance(store, config, tmp_path):
    memory = await server(store, config)
    source = await memory.long_term.add_entity(SCOPE, "Pier", "Place")
    target = await memory.long_term.add_entity(SCOPE, "Bay", "Place")
    args = dict(source_id=source.id, target_id=target.id, relationship_type="near",
                references={source.id: source.identifier, target.id: target.identifier})
    app = create_app(memory, _file(tmp_path))
    async with NamsRemote(URL, TOKEN, transport=httpx.ASGITransport(app)) as remote:
        before = await dump(store)
        for name in sorted(keys.RESERVED_RELATIONSHIP_PROPERTIES):
            properties = {name: ["other"] if name == "sourceMessages" else "other", "route": "river"}
            entry = event(1, "long_term.add_relationship", properties=properties, **args)
            assert await remote.push([entry]) == [Ack("1", "rejected", "invalid")], name
        assert await dump(store) == before
        for i, route in enumerate(("river", "road"), start=1):
            entry = event(i, "long_term.add_relationship", properties={"route": route}, **args)
            assert await remote.push([entry]) == [Ack(str(i), "applied")]
    assert await store.read("MATCH ()-[r:RELATED_TO]->() RETURN r.route AS route, r.method AS method", {}) == [
        {"route": "road", "method": "explicit"}]


async def test_literal_ids_with_wildcard_token(store, config, tmp_path):
    memory = await server(store, config)
    app = create_app(memory, _file(tmp_path, FILE.replace("user:sam", "user:*")))
    before = await dump(store)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url=URL, headers=AUTH) as client:
        assert (await client.post("/v1/slices", json={"users": ["x*"]})).status_code == 400
        entry = event(1).to_dict()
        entry["scope"]["user_id"] = "*"
        reply = await client.post("/v1/journal", json=[entry])
        assert reply.json() == [Ack("1", "rejected", "invalid").to_dict()]
    assert await dump(store) == before


async def test_non_workspace_ceiling_cannot_be_raised_by_pull(store, config, tmp_path):
    memory = await server(store, config.with_values({"slices.max_non_workspace_items": 2}))
    await memory.remember(SCOPE, [{"role": "user", "content": "private"}])
    transport = httpx.ASGITransport(app=create_app(memory, _file(tmp_path)))
    async with httpx.AsyncClient(transport=transport, base_url=URL, headers=AUTH) as client:
        body = {"users": ["sam"], "budget": {"max_items": 10**9, "max_bytes": 10**10}}
        result = await client.post("/v1/slices", json=body)
        assert result.status_code == 200 and json.loads(result.content.splitlines()[0])["nodes"] == 2
        await memory.remember(SCOPE, [{"role": "user", "content": "one more"}])
        refused = await client.post("/v1/slices", json=body)
        assert refused.status_code == 413
        assert "slices.max_non_workspace_items" in refused.json()["message"]
        assert "private" not in refused.text and "sliceId" not in refused.text
