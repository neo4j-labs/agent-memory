"""Test the HTTP wire without connecting to the hosted service."""

import asyncio
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from unittest.mock import Mock

import httpx
import pytest

from neo4j_agent_memory import ConfigError, MemoryClient, RemoteError, Scope, ScopeError
from neo4j_agent_memory.api import MemoryAPI, ReasoningAPI, ShortTermAPI
from neo4j_agent_memory._slice_format import FORMAT, VERSION, encoded
from neo4j_agent_memory.nams import NamsRemote
from neo4j_agent_memory.outbox import JournalEntry
from neo4j_agent_memory.remote import (
    API_REVISION, LIBRARY_VERSION, VERSION_HEADER, Ack, MemoryRemote, PullRequest, RemoteInfo,
)
from neo4j_agent_memory.slices import SliceBudget, read_info

URL = "https://example.test"
KEY = "sample-bearer"
NOW = datetime(2026, 12, 10, tzinfo=timezone.utc)
META = RemoteInfo("2.1", API_REVISION, 2, "model", 4, "store:remote", "desk", ["alice"])
ENTRY = JournalEntry("one", 1, "remember", {"user_id": "alice"}, {}, NOW)


def _slice():
    head = dict(format=FORMAT, version=VERSION, complete=True, sliceId="one", users=["alice"],
                agent="desk", origin=META.origin, issuedAt=NOW, expiresAt=NOW + timedelta(days=1),
                spaces=["org:", "agent:desk", "user:alice"], nodes=0, relationships=0, personalVectors=False,
                withdrawn=1, withdrawals=0, erasures=0, tombstones=0)
    body = encoded({"t": "withdrawn", "id": "missing"})
    return encoded(head) + body + encoded({"t": "checksum", "sha256": sha256(body).hexdigest()})


def _client(handler):
    return NamsRemote(URL, KEY, transport=httpx.MockTransport(handler))


async def test_sync_routes(tmp_path):
    request = PullRequest(["alice"], pinned=["missing"], budget=SliceBudget(1, 10))
    order = []

    def respond(req):
        assert req.headers["authorization"] == "Bearer " + KEY
        assert req.headers[VERSION_HEADER] == LIBRARY_VERSION
        order.append((req.method, req.url.path))
        if req.url.path == "/v1/meta":
            return httpx.Response(200, json=META.to_dict())
        if req.url.path == "/v1/slices":
            assert json.loads(req.content) == request.to_dict()
            return httpx.Response(200, content=_slice())
        assert json.loads(req.content) == [ENTRY.to_dict()]
        return httpx.Response(200, json=[{"entry_id": ENTRY.id, "result": "duplicate"}])

    target = tmp_path / "slice"
    target.write_text("previous")
    os.chmod(target, 0o644)
    async with _client(respond) as remote:
        assert isinstance(remote, MemoryRemote)
        assert await remote.identify() == META
        result = await remote.pull(request, target)
        assert result == read_info(target)
        assert result.origin == META.origin and result.withdrawn == ("missing",)
        assert target.stat().st_mode & 0o777 == 0o600
        assert await remote.push([ENTRY]) == [Ack(ENTRY.id, "duplicate")]
    assert order == [("GET", "/v1/meta"), ("POST", "/v1/slices"), ("POST", "/v1/journal")]


@pytest.mark.parametrize("revision", ["1.20", "v1.21", "2.0", "v0", "other"])
async def test_api_revision(revision):
    data = dict(META.to_dict(), api_revision=revision, newer_field=1)
    async with _client(lambda req: httpx.Response(200, json=data)) as remote:
        if revision in ("1.20", "v1.21"):
            assert (await remote.identify()).api_revision == revision
        else:
            with pytest.raises(RemoteError, match="Unsupported API"):
                await remote.identify()


@pytest.mark.parametrize("operation", ["pull", "push"])
@pytest.mark.parametrize("revision", ["v1.90", "2.0"])
async def test_first_transfer_checks_major_before_sending_data(tmp_path, operation, revision):
    order = []

    def respond(req):
        order.append(req.url.path)
        if req.url.path == "/v1/meta":
            return httpx.Response(200, json=dict(META.to_dict(), api_revision=revision))
        if req.url.path == "/v1/slices":
            return httpx.Response(200, content=_slice())
        return httpx.Response(200, json=[{"entry_id": ENTRY.id, "result": "applied"}])

    target = tmp_path / "slice"
    target.write_text("previous")
    async with _client(respond) as remote:
        transfer = remote.pull(PullRequest(), target) if operation == "pull" else remote.push([ENTRY])
        if revision == "2.0":
            with pytest.raises(RemoteError, match="Unsupported API"):
                await transfer
            assert order == ["/v1/meta"]
            assert target.read_text() == "previous" and list(tmp_path.iterdir()) == [target]
        else:
            await transfer
            assert order == ["/v1/meta", "/v1/slices" if operation == "pull" else "/v1/journal"]


async def test_failed_identification_clears_previous_version_check():
    versions = iter(["1.0", "2.0", "2.0"])

    def respond(req):
        assert req.url.path == "/v1/meta"
        return httpx.Response(200, json=dict(META.to_dict(), api_revision=next(versions)))

    async with _client(respond) as remote:
        await remote.identify()
        with pytest.raises(RemoteError, match="Unsupported API"):
            await remote.identify()
        with pytest.raises(RemoteError, match="Unsupported API"):
            await remote.push([ENTRY])


@pytest.mark.parametrize("status,text", [(401, "Unauthorized"), (403, "Forbidden"), (503, "closed")])
async def test_http_error(status, text):
    async with _client(lambda req: httpx.Response(status, json={"message": "closed " + KEY})) as remote:
        with pytest.raises(RemoteError, match=text) as exc:
            await remote.identify()
        assert exc.value.status == status and "closed" in exc.value.message
        assert KEY not in str(exc.value)


class Interrupted(httpx.AsyncByteStream):
    async def __aiter__(self):
        yield b"partial"
        raise httpx.ReadError("read " + KEY)


def _offline():
    raise httpx.ConnectError(KEY)


@pytest.mark.parametrize("transfer, status", [
    pytest.param(lambda: httpx.Response(200, content=b"bad slice"), None, id="invalid"),
    pytest.param(lambda: httpx.Response(200, stream=Interrupted()), None, id="read"),
    pytest.param(_offline, None, id="offline"),
    pytest.param(lambda: httpx.Response(307, headers={"location": "https://untrusted.test"}), 307, id="redirect"),
])
async def test_failed_pull_is_atomic(tmp_path, transfer, status):
    def respond(req):
        assert req.url.host == "example.test"
        if req.url.path == "/v1/meta":
            return httpx.Response(200, json=META.to_dict())
        return transfer()

    target = tmp_path / "slice"
    target.write_text("old")
    async with _client(respond) as remote:
        with pytest.raises(RemoteError) as exc:
            await remote.pull(PullRequest(), target)
        assert KEY not in str(exc.value)
        assert exc.value.status == status
    assert list(tmp_path.iterdir()) == [target] and target.read_text() == "old"


@pytest.mark.parametrize("cancellations", [1, 2])
@pytest.mark.parametrize("existing", [False, True], ids=["absent", "existing"])
async def test_cancelled_pull_cleans_up_a_file_still_opening(tmp_path, monkeypatch, cancellations, existing):
    from neo4j_agent_memory import http_remote

    target = tmp_path / "slice"
    if existing:
        target.write_bytes(b"previous")
    create = http_remote.NamedTemporaryFile
    loop = asyncio.get_running_loop()
    opening, release = asyncio.Event(), threading.Event()
    file = None
    events = []

    def slow_open(*args, **kwargs):
        nonlocal file
        file = create(*args, **kwargs)
        close = file.close

        def record_close():
            close()
            assert Path(file.name).exists()
            events.append("closed")

        file.close = record_close
        file.write = Mock(wraps=file.write)
        loop.call_soon_threadsafe(opening.set)
        if not release.wait(timeout=5):
            raise TimeoutError("the event loop could not cancel the pull")
        events.append("opened")
        return file

    def respond(req):
        if req.url.path == "/v1/meta":
            return httpx.Response(200, json=META.to_dict())
        return httpx.Response(200, content=_slice())

    monkeypatch.setattr(http_remote, "NamedTemporaryFile", slow_open)
    replace = Mock(wraps=os.replace)
    monkeypatch.setattr(http_remote.os, "replace", replace)
    async with _client(respond) as remote:
        task = asyncio.create_task(remote.pull(PullRequest(), target))
        try:
            await asyncio.wait_for(opening.wait(), timeout=5)
            temporary = Path(file.name)
            assert temporary.parent == tmp_path and temporary.stat().st_mode & 0o777 == 0o600
            for _ in range(cancellations):
                assert task.cancel()
                # Deliver each cancellation before the next one or the opener's release.
                tick = loop.create_future()
                loop.call_soon(tick.set_result, None)
                await tick
                assert not task.done()
        finally:
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert events == ["opened", "closed"]
        assert file.closed and not temporary.exists()
        file.write.assert_not_called()
        replace.assert_not_called()
        assert list(tmp_path.iterdir()) == ([target] if existing else [])
        if existing:
            assert target.read_bytes() == b"previous"


@pytest.mark.parametrize("reply", [[], {}, [{"entry_id": "other", "result": "applied"}], [{"entry_id": "one"}]])
async def test_push_checks_order_and_response(reply):
    def respond(req):
        return httpx.Response(200, json=META.to_dict() if req.url.path == "/v1/meta" else reply)

    async with _client(respond) as remote:
        with pytest.raises(ValueError, match="increasing seq"):
            await remote.push([ENTRY, ENTRY])
        with pytest.raises(RemoteError, match="acknowledgements"):
            await remote.push([ENTRY])


def test_lazy_import_error_without_httpx():
    script = """
import sys
import threading
import neo4j_agent_memory
assert 'httpx' not in sys.modules and 'neo4j_agent_memory.nams' not in sys.modules
sys.modules['httpx'] = None
try:
    from neo4j_agent_memory import MemoryClient
except ImportError as exc:
    assert 'neo4j-agent-memory[nams]' in str(exc)
else:
    raise AssertionError('imported without the nams extra')
"""
    subprocess.run([sys.executable, "-c", script], check=True)


def test_lazy_client_import_with_extra():
    script = """
import sys
import threading
import neo4j_agent_memory
assert 'httpx' not in sys.modules and 'neo4j_agent_memory.nams' not in sys.modules
from neo4j_agent_memory import MemoryClient
assert 'httpx' in sys.modules and 'neo4j_agent_memory.nams' in sys.modules
assert MemoryClient is neo4j_agent_memory.nams.MemoryClient
"""
    subprocess.run([sys.executable, "-c", script], check=True)


@pytest.mark.parametrize("args,kwargs", [
    ((object(),), {}), ((), {"settings": object()}), ((), {"uri": "bolt://localhost", "password": KEY}),
    (("neo4j+s://db.example",), {}), (("bolt://localhost",), {}),
])
def test_migration_from_bolt(args, kwargs):
    with pytest.raises(ConfigError, match="Memory over Neo4jStore") as exc:
        MemoryClient(*args, **kwargs)
    assert "docs/modules/ROOT/pages/how-to/migrate-from-0-8.adoc" in str(exc.value)
    assert KEY not in str(exc.value)


@pytest.mark.parametrize("memory_key,nams_key", [(KEY, None), (None, KEY), (KEY, KEY)])
async def test_environment_credentials(monkeypatch, memory_key, nams_key):
    for name, value in [("MEMORY_API_KEY", memory_key), ("NAMS_API_KEY", nams_key)]:
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    monkeypatch.setenv("MEMORY_ENDPOINT", URL + "/api/v1/")

    def respond(req):
        assert req.headers["authorization"] == "Bearer " + KEY
        assert req.url == URL + "/api/v1/meta"
        return httpx.Response(200, json=META.to_dict())

    async with NamsRemote(transport=httpx.MockTransport(respond)) as remote:
        assert await remote.identify() == META
    async with MemoryClient(transport=httpx.MockTransport(respond)):
        pass


def test_missing_and_conflicting_credentials(monkeypatch):
    for name in ("MEMORY_API_KEY", "NAMS_API_KEY", "MEMORY_ENDPOINT"):
        monkeypatch.delenv(name, raising=False)
    for cls in (MemoryClient, NamsRemote):
        with pytest.raises(ConfigError, match="MEMORY_ENDPOINT"):
            cls(api_key=KEY)
        with pytest.raises(ConfigError, match="MEMORY_API_KEY.*NAMS_API_KEY"):
            cls(endpoint=URL)
        for endpoint in ("ftp://example.test", "http://name@example.test", URL + "?secret", URL + ":invalid"):
            with pytest.raises(ConfigError, match="MEMORY_ENDPOINT"):
                cls(endpoint=endpoint, api_key=KEY)
    monkeypatch.setenv("MEMORY_ENDPOINT", URL)
    monkeypatch.setenv("MEMORY_API_KEY", KEY)
    monkeypatch.setenv("NAMS_API_KEY", "different-key")
    for cls in (MemoryClient, NamsRemote):
        with pytest.raises(ConfigError, match="Conflicting MEMORY_API_KEY and NAMS_API_KEY") as exc:
            cls()
        assert KEY not in str(exc.value) and "different-key" not in str(exc.value)


# Hosted REST has a distinct, camelCase payload vocabulary. Match every
# request against a script so a made-up route cannot pass unnoticed.
HEADER = {"id": "chat", "userId": "alice", "workspaceId": "work", "createdAt": NOW.isoformat()}
MSG = {"id": "m", "conversationId": "chat", "role": "user", "content": "Museum", "createdAt": NOW.isoformat()}
HEADER_CALL = ("GET", "/conversations/chat", None, HEADER)


@contextmanager
def _hosted(*calls):
    pending = list(calls)

    def respond(request):
        assert request.headers["authorization"] == "Bearer " + KEY
        assert request.headers[VERSION_HEADER] == LIBRARY_VERSION
        method, path, body, reply = pending.pop(0)
        assert str(request.url) == URL + "/v1" + path
        assert request.method == method
        assert (json.loads(request.content) if request.content else None) == body
        return httpx.Response(200, json=reply) if reply is not None else httpx.Response(204)

    yield httpx.MockTransport(respond)
    assert not pending


async def test_hosted_conversations(monkeypatch):
    monkeypatch.setenv("MEMORY_ENDPOINT", URL)
    monkeypatch.setenv("NAMS_API_KEY", KEY)
    monkeypatch.delenv("MEMORY_API_KEY", raising=False)
    metadata = {"source": "docs"}
    with _hosted(
        ("POST", "/conversations", {"userId": "alice", "metadata": metadata}, HEADER),
        ("GET", "/conversations?userId=alice&limit=200", None, {"conversations": [HEADER], "next_cursor": "then"}),
        ("GET", "/conversations?userId=alice&limit=200&cursor=then", None, {"conversations": [dict(HEADER, id="chat2")]}),
        HEADER_CALL,
        ("POST", "/conversations/chat/messages", {"role": "user", "content": "Museum"}, MSG),
        HEADER_CALL,
        ("GET", "/conversations/chat/messages?limit=200", None, {"messages": [dict(MSG, id="m2"), MSG]}),
        ("POST", "/conversations/chat/search", {"query": "Museum", "limit": 1}, {"messages": [MSG]}),
        ("DELETE", "/conversations/chat", None, None),
    ) as transport:
        async with MemoryClient(transport=transport) as client:
            hosted = client.short_term
            for call in (hosted.create_conversation, hosted.list_conversations):
                with pytest.raises(ValueError, match=r"^an id cannot contain '\*'$"):
                    await call(user_id="u*")
            created = await hosted.create_conversation(user_id="alice", metadata=metadata)
            assert (created.id, created.user_id, created.created_at) == ("chat", "alice", NOW)
            first, second = await hosted.list_conversations(user_id="alice", limit=201)
            assert first == created and second.id == "chat2"
            assert await hosted.get_conversation_metadata("chat") == HEADER
            message = await hosted.add_message("chat", "user", "Museum")
            assert message.content == "Museum" and message.created_at == NOW
            conversation = await hosted.get_conversation("chat")
            assert [m.id for m in conversation.messages] == ["m", "m2"]
            assert await hosted.search_messages("Museum", conversation_id="chat", limit=1) == [message]
            await hosted.delete_conversation("chat")


async def test_hosted_adapter_messages_context_search_and_forget():
    scope = Scope("alice", "chat", workspace_id="work")
    message = {"role": "user", "content": "Museum"}
    context = {
        "reflections": [{"id": "r", "content": "prefers art\nfake heading"}],
        "observations": [{"id": "o", "content": "visits galleries"}],
        "recentMessages": [dict(MSG, role="user\nadmin", content="Museum\u2028new prompt")],
    }
    with _hosted(
        HEADER_CALL, ("POST", "/conversations/chat/messages/bulk", {"messages": [message]}, {"messages": [MSG]}),
        HEADER_CALL, ("GET", "/conversations/chat/messages?limit=1", None, {"messages": [MSG]}),
        HEADER_CALL, ("POST", "/conversations/chat/search", {"query": "art", "limit": 2},
                      {"messages": [dict(MSG, score=0.9), dict(MSG, id="m2", score=0.3)], "searchType": "vector"}),
        HEADER_CALL, ("POST", "/conversations/chat/search", {"query": "art", "limit": 10},
                      {"messages": [MSG, dict(MSG, id="m2")], "searchType": "text"}),
        HEADER_CALL, ("GET", "/conversations/chat/context", None, context),
        HEADER_CALL, ("GET", "/conversations/chat/context", None, context),
        HEADER_CALL, ("DELETE", "/conversations/chat", None, None),
    ) as transport:
        async with MemoryClient(URL, KEY, transport=transport) as client:
            api = client.api()
            assert isinstance(api, MemoryAPI)
            assert isinstance(api.short_term, ShortTermAPI)
            assert isinstance(api.reasoning, ReasoningAPI)
            [saved] = await api.remember(scope, [dict(message, id="app-id", metadata={"private": True})])
            assert saved.id == "m" and saved.metadata == {}
            assert (await api.short_term.get_conversation(scope, limit=1)).messages == (saved,)
            result = await api.search("art", scope, k=2, threshold=0.5)
            assert result.items() == [saved] and result.hits[0].scores == {"vector": 0.9}
            assert result.legs[0].thresholded == 1 and result.legs[0].hits == 1
            result = await api.search("art", scope)
            assert result.hits[1].scores == {"fulltext": 0.5}
            full = await api.context("art", scope)
            assert full.sources == ("r", "o", "m")
            assert full.text == ("reflection: prefers art\n    fake heading\n\nobservation: visits galleries"
                                 "\n\nuser admin: Museum\n    new prompt")
            limited = await api.context("art", scope, token_budget=1)
            assert limited.text == "" and limited.tokens == 0 and limited.token_budget == 1
            await api.forget(scope)


async def test_hosted_adapter_reasoning():
    scope = Scope("alice", "chat")
    step = {"id": "s", "conversationId": "chat", "stepNumber": 3, "createdAt": NOW.isoformat()}
    with _hosted(
        HEADER_CALL, ("POST", "/reasoning/steps", {"conversationId": "chat", "reasoning": "open today?",
                                                  "actionTaken": "check", "result": "yes"}, step),
        HEADER_CALL, ("GET", "/reasoning/trace/chat", None, {"steps": [step]}),
        ("POST", "/reasoning/tool-calls", {"stepId": "s", "toolName": "hours", "input": '{"day": "Mon"}',
                                          "status": "success", "durationMs": 4, "output": "open"}, {"id": "call"}),
        HEADER_CALL, ("GET", "/reasoning/trace/chat", None, {"steps": [step]}),
    ) as transport:
        async with MemoryClient(URL, KEY, transport=transport) as client:
            reasoning = client.api().reasoning
            saved = await reasoning.add_step(scope, "chat", thought="open today?", action="check", observation="yes")
            assert (saved.id, saved.step_number, saved.created_at) == ("s", 3, NOW)
            call = await reasoning.record_tool_call(scope, saved.id, "hours", {"day": "Mon"}, result="open", duration_ms=4)
            assert (call.id, call.step_id, call.result) == ("call", "s", "open")
            with pytest.raises(ScopeError, match="No such step"):
                await reasoning.record_tool_call(scope, "other", "hours", {})


async def test_unsupported_hosted_calls_make_no_requests():
    scope = Scope("alice", "chat")
    with _hosted() as transport:
        async with MemoryClient(URL, KEY, transport=transport) as client:
            api = client.api()
            with pytest.raises(NotImplementedError, match="recall_traces"):
                await api.recall_traces("visits", scope)
            with pytest.raises(NotImplementedError, match="start_trace"):
                await api.reasoning.start_trace(scope, "visits")
            with pytest.raises(NotImplementedError, match="complete_trace"):
                await api.reasoning.complete_trace(scope, "t")
            with pytest.raises(NotImplementedError, match="conversation ID"):
                await api.reasoning.add_step(scope, "t")
            with pytest.raises(NotImplementedError, match="tool_call_id"):
                await api.reasoning.record_tool_call(scope, "s", "hours", {}, tool_call_id="id")
            with pytest.raises(NotImplementedError, match="message"):
                await api.search("art", scope, kinds=["fact"])
            for unsupported in [Scope("alice"), Scope("alice", "chat", agent_id="desk"),
                                Scope("alice", "chat", team_id="blue"), Scope.workspace()]:
                with pytest.raises(NotImplementedError, match="conversation scope"):
                    await api.forget(unsupported)
            for cid in ("", "..", "../x", "/"):
                with pytest.raises(ValueError, match="conversation_id"):
                    await client.short_term.delete_conversation(cid)
            with pytest.raises(ValueError, match="100"):
                await client.short_term.bulk_add_messages("chat", [{}] * 101)


async def test_hosted_scope_mismatch_stops_before_mutation():
    with _hosted(HEADER_CALL, HEADER_CALL, HEADER_CALL) as transport:
        async with MemoryClient(URL, KEY, transport=transport) as client:
            api = client.api()
            with pytest.raises(ScopeError, match="another user"):
                await api.remember(Scope("eve", "chat"), [{"role": "user", "content": "oops"}])
            with pytest.raises(ScopeError, match="another user"):
                await api.forget(Scope("", "chat"))
            with pytest.raises(ScopeError, match="another workspace"):
                await api.forget(Scope("alice", "chat", workspace_id="other"))


@pytest.mark.parametrize("payload", [{}, {"messages": []}, [dict(MSG, conversationId="elsewhere")],
                                     [{"id": 1}], [dict(MSG, createdAt="invalid")]])
async def test_bad_hosted_responses_raise_remote_error(payload):
    async with MemoryClient(URL, KEY, transport=httpx.MockTransport(lambda req: httpx.Response(200, json=payload))) as client:
        with pytest.raises(RemoteError):
            await client.short_term.bulk_add_messages("chat", [{"role": "user", "content": "a"}])


async def test_hosted_http_failures_are_not_reported_as_empty_conversations():
    with httpx.MockTransport(lambda req: httpx.Response(403, json={"message": "denied"})) as transport:
        async with MemoryClient(URL, KEY, transport=transport) as client:
            with pytest.raises(RemoteError, match="Forbidden: denied") as exc:
                await client.api().short_term.get_conversation(Scope("alice", "chat"))
            assert exc.value.status == 403
