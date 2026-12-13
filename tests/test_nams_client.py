"""Test the HTTP wire without connecting to the hosted service."""

from datetime import datetime, timedelta, timezone
import json
import os
import subprocess
import sys

import httpx
import pytest

from neo4j_agent_memory import ConfigError, RemoteError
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
    return encoded(head) + encoded({"t": "withdrawn", "id": "missing"})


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


@pytest.mark.parametrize("status,text", [(401, "Unauthorized"), (403, "Forbidden"), (503, "closed")])
async def test_http_error(status, text):
    async with _client(lambda req: httpx.Response(status, json={"message": "closed " + KEY})) as remote:
        with pytest.raises(RemoteError, match=text) as exc:
            await remote.identify()
        assert exc.value.status == status and "closed" in exc.value.message
        assert KEY not in str(exc.value)


@pytest.mark.parametrize("failure", ["invalid", "read", "offline", "redirect"])
async def test_failed_pull_is_atomic(tmp_path, failure):
    class Interrupted(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"partial"
            raise httpx.ReadError("read " + KEY)

    def respond(req):
        assert req.url.host == "example.test"
        if failure == "redirect":
            return httpx.Response(307, headers={"location": "https://untrusted.test"})
        if failure == "offline":
            raise httpx.ConnectError(KEY)
        if failure == "read":
            return httpx.Response(200, stream=Interrupted())
        return httpx.Response(200, content=b"bad slice")

    target = tmp_path / "slice"
    target.write_text("old")
    async with _client(respond) as remote:
        with pytest.raises(RemoteError) as exc:
            await remote.pull(PullRequest(), target)
        assert KEY not in str(exc.value)
        if failure in ("read", "offline"):
            assert exc.value.status is None
    assert list(tmp_path.iterdir()) == [target] and target.read_text() == "old"


@pytest.mark.parametrize("reply", [[], {}, [{"entry_id": "other", "result": "applied"}], [{"entry_id": "one"}]])
async def test_push_checks_order_and_response(reply):
    async with _client(lambda req: httpx.Response(200, json=reply)) as remote:
        with pytest.raises(ValueError, match="increasing seq"):
            await remote.push([ENTRY, ENTRY])
        with pytest.raises(RemoteError, match="acknowledgements"):
            await remote.push([ENTRY])


def test_lazy_import_error_without_httpx():
    script = """
import sys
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
    from neo4j_agent_memory import MemoryClient

    with pytest.raises(ConfigError, match="Memory over Neo4jStore") as exc:
        MemoryClient(*args, **kwargs)
    assert "docs/modules/ROOT/pages/how-to/migrate-from-0-8.adoc" in str(exc.value)
    assert KEY not in str(exc.value)

