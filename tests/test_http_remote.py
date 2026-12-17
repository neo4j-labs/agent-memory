"""Check the standalone HTTP sync client without contacting an external service."""

import os
from pathlib import Path
import subprocess
import sys
import tomllib

import httpx
import pytest

from neo4j_agent_memory import ConfigError, RemoteError
from neo4j_agent_memory.http_remote import HttpRemote
from neo4j_agent_memory.reference_server import create_app
from neo4j_agent_memory.remote import LIBRARY_VERSION, VERSION_HEADER, Ack, MemoryRemote, PullRequest, RemoteInfo
from neo4j_agent_memory.slices import read_info
from support.sync_cases import event, server
from support.sync_http import TOKEN, client, write_tokens

URL = "https://example.test/api/v1/"


def test_sync_extra_and_imports():
    project = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())["project"]
    assert project["optional-dependencies"]["sync"] == ["httpx>=0.28,<1"]
    assert not any(dep.startswith("httpx") for dep in project["dependencies"])
    script = """
import sys
import neo4j_agent_memory
from neo4j_agent_memory.remote import MemoryRemote
assert "httpx" not in sys.modules and "neo4j_agent_memory.http_remote" not in sys.modules
sys.modules["httpx"] = None
try:
    from neo4j_agent_memory.http_remote import HttpRemote
except ImportError as exc:
    assert "neo4j-agent-memory[sync]" in str(exc)
else:
    raise AssertionError("imported without httpx")
del sys.modules["httpx"]
from neo4j_agent_memory.http_remote import HttpRemote
assert issubclass(HttpRemote, MemoryRemote)
for module in ("neo4j_agent_memory.nams", "neo4j_agent_memory._hosted",
               "neo4j_agent_memory.reference_server", "starlette", "uvicorn"):
    assert module not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script], check=True)


async def test_credentials_are_explicit_even_with_hosted_environment(monkeypatch):
    env = {"MEMORY_ENDPOINT": "https://other.test", "MEMORY_API_KEY": "first", "NAMS_API_KEY": "second"}
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    getitem = type(os.environ).__getitem__

    def guard(environ, name):
        assert name not in env, f"unexpected read of {name}"
        return getitem(environ, name)

    monkeypatch.setattr(type(os.environ), "__getitem__", guard)
    with pytest.raises(TypeError, match="endpoint"):
        HttpRemote(api_key=TOKEN)
    with pytest.raises(TypeError, match="api_key"):
        HttpRemote(URL)
    for endpoint in (None, "", "ftp://host", "https://user@host", URL + "?query", URL + "#fragment"):
        with pytest.raises(ConfigError, match="endpoint"):
            HttpRemote(endpoint, TOKEN)
    for key in (None, "", "two words", "line\nbreak", "café"):
        with pytest.raises(ConfigError, match="api_key"):
            HttpRemote(URL, key)
    # Construct the default transport, without sending a request.
    await HttpRemote(URL, TOKEN).close()

    def redirect(request):
        assert str(request.url) == URL + "meta"
        assert request.headers["authorization"] == "Bearer " + TOKEN
        assert request.headers[VERSION_HEADER] == LIBRARY_VERSION
        return httpx.Response(307, headers={"location": "https://other.test"}, text=TOKEN)

    async with HttpRemote(URL, TOKEN, transport=httpx.MockTransport(redirect)) as remote:
        with pytest.raises(RemoteError) as error:
            await remote.identify()
        assert error.value.status == 307 and TOKEN not in str(error.value)


async def test_push_checks_revision_before_sending_journal():
    def incompatible(request):
        assert request.url.path == "/api/v1/meta"
        info = RemoteInfo("2.1", "2.0", 2, "model", 4, "store:remote", "desk", ("sam",))
        return httpx.Response(200, json=info.to_dict())

    async with HttpRemote(URL, TOKEN, transport=httpx.MockTransport(incompatible)) as remote:
        with pytest.raises(RemoteError, match="Unsupported API revision"):
            await remote.push([event(1)])


async def test_reference_server_round_trip(store, config, tmp_path):
    memory = await server(store, config)
    tokens = tmp_path / "tokens.toml"
    write_tokens(tokens)
    target = tmp_path / "slice"
    async with client(create_app(memory, tokens)) as remote:
        assert isinstance(remote, HttpRemote)
        assert isinstance(remote, MemoryRemote)
        info = await remote.identify()
        assert info.agent_id == "desk" and info.origin == memory.origin
        assert await remote.push([event(1)]) == [Ack("1", "applied")]
        result = await remote.pull(PullRequest(("sam",)), target)
        assert result == read_info(target)
        assert result.origin == info.origin and result.users == ("sam",) and result.nodes > 0
