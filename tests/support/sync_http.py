"""Reference server and local cache fixtures driven through in-process HTTP."""

from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from pathlib import Path

import httpx
import pytest

from neo4j_agent_memory import Grant, Memory
from neo4j_agent_memory.http_remote import HttpRemote
from neo4j_agent_memory.reference_server import create_app
from support.sync_cases import NOW, local_cache
from write_fakes import ScriptedLLM, item, items_reply


TOKEN = "desk-example"
OTHER = "other-example"
GRANTS = (Grant("org:", "read"), Grant("agent:desk", "write"), Grant("team:red", "read"),
          Grant("user:sam", "write"), Grant("user:lee", "write"))


def token_record(key, agent, grants, *, team=None):
    lines = ["[[tokens]]", f'hash = "sha256:{sha256(key.encode()).hexdigest()}"',
             f'principal = {{ id = "{agent}", kind = "agent" }}']
    if team:
        lines.append(f'team = "{team}"')
    lines.append("grants = [")
    lines.extend(f'  {{ space = "{g.space}", permission = "{g.permission}" }},' for g in grants)
    return "\n".join([*lines, "]", ""])


def write_tokens(path, grants=GRANTS):
    other = (Grant("org:", "read"), Grant("agent:other", "write"), Grant("user:sam", "write"))
    path.write_text(token_record(TOKEN, "desk", grants, team="red") + token_record(OTHER, "other", other))


def client(app, token=TOKEN):
    return HttpRemote(endpoint="http://testserver", api_key=token, transport=httpx.ASGITransport(app))


@dataclass
class Clock:
    now: datetime = NOW

    def __call__(self):
        return self.now


@dataclass
class Sync:
    server: Memory
    local: Memory
    remote: HttpRemote
    clock: Clock
    path: Path


def scripted():
    return ScriptedLLM(items_reply(item("fact", 1, "Acme is open", subject="Acme", predicate="is",
                                       object="open", about_speaker=False)))


@asynccontextmanager
async def _sync(store, config, tmp_path, *, distill=False):
    clock = Clock()
    config = config.with_values({"agents.enabled": True})
    source_config = config.with_values({"distill.enabled": True, "distill.prompt": "distill-v3"}) if distill else config
    server = Memory(store, config=source_config, llm=scripted() if distill else None, clock=clock)
    await server.setup()
    local = await local_cache(config, tmp_path / "cache.rl", clock=clock, outbox=True)
    try:
        path = tmp_path / "tokens.toml"
        write_tokens(path)
        async with client(create_app(server, path)) as remote:
            yield Sync(server, local, remote, clock, path)
    finally:
        await local.close()


@pytest.fixture
async def sync(store, config, tmp_path):
    async with _sync(store, config, tmp_path) as value:
        yield value


@pytest.fixture
async def distilling_sync(store, config, tmp_path):
    async with _sync(store, config, tmp_path, distill=True) as value:
        yield value
