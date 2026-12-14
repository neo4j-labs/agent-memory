"""Deterministic data and embedded cache fixtures shared by the sync suites."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from neo4j_agent_memory import Memory, Principal, Scope, SessionContext
from neo4j_agent_memory.outbox import JournalEntry, apply
from neo4j_agent_memory.spaces import grants_user_agent
from neo4j_agent_memory.stores import RelateStore


NOW = datetime(2026, 12, 10, tzinfo=timezone.utc)
A = Scope("sam", "run-a", agent_id="desk", team_id="red")


def session(memory, grants=None):
    grants = grants if grants is not None else grants_user_agent("sam", "desk", "red")
    return memory.session(SessionContext("pull", "", "desk", memory.origin, Principal("desk", "agent"), grants))


async def server(store, config, *, clock=lambda: NOW):
    memory = Memory(store, config=config.with_values({"agents.enabled": True}), clock=clock)
    await memory.setup()
    return memory


async def seed(memory):
    scopes = [A, Scope("lee", "run-b", agent_id="desk", team_id="blue"),
              Scope("sam", "run-c", agent_id="other")]
    for scope in scopes:
        cid = scope.conversation_id
        await memory.remember(scope, [{"id": "m-" + cid, "role": "user", "content": "message " + cid}])
        await memory.long_term.add_fact(scope, "fact", "for", cid, level="agent")
        await memory.long_term.add_preference(scope, "color", "green " + cid)
        if scope.team_id:
            await memory.long_term.add_fact(scope, "team", "name", scope.team_id, level="team")
    return await memory.long_term.add_entity(A, "Acme", "organization")

async def local_cache(config, path, *, clock=lambda: NOW, outbox=False):
    store = await RelateStore.open(path)
    memory = Memory(store, config=config.with_values({
        "agents.enabled": True, "local.enabled": True, "outbox.enabled": outbox,
    }), clock=clock)
    try:
        await memory.setup()
    except BaseException:
        await memory.close()
        raise
    return memory


@pytest.fixture
async def cache(config, tmp_path):
    memory = await local_cache(config, tmp_path / "local.rl")
    try:
        yield memory
    finally:
        await memory.close()

RUN = Scope("sam", "visit", agent_id="desk")


class Loopback:
    def __init__(self, source):
        self.source = source
        self.grants = grants_user_agent("sam","desk")
        self.calls = []
        self.lose_response = False

    async def identify(self):
        self.calls.append("identify")
        return SimpleNamespace(origin=self.source.origin, agent_id="desk")

    async def push(self, batch):
        self.calls.append("push")
        acks = await apply(self.source, Principal("desk","agent"), self.grants, batch)
        if self.lose_response:
            raise ConnectionError("response lost")
        return acks

    async def pull(self, request, path):
        self.calls.append("pull")
        return await session(self.source, self.grants).slices.export(
            users=request.users, pinned=request.pinned, budget=request.budget,
            personal_vectors=request.personal_vectors, path=path)


@pytest.fixture
async def pair(store, config, tmp_path):
    now = NOW
    def clock():
        nonlocal now
        now += timedelta(milliseconds=1)
        return now

    source = await server(store, config, clock=clock)
    cache = await local_cache(config, tmp_path / "cache.rl", clock=clock, outbox=True)
    try:
        peer = Loopback(source)
        yield cache, source, peer
    finally:
        await cache.close()

AGENT = Principal("desk", "agent")
GRANTS = grants_user_agent("sam", "desk")
SCOPE = Scope("sam", "r", agent_id="desk")


def event(i, op="short_term.add_message", cid="r", **args):
    scope = dict(user_id="sam", conversation_id=cid, agent_id="desk", team_id=None, workspace_id=None)
    if op == "short_term.add_message":
        args = dict({"message_id": "m" + str(i), "content": "hello", "created_at": NOW.isoformat(),
                     "role": "user"}, **args)
    return JournalEntry(str(i), i, op, scope, args, NOW)
