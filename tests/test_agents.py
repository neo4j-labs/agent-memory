"""Agent ids, criteria history and retirement."""
import asyncio
from datetime import datetime, timezone
from pathlib import Path
import sys

import pytest

from conftest import NEO4J_AUTH, NEO4J_DATABASE, NEO4J_URI
from neo4j_agent_memory import (
    ConfigError, IdConflictError, Memory, MemoryConfig, NotFoundError, Principal, Scope, ScopeError, SessionContext,
    VisibilityError, queries as Q,
)
from neo4j_agent_memory.spaces import grants_agent_wide, grants_user_agent, grants_workspace
from neo4j_agent_memory.stores import Neo4jStore
from support.recording import dump


@pytest.fixture
async def workbench(store, config):
    memory = Memory(store, config=config.with_values({"agents.enabled": True}))
    await memory.setup()
    return memory


def session(memory, grants, agent=""):
    return memory.session(SessionContext("review", "", agent, memory.origin, Principal("alice", "human"), grants))


async def test_operating_without_agents_does_not_enable_workbench(store, config):
    memory = Memory(store, config=config)
    for name in ("runs", "agents"):
        with pytest.raises(ConfigError):
            getattr(memory, name)
    with pytest.raises(ConfigError):
        await memory.short_term.add_message(Scope("u", "c"), "user", "hi", token_count=1)
    with pytest.raises(ConfigError):
        await memory.reasoning.add_step(Scope("u", "c"), "trace", influenced=["unknown"])


async def test_literal_agent_targets_precede_reads(store, config, monkeypatch):
    memory = Memory(store, config=config.with_values({"agents.enabled": True, "curation.enabled": True}))
    await memory.setup()
    agent = await memory.agents.create(Scope.workspace(), "旅 行:a", name="Travel")
    assert agent.id == "旅 行:a"
    before = await dump(store)
    now = datetime.now(timezone.utc)

    def unexpected(*args, **kwargs):
        pytest.fail("invalid target reached the store")

    with monkeypatch.context() as patch:
        patch.setattr(store, "read", unexpected)
        for api, scope in ((memory, (Scope.workspace(),)), (session(memory, grants_workspace(), "actor"), ()),
                           (session(memory, (), "actor"), ())):
            for call, args, kwargs in (
                (api.agents.create, ("*",), {"name": "bad"}),
                (api.agents.get, ("*x",), {}),
                (api.runs.assign, (["run"], "x*"), {}),
                (api.runs.list, (), {"agent_id": "x*y"}),
                (api.runs.stats, (), {"agent_id": "*"}),
                (api.runs.markers, (), {"agent_id": "x*"}),
                (api.review.remove_by_agent, ("a*", now), {}),
                (api.curation.demote_by_agent, ("*a", now), {}),
                (api.ontologies.assign, ("a*", "revision"), {}),
                (api.skills.distill, (), {"agent_id": "a*"}),
            ):
                with pytest.raises(ValueError, match=r"^an id cannot contain '\*'$"):
                    await call(*scope, *args, **kwargs)
    assert await dump(store) == before


async def test_registry_and_history(workbench):
    m = workbench
    workspace = Scope.workspace()
    spec = dict(name="Support", criteria=["Greet the customer"], expected_tools=["search"], judge_on_complete=True)
    a = await m.agents.create(workspace, "support", **spec)
    assert await m.agents.create(workspace, "support", **spec) == a
    assert (await m.agents.list(workspace)) == [a]
    assert await m.agents.get(Scope.agent("support"), "support") == a
    with pytest.raises(IdConflictError):
        await m.agents.create(workspace, "support", name="Other")
    with pytest.raises(VisibilityError):
        await m.agents.get(Scope.agent("other"), "support")
    with pytest.raises(VisibilityError):
        await m.agents.list(Scope.agent("support"))
    for changes in ({"criteria": [""]}, {"criteria": ["ok"] * 21}, {"bad": True}):
        with pytest.raises(ValueError):
            await m.agents.update(workspace, "support", **changes)
    admin = session(m, grants_workspace())
    reader = session(m, grants_agent_wide("support"), "support")
    with pytest.raises(ValueError, match="by"):
        await admin.agents.update(agent_id="support", by="other", name="New")
    with pytest.raises(VisibilityError):
        await reader.agents.update("support", name="New")
    with pytest.raises(VisibilityError):
        await reader.agents.get("other")
    assert await reader.agents.get(agent_id="support") == a
    b = await admin.agents.update(agent_id="support", criteria=["Ask for feedback"])
    assert b.criteria_revision == 2
    assert await admin.agents.update("support", criteria=["Ask for feedback"]) == b
    initial = await admin.agents.criteria("support", 1)
    assert initial.criteria == ("Greet the customer",) and initial.created_by is None
    current = await reader.agents.criteria("support")
    assert current.criteria == ("Ask for feedback",)
    assert current.created_by == "alice" and current.created_by_kind == "human"
    assert await m.store.read("MATCH (m:Marker) RETURN m.kind AS kind", {}) == [{"kind": "criteria_changed"}]


async def test_retirement(workbench):
    m, w = workbench, Scope.workspace()
    a = await m.agents.create(w, "a", name="A", criteria=["Test"], by="owner")
    assert (await m.agents.criteria(w, "a")).created_by == "owner"
    scope = Scope("u", "run", agent_id="a")
    await m.runs.start(scope, task="task")
    retired = await m.agents.delete(w, "a")
    assert retired.status == "deleted"
    assert await m.agents.delete(w, "a") == retired
    assert await m.agents.list(w) == []
    assert await m.agents.list(w, include_deleted=True) == [retired]
    assert (await m.runs.list(w, agent_id="")).items[0].id == "run"
    assert await m.store.read("MATCH (c:Conversation) RETURN c.formerAgentId AS id", {}) == [{"id": "a"}]
    with pytest.raises(IdConflictError):
        await m.agents.create(w, a.id, name=a.name)
    with pytest.raises(ValueError):
        await m.agents.update(w, a.id, name="changed")
    with pytest.raises(ScopeError):
        await m.runs.start(scope)
    with pytest.raises(ScopeError):
        session(m, grants_agent_wide("a"), "a")


def user_session(memory):
    return memory.session(SessionContext("run", "u", "a", memory.origin, Principal("a", "agent"),
                                         grants_user_agent("u", "a")))


async def test_sessions_check_retirement_before_any_data_access(workbench, monkeypatch, tmp_path):
    first, w = workbench, Scope.workspace()
    peer = Memory(first.store, config=first.config)
    await peer.setup()
    await first.agents.create(w, "a", name="A")
    local, remote = user_session(first), user_session(peer)
    await remote.short_term.add_message("user", "private")
    await first.agents.delete(w, "a")
    with pytest.raises(ScopeError, match="^the agent is retired$"):
        user_session(first)
    new = user_session(peer)
    denied = session(peer, (), "a")
    wide = session(peer, grants_workspace(), "a")
    before = await dump(first.store)
    reads = []
    read = first.store.read

    async def track(query, params):
        reads.append(query)
        return await read(query, params)

    monkeypatch.setattr(first.store, "read", track)
    scope = Scope("u", "run", agent_id="a")
    for call in (
        lambda: local.search("private"), remote.short_term.get_conversation, lambda: new.context("private"),
        remote.runs.get, remote.agents.list, denied.counts, wide.counts,
        lambda: new.slices.export(path=tmp_path / "data"),
        lambda: new.remember([{"role": "user", "content": "refuse"}]),
        lambda: remote.long_term.add_relationship("s", "t", "KNOWS", properties={"since": 2024}),
        lambda: peer.long_term.add_relationship(scope, "s", "t", "KNOWS", properties={"since": 2024}),
        lambda: first.runs.start(scope), lambda: peer.runs.start(scope),
    ):
        reads.clear()
        with pytest.raises(ScopeError, match="^the agent is retired$"):
            await call()
        assert reads == [Q.RETIRED_AGENTS]
    assert await dump(first.store) == before
    assert not (tmp_path / "data").exists()
    await first.wipe(w, keep_workbench=False)
    await first.agents.create(w, "a", name="Replacement")
    reads.clear()
    await user_session(peer).short_term.add_message("user", "new")
    assert reads.count(Q.RETIRED_AGENTS) == 1
    assert (await user_session(first).short_term.get_conversation()).messages[0].content == "new"

    # An object that retired an agent can also recreate it after a peer wipes.
    await first.agents.delete(w, "a")
    await peer.wipe(w, keep_workbench=False)
    await first.agents.create(w, "a", name="Another")
    await user_session(first).runs.start()


async def test_setup_after_peer_deletion_does_not_reserve_a_recreated_id(workbench):
    owner, w = workbench, Scope.workspace()
    await owner.agents.create(w, "a", name="Original")
    await owner.agents.delete(w, "a")
    peer = Memory(owner.store, config=owner.config)
    await peer.setup()
    with pytest.raises(ScopeError, match="^the agent is retired$"):
        await user_session(peer).runs.start()
    await owner.wipe(w, keep_workbench=False)
    await owner.agents.create(w, "a", name="Replacement")
    await user_session(peer).runs.start()

    # Even a no-op registration confirms the replacement to the original deleter.
    await peer.agents.delete(w, "a")
    await peer.setup()
    with pytest.raises(ScopeError, match="^the agent is retired$"):
        user_session(peer)
    await owner.wipe(w, keep_workbench=False)
    replacement = await owner.agents.create(w, "a", name="Another")
    assert await peer.agents.create(w, "a", name="Another") == replacement
    await user_session(peer).runs.start()

    # Re-running setup also rechecks deletions made by this instance.
    await peer.agents.delete(w, "a")
    await owner.wipe(w, keep_workbench=False)
    await owner.agents.create(w, "a", name="Reopened")
    await peer.setup()
    await user_session(peer).runs.start()


async def test_peer_process_observes_retirement_and_recreation(neo4j_store):
    m = Memory(neo4j_store, config=MemoryConfig().with_values({"agents.enabled": True, "context.statements": True}))
    await m.setup()
    w = Scope.workspace()
    await m.agents.create(w, "a", name="A")
    fact = await user_session(m).long_term.add_fact("Travel", "includes", "tokPrivate", level="agent")
    proc = await asyncio.create_subprocess_exec(
        sys.executable, str(Path(__file__).resolve()), fact.identifier, stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )

    async def expect(message):
        line = await asyncio.wait_for(proc.stdout.readline(), 60)
        assert line == message, line or (await proc.stderr.read()).decode()

    try:
        await expect(b"ready\n")
        await m.agents.delete(w, "a")
        proc.stdin.write(b"deleted\n")
        await expect(b"retired\n")
        await m.wipe(w, keep_workbench=False)
        await m.agents.create(w, "a", name="Replacement")
        _, err = await asyncio.wait_for(proc.communicate(b"created\n"), 60)
        assert not proc.returncode, err.decode()
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()


async def _worker(identifier):
    # Connect to the parent's prepared database without invoking the destructive fixture.
    store = Neo4jStore.connect(NEO4J_URI, NEO4J_AUTH, NEO4J_DATABASE)
    m = Memory(store, config=MemoryConfig().with_values({"agents.enabled": True, "context.statements": True}))
    try:
        await m.setup()
        bound = user_session(m)
        assert await bound.lookup(identifier)
        print("ready", flush=True)
        assert input() == "deleted"
        with pytest.raises(ScopeError, match="the agent is retired"):
            await bound.search("tokPrivate")
        with pytest.raises(ScopeError, match="the agent is retired"):
            await user_session(m).lookup(identifier)
        scope = Scope("u", agent_id="a")
        assert not (await m.search("tokPrivate", scope, kinds=("fact",))).hits
        assert "tokPrivate" not in (await m.context("tokPrivate", scope)).text
        with pytest.raises(NotFoundError):
            await m.lookup(scope, identifier)
        assert await m.lookup(Scope.workspace(), identifier)
        with pytest.raises(ScopeError, match="the agent is retired"):
            await m.runs.start(Scope("u", "other", agent_id="a"))
        await m.setup()  # The peer reopens while the old id is still retired.
        print("retired", flush=True)
        assert input() == "created"
        await user_session(m).runs.start()
    finally:
        await m.close()


if __name__ == "__main__":
    asyncio.run(_worker(sys.argv[1]))
