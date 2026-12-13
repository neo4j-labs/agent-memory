"""Server-side selection uses the session's actual grants."""

from datetime import datetime, timezone

import pytest

from neo4j_agent_memory import Grant, Memory, Principal, Scope, SessionContext, VisibilityError
from neo4j_agent_memory._slice_format import read
from neo4j_agent_memory.slices import SliceBudget, read_info
from neo4j_agent_memory.spaces import grants_user_agent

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


async def test_export_selects_only_readable_spaces(store, config, tmp_path):
    memory = await server(store, config)
    await seed(memory)
    path = tmp_path / "pull"
    info = await session(memory).slices.export(path=path, users=["sam"])
    assert read_info(path) == info
    assert info.spaces == ("org:", "agent:desk", "team:red", "user:sam")
    assert info.agent_id == "desk" and info.origin == memory.origin
    assert path.stat().st_mode & 0o777 == 0o600
    header, records = read(path)
    nodes = [r for r in records if r["t"] == "node"]
    assert len(nodes) == info.nodes == header["nodes"]
    assert [r["key"] for r in nodes if "Message" in r["labels"]] == ["m-run-a"]
    assert {r["props"]["text"] for r in nodes if "Fact" in r["labels"]} == {"team name red", "fact for run-a"}
    for node in nodes:
        if set(node["labels"]) & {"Statement", "Entity"}:
            assert all(node["props"][k] for k in ("identifier", "rev", "space"))
    assert not any(word in path.read_text() for word in ("grants", "team:blue", "agent:other", "user:lee"))


async def test_budget_and_pin(store, config, tmp_path):
    memory = await server(store, config)
    entity = await seed(memory)
    path = tmp_path / "pull"
    for budget in (SliceBudget(0, 10000), SliceBudget(10, 1)):
        await session(memory).slices.export(path=path, budget=budget)
        header, records = read(path)
        assert not header["budgetedNodes"] and not header["budgetedBytes"]
        assert entity.id not in repr(records) and "team name red" in repr(records)
        info = await session(memory).slices.export(path=path, budget=budget, pinned=[entity.id, "missing", "m-run-b"])
        assert info.withdrawn == ("missing", "m-run-b")
        assert entity.id in path.read_text()


async def test_grant_failures_precede_store_reads(store, config, tmp_path, monkeypatch):
    memory = await server(store, config)
    def forbidden(*args, **kwargs):
        pytest.fail("grant checks must run before reading")
    monkeypatch.setattr(memory, "_read", forbidden)
    grants = (Grant("org:", "read"), Grant("agent:desk", "read"), Grant("user:sam", "write"))
    for i in range(len(grants)):
        with pytest.raises(VisibilityError):
            await session(memory, grants[:i] + grants[i+1:]).slices.export(users=["sam"], path=tmp_path / "out")
    with pytest.raises(VisibilityError):
        await session(memory).slices.export(users=["lee"], path=tmp_path / "out")
    assert not (tmp_path / "out").exists()
