"""Agent ids, criteria history and retirement."""
import pytest
from neo4j_agent_memory import (
    ConfigError, IdConflictError, Memory, Principal, Scope, ScopeError, SessionContext, VisibilityError,
)
from neo4j_agent_memory.spaces import grants_agent_wide, grants_workspace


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
