"""Assignment is atomic and retains shared support."""
import pytest
from neo4j_agent_memory import Memory, Scope, NotFoundError, Principal, SessionContext
from neo4j_agent_memory.spaces import grants_workspace


async def test_assignment(store, config):
    m = Memory(store, config=config.with_values({"agents.enabled": True}))
    await m.setup()
    w = Scope.workspace()
    for agent in ("a", "b"):
        await m.agents.create(w, agent, name=agent)
    for cid in ("one", "two"):
        await m.runs.start(Scope("u", cid, agent_id="a"))
    await m.runs.start(Scope("v", "three"))
    s = Scope("u", "one", agent_id="a")
    await m.long_term.add_fact(s, "Paris", "in", "France", statement_id="f", level="agent")
    await m.long_term.add_fact(s, "Lisbon", "in", "Portugal", statement_id="f2", level="agent")
    [msg] = await m.remember(Scope("u", "two", agent_id="a"), [{"role": "user", "content": "Lisbon"}])
    await store.write("MATCH (m:Message {id: $id}), (s:Statement {id: 'f2'}) CREATE (s)-[:EXTRACTED_FROM]->(m)", {"id": msg.id})
    with pytest.raises(NotFoundError):
        await m.runs.assign(w, ["one", "unknown"], "b")
    with pytest.raises(ValueError):
        await m.runs.assign(w, ["one"], "")
    assert (await m.runs.get(s)).agent_id == "a"
    [before] = await store.read("MATCH (s:Statement {id: 'f'}) RETURN s.rev AS rev", {})
    ctx = SessionContext("review", "", "", m.origin, Principal("owner", "human"), grants_workspace())
    assert await m.session(ctx).runs.assign(["one", "three"], agent_id="b") == 2
    assert len((await m.runs.list(w, agent_id="b")).items) == 2
    [moved] = await store.read("MATCH (s:Statement {id: 'f'}) RETURN properties(s) AS props", {})
    assert moved["props"]["space"] == "agent:b"
    assert moved["props"]["stage"] == "assign"
    assert moved["props"]["principalId"] == "owner"
    assert moved["props"]["parentRevs"] == [before["rev"]]
    assert await store.read(
        "MATCH (w:Withdrawal) RETURN w.identifier AS id, w.rev AS rev, w.space AS space, w.withdrawnBy AS actor", {}
    ) == [dict(id=moved["props"]["identifier"], rev=before["rev"], space="agent:a", actor="owner")]
    assert await store.read("MATCH (s:Statement {id: 'f2'}) RETURN s.agentId AS a", {}) == [{"a": "a"}]
