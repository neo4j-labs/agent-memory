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


@pytest.mark.parametrize("occupied", [False, True])
async def test_assignment_resolves_colliding_keys(store, config, occupied):
    m = Memory(store, config=config.with_values({"agents.enabled": True}))
    await m.setup()
    w = Scope.workspace()
    await m.agents.create(w, "dest", name="Destination")
    for agent in ("a", "b"):
        s = Scope("u", agent, agent_id=agent)
        msg = await m.short_term.add_message(s, "user", "Portland")
        # Agent entities are a possible import. Ordinary W1 extraction writes them in org:.
        await store.write(
            "MATCH (m:Message {id: $id}) CREATE (e:Entity {id: $agent, key: $key, "
            "agentId: $agent, space: $space, name: 'Portland', aliases: [$alias]}) "
            "CREATE (m)-[:MENTIONS]->(e)",
            dict(id=msg.id, agent=agent, space="agent:" + agent, key=f"a:{agent}|city|portland", alias=agent + " town"),
        )
    await store.write(
        "MATCH (e:Entity {id: 'b'}) CREATE (e)-[:RELATED_TO {predicate: 'in'}]->"
        "(:Entity {id: 'state', space: 'org:', name: 'Oregon'})", {})
    if occupied:
        await store.write(
            "CREATE (:Entity {id:'target', agentId:'dest', name:'Portland', key:'a:dest|city|portland', "
            "space:'agent:dest'})", {})
    assert await m.runs.assign(w, ["b", "a"], "dest") == 2
    target = "target" if occupied else "a"
    [row] = await store.read(
        "MATCH (t:Entity {key:'a:dest|city|portland'})-[:RELATED_TO]->(:Entity {id:'state'}) "
        "RETURN t.id AS id, t.space AS space, t.aliases AS aliases, t.stage AS stage", {})
    assert row == {"id": target, "space": "agent:dest", "aliases": ["a town", "b town"], "stage": "assign"}
    assert await store.read("MATCH (e:Entity {id:'b'}) RETURN e.mergedInto AS live", {}) == [{"live": target}]


async def test_assignment_moves_a_skills_version_and_steps(store, config):
    m = Memory(store, config=config.with_values({"agents.enabled": True}))
    await m.setup()
    w = Scope.workspace()
    await m.agents.create(w, "b", name="Destination")
    trace = await m.reasoning.start_trace(Scope("u", "one", agent_id="a"), "find")
    await store.write(
        "MATCH (t:ReasoningTrace {id:$id}) "
        "CREATE (s:Skill {id:'s', agentId:'a', space:'agent:a'})-[:HAS_VERSION]->"
        "(v:SkillVersion {id:'v', agentId:'a', space:'agent:a'})-[:DISTILLED_FROM]->(t) "
        "CREATE (v)-[:HAS_STEP]->(:SkillStep {id:'step', agentId:'a', space:'agent:a'}) "
        "CREATE (v)-[:HAS_COMPONENT]->(:SkillComponent {id:'p', agentId:'a', space:'agent:a'})", {"id": trace.id})
    await m.runs.assign(w, ["one"], "b")
    assert await store.read(
        "MATCH (n) WHERE n.id IN ['s', 'v', 'step', 'p'] RETURN n.agentId AS agent, n.space AS space, count(*) AS n",
        {}) == [{"agent": "b", "space": "agent:b", "n": 4}]
