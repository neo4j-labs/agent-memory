"""A run's assignment is the authority for the attribution view."""

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.attribution import attributed


async def test_attribution_follows_current_owner(store, config):
    memory = Memory(store, config=config.with_values({"agents.enabled": True}))
    await memory.setup()
    scope = Scope("u", "c", agent_id="a")
    (msg,) = await memory.remember(scope, [{"role": "user", "content": "Discussed Ada"}])
    trace = await memory.reasoning.start_trace(scope, "Review")
    step = await memory.reasoning.add_step(scope, trace.id)
    explicit = await memory.long_term.add_entity(scope, "Alice", "Person", description="Artist")
    await store.write_batch([(
        "MATCH (c:Conversation {id:'c'}), (m:Message {id:$m}), (t:ReasoningTrace {id:$t}), (s:AgentStep {id:$s}) "
        "CREATE (n:Statement {id:'customer', space:'agent:a', text:'policy'})-[:EXTRACTED_FROM]->(m) "
        "CREATE (:Entity {id:'ada', space:'org:'})-[:EXTRACTED_FROM]->(m) "
        "CREATE (m)-[:MENTIONS]->(:Entity {id:'bob', space:'org:'}) "
        "CREATE (c)-[:HAS_OBSERVATION]->(o:Observation {id:'o', userId:'u', space:'agent:a'}) "
        "CREATE (:Reflection {id:'p', space:'agent:a'})-[:GROUNDED_IN]->(o) "
        "CREATE (:Statement {id:'decision', space:'agent:a'})-[:GROUNDED_IN]->(s) "
        "CREATE (:Skill {id:'sk', space:'agent:a', status:'published'})-[:HAS_VERSION]->(:SkillVersion) "
        "-[:DISTILLED_FROM]->(t)", {"m": msg.id, "t": trace.id, "s": step.id},
    )])
    ids = {r["id"] for r in await attributed(memory, Scope.workspace(), "a")}
    assert ids == {"ada", "bob", "o", "p", "customer", "decision", "sk", explicit.id}
    assert not await attributed(memory, Scope.workspace(), "b")
    await store.write_batch([("MATCH (c:Conversation {id:'c'}) SET c.agentId='b'", {})])
    assert [r["id"] for r in await attributed(memory, Scope.workspace(), "a")] == [explicit.id]
    rows = {r["id"]: r for r in await attributed(memory, Scope.agent("b"), "b")}
    assert rows["customer"] == {"kind": "Statement", "id": "customer", "heldElsewhere": True, "sources": []}
    assert rows["ada"]["sources"] == [] and not rows["ada"]["heldElsewhere"]
    assert all(r["sources"] == ["c"] for r in await attributed(memory, Scope.workspace(), "b"))


async def test_explicit_unassigned_items(store, config):
    memory = Memory(store, config=config.with_values({"agents.enabled": True}))
    await memory.setup()
    scope = Scope("u")
    a = await memory.long_term.add_entity(scope, "Erin", "Person", description="Artist")
    b = await memory.long_term.add_entity(scope, "Alex", "Person")
    await memory.long_term.add_relationship(scope, a.id, b.id, "KNOWS")
    rows = await attributed(memory, Scope.agent(""), "")
    assert {r["id"] for r in rows} == {a.id, b.id}
    assert await store.read("MATCH ()-[r:KNOWS]->() RETURN r.createdByAgent AS agent", {}) == [{"agent": ""}]
