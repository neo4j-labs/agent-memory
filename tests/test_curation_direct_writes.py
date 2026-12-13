"""Explicit writes to the shared layer require both the switch and the destination grant."""

import pytest

from neo4j_agent_memory import ConfigError, Memory, Principal, Scope, SessionContext, VisibilityError
from neo4j_agent_memory.spaces import grant_admin, grants_workspace
from support.recording import dump


def session(memory, grants, user=""):
    return memory.session(SessionContext("console", user, "", memory.origin, Principal("editor", "human"), grants))


@pytest.mark.parametrize("enabled", [False, True])
async def test_admin_mark_and_switch(store, config, enabled):
    memory = Memory(store, config=config.with_values({"agents.enabled": True, "curation.direct_writes": enabled}))
    await memory.setup()
    with pytest.raises(ConfigError):
        _ = memory.curation
    before = await dump(store)
    for grants in [grants_workspace()] + ([] if enabled else [grant_admin()]):
        for call in (
            session(memory, grants).long_term.add_fact("A", "uses", "B"),
            session(memory, grants, "u").long_term.add_fact("A", "uses", "B", level="workspace"),
            session(memory, grants).long_term.add_entity("A", "Thing", description="A tool"),
            session(memory, grants).reasoning.record_decision(chosen="B", level="workspace"),
        ):
            with pytest.raises(VisibilityError):
                await call
    assert await dump(store) == before
    if not enabled:
        with pytest.raises(VisibilityError):
            await memory.long_term.add_entity(Scope(""), "A", "Thing")
        with pytest.raises(VisibilityError):
            await memory.long_term.add_relationship(Scope(""), "A", "B", "USES")
        with pytest.raises(VisibilityError):
            await memory.long_term.merge_duplicate_entities(Scope(""), "A", "B")
        assert await dump(store) == before
        return
    admin = session(memory, grant_admin())
    fact = await admin.long_term.add_fact("A", "uses", "B")
    decision = await session(memory, grant_admin(), "u").reasoning.record_decision(chosen="go", level="workspace")
    program = await memory.long_term.add_fact(Scope(""), "B", "uses", "C", by="publisher")
    rows = await store.read("MATCH (n:Statement) RETURN properties(n) AS props", {})
    assert len(rows) == 3
    for row in rows:
        item = row["props"]
        assert item["space"] == "org:" and item["curated"] and item["stage"] == "explicit"
        assert not any(item.get(key) for key in ("agentId", "userId", "promotedFrom", "boundUserId"))
        if item["id"] == program.id:
            assert item["principalId"] == "publisher" and not item.get("principalKind")
        else:
            assert item["id"] in (fact.id, decision.id)
            assert (item["principalId"], item["principalKind"]) == ("editor", "human")
    assert not await store.read("MATCH (p:Proposal) RETURN p", {})


@pytest.mark.parametrize("erase", ["agent", "contributions"])
async def test_admin_contribution_precedes_agents_and_unassigned(store, config, erase):
    memory = Memory(store, config=config.with_values({"agents.enabled": True, "curation.direct_writes": True}))
    await memory.setup()
    admin = session(memory, grant_admin())
    original = await admin.long_term.add_entity("Delta", "Company", description="Verified")
    for scope in (Scope("u"), Scope("u", agent_id="a")):
        entity = await memory.long_term.add_entity(scope, "Delta", "Company", description="Unverified")
        assert entity.id == original.id and entity.description == "Verified"
    contributions = await store.read("MATCH (c:EntityContribution) RETURN properties(c) AS c ORDER BY c.source", {})
    assert len(contributions) == 3
    first = contributions[0]["c"]
    assert (first["source"], first["stage"], first["principalId"]) == ("admin", "explicit", "editor")
    changed = await memory.long_term.add_entity(Scope(""), "Delta", "Company", description="Corrected")
    assert changed.description == "Corrected"

    # An administrator's contribution uses the same empty agent id as
    # Unassigned. Neither erasure route may withdraw it or its entity.
    await admin.long_term.add_entity("Admin only", "Company", description="Official")
    if erase == "agent":
        await memory.forget(Scope.agent(""))
    else:
        from neo4j_agent_memory.write.contributions import remove

        assert await remove(memory, "") == 1
        assert await remove(memory, "") == 0
    rows = await store.read(
        "MATCH (c:EntityContribution)-[:CONTRIBUTES_TO]->(e:Entity) "
        "RETURN c.source AS source, c.agentId AS agent, e.name AS name, e.description AS description", {})
    assert sorted((r["name"], r["source"], r["agent"], r["description"]) for r in rows) == [
        ("Admin only", "admin", "", "Official"),
        ("Delta", "admin", "", "Corrected"),
        ("Delta", "explicit", "a", "Corrected"),
    ]
