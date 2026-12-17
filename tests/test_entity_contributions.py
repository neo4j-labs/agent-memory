"""Contribution choice, replacement and removal on both stores."""

from datetime import datetime, timedelta, timezone

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.write.contributions import refresh, remove
from test_write_extract import Embedder, said
from write_fakes import ScriptedLLM, ent, extract_reply


async def versions(store):
    return await store.read(
        "MATCH (c:EntityContribution)-[:CONTRIBUTES_TO]->(e:Entity) RETURN c.agentId AS agent, "
        "c.description AS description, c.runIds AS runs, e.description AS chosen, e.rev AS rev, "
        "c.rev AS version, c.parentRevs AS parents, e.aliases AS aliases ORDER BY agent", {},
    )


async def test_explicit_contributions(store, config):
    now = datetime.now(timezone.utc)
    embedder = Embedder()
    memory = Memory(store, embedder, config.with_values({"agents.enabled": True}), clock=lambda: now)
    await memory.setup()
    add = memory.long_term.add_entity
    a, b = Scope("u", agent_id="a"), Scope("v", agent_id="b")
    first = await add(a, "Delta", "Company", description="First")
    now += timedelta(days=1)
    second = await add(b, "DELTA", "Company", description="Second")
    rows = await versions(store)
    assert first.id == second.id and second.description == "Second"
    assert [(r["agent"], r["description"], r["runs"]) for r in rows] == [("a", "First", []), ("b", "Second", [])]
    assert rows[0]["aliases"] == ["DELTA"]
    now += timedelta(days=1)
    await add(a, "Delta", "Company", description="Third")
    a_row, b_row = await versions(store)
    assert a_row["chosen"] == "Third" and a_row["parents"] == [rows[0]["version"]]
    assert b_row["version"] == rows[1]["version"]
    assert await remove(memory, "b", since=now) == 0
    assert await remove(memory, "a") == 1
    (last,) = await versions(store)
    assert last["chosen"] == "Second" and last["rev"] != a_row["rev"]
    assert embedder.texts[-1] == "Delta: Second"
    assert await remove(memory, "b") == 1
    assert not await store.read("MATCH (e:Entity) RETURN e.id", {})


async def test_support_and_verdict_over_newer_description(store, config):
    now = datetime.now(timezone.utc)
    llm = ScriptedLLM(lambda text: extract_reply([ent("Delta", "organization", desc)])(text))
    memory = Memory(store, config=config.with_values({"agents.enabled": True, "extract.enabled": True}),
                    llm=llm, clock=lambda: now)
    await memory.setup()
    for i, desc in enumerate(["First", "Second", "Second"]):
        now += timedelta(days=1)
        await memory.remember(Scope("user", f"r{i}", agent_id="a" if i == 0 else "b"),
                              said("Delta is a company", prefix=f"m{i}"))
        await memory.flush()
    a, b = await versions(store)
    assert a["runs"] == ["r0"] and b["runs"] == ["r1", "r2"] and a["chosen"] == "Second"
    result = await memory.long_term.add_entity(Scope("user", agent_id="c"), "Delta", "organization", description="Third")
    assert result.description == "Second"
    await store.write_batch([("MATCH (c:Conversation {id:'r0'}) CREATE (c)-[:HAS_VERDICT]->"
                              "(:Verdict {id: 'winner', value:'success', source:'human'})", {})])
    await refresh(memory, "r0")
    assert (await versions(store))[0]["chosen"] == "First"


async def test_reassignment_moves_only_whole_contributions(store, config):
    llm = ScriptedLLM(extract_reply([ent("Delta", "organization", "A company")]))
    memory = Memory(store, config=config.with_values({"agents.enabled": True, "extract.enabled": True}), llm=llm)
    await memory.setup()
    workbench = Scope.workspace()
    for agent in ("a", "b", "c"):
        await memory.agents.create(workbench, agent, name=agent)
    for agent, cid in (("a", "first"), ("a", "second"), ("b", "third")):
        await memory.remember(Scope("u", cid, agent_id=agent), said("Delta is a company", prefix=cid))
        await memory.flush()
    await memory.runs.assign(workbench, ["first", "third"], agent_id="c")
    a, c = await versions(store)
    assert (a["agent"], a["runs"]) == ("a", ["first", "second"])
    assert (c["agent"], c["runs"]) == ("c", ["third"])
    await memory.runs.assign(workbench, ["third"], agent_id="a")
    (combined,) = await versions(store)
    assert (combined["agent"], combined["runs"]) == ("a", ["first", "second", "third"])


async def test_admin_description_has_priority_even_after_a_later_write(store, config):
    now = datetime.now(timezone.utc)
    memory = Memory(store, config=config.with_values({"agents.enabled": True}), clock=lambda: now)
    await memory.setup()
    add = memory.long_term.add_entity
    await add(Scope("u", agent_id="a"), "Delta", "Company", description="Verified")
    await store.write("MATCH (c:EntityContribution {agentId:'a'}) SET c.source='admin'", {})
    now += timedelta(days=1)
    entity = await add(Scope("u", agent_id="b"), "Delta", "Company", description="Newer")
    assert entity.description == "Verified"


async def test_multiple_agents_move_to_one_entity_in_one_batch(store, config):
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    llm = ScriptedLLM(lambda text: extract_reply([ent("Delta", "organization", desc)])(text))
    memory = Memory(store, config=config.with_values({"agents.enabled": True, "extract.enabled": True}),
                    llm=llm, clock=lambda: now)
    await memory.setup()
    w = Scope.workspace()
    for agent in ("a", "b", "c", "d", "target"):
        await memory.agents.create(w, agent, name=agent)
    for agent, desc in (("a", "Supported"), ("b", "Recent"), ("c", "Later"), ("d", "Latest")):
        now += timedelta(days=1)
        await memory.remember(Scope("user", agent, agent_id=agent), said("Delta is a company", prefix=agent))
        await memory.flush()
    await memory.verdicts.record(w, conversation_id="a", value="success")
    for ids in (["a", "b"], ["c", "d"]):
        assert await memory.runs.assign(w, ids, "target") == 2
    [combined] = await versions(store)
    assert (combined["agent"], combined["runs"]) == ("target", ["a", "b", "c", "d"])
    assert combined["description"] == combined["chosen"] == "Supported"



async def test_relationship_is_workspace_wide_and_later_properties_win(store, config):
    memory = Memory(store, config=config.with_values({"agents.enabled": True}))
    await memory.setup()
    a = Scope("u", agent_id="a")
    b = Scope("v", agent_id="b")
    one = await memory.long_term.add_entity(a, "Erin", "Person")
    two = await memory.long_term.add_entity(b, "Jules", "Person")
    first = await memory.long_term.add_relationship(a, one.id, two.id, "KNOWS", properties={"since": 2024})
    last = await memory.long_term.add_relationship(b, one.id, two.id, "KNOWS", properties={"since": 2025})
    assert first.id == last.id
    assert await store.read("MATCH ()-[r:KNOWS]->() RETURN r.since AS since", {}) == [{"since": 2025}]


async def test_one_contribution_per_served_user_and_no_public_attribution(store, config):
    import pytest

    from neo4j_agent_memory import NotFoundError, Principal, SessionContext, VisibilityError
    from neo4j_agent_memory.spaces import grants_user_agent

    memory = Memory(store, config=config.with_values({"agents.enabled": True, "curation.direct_writes": True}))
    await memory.setup()

    def actor(user, grants):
        return memory.session(SessionContext("chat-" + user, user, "support", memory.origin,
                                             Principal("staff", "human"), grants))

    denied = actor("alice", ())
    with pytest.raises(VisibilityError):
        await denied.long_term.add_entity("Seal", "product", description="hidden")
    writer = actor("alice", grants_user_agent("alice", "support"))
    product = await writer.long_term.add_entity("Seal", "product", description="Replacement lid")
    reader = actor("bob", grants_user_agent("bob", "support"))
    [first] = await versions(store)
    [held] = await reader.lookup(product.identifier, rev=first["version"])
    result = await reader.search("Seal", kinds=["entity"])
    assert result.hits
    assert held.item.description == "Replacement lid" and held.provenance.user_id is None
    for view in [held, result, await reader.long_term.get_entity(product.id)]:
        assert "alice" not in repr(view) and "forUserId" not in repr(view)
    with pytest.raises(NotFoundError):
        await denied.lookup(product.identifier, rev=first["version"])
    await reader.long_term.add_entity("Seal", "product", description="Second")
    await writer.long_term.add_entity("Seal", "product", description="Replaced")
    await memory.long_term.add_entity(Scope(""), "Seal", "product", description="Official")
    rows = await store.read("MATCH (c:EntityContribution) RETURN c.forUserId AS served, c.source AS source, "
                            "c.description AS value, c.runIds AS runs ORDER BY value", {})
    assert rows == [dict(served=None, source="admin", value="Official", runs=[]),
                    dict(served="alice", source="explicit", value="Replaced", runs=["chat-alice"]),
                    dict(served="bob", source="explicit", value="Second", runs=["chat-bob"])]
    for user in ("alice", "bob"):
        await memory.forget(Scope(user))
        assert (await memory.long_term.get_entity(Scope.workspace(), product.id)).description == "Official"
    assert len(await versions(store)) == 1


async def test_extract_reassignment_keeps_users_separate(store, config):
    llm = ScriptedLLM(lambda text: extract_reply([ent("Delta", "organization", description)])(text))
    memory = Memory(store, config=config.with_values({"agents.enabled": True, "extract.enabled": True}), llm=llm)
    await memory.setup()
    for agent in ("a", "b"):
        await memory.agents.create(Scope.workspace(), agent, name=agent)
    for user, description in (("u", "First"), ("v", "Second")):
        await memory.remember(Scope(user, "run-" + user, agent_id="a"), said("Delta is a company", prefix=user))
        await memory.flush()
    await memory.runs.assign(Scope.workspace(), ["run-u", "run-v"], "b")
    assert len(await versions(store)) == 2
    await memory.forget(Scope("v"))
    [row] = await versions(store)
    assert (row["agent"], row["description"], row["chosen"], row["runs"]) == ("b", "First", "First", ["run-u"])


async def test_prepare_and_verdict_refresh_are_batched_even_when_winners_change(store, config):
    from neo4j_agent_memory import keys
    from neo4j_agent_memory.spaces import grants_workspace
    from neo4j_agent_memory.write.contributions import prepare
    from support.scale_metrics import MeteredStore
    from support.skill_scenarios import session

    meter = MeteredStore(store)
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    m = Memory(meter, config=config.with_values({"agents.enabled": True}), clock=lambda: now)
    await m.setup()
    counts = []
    for size in (5, 500):
        run = "run" + str(size)
        await m.runs.start(Scope("u", run, agent_id="a"))
        await store.write(
            "UNWIND range(1, $size) AS i WITH $run + toString(i) AS name "
            "CREATE (e:Entity {id:name, key:name, name:name, space:'org:', description:'recent', rev:'old'}) "
            "CREATE (:EntityContribution {id:'prior-'+name, agentId:'b', forUserId:'v', source:'extract', "
            "runIds:['other'], description:'recent', updatedAt:$later})-[:CONTRIBUTES_TO]->(e)",
            {"run": run, "size": size, "later": now + timedelta(days=1)})
        rows = [dict(key=run + str(i), id="candidate", description="supported", stamp=keys.mint("extract")["stamp"])
                for i in range(1, size + 1)]
        meter.reset()
        ops = await prepare(m, rows, "a", now, user="u", run_id=run)
        await m._write_metadata(ops)
        prepared = meter.statements
        assert all(r["id"] == r["key"] == r["canonical"] and r["description"] == "recent" for r in rows)
        meter.reset()
        await session(m, grants_workspace()).verdicts.record(value="success", conversation_id=run)
        counts.append((prepared, meter.statements))
        selected = await store.read(
            "MATCH (c:EntityContribution)-[:CONTRIBUTES_TO]->(e:Entity) WHERE $run IN c.runIds "
            "RETURN c.agentId AS agent, c.forUserId AS user, c.runIds AS support, c.description AS text, "
            "e.description AS chosen, e.parentRevs AS parents, e.id AS id", {"run": run})
        assert len(selected) == size and {r["id"] for r in selected} == {r["id"] for r in rows}
        assert all((r["agent"], r["user"], r["support"], r["text"], r["chosen"], r["parents"]) ==
                   ("a", "u", [run], "supported", "supported", ["old"]) for r in selected)
    assert counts[0] == counts[1]


async def test_refresh_shares_run_outcomes_across_entity_batches(store, config):
    from support.verdict_projection import NOW, seeded

    m, [run] = await seeded(store, config)
    await store.write(
        "UNWIND range(1, 1001) AS i WITH toString(i) AS name "
        "CREATE (e:Entity {id:name, key:name, name:name, space:'org:', description:'chosen'}) "
        "CREATE (:EntityContribution {id:'a'+name, source:'extract', runIds:[$run], "
        "description:'chosen', updatedAt:$now})-[:CONTRIBUTES_TO]->(e) "
        "CREATE (:EntityContribution {id:'b'+name, source:'extract', runIds:['missing'], "
        "description:'other', updatedAt:$now})-[:CONTRIBUTES_TO]->(e) "
        "CREATE (:EntityContribution {id:'c'+name, source:'explicit', runIds:['ignored'], "
        "description:'explicit', updatedAt:$now})-[:CONTRIBUTES_TO]->(e)",
        {"run": run, "now": NOW})
    with m.store.projection([run, "missing"], returned=[run]):
        await refresh(m, run)
    assert (await store.read("MATCH (e:Entity) RETURN DISTINCT e.description AS chosen", {})) == [{"chosen": "chosen"}]
