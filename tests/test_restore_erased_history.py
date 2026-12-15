"""A newer store's revision tombstones protect older graph snapshots and local copies."""

import pytest

from neo4j_agent_memory import Grant, Memory, Principal, Scope, SessionContext, VisibilityError
from neo4j_agent_memory import keys
from neo4j_agent_memory._slice_format import read
from neo4j_agent_memory.revisions import revise
from neo4j_agent_memory.snapshot import restore_graph, snapshot_graph
from neo4j_agent_memory.spaces import grants_user_agent
from support.recording import unchanged
from support.sync_cases import RUN, pair, session
from test_community_summaries import ON, llm, partitioned, summaries
from test_forget_levels import references, session as actor
from test_revisions import history
from test_snapshot import recovery_store
from write_fakes import ScriptedLLM, items_reply, said


@pytest.mark.parametrize("erase", ["message", "conversation", "user"])
async def test_recover_kept_statement(store, config, tmp_path, recovery_store, erase):
    agent = erase == "user"
    memory = Memory(store, config=config.with_values({"agents.enabled": agent, "distill.enabled": not agent}),
                    llm=ScriptedLLM(items_reply(said(1, "private first"))))
    await memory.setup()
    keep = Scope("v" if agent else "u", "keep", agent_id="a" if agent else None)
    first = await memory.short_term.add_message(keep, "user", "first source")
    if agent:
        await memory.long_term.add_fact(keep, "A", "likes", "private first", level="agent")
        await store.write("MATCH (s:Fact), (m:Message {id:$id}) CREATE (s)-[:EXTRACTED_FROM]->(m)", {"id": first.id})
    else:
        await memory.flush()
    lost = keep if erase == "message" else Scope("u", "lost", agent_id=keep.agent_id)
    second = await memory.short_term.add_message(lost, "user", "second source")
    await store.write("MATCH (s:Fact), (m:Message {id:$id}) CREATE (s)-[:EXTRACTED_FROM]->(m)", {"id": second.id})
    [row] = await store.read("MATCH (s:Fact) RETURN s.identifier AS id, s.rev AS rev", {})
    identifier, rev = row["id"], row["rev"]
    for value in ("private second", "public"):
        new = keys.new_rev()
        change = {"rev": new, "parentRevs": [rev], "text": value, "object": value}
        assert await revise(memory, "Fact", identifier, change) == "applied"
        rev = new
    old = await history(store, identifier)
    assert len(old) == 2 and all("private" in r["text"] for r in old.values())
    before = tmp_path / "before.jsonl"
    await snapshot_graph(store, before)
    if erase == "message":
        assert await memory.short_term.delete_message(lost, second.id, reason="legal", by="operator")
    else:
        await memory.forget(Scope("u") if agent else lost, reason="legal", by="operator")
    assert not await history(store, identifier)
    await restore_graph(recovery_store, before, forgotten=store)
    restored = await history(recovery_store, identifier)
    assert restored.keys() == old.keys()
    assert all(r.get("emptied") for r in restored.values())
    assert "private" not in str(await recovery_store.read("MATCH (n) RETURN properties(n)", {}))
    for database in (store, recovery_store):
        assert await database.read("MATCH (s:Fact) RETURN s.text AS text, s.rev AS rev", {}) == [
            {"text": "public", "rev": rev}]
        records = await references(database)
        assert len(records) == 2
        assert {r["rev"] for r in records} == old.keys()
        assert all(r == dict(id=identifier, space="agent:a" if agent else "user:u", rev=r["rev"],
                             reason="legal", actor="operator") for r in records)


@pytest.mark.parametrize("as_session", [False, True])
async def test_message_deletion_requires_permission_to_cut_history(store, config, as_session):
    memory = Memory(store, config=config.with_values({"agents.enabled": True}))
    await memory.setup()
    scope = Scope("u", "run-u", agent_id="a")
    message = await memory.short_term.add_message(scope, "user", "source")
    decision = await memory.reasoning.record_decision(scope, chosen="bus", based_on=[message.id])
    await memory.reasoning.set_decision_outcome(scope, decision.id, "arrived")
    with pytest.raises(VisibilityError):
        await actor(memory, (Grant("user:u", "read"),)).short_term.delete_message(message.id)
    assert await history(store, decision.identifier)
    assert not await references(store)
    if as_session:
        caller = actor(memory, grants_user_agent("u", "a"))
        assert await caller.short_term.delete_message(message.id, reason="error")
    else:
        assert await memory.short_term.delete_message(scope, message.id, by="operator", reason="error")
    assert not await history(store, decision.identifier)
    assert await references(store) == [
        dict(id=decision.identifier, space="user:u", rev=decision.rev, reason="error", actor="operator")]


@pytest.mark.parametrize("as_session", [False, True])
async def test_clear_community_on_recovery_and_pull(pair, tmp_path, recovery_store, as_session):
    cache, server, peer = pair
    store = server.store
    # Personal communities predate the switch to workspace entities.
    personal = Memory(store, config=ON, llm=llm())
    await personal.setup()
    await partitioned(personal, "sam")
    await personal.flush()
    await server.short_term.add_message(RUN, "user", "another run")
    original = await summaries(store, "sam")
    item = original[3]
    alternate = keys.new_rev()
    assert await revise(server, "Community", item["identifier"],
                        {"rev": alternate, "summary": "private alternate"}) == "branched"
    before = tmp_path / "before.jsonl"
    await snapshot_graph(store, before)
    await cache.slices.pull(peer, users=["sam"])
    assert (await summaries(cache.store, "sam"))[3]["summary"] == item["summary"]

    def caller(grants):
        return server.session(SessionContext("visit", "sam", "desk", server.origin, Principal("operator", "human"), grants))

    with pytest.raises(VisibilityError):
        await caller((Grant("user:sam", "read"),)).forget()
    assert not await references(store)
    if as_session:
        await caller(grants_user_agent("sam", "desk")).forget(reason="legal")
    else:
        await server.forget(RUN, reason="legal", by="operator")

    info = await restore_graph(recovery_store, before, forgotten=store)
    assert info.skipped > 0
    assert (await summaries(recovery_store, "sam")).keys() == {2}
    restored = str(await recovery_store.read("MATCH (n) RETURN properties(n)", {}))
    assert "private alternate" not in restored and item["summary"] not in restored
    current = await summaries(store, "sam")
    assert current[2]["rev"] == original[2]["rev"]  # no summary to clear
    for size in (3, 4):
        assert "summary" not in current[size] and "name" not in current[size]
        assert current[size]["identifier"] == original[size]["identifier"]
        assert current[size]["rev"] != original[size]["rev"]
        assert current[size]["parentRevs"] == [original[size]["rev"]]
    assert not await history(store, item["identifier"])
    expected = {(original[k]["identifier"], original[k]["rev"]) for k in (3, 4)} | {(item["identifier"], alternate)}
    records = await references(store)
    assert len(records) == 3 and {(r["id"], r["rev"]) for r in records} == expected
    assert all(r["space"] == "user:sam" and r["actor"] == "operator" and r["reason"] == "legal" for r in records)

    path = tmp_path / "pull"
    await session(server).slices.export(users=["sam"], path=path)
    tombstones = [r for r in read(path)[1] if r["t"] == "tombstone"]
    assert {(r["identifier"], r["rev"]) for r in tombstones} == expected
    assert all(r.keys() == {"t", "identifier", "rev", "origin", "reason", "at"} for r in tombstones)
    await cache.slices.pull(peer, users=["sam"])
    refreshed = await summaries(cache.store, "sam")
    for size in (3, 4):
        assert refreshed[size]["rev"] == current[size]["rev"] and "summary" not in refreshed[size]
    assert {(r["id"], r["rev"], r["space"], r["actor"]) for r in await references(cache.store)} == {
        (*key, None, None) for key in expected}


async def test_clear_legacy_community_only_for_its_owner(store, config):
    memory = Memory(store, config=config)
    await memory.setup()
    scope = Scope("u", "run")
    await memory.short_term.add_message(scope, "user", "source")
    await store.write(
        "CREATE (:Community {id:'old', userId:'u', identifier:'legacy', rev:'head', name:'private'})"
        "-[:EARLIER_REVISION]->(:MemoryRevision {id:'prior', identifier:'legacy', rev:'prior', summary:'secret'}), "
        "(:Community {id:'other', userId:'v', summary:'other user'}), "
        "(:Community {id:'team', userId:'u', space:'team:t', summary:'another space'}), "
        "(:Community {id:'mismatch', userId:'v', space:'user:u', summary:'wrong owner'})", {})
    others = "MATCH (c:Community) WHERE c.id <> 'old' RETURN properties(c) AS props ORDER BY c.id"
    kept = await store.read(others, {})
    async with unchanged(store):
        await memory.forget(Scope("u", "missing"))
    await memory.forget(scope, reason="legal", by="operator")
    [row] = await store.read("MATCH (c:Community {id:'old'}) RETURN properties(c) AS props", {})
    head = row["props"]
    assert "name" not in head and head["identifier"] == "legacy"
    assert head["rev"] != "head" and head["parentRevs"] == ["head"]
    assert not await history(store, "legacy")
    assert await store.read(others, {}) == kept
    assert sorted(await references(store), key=lambda r: r["rev"]) == [
        dict(id="legacy", space="user:u", rev=rev, reason="legal", actor="operator")
        for rev in ("head", "prior")]
    async with unchanged(store):
        await memory.forget(scope)
