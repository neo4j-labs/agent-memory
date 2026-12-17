"""The contribution-removal transaction runs after the caller selects its records."""

from datetime import datetime, timedelta, timezone
from itertools import count

import pytest

from neo4j_agent_memory import Memory, NotFoundError, Scope, StaleError, forgetting
from neo4j_agent_memory.write.remove_contributions import remove_selected
from support.curation_scenarios import assert_failed_removal, assert_stale_removal
from support.recording import RecordingStore, dump
from test_write_extract import Embedder, said
from write_fakes import ScriptedLLM, ent, extract_reply

A, B, W = Scope("sam", agent_id="a"), Scope("lee", agent_id="b"), Scope.workspace()


async def _memory(store, config, *, embedder=None, extract=False):
    clock = count()
    settings = {"agents.enabled": True, "curation.enabled": True, "curation.direct_writes": True,
                "context.entities": True, "extract.enabled": extract}
    llm = ScriptedLLM(extract_reply([ent("Delta", "organization", "Bad version")])) if extract else None
    memory = Memory(store, embedder, config.with_values(settings), llm=llm,
                    clock=lambda: datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=next(clock)))
    await memory.setup()
    return memory


async def _selected(store, agent="a"):
    rows = await store.read(
        "MATCH (c:EntityContribution {agentId:$agent}) RETURN properties(c) AS item ORDER BY c.id",
        {"agent": agent})
    return [r["item"] for r in rows]


async def _remove(memory, selected, agent="a"):
    async with memory._flush_lock():
        context = await forgetting.deletion_context(memory, W, "error", "editor")
        return await remove_selected(memory, agent, selected, context=context)


async def _link(store, fact, entity):
    await store.write("MATCH (f:Statement {id:$fact}), (e:Entity {id:$entity}) MERGE (f)-[:ABOUT]->(e)",
                      {"fact": fact.id, "entity": entity.id})


async def test_selected_versions_retire_together_and_the_shared_entity_keeps_its_identity(store, config):
    embedder = Embedder()
    memory = await _memory(store, config, embedder=embedder)
    add = memory.long_term.add_entity
    clean = await add(B, "Delta", "Company", description="Clean")
    [kept] = await _selected(store, "b")
    shared = await add(A, "Delta", "Company", description="Wrong")
    bad = await add(A, "SpoofHarbor", "Location", description="Invented pier")
    fact = await memory.long_term.add_fact(B, "The ferry", "stops", "daily", level="agent")
    await _link(store, fact, bad)
    assert shared.description == "Wrong"
    assert bad.id in {h.id for h in (await memory.search("SpoofHarbor", W, kinds=["entity"])).hits}
    assert "SpoofHarbor" in (await memory.context("SpoofHarbor", W)).text
    selected = await _selected(store)
    assert len(selected) == 2
    assert await _remove(memory, selected) == 2
    assert embedder.texts[-1] == "Delta: Clean"
    assert not await _selected(store) and await _selected(store, "b") == [kept]
    [entity] = await store.read("MATCH (e:Entity) RETURN properties(e) AS props", {})
    props = entity["props"]
    assert props["identifier"] == clean.identifier == shared.identifier and props["id"] == clean.id
    assert props["rev"] != shared.rev and props["parentRevs"] == [shared.rev]
    assert props["stage"] == "choose" and "principalId" not in props and "principalKind" not in props
    assert props["description"] == "Clean"
    assert await store.read("MATCH (f:Statement) OPTIONAL MATCH (f)-[:ABOUT]->(e:Entity) "
                            "RETURN f.id AS id, f.rev AS rev, count(e) AS links", {}) == [
        {"id": fact.id, "rev": fact.rev, "links": 0}]
    ids = {bad.id: bad.identifier, shared.id: shared.identifier}
    tombstones = [r["t"] for r in await store.read("MATCH (t:Tombstone) RETURN properties(t) AS t", {})]
    expected = {(ids[c["entityId"]], c["rev"]) for c in selected} | {(bad.identifier, None)}
    assert {(t["identifier"], t.get("rev")) for t in tombstones} == expected
    assert all(t["space"] == "org:" and t["origin"] == memory.origin and t["reason"] == "error"
               and t["forgottenBy"] == "editor" for t in tombstones)
    assert "Wrong" not in str(tombstones) and "Invented pier" not in str(tombstones)
    for scope in (Scope.agent("a"), Scope.agent("b"), W, Scope("")):
        assert (await memory.long_term.get_entity(scope, clean.id)).description == "Clean"
        with pytest.raises(NotFoundError):
            await memory.long_term.get_entity(scope, bad.id)
        assert bad.id not in {h.id for h in (await memory.search("SpoofHarbor", scope, kinds=["entity"])).hits}
        assert "SpoofHarbor" not in (await memory.context("SpoofHarbor", scope)).text
    with pytest.raises(NotFoundError):
        await memory.lookup(W, bad.identifier)
    replacement = await add(B, "SpoofHarbor", "Location", description="Fresh information")
    assert replacement.identifier != bad.identifier


async def test_removed_merged_entity_repoints_facts_once_and_prunes_its_aliases(store, config):
    memory = await _memory(store, config)
    add = memory.long_term.add_entity
    bad = await add(A, "Invented", "Company", description="Unsupported")
    other = await add(B, "North", "Company", description="Valid")
    target = await add(B, "Delta", "Company", description="Clean")
    merge = memory.long_term.merge_duplicate_entities
    await merge(B, other.id, target.id)
    merged = await merge(B, bad.id, target.id)
    assert set(merged.aliases) == {"Invented", "North"}
    one = await memory.long_term.add_fact(A, "Transit", "runs", "daily", level="agent")
    two = await memory.long_term.add_fact(B, "Transit", "opens", "early", level="agent")
    await _link(store, one, bad)
    await _link(store, two, bad)
    await _link(store, two, target)
    assert await _remove(memory, await _selected(store)) == 1
    rows = await store.read("MATCH (f:Fact)-[:ABOUT]->(e:Entity) RETURN f.id AS fact, e.id AS id", {})
    assert len(rows) == 2 and {(r["fact"], r["id"]) for r in rows} == {(one.id, target.id), (two.id, target.id)}
    live = await memory.long_term.get_entity(W, target.id)
    assert live.identifier == target.identifier and live.aliases == ("North",)
    assert live.rev != merged.rev and live.description == "Clean"
    assert (await memory.long_term.get_entity(W, other.id)).merged_into == target.id
    assert not await store.read("MATCH (e:Entity {id:$id}) RETURN e", {"id": bad.id})


async def test_removing_the_merge_target_restores_an_independently_supported_member(store, config):
    memory = await _memory(store, config)
    bad = await memory.long_term.add_entity(A, "Invented", "Company", description="Unsupported")
    real = await memory.long_term.add_entity(B, "Delta", "Company", description="Valid")
    await memory.long_term.merge_duplicate_entities(A, real.id, bad.id)
    assert await _remove(memory, await _selected(store)) == 1
    restored = await memory.long_term.get_entity(W, real.id)
    assert not restored.merged_into and restored.identifier == real.identifier and restored.rev == real.rev
    assert restored.description == "Valid"


@pytest.mark.parametrize("other_mention", [False, True])
async def test_extracted_entity_may_have_independent_support_without_a_description(store, config, other_mention):
    memory = await _memory(store, config, extract=True)
    await memory.remember(Scope("sam", "first", agent_id="a"), said("Delta is a company"))
    await memory.flush()
    [version] = await _selected(store)
    assert version["runIds"] == ["first"]
    if other_mention:
        await memory.remember(Scope("lee", "second", agent_id="b"), said("Delta", prefix="other"))
        await store.write("MATCH (m:Message {id:'other1'}), (e:Entity {id:$id}) MERGE (m)-[:MENTIONS]->(e)",
                          {"id": version["entityId"]})
    assert await _remove(memory, [version]) == 1
    rows = await store.read("MATCH (e:Entity {id:$id}) RETURN e.description AS description",
                            {"id": version["entityId"]})
    assert rows == ([{"description": None}] if other_mention else [])
    assert await store.read("MATCH (m:Message {id:'m1'}) RETURN m.id AS id", {}) == [{"id": "m1"}]


async def test_reject_admin_and_mixed_selections_and_keep_unchanged_winner(store, config):
    memory = await _memory(store, config)
    original = await memory.long_term.add_entity(Scope(""), "Delta", "Company", description="Verified")
    await memory.long_term.add_entity(A, "Delta", "Company", description="Bad")
    [admin] = await _selected(store, "")
    [version] = await _selected(store)
    untouched = await memory.long_term.add_entity(A, "Unaffected", "Company", description="Valid")
    before = await dump(store)
    assert await _remove(memory, []) == 0
    for agent, items in [("", [admin]), ("b", [version]), ("a", [version, admin]), ("a", [version, version])]:
        with pytest.raises(ValueError):
            await _remove(memory, items, agent)
    assert await dump(store) == before
    assert await _remove(memory, [version]) == 1
    kept = await memory.long_term.get_entity(W, original.id)
    assert kept.rev == original.rev and kept.description == "Verified"
    assert (await memory.long_term.get_entity(W, untouched.id)).identifier == untouched.identifier
    [other] = await _selected(store)
    assert other["entityId"] == untouched.id


@pytest.mark.parametrize("change", ["before", "support", "other", "new", "mention", "merge", "remove", "abort"])
async def test_stale_or_failed_selection_is_atomic(store, config, monkeypatch, change):
    memory = await _memory(store, config)
    add = memory.long_term.add_entity
    solo = await add(A, "Sole", "Company", description="Only")
    await add(B, "Delta", "Company", description="Clean")
    await add(A, "Delta", "Company", description="Wrong")
    selected = await _selected(store)
    original = store.write_guarded
    peer = await _memory(store, config)
    change_runs = "MATCH (c:EntityContribution {agentId:'a'}) SET c.runIds=['more']"
    if change == "before":
        await peer._write_metadata([(change_runs, {})])
    expected = await dump(store)

    async def intervene(guards, ops):
        nonlocal expected
        if change == "support":
            await peer._write_metadata([(change_runs, {})])
        elif change == "other":
            await store.write("MATCH (c:EntityContribution {agentId:'b'}) SET c.description='revised', c.rev='new'", {})
        elif change == "new":
            await store.write("MATCH (e:Entity {id:$id}) CREATE (:EntityContribution {id:'c', agentId:'c', "
                              "rev:'new', description:'New'})-[:CONTRIBUTES_TO]->(e)", {"id": solo.id})
        elif change == "mention":
            await store.write("MATCH (e:Entity {id:$id}) CREATE (:Message {id:'more', conversationId:'new', "
                              "agentId:'b'})-[:MENTIONS]->(e)", {"id": solo.id})
        elif change == "merge":
            await store.write("MATCH (e:Entity {id:$id}), (target:Entity {name:'Delta'}) "
                              "SET e.mergedInto=target.id", {"id": solo.id})
        elif change == "remove":
            await store.write("MATCH (c:EntityContribution {agentId:'a'}) DETACH DELETE c", {})
        elif change == "abort":
            ops = [*ops, ("CREATE (:PipelineMeta {id:'store', workspaceId:''})", {})]
        expected = await dump(store)
        await original(guards, ops)

    monkeypatch.setattr(store, "write_guarded", intervene)
    failure = (pytest.raises(Exception, match=r"(?i)pipeline_meta_key|uniqueness|already exists")
               if change == "abort" else pytest.raises(ValueError, match="selection changed"))
    with failure as error:
        await _remove(memory, selected)
    if change != "abort":
        assert isinstance(error.value, StaleError)
    assert await dump(store) == expected


async def _removal_request(store, config):
    wrapper = RecordingStore(store)
    memory = await _memory(wrapper, config)
    await memory.long_term.add_entity(A, "Sole", "Company", description="Only")
    [item] = await _selected(store)

    async def peer_change(*, restore=False):
        await store.write("MATCH (c:EntityContribution {id:$id}) SET c.runIds=$runs",
                          {"id": item["id"], "runs": item.get("runIds") if restore else ["extra"]})

    request = memory.review.remove_by_agent(W, "a", item["createdAt"])
    return wrapper, request, peer_change


async def test_remove_by_agent_stale_transaction_outcome(store, config, monkeypatch):
    wrapper, request, peer_change = await _removal_request(store, config)
    await assert_stale_removal(wrapper, monkeypatch, request, peer_change, "entity contribution selection changed")


async def test_remove_by_agent_failed_transaction_outcome(store, config, monkeypatch):
    wrapper, request, peer_change = await _removal_request(store, config)
    await assert_failed_removal(wrapper, monkeypatch, request, peer_change)
