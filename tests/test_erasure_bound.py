"""An erasure reads only the reached part of a workspace, even with curation switched off."""

from collections import Counter

import pytest

from neo4j_agent_memory import Memory, Scope, UpgradeRequiredError, migrate, queries as Q, setup
from neo4j_agent_memory.schema import v2
from test_curation_proposals import pair
from test_delete_message import seeded


async def unrelated(store, n):
    # Give every unrelated owner a private statement, reflection and skill,
    # a team item, a review row, a retired head and a workspace contribution.
    await store.write(
        "UNWIND range(1,$n) AS i WITH 'other-' + toString(i) AS k "
        "CREATE (s:Statement:Fact {id:k,identifier:k,space:'agent:'+k,boundUserId:k}), "
        "(t:Statement:Fact {id:k+'t',identifier:k+'t',space:'team:'+k,forUserId:k}), "
        "(r:Reflection {id:k,identifier:k+'r',space:'agent:'+k,userId:k}), "
        "(sk:Skill {id:k,identifier:k+'sk',space:'agent:'+k})-[:HAS_VERSION]->(:SkillVersion {id:k}), "
        "(e:Entity {id:k,key:k,identifier:k+'e',space:'org:'})-[:KNOWS {id:k,sourceMessages:[k]}]->"
        "(d:Entity {id:k+'d',key:k+'d',identifier:k+'d',space:'org:'}), "
        "(c:EntityContribution {id:k+'r',entityId:k,agentId:k,forUserId:k,source:'relationship',runIds:[k]})"
        "-[:SUPPORTED_BY {note:1}]->(e), (c)-[:TARGETS {note:k}]->(d), "
        "(:EntityContribution {id:k,agentId:k,forUserId:k,source:'extract',runIds:[k]})-[:CONTRIBUTES_TO]->(e), "
        "(p:Proposal {id:k,itemId:k,kind:'fact',supportIds:[k],previousBinding:k})-[:PROPOSES]->(s), "
        "(p)-[:SUPPORTED_BY]->(s), "
        "(:MemoryRevision {id:k,identifier:k+'h',rev:k,space:'agent:'+k,emptied:true,head:true,conversationId:k})",
        {"n": n})


async def measure(memory, monkeypatch, shape, suffix):
    key = shape + str(suffix)
    scope = Scope(key, key, agent_id=key)
    await memory.remember(scope, [{"id": key, "role": "user", "content": "private"}])
    a = await memory.long_term.add_entity(scope, "Item " + key, "product", description="Explicit")
    b = await memory.long_term.add_entity(scope, "Part " + key, "product")
    await memory.long_term.add_relationship(scope, a.id, b.id, "KNOWS", properties={"note": key})
    await memory.store.write(
        "MATCH (m:Message {id:$key}) "
        "CREATE (s:Statement:Fact {id:$key,identifier:$key,rev:'r',space:'agent:'+$key,agentId:$key,boundUserId:$key})"
        "-[:EXTRACTED_FROM]->(m), "
        "(p:Proposal {id:$key,itemId:$key,kind:'fact',supportIds:[$key],status:'proposed'})-[:PROPOSES]->(s), "
        "(p)-[:SUPPORTED_BY]->(s), "
        "(m)-[:MENTIONS]->(e:Entity {id:$key,key:$key,identifier:$key+'e',space:'org:'}), "
        "(e)-[:EXTRACTED_FROM]->(m), "
        "(:EntityContribution {id:$key,rev:'r',agentId:$key,source:'extract',runIds:[$key]})-[:CONTRIBUTES_TO]->(e)",
        {"key": key})
    # Both support variants coexist. Proposal cleanup must leave the explicit
    # relationship alone when the erased message was never a source for it.
    support = ("MATCH (c:EntityContribution {forUserId:$key})-[:SUPPORTED_BY]->(:Entity) "
               "RETURN c.source AS source")
    assert await memory.store.read(support, {"key": key}) == [{"source": "relationship"}]
    released = await memory.review.release(Scope.workspace(), [key], by="reviewer")
    assert released.released == (key,)
    if shape == "user":
        team = await memory.long_term.add_fact(Scope(key, team_id="t"), "Desk", "uses", "rail", level="team")
    counts = Counter()
    read = memory._read

    async def counted(statement, params):
        rows = await read(statement, params)
        counts[statement] += len(rows)
        return rows

    with monkeypatch.context() as patch:
        patch.setattr(memory, "_read", counted)
        if shape == "message":
            assert await memory.short_term.delete_message(scope, key)
        elif shape == "conversation":
            await memory.forget(scope)
        elif shape == "user":
            await memory.forget(Scope(key))
        else:
            await memory.forget(Scope.agent(key))
    assert not await memory.store.read("MATCH (s:Statement {id:$key}) RETURN s.id", {"key": key})
    assert not await memory.store.read("MATCH (p:Proposal {id:$key}) RETURN p.id", {"key": key})
    assert sum(counts.values()) > 0
    if shape == "user":
        assert counts[Q.ERASE_BOUND] == 1
        assert not await memory.store.read("MATCH (s:Statement {id:$id}) RETURN s.id", {"id": team.id})
    if shape in ("user", "conversation"):
        assert counts[Q.ERASE_USER_CONTRIBUTIONS] == 2
        assert counts[Q.ERASE_USER_RELATIONS] == 1
        assert not await memory.store.read(support, {"key": key})
    if shape == "message":
        assert await memory.store.read(support, {"key": key}) == [{"source": "relationship"}]
    return counts


async def test_unchanged_rows_per_statement(store, config, monkeypatch):
    memory = Memory(store, config=config.with_values({"agents.enabled": True}))
    await memory.setup()
    shapes = ("message", "conversation", "user", "agent")
    before = {shape: await measure(memory, monkeypatch, shape, 0) for shape in shapes}
    await unrelated(store, 5000)
    after = {shape: await measure(memory, monkeypatch, shape, 5000) for shape in shapes}
    changes = {(shape, query): (before[shape][query], after[shape][query]) for shape in shapes
               for query in before[shape].keys() | after[shape].keys() if before[shape][query] != after[shape][query]}
    assert not changes, changes


async def test_message_reads_only_its_drawn_summaries(store, monkeypatch):
    memory = await seeded(store)
    # The run also has a reflection with mixed support and one with no link
    # at all to the deleted message. Each has a private review copy.
    await store.write(
        "MATCH (c:Conversation {id:'c1'}) CREATE (c)-[:HAS_REFLECTION]->"
        "(:Reflection {id:'other',conversationId:'c1',sourceObsIds:['obs-many']})", {})
    await store.write(
        "MATCH (:Conversation {id:'c1'})-[:HAS_REFLECTION]->(r:Reflection) "
        "CREATE (:Proposal {id:r.id,itemId:r.id,status:'proposed'})-[:PROPOSES]->(r)", {})
    summaries = {}
    read = memory._read

    async def capture(query, params):
        rows = await read(query, params)
        if query == Q.DELETE_MESSAGE_REFLECTIONS:
            summaries["reflections"] = [row["id"] for row in rows]
        if query == Q.ERASE_LEVEL_RUNS_USER:
            summaries["proposals"] = rows[0]["proposedSummaries"]
        return rows

    monkeypatch.setattr(memory, "_read", capture)
    assert await memory.short_term.delete_message(Scope("u1"), "c1-3")
    assert summaries == {"reflections": ["refl-only"], "proposals": ["refl-only"]}
    assert await store.read("MATCH (p:Proposal) RETURN p.id AS id ORDER BY id", {}) == [
        {"id": "other"}, {"id": "refl-both"}]


async def test_interrupted_version_two_backfill_and_recount(store, config, monkeypatch):
    memory, proposal = await pair(store, config)
    head, other = [s["id"] for s in proposal.support]
    support = ("MATCH (p:Proposal)-[:SUPPORTED_BY]->(s:Statement) "
               "RETURN s.id AS id ORDER BY id")
    assert await store.read(support, {}) == [{"id": i} for i in sorted((head, other))]

    # Simulate a version 2 store from before the erasure indexes existed.
    await store.write("MATCH (:Proposal)-[r:SUPPORTED_BY]->() DELETE r", {})
    await store.write("CREATE (:Proposal {id:'dangling', kind:'fact', supportIds:['missing'], status:'removed'})", {})
    for index in v2.ERASURE_INDEXES:
        await store.write(index.drop_statement(), {})
    with pytest.raises(UpgradeRequiredError, match="migrate"):
        await setup(store, config)

    write = store.write

    async def stop(query, params):
        await write(query, params)
        if query == Q.PROPOSAL_SUPPORT:
            raise RuntimeError("after first backfill page")

    with monkeypatch.context() as patch:
        patch.setattr(v2, "BACKFILL_BATCH", 1)
        patch.setattr(store, "write", stop)
        with pytest.raises(RuntimeError, match="after first backfill page"):
            await migrate(store, config)
    with pytest.raises(UpgradeRequiredError, match="migrate"):
        await setup(store, config, read_only=True)
    assert (await migrate(store, config)).action == "migrated"
    assert (await migrate(store, config)).action == "current"
    assert (await setup(store, config)).version == 2
    assert await store.read(support, {}) == [{"id": i} for i in sorted((head, other))]
    assert await store.read("MATCH (:Proposal)-[:PROPOSES]->(n) RETURN n.id AS id", {}) == [{"id": head}]

    # The second supporter has no PROPOSES, RESTATES or PROMOTED_FROM edge.
    await memory.forget(Scope.agent("b"))
    assert await store.read(support, {}) == [{"id": head}]
    assert await store.read("MATCH (p:Proposal {itemId:$id}) RETURN p.supportIds AS ids", {"id": head}) == [
        {"ids": [head]}]


async def test_entity_counts_distinct_messages_and_trims_incident_sources(store, config):
    memory = Memory(store, config=config.with_values({"agents.enabled": True}))
    await memory.setup()
    scope = Scope("user", "run", agent_id="a")
    await memory.remember(scope, [{"id": key, "role": "user", "content": key} for key in ("one", "two")])
    await store.write(
        "MATCH (m:Message {id:'one'}), (n:Message {id:'two'}) "
        "CREATE (e:Entity {key:'e',id:'e',identifier:'e',rev:'r',space:'org:'}), "
        "(e)-[:EXTRACTED_FROM]->(m), (m)-[:MENTIONS]->(e), "
        "(e)-[:EXTRACTED_FROM]->(n), (n)-[:MENTIONS]->(e), "
        "(:EntityContribution {id:'c',agentId:'a',source:'extract',runIds:['run'],rev:'r',updatedAt:$now})-[:CONTRIBUTES_TO]->(e), "
        "(d:Entity {key:'d',id:'d',identifier:'d',space:'org:'})-[:KNOWS {id:'k',sourceMessages:['one','two']}]->(e), "
        "(m)-[:MENTIONS]->(:Entity {key:'old',id:'old',identifier:'old',space:'org:',mergedInto:'live'}), "
        "(d)-[:KNOWS {id:'copy',sourceMessages:['one'],mergedMessages:['one']}]->(:Entity {key:'live',id:'live',identifier:'live',space:'org:'})",
        {"now": memory._now()})
    assert await memory.short_term.delete_message(scope, "one")
    assert await store.read(
        "MATCH ()-[r:KNOWS]->(e:Entity)<-[:CONTRIBUTES_TO]-(c:EntityContribution) "
        "RETURN r.sourceMessages AS messages, e.mentionCount AS n, c.runIds AS runs", {}
    ) == [{"messages": ["two"], "n": 1, "runs": ["run"]}]
    assert await store.read(
        "MATCH ()-[r:KNOWS {id:'copy'}]->() RETURN r.sourceMessages AS sources, r.mergedMessages AS copied", {}
    ) == [{"sources": [], "copied": []}]
