"""A public identity lasts across edits. Only content writes advance its revision."""

from datetime import datetime, timedelta, timezone
from uuid import UUID

import pytest

from neo4j_agent_memory import Memory, Scope, keys
from neo4j_agent_memory import queries as Q


T = datetime(2026, 12, 11, tzinfo=timezone.utc)
USER = Scope("u", conversation_id="c")


async def props(store, label, node_id):
    (row,) = await store.read(f"MATCH (n:{label} {{id: $id}}) RETURN properties(n) AS data", {"id": node_id})
    return row["data"]


def first_revision(row, when):
    assert str(UUID(row["identifier"])) == row["identifier"]
    assert UUID(row["identifier"]).version == 4
    assert UUID(row["rev"]).version == 4
    assert UUID(row["rev"]).hex == row["rev"]
    assert not row.get("parentRevs")
    assert row["revAt"] == when


def replaces(row, previous, when):
    assert row["identifier"] == previous["identifier"]
    assert row["rev"] != previous["rev"]
    assert row["parentRevs"] == [previous["rev"]]
    assert row["revAt"] == when


async def test_the_origin_survives_setup_and_forget(store, config):
    memory = Memory(store, config=config)
    assert memory.origin is None
    await memory.setup()
    origin = memory.origin
    assert origin.startswith("store:") and UUID(origin[6:]).version == 4
    await memory.long_term.add_fact(USER, "A", "likes", "B")
    await memory.forget(Scope("u"))
    await memory.setup()
    second = Memory(store, config=config, read_only=True)
    await second.setup()
    assert second.origin == memory.origin == origin
    assert await store.read("MATCH (n:PipelineMeta {id:'store'}) RETURN n.origin AS origin", {}) == [{"origin": origin}]


async def test_reserved_caller_ids_and_evidence_keep_their_meanings(store, config):
    memory = Memory(store, config=config, clock=lambda: T)
    await memory.setup()
    await memory.remember(USER, [{"role": "user", "content": "Book a train"}])
    trace = await memory.reasoning.start_trace(USER, "book a train")
    step = await memory.reasoning.add_step(USER, trace.id, thought="find trains")
    await memory.reasoning.record_tool_call(USER, step.id, "find", {})
    fact = await memory.long_term.add_fact(USER, "A", "likes", "trains", statement_id="f")
    preference = await memory.long_term.add_preference(USER, "travel", "trains", statement_id="p")
    for item, caller_id in ((fact, "f"), (preference, "p")):
        row = await props(store, "Statement", caller_id)
        first_revision(row, T)
        assert item.id == caller_id and item.identifier == row["identifier"] and item.rev == row["rev"]
    assert fact == await memory.long_term.add_fact(USER, "A", "likes", "trains", statement_id="f")
    assert preference == await memory.long_term.add_preference(USER, "travel", "trains", statement_id="p")
    found = await memory.search("trains", USER, kinds=["preference", "fact"])
    assert {hit.item.identifier for hit in found.hits} == {fact.identifier, preference.identifier}
    assert not await store.read(
        "MATCH (n) WHERE NOT n:Statement AND (n.identifier IS NOT NULL OR n.rev IS NOT NULL) RETURN labels(n)", {}
    )


async def test_entity_edits_merge_and_replay(store, config):
    now = T
    memory = Memory(store, config=config, clock=lambda: now)
    await memory.setup()
    entity = await memory.long_term.add_entity(USER, "Ada", "Person", description="writer")
    first = await props(store, "Entity", entity.id)
    first_revision(first, T)
    now += timedelta(seconds=3)
    for description in (None, "writer"):
        replay = await memory.long_term.add_entity(USER, "Ada", "Person", description=description)
        assert replay.identifier == entity.identifier and replay.rev == entity.rev
        assert (await props(store, "Entity", entity.id))["revAt"] == T
    edit = await memory.long_term.add_entity(USER, "Ada", "Person", description="engineer")
    assert edit.id == entity.id and edit.identifier == entity.identifier
    second = await props(store, "Entity", entity.id)
    replaces(second, first, now)
    alias = await memory.long_term.add_entity(USER, "Ada Lovelace", "Person")
    await memory.long_term.merge_duplicate_entities(USER, alias.id, entity.id, canonical_name="Ada Lovelace")
    third = await props(store, "Entity", entity.id)
    replaces(third, second, now)
    assert (await props(store, "Entity", alias.id))["rev"] == alias.rev


async def test_decision_changes_and_explicit_null(store, config):
    now = T
    memory = Memory(store, config=config, clock=lambda: now)
    await memory.setup()
    decision = await memory.reasoning.record_decision(USER, chosen="go", decision_id="d")
    first = await props(store, "Statement", "d")
    first_revision(first, T)
    now += timedelta(days=1)
    assert decision == await memory.reasoning.record_decision(USER, chosen="go", decision_id="d")
    previous = first
    for outcome in ("on time", None):
        changed = await memory.reasoning.set_decision_outcome(USER, "d", outcome)
        assert changed.identifier == decision.identifier and changed.rev != previous["rev"]
        current = await props(store, "Statement", "d")
        replaces(current, previous, now)
        assert changed == await memory.reasoning.set_decision_outcome(USER, "d", outcome)
        previous = current
    await memory.reasoning.record_decision(USER, chosen="stay", decision_id="d")
    replaces(await props(store, "Statement", "d"), previous, now)


@pytest.mark.parametrize("kind", ["Observation", "Reflection", "Community"])
async def test_derived_content_and_bookkeeping(store, config, kind):
    memory = Memory(store, config=config)
    await memory.setup()
    await memory.remember(USER, [{"role": "user", "content": "Book a train"}])
    if kind == "Community":
        await store.write(Q.COMMUNITIES_WRITE, {
            "userId": "u", "communities": [{**keys.mint(), "id": "x", "size": 0, "members": []}],
            "now": T, "algorithm": "test", "runSize": 0, "runConfig": "test", "runHash": "hash",
        })
        first_revision(await props(store, kind, "x"), T)

    async def write(content, when):
        if kind == "Observation":
            rows = [{**keys.mint(), "id": "x", "props": {"content": content, "updatedAt": when}}]
            await store.write(Q.OBSERVATION_WRITE, {"conversationId": "c", "observations": rows, "now": when})
        elif kind == "Reflection":
            await store.write(Q.USER_REFLECTION_WRITE, {
                **keys.mint(), "reflectionId": "x", "props": {"content": content, "updatedAt": when}, "now": when,
            })
        else:
            await store.write(Q.COMMUNITY_SUMMARY_WRITE, {
                **keys.mint(), "communityId": "x", "userId": "u", "title": "title", "summary": content,
                "inputHash": "hash", "prompt": "p", "model": "stub", "now": when,
            })
        return await props(store, kind, "x")

    first = await write("Budget", T)
    if kind != "Community":
        first_revision(first, T)
    later = T + timedelta(hours=2)
    unchanged = await write("Budget", later)
    assert unchanged["rev"] == first["rev"] and unchanged["revAt"] == T
    replaces(await write("Travel", later), first, later)


async def test_learned_rules_and_skills_keep_their_revision_on_replay(store, config):
    await Memory(store, config=config).setup()
    params = {**USER.params(), "now": T}
    await store.write(Q.RULES_WRITE, {**params, "rules": [
        {**keys.mint(), "id": "policy", "text": "Be brief", "category": "style", "saidAt": T, "embedding": None}
    ]})
    first_revision(await props(store, "Statement", "policy"), T)
    first = None
    for vid in ("v1", "v1", "v2"):
        await store.write(Q.SKILL_WRITE, {**params, "skills": [
            {**keys.mint(), "id": "s", "leaderTraceId": "trace", "props": {"latestVersionId": vid}}
        ]})
        await store.write(Q.SKILL_VERSION_WRITE, {**params, "skillId": "s", "versionId": vid, "version": {}})
        version = await props(store, "SkillVersion", vid)
        skill = await props(store, "Skill", "s")
        assert version["rev"] == skill["rev"]
        if vid == "v1":
            first_revision(skill, T)
            if first is not None:
                assert skill == first
            first = skill
        else:
            replaces(skill, first, T)
            assert version["parentRevs"] == [first["rev"]]


async def test_conversation_reflections_have_independent_first_revisions(store, config):
    memory = Memory(store, config=config)
    await memory.setup()
    await memory.remember(USER, [{"role": "user", "content": "Book a train"}])
    for i in (1, 2):
        params = {
            **keys.mint(), "conversationId": "c", "reflectionId": str(i),
            "props": {"content": f"Reflection {i}"}, "now": T,
        }
        await store.write(Q.REFLECTION_WRITE, params)
        await store.write(Q.REFLECTIONS_SUPERSEDE, params)
        current = await props(store, "Reflection", str(i))
        first_revision(current, T)
        if i == 1:
            first = current
    assert (await props(store, "Reflection", "1")) == {**first, "supersededById": "2"}
    assert current["identifier"] != first["identifier"] and current["rev"] != first["rev"]


async def test_a_hosted_entity_without_identity_gets_one_on_write(store, config):
    memory = Memory(store, config=config, clock=lambda: T)
    await memory.setup()
    entity = await memory.long_term.add_entity(USER, "Ada", "Person")
    await store.write(
        "MATCH (e:Entity {id: $id}) REMOVE e.identifier, e.rev, e.revAt", {"id": entity.id}
    )
    restored = await memory.long_term.add_entity(USER, "Ada", "Person")
    assert restored.id == entity.id
    first_revision(await props(store, "Entity", entity.id), T)
    assert restored.identifier and restored.rev
