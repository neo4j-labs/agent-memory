"""Inventory, interruption and workspace retention with bounded deletion."""

import pytest

from neo4j_agent_memory import (
    ConfigError, Grant, IdConflictError, Memory, Principal, ReadOnlyError, Scope, SessionContext,
    VisibilityError, forgetting, queries as Q,
)
from neo4j_agent_memory.schema import slices, v1, v2
from neo4j_agent_memory.spaces import grants_workspace, grants_workspace_admin
from neo4j_agent_memory.write.graphrag_extract import schema_text
from support.curation_scenarios import evidence, reviewer, scripted
from support.recording import RecordingStore, dump
from support.sync_cases import RUN, pair
from test_forget_complete import fill
from test_write_read_integration import labels_left

W = Scope.workspace()


def test_library_labels_cover_the_schema():
    declared = {
        *v1.NAMS_LABELS, *v1.CORE_LABELS, v1.RULE_LABEL, v1.COMMUNITY_LABEL, v1.ENTITY_PATH_LABEL,
        *v2.MEMORY_LABELS, v2.MEMORY_REVISION_LABEL, *v2.SPACE_LABELS, *v2.WORKBENCH_LABELS,
        *v2.LOCAL_PROPERTIES, *slices.LABELS,
    }
    declared.update(obj.label for obj in v2.SCHEMA_OBJECTS if not obj.relationship)
    assert set(v2.LIBRARY_LABELS) == declared
    assert len(v2.LIBRARY_LABELS) == len(declared)
    assert set(Q.SNAPSHOT_LABELS) == declared - {v1.META_LABEL, v2.GUARD_ABORT_LABEL}
    assert Q.primary_label(["Rule", "Statement"]) == "Statement"


async def test_library_labels_cover_stages_workbench_curation_and_sync(pair):
    cache, source, peer = pair
    memory = await scripted(source.store, source.config, extra={"curation.promote_at": 0.6})
    await memory.agents.create(W, "desk", name="Desk", criteria=["Accurate"])
    await memory.ontologies.create(W, "cities", name="Cities", schema=schema_text("general"), source="template")
    await evidence(memory, "sam", "desk", verdict="success")
    await evidence(memory, "lee", "other", verdict="success")
    await memory.run_sets.create(W, name="visit", agent_id="desk", conversation_ids=["run-desk"])
    assert (await memory.flush()).complete
    await memory.skills.distill(Scope.agent("desk"))
    await cache.slices.pull(peer, users=["sam"])
    await cache.short_term.add_message(RUN, "user", "visit Porto")
    assert (await cache.outbox.push(peer)).applied == 1
    local = set(await labels_left(cache.store))
    assert {"JournalEntry", "PipelineMeta", "Message"} <= local
    await fill(source.store, "u1", "c")
    written = set(await labels_left(source.store))
    assert {"Agent", "CriteriaRevision", "RunSet", "Verdict", "Proposal", "DistillationRun",
            "Skill", "Rule", "Community", "Observation", "Reflection"} <= written
    assert written | local <= set(v2.LIBRARY_LABELS)


async def shared_database(store, config):
    memory = Memory(store, config=config.with_values({
        "agents.enabled": True, "forget.batch_nodes": 1, "long_term.allowed_relations": ("VISITED",),
    }))
    await memory.setup()
    await store.write("CREATE INDEX customer_code FOR (n:Customer) ON (n.code)", {})
    await store.write("CREATE CONSTRAINT placed_key FOR ()-[r:PLACED]-() REQUIRE r.id IS UNIQUE", {})
    await store.write(
        "CREATE (:Customer {id:'customer', code:1})-[:PLACED {quantity:2}]->(:Order {id:'order'}), "
        "(f:Foreign {id:'outside'})-[:LINK]->(e:Entity {id:'entity'}), "
        "(s:Statement:Fact {id:'fact'})-[:ABOUT]->(e), "
        "(e)-[:VISITED]->(m:Entity:Customer {id:'mixed'})-[:LINK]->(f)", {})
    return memory


async def test_counts_only_library_data_in_a_shared_database(store, config):
    memory = await shared_database(store, config)
    before = await memory.counts(W)
    assert before == await reviewer(memory).counts()
    with pytest.raises(VisibilityError, match="share permission"):
        await reviewer(memory, [Grant("org:", "read")]).counts()
    assert before.nodes == 3
    assert before.by_label == {"Statement": 1, "Fact": 1, "Entity": 2}
    assert before.relationships == 2
    assert before.indexes == len(v2.SCHEMA_OBJECTS) + 1  # VISITED key, no lookup or foreign indexes


@pytest.mark.parametrize("keep_workbench", [True, False])
@pytest.mark.parametrize("session", [False, True])
async def test_wipe_in_a_shared_database(store, config, keep_workbench, session):
    memory = await shared_database(store, config)
    await store.write(
        "CREATE (:Agent {id:'a'}), (:CriteriaRevision {id:'c'}), (:Ontology {id:'o'}), "
        "(:OntologyRevision {id:'r'}), (:Tombstone {id:'t'}), (:Withdrawal {id:'w'}), "
        "(:PipelineMeta {id:'evidence:extract', workspaceId:''}), "
        "(:PipelineMeta {id:'forget:u', workspaceId:''}), "
        "(:PipelineMeta {id:'stage:extract:chat', workspaceId:''})", {})
    if session:
        removed = await reviewer(memory, grants_workspace_admin()).wipe(keep_workbench=keep_workbench)
    else:
        removed = await memory.wipe(W, keep_workbench=keep_workbench)
    graph = await dump(store)
    expected = {"schema", "store", "forget:u", "evidence:extract", "t", "w", "outside", "order", "customer"}
    if keep_workbench:
        expected.update(("a", "c", "o", "r"))
    assert {node["props"].get("id") for node in graph["nodes"]} == expected
    assert graph["relationships"] == [{
        "a": ["Customer"], "aid": "customer", "type": "PLACED", "props": {"quantity": 2},
        "b": ["Order"], "bid": "order",
    }]
    assert removed == (4 if keep_workbench else 8)  # three memory nodes and the stage cursor
    assert await memory.wipe(W, keep_workbench=keep_workbench) == 0


async def test_inventory_and_bounded_wipe(store, config, monkeypatch):
    disabled = Memory(store, config=config)
    for call in (disabled.counts(W), disabled.wipe(W)):
        with pytest.raises(ConfigError):
            await call
    cfg = config.with_values({"agents.enabled": True, "forget.batch_nodes": 2})
    m = Memory(store, config=cfg)
    await m.setup()
    await m.agents.create(W, "a", name="Travel", criteria=["Accurate"])
    await m.agents.create(W, "b", name="Retired")
    await m.agents.delete(W, "b")
    ontology = await m.ontologies.create(W, "cities", name="Cities", schema=schema_text("general"), source="template")
    await m.ontologies.assign(W, "a", ontology.latest_revision.id)
    user = Scope("u", "chat", agent_id="a")
    await m.runs.start(user, task="plan")
    await m.short_term.add_message(user, "user", "visit Porto")
    await m.long_term.add_fact(user, "Porto", "in", "Portugal")
    await m.run_sets.create(W, name="visit", agent_id="a", conversation_ids=["chat"])
    await m.verdicts.record(W, conversation_id="chat", value="partial")
    before = await m.counts(W)
    assert before.by_label["Statement"] == before.by_label["Fact"] == 1
    assert before.nodes == sum(before.by_label.values()) - 1
    assert before.relationships > 3 and before.indexes > 0
    graph = await dump(store)
    for call in (m.wipe(Scope.agent("a")), m.counts(Scope.agent("a"))):
        with pytest.raises(VisibilityError):
            await call
    with pytest.raises(ReadOnlyError):
        await Memory(store, config=cfg, read_only=True).wipe(W)
    assert await dump(store) == graph
    write = m._write_metadata
    calls = 0

    async def interrupt(ops):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated interruption")
        await write(ops)

    with monkeypatch.context() as patch:
        patch.setattr(m, "_write_metadata", interrupt)
        with pytest.raises(RuntimeError, match="simulated interruption"):
            await m.wipe(W)
    assert (await m.counts(W)).nodes == before.nodes - 2
    # An interrupted whole-user forget must end with a durable erasure
    # record, even when the last batch is cleared by a workspace wipe.
    await store.write(Q.FORGET_JOB_START, {"jobId": "forget:u"})
    deleted = await m.wipe(W)
    assert "u" in await forgetting.erasures(m, ["u"])
    assert not await m._forget.excluded_users()
    after = await m.counts(W)
    assert deleted == before.nodes - 2 - after.nodes
    assert set(after.by_label) == {"Agent", "CriteriaRevision", "Ontology", "OntologyRevision"}
    assert after.relationships == 3
    assert (await m.agents.criteria(W, "a")).criteria == ("Accurate",)
    assert (await m.ontologies.get(Scope.agent("a"), "cities")).latest_revision == ontology.latest_revision
    with pytest.raises(IdConflictError):
        await m.agents.create(W, "b", name="Reused")
    await m.setup()
    await m.short_term.add_message(user, "user", "new")
    assert (await m.short_term.get_conversation(user)).id == "chat"
    await m.wipe(W, keep_workbench=False)
    assert (await m.counts(W)).nodes == 0
    await m.setup()
    await m.agents.create(W, "b", name="Reused")


@pytest.mark.parametrize("keep_workbench", [True, False])
async def test_wipe_requires_both_workspace_read_and_forget(store, config, keep_workbench):
    recorded = RecordingStore(store)
    memory = Memory(recorded, config=config.with_values({"agents.enabled": True}))
    await memory.setup()
    await memory.agents.create(W, "a", name="Travel")
    await memory.long_term.add_fact(Scope("alice"), "Lisbon", "in", "Portugal")

    def session(*grants):
        return memory.session(SessionContext("review", "", "", memory.origin, Principal("op", "human"), grants))

    read = Grant("org:", "read")
    forget = Grant("org:", "forget")
    write = Grant("org:", "write")
    share = Grant("org:", "share")
    before = await dump(store)
    for grants, missing in [
        ((forget,), "read"),
        ((forget, share, Grant("agent:*", "read")), "read"),
        ((read,), "forget"),
        ((write, share), "forget"),
        (grants_workspace(), "forget"),
    ]:
        recorded.calls.clear()
        with pytest.raises(VisibilityError, match=f"{missing} permission required on org space"):
            await session(*grants).wipe(keep_workbench=keep_workbench)
        assert recorded.calls == []
        assert await dump(store) == before

    # Counts needs only share. A write includes read but never implies forget.
    assert (await session(share).counts()).by_label["Fact"] == 1
    for access in (read, write):
        await session(access, forget).wipe(keep_workbench=keep_workbench)
        counts = await memory.counts(W)
        assert "Fact" not in counts.by_label
        assert ("Agent" in counts.by_label) == keep_workbench
        if access == read:
            await memory.long_term.add_fact(Scope("bob"), "Porto", "in", "Portugal")
