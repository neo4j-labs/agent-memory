"""Inventory, interruption and workspace retention with bounded deletion."""

import pytest

from neo4j_agent_memory import ConfigError, IdConflictError, Memory, ReadOnlyError, Scope, VisibilityError
from neo4j_agent_memory import forgetting, queries as Q
from neo4j_agent_memory.write.graphrag_extract import schema_text
from support.recording import dump

W = Scope.workspace()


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
