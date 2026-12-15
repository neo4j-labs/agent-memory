"""An operator can clear a single database for a new embedding model."""

import pytest

from neo4j_agent_memory import (
    EmbeddingMismatchError, LocalStoreError, Memory, Principal, ReadOnlyError, SchemaError, Scope, SessionContext,
    forgetting, queries as Q,
)
from neo4j_agent_memory.schema import v2
from neo4j_agent_memory.spaces import grants_workspace_admin
from support.recording import dump
from test_workspace import shared_database


@pytest.mark.parametrize("agents", [False, True])
async def test_reset_preserves_foreign_graph_and_erasure_evidence(store, config, agents):
    original = await shared_database(store, config)
    config = config.with_values({"agents.enabled": agents})
    memory = Memory(store, config=config)
    await memory.short_term.add_message(Scope("u", "chat"), "user", "private")
    await store.write(
        "CREATE (:Tombstone {id:'t', identifier:'gone'}), (:Withdrawal {id:'w', identifier:'removed'}), "
        "(:Agent {id:'retired'}), (:PipelineMeta {id:'evidence:resolve', workspaceId:''})", {})
    await store.write(Q.FORGET_JOB_START, {"jobId": "forget:u"})
    replacement = Memory(store, config=config.with_values({"embedding.dimensions": 16, "embedding.model": "other"}))
    with pytest.raises(EmbeddingMismatchError):
        await replacement.setup()

    await memory.reset()
    assert {r["name"] for r in await store.read(Q.SHOW_CONSTRAINTS, {})} == {"placed_key"}
    assert {r["name"] for r in await store.read(Q.SHOW_INDEXES, {}) if r["type"] != "LOOKUP"} == {
        "placed_key", "customer_code",
    }
    with pytest.raises(SchemaError, match="setup"):
        await memory.short_term.add_message(Scope("v", "run"), "user", "too early")
    status = await replacement.setup()
    assert (status.action, status.embedding_dimensions, status.embedding_model) == ("created", 16, "other")
    assert replacement.origin == original.origin
    assert (await replacement.setup()).action == "verified"
    assert "u" in await forgetting.erasures(replacement, ["u"])
    graph = await dump(store)
    nodes = {row["props"]["id"]: row["props"] for row in graph["nodes"]}
    assert set(nodes) == {"schema", "store", "evidence:resolve", "forget:u", "w", "t", "customer", "order", "outside"}
    assert nodes["w"]["identifier"] == "removed" and nodes["t"]["identifier"] == "gone"
    assert graph["relationships"] == [{
        "a": ["Customer"], "aid": "customer", "type": "PLACED", "props": {"quantity": 2},
        "b": ["Order"], "bid": "order",
    }]
    indexes = {r["name"] for r in await store.read(Q.SHOW_INDEXES, {})}
    assert v2.DECLARED_INDEXES | {"customer_code", "placed_key"} <= indexes
    assert "rel_visited_id" not in indexes
    await replacement.short_term.add_message(Scope("u", "chat"), "user", "new")


async def test_reset_requires_a_writable_application_memory(store, config):
    memory = Memory(store, config=config.with_values({"agents.enabled": True}))
    with pytest.raises(SchemaError, match="setup"):
        await memory.reset()
    await memory.setup()
    await memory.long_term.add_fact(Scope("u"), "City", "in", "Country")
    before = await dump(store)
    admin = memory.session(SessionContext("s", "", "", memory.origin, Principal("admin", "human"),
                                          grants_workspace_admin()))
    assert not hasattr(admin, "reset")
    with pytest.raises(ReadOnlyError):
        await Memory(store, config=memory.config, read_only=True).reset()
    assert await dump(store) == before
    assert (await memory.setup()).action == "verified"


async def test_resume_schema_reset_preserves_unrelated_index_with_a_library_name(store, config, monkeypatch):
    memory = Memory(store, config=config)
    await memory.setup()
    await store.write("DROP INDEX idx_entity_norm_name", {})
    await store.write("CREATE INDEX idx_entity_norm_name FOR (n:Customer) ON (n.name)", {})
    write = store.write

    async def interrupt(query, params):
        if query.startswith("DROP "):
            raise RuntimeError("interrupted after deletion")
        await write(query, params)

    with monkeypatch.context() as patch:
        patch.setattr(store, "write", interrupt)
        with pytest.raises(RuntimeError, match="interrupted"):
            await memory.reset()
    await Memory(store, config=config).reset()
    rows = await store.read("SHOW INDEXES YIELD name, labelsOrTypes, type WHERE type <> 'LOOKUP' "
                            "RETURN name, labelsOrTypes", {})
    assert rows == [{"name": "idx_entity_norm_name", "labelsOrTypes": ["Customer"]}]


async def test_local_cache_cannot_reset(tmp_path, config):
    from neo4j_agent_memory.stores import RelateStore

    config = config.with_values({"agents.enabled": True, "local.enabled": True})
    async with Memory(await RelateStore.open(tmp_path / "cache.rl"), config=config) as memory:
        await memory.setup()
        with pytest.raises(LocalStoreError):
            await memory.reset()
