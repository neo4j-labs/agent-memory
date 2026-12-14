"""Only current stores exchange slices. Migration preserves the identities they carry."""

import pytest

from neo4j_agent_memory import LocalStoreError, Memory, UpgradeRequiredError, migrate
from neo4j_agent_memory._slice_format import read, write
from neo4j_agent_memory.schema import v2
from neo4j_agent_memory.stores.relate_store import RelateStore
from support.recording import dump
from support.schema_stores import make_version_1_store, provision_like_nams, record, write_record
from support.sync_cases import cache
from support.sync_cases import A, NOW, server, session


@pytest.mark.parametrize("draft", [None, 1, 18], ids=["version-1", "obsolete-draft", "journal-draft"])
async def test_matching_slice_header_cannot_bypass_target_schema_check(store, config, tmp_path, draft):
    source = await server(store, config)
    await source.short_term.add_message(A, "user", "From the server")
    path = tmp_path / "slice"
    await session(source).slices.export(users=["sam"], path=path)
    local = await RelateStore.open(tmp_path / "local.rl")
    cache = Memory(local, config=config.with_values({"agents.enabled": True, "local.enabled": True}), clock=lambda: NOW)
    try:
        await make_version_1_store(local)
        if draft is not None:
            await write_record(local, schemaVersion=2, schemaDraft=draft)
        # Simulate reopening without setup(). Even a file that agrees with
        # this store's metadata must not make the old store writable.
        header, rows = read(path)
        target = await record(local)
        header["meta"] = {k: target[k] for k in v2.META_PROPERTIES}
        write(path, header, rows)
        original = path.read_bytes()
        before = await dump(local)
        with pytest.raises(UpgradeRequiredError):
            await cache.slices.apply(path)
        assert await dump(local) == before
        assert path.read_bytes() == original
    finally:
        await cache.close()


async def test_draft_slice_cannot_populate_a_current_cache(store, config, tmp_path, cache):
    source = await server(store, config)
    await source.short_term.add_message(A, "user", "From the server")
    path = tmp_path / "slice"
    await session(source).slices.export(users=["sam"], path=path)
    header, rows = read(path)
    assert "schemaDraft" not in header["meta"]
    header["meta"]["schemaDraft"] = 18
    write(path, header, rows)
    original = path.read_bytes()
    before = await dump(cache.store)
    with pytest.raises(LocalStoreError, match="schema record mismatch"):
        await cache.slices.apply(path)
    assert await dump(cache.store) == before
    assert path.read_bytes() == original


@pytest.mark.parametrize("seed, legacy_id", [(make_version_1_store, "e2"), (provision_like_nams, "e-shared")])
async def test_upgraded_workspace_entity_survives_slice_transfer(store, config, tmp_path, cache, seed, legacy_id):
    await seed(store)
    await migrate(store, config)
    source = await server(store, config)
    [row] = await store.read(
        "MATCH (e:Entity {id: $id}) RETURN e.identifier AS identifier, e.key AS key", {"id": legacy_id}
    )
    assert row["key"] == "w:|organization|acme"
    entity = await source.long_term.add_entity(A, "Acme", "organization")
    assert (entity.id, entity.identifier) == (legacy_id, row["identifier"])
    path = tmp_path / "slice"
    await session(source).slices.export(users=["sam"], path=path)
    await cache.slices.apply(path)
    [found] = await cache.lookup(A, entity.identifier, origin=source.origin, rev=entity.rev)
    assert (found.origin, found.item.id) == (source.origin, legacy_id)
    assert await cache.store.read("MATCH (e:Entity) RETURN e.id AS id, e.key AS key", {}) == [
        {"id": legacy_id, "key": row["key"]}
    ]
