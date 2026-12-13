"""A slice cannot authorize writes to a store whose migration has not finished."""

import pytest

from neo4j_agent_memory import Memory, UpgradeRequiredError
from neo4j_agent_memory._slice_format import read, write
from neo4j_agent_memory.schema import v2
from neo4j_agent_memory.stores.relate_store import RelateStore
from support.recording import dump
from support.schema_stores import make_version_1_store, record, write_record
from test_slices_export import A, NOW, server, session


@pytest.mark.parametrize("draft", [None, 1], ids=["version-1", "obsolete-draft"])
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
