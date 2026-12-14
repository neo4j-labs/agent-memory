"""The test store fixtures select a backend and safely reuse a compatible Neo4j schema."""

import pytest

import conftest
from conftest import _neo4j_schema, open_neo4j, open_store
from neo4j_agent_memory import setup
from neo4j_agent_memory.schema.manager import _await_indexes


async def test_open_store_rejects_unknown_backend(tmp_path, monkeypatch):
    async def fail_if_opened(*args, **kwargs):
        pytest.fail("an unsupported backend must be rejected before opening a store")

    monkeypatch.setattr(conftest, "open_neo4j", fail_if_opened)
    monkeypatch.setattr(conftest.RelateStore, "open", fail_if_opened)
    with pytest.raises(ValueError, match="unsupported test backend: 'ne04j'"):
        async with open_store("ne04j", tmp_path):
            pytest.fail("an unsupported backend must not yield a store")


async def test_schema_reuse_clears_data_and_refuses_drift(neo4j_store, config):
    await setup(neo4j_store, config)
    expected = await _neo4j_schema(neo4j_store)
    assert all(expected)
    await neo4j_store.write("CREATE (:FixtureProbe {name: 'earlier case'})", {})

    next_case = await open_neo4j(reuse_schema=expected)
    try:
        assert await next_case.read("MATCH (n) RETURN count(n) AS count", {}) == [{"count": 0}]
        assert await _neo4j_schema(next_case) == expected
        # Drift with the same name and type must still disqualify this schema.
        await next_case.write("DROP INDEX idx_entity_fulltext", {})
        await next_case.write("CREATE FULLTEXT INDEX idx_entity_fulltext FOR (n:Entity) ON EACH [n.name]", {})
        await _await_indexes(next_case, 60)
        await next_case.write("CREATE (:FixtureProbe {name: 'later case'})", {})
    finally:
        await next_case.close()

    after_drift = await open_neo4j(reuse_schema=expected)
    try:
        assert await after_drift.read("MATCH (n) RETURN count(n) AS count", {}) == [{"count": 0}]
        assert await _neo4j_schema(after_drift) == ([], [])
        assert (await setup(after_drift, config)).action == "created"
        assert await _neo4j_schema(after_drift) == expected
    finally:
        await after_drift.close()
