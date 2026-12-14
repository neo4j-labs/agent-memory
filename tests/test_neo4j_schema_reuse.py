"""The opt-in fixture resets graph data and falls back to a full wipe after schema changes."""

from conftest import _neo4j_schema, open_neo4j
from neo4j_agent_memory import setup
from neo4j_agent_memory.schema.manager import _await_indexes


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
