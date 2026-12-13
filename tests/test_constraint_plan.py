"""What ADR 0125's planned constraints rest on, as each engine behaves (the review of 2026-11-28).

Nothing here is the library's statements: the test pins the engine behaviour that schema version 2's
keys (`schema/v2.py`) and the step from version 1 rest on, on a probe label of its own, as measured: a uniqueness constraint is refused while a range
index covers the same label and property; once the index is dropped the constraint is created and
holds; afterwards a range index statement with `IF NOT EXISTS` (the form NAMS's statements and
`schema/v1.py` use) is accepted and creates nothing, while one without it is refused.
"""

from __future__ import annotations

import pytest

INDEX = "CREATE INDEX probe_idx_id IF NOT EXISTS FOR (n:ConstraintProbe) ON (n.id)"
INDEX_STRICT = "CREATE INDEX probe_idx_id FOR (n:ConstraintProbe) ON (n.id)"
CONSTRAINT = "CREATE CONSTRAINT probe_id FOR (n:ConstraintProbe) REQUIRE n.id IS UNIQUE"


async def test_relationship_property_uniqueness_applies_across_different_endpoints(store):
    try:
        await store.write("CREATE CONSTRAINT probe_link_id FOR ()-[r:PROBE_LINK]-() REQUIRE r.id IS UNIQUE", {})
        await store.write("CREATE (:ConstraintProbe)-[:PROBE_LINK {id:'one'}]->(:ConstraintProbe)", {})
        with pytest.raises(Exception, match=r"(?i)probe_link_id|uniqueness|already exists"):
            await store.write("CREATE (:ConstraintProbe)-[:PROBE_LINK {id:'one'}]->(:ConstraintProbe)", {})
        assert await store.read("MATCH ()-[r:PROBE_LINK]->() RETURN r.id AS id", {}) == [{"id": "one"}]
    finally:
        await store.write("MATCH (n:ConstraintProbe) DETACH DELETE n", {})
        await store.write("DROP CONSTRAINT probe_link_id IF EXISTS", {})


async def test_a_uniqueness_constraint_needs_the_range_index_dropped_first(store):
    try:
        await store.write(INDEX, {})
        with pytest.raises(Exception, match=r"(?i)already exists an index"):
            await store.write(CONSTRAINT, {})
        await store.write("DROP INDEX probe_idx_id IF EXISTS", {})
        await store.write(CONSTRAINT, {})

        await store.write(INDEX, {})  # NAMS's form: accepted, and a no-op
        with pytest.raises(Exception):
            await store.write(INDEX_STRICT, {})

        await store.write("CREATE (:ConstraintProbe {id: 'a'})", {})
        with pytest.raises(Exception, match=r"(?i)probe_id|uniqueness|already exists"):
            await store.write("CREATE (:ConstraintProbe {id: 'a'})", {})
        rows = await store.read("MATCH (n:ConstraintProbe) RETURN count(n) AS n", {})
        assert rows[0]["n"] == 1
    finally:
        await store.write("MATCH (n:ConstraintProbe) DELETE n", {})
        await store.write("DROP CONSTRAINT probe_id IF EXISTS", {})
        await store.write("DROP INDEX probe_idx_id IF EXISTS", {})


async def test_after_the_constraint_the_if_not_exists_index_creates_nothing_on_neo4j(neo4j_store):
    try:
        await neo4j_store.write(CONSTRAINT, {})
        await neo4j_store.write(INDEX, {})
        rows = await neo4j_store.read(
            "SHOW INDEXES YIELD name, owningConstraint WHERE name STARTS WITH 'probe' RETURN name, owningConstraint", {})
        assert rows == [{"name": "probe_id", "owningConstraint": "probe_id"}], rows
    finally:
        await neo4j_store.write("DROP CONSTRAINT probe_id IF EXISTS", {})
        await neo4j_store.write("DROP INDEX probe_idx_id IF EXISTS", {})
