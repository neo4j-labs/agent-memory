"""The GraphStore contract, on both backends."""

from __future__ import annotations

import asyncio
from datetime import date, datetime, timedelta, timezone
from unittest.mock import AsyncMock

import pytest

from conftest import DIM, axis
from neo4j_agent_memory import Memory, StoreError, setup
from neo4j_agent_memory.stores import GraphStore, Neo4jStore, to_native

WHEN = datetime(2026, 11, 24, 12, 30, 15, 250000, tzinfo=timezone.utc)


async def test_store_satisfies_the_protocol(store):
    assert isinstance(store, GraphStore)


async def test_write_then_read_round_trips_values_as_plain_python(store):
    await store.write(
        "UNWIND $rows AS row MERGE (n:Probe {id: row.id}) SET n += row.props",
        {"rows": [{"id": "p1", "props": {"at": WHEN, "day": date(2026, 1, 2), "tags": ["a", "b"], "embedding": axis(0), "n": 3}}]},
    )
    (row,) = await store.read("MATCH (n:Probe {id: $id}) RETURN n.at AS at, n.day AS day, n AS node", {"id": "p1"})
    assert type(row["at"]) is datetime and row["at"] == WHEN
    assert type(row["day"]) is date and row["day"] == date(2026, 1, 2)
    node = row["node"]
    assert isinstance(node, dict) and type(node["at"]) is datetime
    assert node["tags"] == ["a", "b"] and node["n"] == 3
    assert node["embedding"] == axis(0) and len(node["embedding"]) == DIM


async def test_datetimes_compare_and_order_in_queries(store):
    rows = [{"id": f"p{i}", "props": {"at": WHEN - timedelta(days=i)}} for i in range(4)]
    await store.write("UNWIND $rows AS row MERGE (n:Probe {id: row.id}) SET n += row.props", {"rows": rows})
    found = await store.read(
        "MATCH (n:Probe) WHERE n.at >= $since RETURN n.id AS id ORDER BY n.at DESC", {"since": WHEN - timedelta(days=1)}
    )
    assert [r["id"] for r in found] == ["p0", "p1"]


async def test_property_projection_preserves_nested_values(store):
    from neo4j_agent_memory.stores.base import PropertyProjection

    await store.write("CREATE (:Probe {at:$at, embedding:$vector})", {"at": WHEN, "vector": axis(2)})
    query = "MATCH (n:Probe) RETURN properties(n) AS props, labels(n) AS labels, n.at AS stamp"
    projected = await store.read(PropertyProjection(query), {})
    assert projected == await store.read(query, {})
    assert type(projected[0]["props"]["at"]) is type(projected[0]["stamp"]) is datetime


async def test_writes_are_idempotent(store):
    query = "UNWIND $rows AS row MERGE (n:Probe {id: row.id}) SET n += row.props"
    params = {"rows": [{"id": "p1", "props": {"v": 1}}, {"id": "p2", "props": {"v": 2}}]}
    await store.write(query, params)
    await store.write(query, params)
    assert (await store.read("MATCH (n:Probe) RETURN count(n) AS n", {}))[0]["n"] == 2


async def test_write_batch_commits_together(store):
    await store.write_batch(
        [
            ("MERGE (n:Probe {id: 'a'})", {}),
            ("MERGE (n:Probe {id: 'b'}) SET n.v = $v", {"v": 7}),
        ]
    )
    rows = await store.read("MATCH (n:Probe) RETURN n.id AS id, n.v AS v ORDER BY id", {})
    assert rows == [{"id": "a", "v": None}, {"id": "b", "v": 7}]


async def test_write_batch_rolls_back_together(store, config):
    await setup(store, config)  # creates the Entity.key uniqueness constraint
    with pytest.raises(Exception) as raised:
        await store.write_batch(
            [
                ("CREATE (:Entity {id: 'e1', key: 'k'})", {}),
                ("CREATE (:Entity {id: 'e2', key: 'k'})", {}),
            ]
        )
    assert not isinstance(raised.value, StoreError)
    assert (await store.read("MATCH (e:Entity) RETURN count(e) AS n", {}))[0]["n"] == 0
    # The store is still usable afterwards.
    await store.write("CREATE (:Entity {id: 'e3', key: 'k3'})", {})
    assert (await store.read("MATCH (e:Entity) RETURN count(e) AS n", {}))[0]["n"] == 1


async def test_engine_errors_reach_the_caller(store):
    with pytest.raises(Exception, match="(?i)syntax|invalid|mismatched|expected"):
        await store.read("MATCH (n RETURN n", {})


async def test_concurrent_tasks_share_one_store(store):
    await asyncio.gather(*(store.write("MERGE (n:Probe {id: $id})", {"id": f"p{i}"}) for i in range(25)))
    assert (await store.read("MATCH (n:Probe) RETURN count(n) AS n", {}))[0]["n"] == 25


async def test_a_closed_store_refuses_calls(store):
    await store.close()
    with pytest.raises(StoreError):
        await store.read("RETURN 1 AS x", {})
    await store.close()  # closing twice is harmless


async def test_memory_context_closes_the_store(store):
    memory = Memory(store)
    async with memory as opened:
        assert opened is memory
        assert await store.read("RETURN 1 AS x", {}) == [{"x": 1}]
    with pytest.raises(StoreError, match="closed"):
        await store.read("RETURN 1 AS x", {})
    await memory.close()


async def test_memory_context_closes_the_store_on_error(store):
    with pytest.raises(RuntimeError, match="script failed"):
        async with Memory(store):
            raise RuntimeError("script failed")
    with pytest.raises(StoreError, match="closed"):
        await store.read("RETURN 1 AS x", {})


# --- Neo4jStore specifics ----------------------------------------------------------


@pytest.mark.parametrize("owns_driver", [True, False])
async def test_memory_context_respects_driver_ownership(owns_driver):
    driver = AsyncMock()
    async with Memory(Neo4jStore(driver, owns_driver=owns_driver)) as memory:
        pass
    await memory.close()
    assert driver.close.await_count == int(owns_driver)


async def test_neo4j_reads_run_in_read_only_transactions(neo4j_store):
    # A regression to execute_write for reads would accept this write.
    with pytest.raises(Exception, match="(?i)read access mode|read only|read-only") as raised:
        await neo4j_store.read("CREATE (n:Probe {id: 'x'}) RETURN n.id AS id", {})
    assert not isinstance(raised.value, StoreError)
    assert (await neo4j_store.read("MATCH (n:Probe) RETURN count(n) AS n", {}))[0]["n"] == 0


async def test_neo4j_every_session_shares_one_bookmark_manager(neo4j_store):
    # On a cluster a read routed to a follower sees an earlier write only when
    # its session carries that write's bookmark.
    seen: list[dict] = []
    open_session = neo4j_store._driver.session

    def recording(**kwargs):
        seen.append(kwargs)
        return open_session(**kwargs)

    neo4j_store._driver.session = recording
    try:
        await neo4j_store.write("MERGE (n:Probe {id: 'b1'})", {})
        await neo4j_store.write_batch([("MERGE (n:Probe {id: 'b2'})", {})])
        rows = await neo4j_store.read("MATCH (n:Probe) RETURN n.id AS id ORDER BY id", {})
    finally:
        del neo4j_store._driver.session
    assert [r["id"] for r in rows] == ["b1", "b2"]
    managers = [kwargs.get("bookmark_manager") for kwargs in seen]
    assert len(managers) == 3 and managers[0] is not None and all(m is managers[0] for m in managers)
    assert await managers[0].get_bookmarks()  # the writes' bookmarks were recorded


def test_to_native_converts_neo4j_temporals():
    from neo4j.time import Date, DateTime

    value = {"at": DateTime(2026, 11, 24, 12, 0, 0, tzinfo=timezone.utc), "days": [Date(2026, 1, 2)], "n": 1.5}
    native = to_native(value)
    assert native == {"at": datetime(2026, 11, 24, 12, 0, tzinfo=timezone.utc), "days": [date(2026, 1, 2)], "n": 1.5}
    assert type(native["at"]) is datetime


# --- The test fixtures distinguish connectivity and authentication failures ----------------------------


def test_an_unreachable_server_is_reported_as_a_reason_to_skip(monkeypatch):
    from neo4j import GraphDatabase
    from neo4j.exceptions import ServiceUnavailable

    from support.neo4j_target import probe_neo4j

    def unreachable(*args, **kwargs):
        raise ServiceUnavailable("connection refused")

    monkeypatch.setattr(GraphDatabase, "driver", unreachable)
    reason = probe_neo4j("bolt://unreachable.invalid", ("neo4j", "x"))
    assert reason and "unreachable" in reason and "NAM_TEST_NEO4J_URI" in reason


def test_bad_credentials_fail_instead_of_skipping():
    from neo4j.exceptions import AuthError

    from support.neo4j_target import checked_neo4j_uri, probe_neo4j

    uri = checked_neo4j_uri()
    # A user that does not exist, so no real account is locked out by failed attempts.
    with pytest.raises(AuthError):
        probe_neo4j(uri, ("nam-test-no-such-user", "wrong"))
