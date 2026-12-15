"""Notification settings on the store's sessions and on the driver's other sessions."""

import logging

import pytest
from neo4j import AsyncGraphDatabase

from conftest import NEO4J_AUTH, NEO4J_DATABASE, NEO4J_URI
from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import Neo4jStore
from test_off_means_unchanged import Embedder

UNKNOWN_LABEL = "MATCH (n:MissingNotificationProbe) RETURN n"


@pytest.fixture
def _check_cypher_deprecations():
    """Exercise real notification settings instead of the suite's WARNING override."""


def notification_warnings(caplog):
    return [record.getMessage() for record in caplog.records
            if record.name == "neo4j.notifications" and record.levelno >= logging.WARNING]


async def test_store_sessions_are_quiet_and_the_callers_session_still_warns(neo4j_store, config, caplog):
    async with AsyncGraphDatabase.driver(NEO4J_URI, auth=NEO4J_AUTH) as driver:
        scope = Scope("alice", conversation_id="trip")
        async with Memory(Neo4jStore(driver, NEO4J_DATABASE), Embedder(), config) as memory:
            await memory.setup()
            await memory.remember(scope, [{"role": "user", "content": "I live in Lisbon."}])
            await memory.long_term.add_fact(scope, "alice", "lives in", "Lisbon")
            assert (await memory.search("Lisbon", scope, kinds=["fact"])).hits
            assert "Lisbon" in (await memory.context("Lisbon", scope)).text
            await memory.store.read(UNKNOWN_LABEL, {})
        assert not notification_warnings(caplog)

        async with driver.session(database=NEO4J_DATABASE) as session:
            await (await session.run(UNKNOWN_LABEL)).consume()
        assert any("MissingNotificationProbe" in warning for warning in notification_warnings(caplog))


@pytest.mark.parametrize("severity", ["OFF", "WARNING"])
async def test_none_inherits_the_driver_setting(neo4j_store, severity, caplog):
    async with AsyncGraphDatabase.driver(NEO4J_URI, auth=NEO4J_AUTH, notifications_min_severity=severity) as driver:
        store = Neo4jStore(driver, NEO4J_DATABASE, notifications_min_severity=None)
        await store.read(UNKNOWN_LABEL, {})
        await store.close()
        assert bool(notification_warnings(caplog)) == (severity == "WARNING")


@pytest.mark.parametrize(("options", "warns"), [
    ({}, False),
    ({"notifications_min_severity": "WARNING"}, True),
    ({"notifications_min_severity": None}, True),
])
async def test_connect_keeps_its_default_and_accepts_an_override(neo4j_store, options, warns, caplog):
    store = Neo4jStore.connect(NEO4J_URI, NEO4J_AUTH, NEO4J_DATABASE, **options)
    try:
        await store.read(UNKNOWN_LABEL, {})
        assert bool(notification_warnings(caplog)) == warns
    finally:
        await store.close()
