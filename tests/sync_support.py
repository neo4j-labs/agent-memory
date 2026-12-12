"""Shared helpers for the tests of the synchronous facade and the integrations built on it.

`sync_memory` opens a store that no event loop has used yet, so a `SyncMemory` owns it from the
start: on Neo4j the database is wiped with the synchronous driver (an async wipe would bind the
store's pooled connections to the test's loop). The stand-ins for the protocol live in
protocol_doubles.py."""

from __future__ import annotations

import os
from typing import Any

import pytest

from conftest import DIM, NEO4J_AUTH, NEO4J_DATABASE, NEO4J_URI, REQUIRE_NEO4J, neo4j_unreachable
from neo4j_agent_memory import EmbeddingConfig, Memory, MemoryConfig
from neo4j_agent_memory.stores import Neo4jStore, RelateStore
from neo4j_agent_memory.sync import SyncMemory
from protocol_doubles import AsyncStandIn, SyncStandIn, UnitEmbedder  # noqa: F401  (re-exported)

CONFIG = MemoryConfig(embedding=EmbeddingConfig(model="test-embedder", dimensions=DIM))
BACKENDS = ["neo4j", "relate"]


def wipe_neo4j_sync() -> None:
    from neo4j import GraphDatabase

    with GraphDatabase.driver(NEO4J_URI, auth=NEO4J_AUTH) as driver, driver.session(database=NEO4J_DATABASE) as session:
        session.run("MATCH (n) DETACH DELETE n").consume()
        for row in session.run("SHOW CONSTRAINTS YIELD name RETURN name").data():
            session.run(f"DROP CONSTRAINT `{row['name']}`").consume()
        for row in session.run("SHOW INDEXES YIELD name, type WHERE type <> 'LOOKUP' RETURN name").data():
            session.run(f"DROP INDEX `{row['name']}`").consume()


def fresh_store(kind: str, tmp_path: Any, name: str = "store") -> Any:
    """A store no event loop has used: a Neo4jStore over a new driver, or a RelateStore."""
    if kind == "neo4j":
        reason = neo4j_unreachable()
        if reason and REQUIRE_NEO4J:
            pytest.fail(f"{reason} (NAM_TEST_REQUIRE_NEO4J is set)")
        if reason:
            pytest.skip(reason)
        wipe_neo4j_sync()
        return Neo4jStore.connect(NEO4J_URI, NEO4J_AUTH, NEO4J_DATABASE)
    return RelateStore(os.fspath(tmp_path / f"{name}.rl"))


def sync_memory(kind: str, tmp_path: Any, *, config: MemoryConfig = CONFIG, setup: bool = True, name: str = "store",
                **options: Any) -> SyncMemory:
    """`name` names the Relate file: a test that already holds the `store` fixture's
    file (`tmp_path / "store.rl"`) must pass another, or the second open is refused."""
    sync = SyncMemory(Memory(fresh_store(kind, tmp_path, name), config=config, **options))
    if setup:
        sync.setup()
    return sync
