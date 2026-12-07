"""One `memory` fixture for both backends: a SyncMemory over embedded Relate, or over
Neo4j read from the root suite's environment variables (NAM_TEST_NEO4J_URI, _USER,
_PASSWORD, _DATABASE; NAM_TEST_REQUIRE_NEO4J=1 turns an unreachable server into a
failure). No embedder and no LLM: the fulltext legs carry the tests."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from neo4j_agent_memory import EmbeddingConfig, Memory, MemoryConfig
from neo4j_agent_memory.stores import Neo4jStore, RelateStore
from neo4j_agent_memory.sync import SyncMemory

# The protocol doubles the core's tests use too (tests/protocol_doubles.py at the repository's
# root): they import only the standard library and the core, which this environment installs.
sys.path.append(str(Path(__file__).resolve().parents[3] / "tests"))

URI = os.environ.get("NAM_TEST_NEO4J_URI", "bolt://127.0.0.1:17687")
AUTH = (os.environ.get("NAM_TEST_NEO4J_USER", "neo4j"), os.environ.get("NAM_TEST_NEO4J_PASSWORD", "not-a-real-password"))
DATABASE = os.environ.get("NAM_TEST_NEO4J_DATABASE", "neo4j")
REQUIRE = os.environ.get("NAM_TEST_REQUIRE_NEO4J", "") not in ("", "0")
CONFIG = MemoryConfig(embedding=EmbeddingConfig(model="test-embedder", dimensions=8))


def wipe_neo4j() -> None:
    """With the synchronous driver, closed before the store is made: an async wipe would
    bind the store's pooled connections to another event loop than the facade's."""
    from neo4j import GraphDatabase
    from neo4j.exceptions import ServiceUnavailable

    try:
        with GraphDatabase.driver(URI, auth=AUTH) as driver:
            driver.verify_connectivity()
            with driver.session(database=DATABASE) as session:
                session.run("MATCH (n) DETACH DELETE n").consume()
                for row in session.run("SHOW CONSTRAINTS YIELD name RETURN name").data():
                    session.run(f"DROP CONSTRAINT `{row['name']}`").consume()
                for row in session.run("SHOW INDEXES YIELD name, type WHERE type <> 'LOOKUP' RETURN name").data():
                    session.run(f"DROP INDEX `{row['name']}`").consume()
    except (ServiceUnavailable, OSError) as error:
        reason = f"Neo4j at {URI} is unreachable ({type(error).__name__})"
        if REQUIRE:
            pytest.fail(f"{reason} (NAM_TEST_REQUIRE_NEO4J is set)")
        pytest.skip(reason)


@pytest.fixture(params=["neo4j", "relate"])
def memory(request, tmp_path):
    if request.param == "neo4j":
        wipe_neo4j()
        store = Neo4jStore.connect(URI, AUTH, DATABASE)
    else:
        store = RelateStore(tmp_path / "memory.rl")
    sync = SyncMemory(Memory(store, config=CONFIG))
    try:
        sync.setup()
        yield sync
    finally:
        sync.close()
