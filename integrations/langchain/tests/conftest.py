"""One `memory` fixture for both backends: a SyncMemory over embedded Relate, or over
Neo4j read from the root suite's environment variables (NAM_TEST_NEO4J_URI, _USER,
_PASSWORD, _DATABASE; a missing URI or unreachable server skips unless
NAM_TEST_REQUIRE_NEO4J=1). No embedder and no LLM: the fulltext legs carry the tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from neo4j_agent_memory import EmbeddingConfig, Memory, MemoryConfig
from neo4j_agent_memory.stores import RelateStore
from neo4j_agent_memory.sync import SyncMemory

# Share the core tests' target guard and protocol doubles.
sys.path.append(str(Path(__file__).resolve().parents[3] / "tests"))
from support.neo4j_target import fresh_neo4j_store  # noqa: E402

CONFIG = MemoryConfig(embedding=EmbeddingConfig(model="test-embedder", dimensions=8))


@pytest.fixture(params=["neo4j", "relate"])
def memory(request, tmp_path):
    if request.param == "neo4j":
        store = fresh_neo4j_store()
    else:
        store = RelateStore(tmp_path / "memory.rl")
    sync = SyncMemory(Memory(store, config=CONFIG))
    try:
        sync.setup()
        yield sync
    finally:
        sync.close()
