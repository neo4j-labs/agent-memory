"""One async `memory` fixture for both backends: a `Memory` over embedded Relate, or over
Neo4j read from the root suite's environment variables (NAM_TEST_NEO4J_URI, _USER,
_PASSWORD, _DATABASE; a missing URI or unreachable server skips unless
NAM_TEST_REQUIRE_NEO4J=1). No embedder and no LLM: the fulltext legs carry the tests. Pydantic AI's own
test models only; `ALLOW_MODEL_REQUESTS = False` refuses any real model."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
from pydantic_ai import models

from neo4j_agent_memory import EmbeddingConfig, Memory, MemoryConfig
from neo4j_agent_memory.stores import RelateStore

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
models.ALLOW_MODEL_REQUESTS = False

# Share the core tests' target guard and protocol doubles.
sys.path.append(str(Path(__file__).resolve().parents[3] / "tests"))
from support.neo4j_target import fresh_neo4j_store  # noqa: E402

CONFIG = MemoryConfig(embedding=EmbeddingConfig(model="test-embedder", dimensions=8))


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(params=["neo4j", "relate"])
async def memory(request, tmp_path):
    if request.param == "neo4j":
        store = fresh_neo4j_store()
    else:
        store = RelateStore(tmp_path / "memory.rl")
    mem = Memory(store, config=CONFIG)
    try:
        await mem.setup()
        yield mem
    finally:
        await mem.close()
