"""Runs the compliance kit's own tests (the installed `tck.tests.v1`) against
neo4j_agent_memory's MemoryAdapter. See README.md in this directory.

The kit's conftest files wire its reference adapter, and pytest prefers a
conftest fixture over a plugin's, so the run uses `--noconftest` and this
plugin provides the same fixtures the kit's `tck/tests/conftest.py` does:
`adapter` (session-scoped), the autouse clean-up before each test,
`session_id` and `mock_embedder`. The kit's test files run unmodified.
"""

from __future__ import annotations

import os
import sys
from collections import Counter, defaultdict
from uuid import uuid4

import pytest
from tck.fixtures.mocks import MockEmbedder

from neo4j_agent_memory import EmbeddingConfig, Memory, MemoryConfig
from neo4j_agent_memory.tck_adapter import KitMockEmbedder, MemoryAdapter

TIERS = ("bronze", "silver", "gold", "platinum")
DIMENSIONS = 1536  # the kit's MockEmbedder

# Outcomes per tier for the summary; one pytest session per process.
_TIER_OF: dict[str, str] = {}
_OUTCOMES: defaultdict[str, Counter] = defaultdict(Counter)


def pytest_addoption(parser):
    group = parser.getgroup("neo4j-agent-memory")
    group.addoption(
        "--nam-backend",
        choices=("neo4j", "relate"),
        default=os.environ.get("NAM_TCK_BACKEND"),
        help="Store to run the kit against (or set NAM_TCK_BACKEND).",
    )
    group.addoption(
        "--nam-embedder",
        choices=("mock", "none"),
        default=os.environ.get("NAM_TCK_EMBEDDER", "mock"),
        help="'mock' uses the kit's MockEmbedder (1536 dimensions) for the vector legs; 'none' runs fulltext only.",
    )


def pytest_configure(config):
    if config.getoption("--nam-backend") is None:
        raise pytest.UsageError("choose a store with --nam-backend=neo4j or --nam-backend=relate")


def pytest_collection_modifyitems(config, items):
    for item in items:
        _TIER_OF[item.nodeid] = next((t for t in TIERS if item.get_closest_marker(t)), "untiered")


def pytest_runtest_logreport(report):
    # A test counts once: by its call, or by its setup when that did not pass.
    if report.when == "call" or (report.when == "setup" and not report.passed):
        _OUTCOMES[_TIER_OF.get(report.nodeid, "untiered")][report.outcome] += 1


HEAVY = ("neo4j", "graphdatascience", "neo4j_graphrag.llm")


def _heavy_loaded() -> list[str]:
    return sorted(m for m in HEAVY if m in sys.modules)


def pytest_sessionfinish(session, exitstatus):
    # The Relate run must not need these (PLAN.md Phase 1 exit); loading one fails the run.
    if session.config.getoption("--nam-backend") == "relate" and _heavy_loaded():
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_terminal_summary(terminalreporter, config):
    backend = config.getoption("--nam-backend")
    write = terminalreporter.write_line
    write(f"neo4j-agent-memory TCK run: backend={backend}, embedder={config.getoption('--nam-embedder')}, no LLM")
    for tier in (*TIERS, "untiered"):
        counts = _OUTCOMES.get(tier)
        if counts:
            total = sum(counts.values())
            rate = 100.0 * counts["passed"] / total
            detail = ", ".join(f"{n} {k}" for k, n in sorted(counts.items()))
            write(f"  {tier}: {counts['passed']}/{total} passed ({rate:.1f}%): {detail}")
    if backend == "relate":
        loaded = _heavy_loaded()
        write(f"  modules loaded that the Relate path must not need: {loaded or 'none'}")
        if loaded:
            write("  FAILED: the Relate run loaded modules it must not need", red=True)


async def _wipe_neo4j(store) -> None:
    await store.write("MATCH (n) DETACH DELETE n", {})
    for row in await store.read("SHOW CONSTRAINTS YIELD name RETURN name", {}):
        await store.write(f"DROP CONSTRAINT `{row['name']}`", {})
    for row in await store.read("SHOW INDEXES YIELD name, type WHERE type <> 'LOOKUP' RETURN name", {}):
        await store.write(f"DROP INDEX `{row['name']}`", {})


@pytest.fixture(scope="session")
async def adapter(request, tmp_path_factory):
    backend = request.config.getoption("--nam-backend")
    if backend == "neo4j":
        from neo4j_agent_memory.stores import Neo4jStore

        store = Neo4jStore.connect(
            os.environ.get("NAM_TEST_NEO4J_URI", "bolt://127.0.0.1:17687"),
            (
                os.environ.get("NAM_TEST_NEO4J_USER", "neo4j"),
                os.environ.get("NAM_TEST_NEO4J_PASSWORD", "not-a-real-password"),
            ),
            os.environ.get("NAM_TEST_NEO4J_DATABASE", "neo4j"),
        )
        # The run needs a store at 1536 dimensions; the test database is
        # dedicated to tests and is wiped, schema included.
        await _wipe_neo4j(store)
    else:
        from neo4j_agent_memory.stores import RelateStore

        store = await RelateStore.open(tmp_path_factory.mktemp("tck") / "tck.rl")
    mock = request.config.getoption("--nam-embedder") == "mock"
    config = MemoryConfig(embedding=EmbeddingConfig(model="tck-mock" if mock else None, dimensions=DIMENSIONS))
    adapter = MemoryAdapter(Memory(store, embedder=KitMockEmbedder(DIMENSIONS) if mock else None, config=config))
    await adapter.setup()
    yield adapter
    await adapter.teardown()


# The three fixtures below are the kit's own (tck/tests/conftest.py).


@pytest.fixture(autouse=True)
async def _check_adapter_and_clean(adapter):
    await adapter.clear_all_data()
    yield


@pytest.fixture
def session_id() -> str:
    return f"tck-{uuid4()}"


@pytest.fixture
def mock_embedder() -> MockEmbedder:
    return MockEmbedder()
