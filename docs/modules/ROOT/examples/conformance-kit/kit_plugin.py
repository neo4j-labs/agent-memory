"""A pytest plugin that gives the conformance kit's tests an adapter over your own Memory.

The kit's tests ask for four fixtures: `adapter`, a clean-up that runs before each test,
`session_id` and `mock_embedder`. Load this file with `-p kit_plugin` and `--noconftest`,
so that the kit's own conftest files, which wire the kit's reference adapter, are not used.
"""

from uuid import uuid4

import pytest
from tck.fixtures.mocks import MockEmbedder

from neo4j_agent_memory import EmbeddingConfig, Memory, MemoryConfig
from neo4j_agent_memory.stores import RelateStore
from neo4j_agent_memory.tck_adapter import KitMockEmbedder, MemoryAdapter


def pytest_configure(config):
    for tier in ("bronze", "silver", "gold", "platinum"):
        config.addinivalue_line("markers", f"{tier}: the kit's {tier} tier")


@pytest.fixture(scope="session")
async def adapter(tmp_path_factory):
    # tag::memory[]
    # The Memory under test: change the store, the embedder or the configuration here.
    store = await RelateStore.open(tmp_path_factory.mktemp("kit") / "kit.rl")
    config = MemoryConfig(embedding=EmbeddingConfig(model="tck-mock", dimensions=1536))
    memory = Memory(store, embedder=KitMockEmbedder(1536), config=config)
    # end::memory[]
    adapter = MemoryAdapter(memory)
    await adapter.setup()
    yield adapter
    await adapter.teardown()  # closes the store


@pytest.fixture(autouse=True)
async def _clean(adapter):
    await adapter.clear_all_data()
    yield


@pytest.fixture
def session_id() -> str:
    return f"tck-{uuid4()}"


@pytest.fixture
def mock_embedder() -> MockEmbedder:
    return MockEmbedder()
