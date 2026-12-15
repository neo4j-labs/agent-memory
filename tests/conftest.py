"""Backend fixtures: each store-level test runs on Neo4j and on embedded Relate.

Neo4j is read from these environment variables, with the defaults used by the
project's dedicated test container:

    NAM_TEST_NEO4J_URI       bolt://127.0.0.1:17687
    NAM_TEST_NEO4J_USER      neo4j
    NAM_TEST_NEO4J_PASSWORD  not-a-real-password
    NAM_TEST_NEO4J_DATABASE  neo4j

The shared fixtures wipe the Neo4j database before every test. By default,
only an unreachable server (connection refused, timeout, or no route) skips
the Neo4j half. Other errors, including a wrong password, fail the test.
NAM_TEST_REQUIRE_NEO4J=1 makes an unreachable server fail in CI too.
Every Relate test gets a fresh store file.
"""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import cache
from pathlib import Path
from typing import Literal

import pytest

from neo4j_agent_memory import EmbeddingConfig, MemoryConfig
from neo4j_agent_memory.stores import Neo4jStore, RelateStore

DIM = 8
NEO4J_URI = os.environ.get("NAM_TEST_NEO4J_URI", "bolt://127.0.0.1:17687")
NEO4J_AUTH = (
    os.environ.get("NAM_TEST_NEO4J_USER", "neo4j"),
    os.environ.get("NAM_TEST_NEO4J_PASSWORD", "not-a-real-password"),
)
NEO4J_DATABASE = os.environ.get("NAM_TEST_NEO4J_DATABASE", "neo4j")


REQUIRE_NEO4J = os.environ.get("NAM_TEST_REQUIRE_NEO4J", "") not in ("", "0")


def probe_neo4j(uri: str, auth: tuple[str, str]) -> str | None:
    """Why the server at `uri` cannot be reached, or None when it answers.
    Only unreachability is returned; anything else (bad credentials, a
    driver error) raises."""
    from neo4j import GraphDatabase
    from neo4j.exceptions import ServiceUnavailable

    try:
        with GraphDatabase.driver(uri, auth=auth) as driver:
            driver.verify_connectivity()
    except (ServiceUnavailable, OSError) as error:
        return f"Neo4j at {uri} is unreachable ({type(error).__name__}: {error}); start it with `docker start nam-neo4j`"
    return None


@cache
def neo4j_unreachable() -> str | None:
    """Why Neo4j cannot be used, or None when it can."""
    return probe_neo4j(NEO4J_URI, NEO4J_AUTH)


_CLEAR_GRAPH = "MATCH (n) DETACH DELETE n"


async def wipe_neo4j(store: Neo4jStore) -> None:
    await store.write(_CLEAR_GRAPH, {})
    for row in await store.read("SHOW CONSTRAINTS YIELD name RETURN name", {}):
        await store.write(f"DROP CONSTRAINT `{row['name']}`", {})
    for row in await store.read("SHOW INDEXES YIELD name, type WHERE type <> 'LOOKUP' RETURN name", {}):
        await store.write(f"DROP INDEX `{row['name']}`", {})


_Neo4jSchema = tuple[list[dict], list[dict]]


async def _neo4j_schema(store: Neo4jStore) -> _Neo4jSchema:
    """Compare the definitions and readiness, including vector index options."""
    indexes = await store.read(
        "SHOW INDEXES YIELD name, type, state, createStatement WHERE type <> 'LOOKUP' "
        "RETURN name, type, state, createStatement ORDER BY name",
        {},
    )
    constraints = await store.read(
        "SHOW CONSTRAINTS YIELD name, createStatement RETURN name, createStatement ORDER BY name", {},
    )
    return indexes, constraints


async def open_neo4j(*, reuse_schema: _Neo4jSchema | None = None) -> Neo4jStore:
    reason = neo4j_unreachable()
    if reason and REQUIRE_NEO4J:
        pytest.fail(f"{reason} (NAM_TEST_REQUIRE_NEO4J is set)")
    if reason:
        pytest.skip(reason)
    backend = Neo4jStore.connect(NEO4J_URI, NEO4J_AUTH, NEO4J_DATABASE)
    try:
        if reuse_schema is not None and await _neo4j_schema(backend) == reuse_schema:
            await backend.write(_CLEAR_GRAPH, {})
        else:
            await wipe_neo4j(backend)
    except BaseException:
        await backend.close()
        raise
    return backend


@asynccontextmanager
async def open_store(
    backend_name: Literal["neo4j", "relate"], tmp_path: Path, *, reuse_schema: _Neo4jSchema | None = None,
) -> AsyncIterator[Neo4jStore | RelateStore]:
    if backend_name == "neo4j":
        backend = await open_neo4j(reuse_schema=reuse_schema)
    elif backend_name == "relate":
        backend = await RelateStore.open(tmp_path / "store.rl")
    else:
        raise ValueError(f"unsupported test backend: {backend_name!r}")
    try:
        yield backend
    finally:
        await backend.close()


@pytest.fixture(params=["neo4j", "relate"])
async def store(request, tmp_path):
    async with open_store(request.param, tmp_path) as backend:
        yield backend


@pytest.fixture
async def neo4j_store():
    """For tests of behaviour only Neo4j has, such as read-only transactions."""
    backend = await open_neo4j()
    try:
        yield backend
    finally:
        await backend.close()


@pytest.fixture
def config() -> MemoryConfig:
    return MemoryConfig(embedding=EmbeddingConfig(model="test-embedder", dimensions=DIM))


def axis(i: int, scale: float = 1.0, tilt: float = 0.0) -> list[float]:
    """A test embedding on axis i, optionally tilted towards the next axis."""
    vector = [0.0] * DIM
    vector[i] = scale
    vector[(i + 1) % DIM] = tilt
    return vector


# --- A statement the library wrote reaches a store still declared scoped -------------------------
#
# A shipped store binds a statement of the query module that holds a scope fragment only while it
# is a `ScopedStatement` (`neo4j_agent_memory._scope_filter`); a derivation (`str(q)`, `q + "..."`, an
# f-string, a join) is a plain string, which runs unbound with the same rows and no error. In this
# suite, a plain string holding an exact fragment that reaches a shipped store is taken to be such a
# derivation and fails the test. A test that sends a caller's own Cypher holding fragment text says
# so with `@pytest.mark.own_cypher`, as does one that runs a statement as a recording holds it. Outside the suite nothing is checked: a caller's own Cypher
# runs exactly as sent, and its text cannot be told from a derivation.


def pytest_configure(config):
    config.addinivalue_line("markers", "own_cypher: the test sends Cypher of its own (a caller's, or a statement as "
                                       "a recording holds it) that holds scope fragment text, which the stores run "
                                       "as written")


@pytest.fixture(autouse=True)
def _library_statements_stay_scoped(request, monkeypatch):
    if request.node.get_closest_marker("own_cypher"):
        return
    import neo4j_agent_memory.stores.neo4j_store as neo4j_module
    import neo4j_agent_memory.stores.relate_store as relate_module
    from neo4j_agent_memory._scope_filter import ScopedStatement, holds_fragment, text_to_run

    def checked(cypher, params):
        if not isinstance(cypher, ScopedStatement) and holds_fragment(cypher):
            raise AssertionError(f"a statement holding a scope fragment reached a store as a plain string, so it "
                                 f"runs unbound (derived from a scoped statement?): {cypher[:160]}")
        return text_to_run(cypher, params)

    for module in (neo4j_module, relate_module):
        monkeypatch.setattr(module, "text_to_run", checked)


@pytest.fixture(autouse=True)
def _check_cypher_deprecations():
    """Check Neo4j summaries after each read or write, even when the library catches a failure."""
    session, run = Neo4jStore._session, Neo4jStore._run
    deprecations = set()

    def checked_session(store):
        store._notifications_min_severity = "WARNING"
        return session(store)

    class CheckedResult:
        def __init__(self, result):
            self.result = result

        async def data(self):
            rows = await self.result.data()
            await self.consume()
            return rows

        async def consume(self):
            from neo4j import NotificationClassification

            summary = await self.result.consume()
            for status in summary.gql_status_objects:
                if status.classification == NotificationClassification.DEPRECATION:
                    deprecations.add(f"{status.status_description}\n{summary.query}")
            return summary

    async def checked_run(tx, cypher, params):
        return CheckedResult(await run(tx, cypher, params))

    # A separate context survives tests undoing their own monkeypatches between queries.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Neo4jStore, "_session", checked_session)
        patch.setattr(Neo4jStore, "_run", staticmethod(checked_run))
        # The summaries above are authoritative. Avoid logging every unknown name in a fresh database.
        patch.setattr(logging.getLogger("neo4j.notifications"), "disabled", True)
        yield
    if deprecations:
        pytest.fail("Deprecated Cypher:\n" + "\n".join(sorted(deprecations)))
