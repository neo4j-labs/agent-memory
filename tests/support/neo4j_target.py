"""Shared target selection for test fixtures that wipe a Neo4j database."""

import os
from functools import cache
from typing import NoReturn

import pytest

from neo4j_agent_memory.stores import Neo4jStore

NEO4J_AUTH = (
    os.environ.get("NAM_TEST_NEO4J_USER", "neo4j"),
    os.environ.get("NAM_TEST_NEO4J_PASSWORD", "not-a-real-password"),
)
NEO4J_DATABASE = os.environ.get("NAM_TEST_NEO4J_DATABASE", "neo4j")


def unavailable(reason: str) -> NoReturn:
    if os.environ.get("NAM_TEST_REQUIRE_NEO4J", "") not in ("", "0"):
        pytest.fail(reason)
    pytest.skip(reason)


def neo4j_uri() -> str:
    uri = os.environ.get("NAM_TEST_NEO4J_URI")
    if not uri:
        unavailable("NAM_TEST_NEO4J_URI is not set")
    return uri


@cache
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
        return f"Neo4j at {uri} is unreachable ({type(error).__name__}: {error}). Check NAM_TEST_NEO4J_URI"
    return None


def checked_neo4j_uri() -> str:
    uri = neo4j_uri()
    if reason := probe_neo4j(uri, NEO4J_AUTH):
        unavailable(reason)
    return uri


def fresh_neo4j_store() -> Neo4jStore:
    """Wipe with a synchronous driver so the new store is still unbound to an event loop."""
    from neo4j import GraphDatabase

    uri = checked_neo4j_uri()
    with GraphDatabase.driver(uri, auth=NEO4J_AUTH) as driver, driver.session(database=NEO4J_DATABASE) as session:
        session.run("MATCH (n) DETACH DELETE n").consume()
        for row in session.run("SHOW CONSTRAINTS YIELD name RETURN name").data():
            session.run(f"DROP CONSTRAINT `{row['name']}`").consume()
        for row in session.run("SHOW INDEXES YIELD name, type WHERE type <> 'LOOKUP' RETURN name").data():
            session.run(f"DROP INDEX `{row['name']}`").consume()
    return Neo4jStore.connect(uri, NEO4J_AUTH, NEO4J_DATABASE)
