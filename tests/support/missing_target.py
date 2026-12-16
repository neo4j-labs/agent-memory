"""Exercise fixture setup with no test URI, even in CI with a real server."""

import pytest


@pytest.fixture(params=[False, True], ids=["optional", "required"])
def missing_target(request, monkeypatch):
    from neo4j import AsyncGraphDatabase, GraphDatabase

    def unexpected_driver(*args, **kwargs):
        raise AssertionError("no driver may be created without NAM_TEST_NEO4J_URI")

    monkeypatch.setattr(GraphDatabase, "driver", unexpected_driver)
    monkeypatch.setattr(AsyncGraphDatabase, "driver", unexpected_driver)
    monkeypatch.delenv("NAM_TEST_NEO4J_URI", raising=False)
    if request.param:
        monkeypatch.setenv("NAM_TEST_REQUIRE_NEO4J", "1")
    else:
        monkeypatch.delenv("NAM_TEST_REQUIRE_NEO4J", raising=False)
    expected = pytest.fail.Exception if request.param else pytest.skip.Exception
    return pytest.raises(expected, match="^NAM_TEST_NEO4J_URI is not set$")
