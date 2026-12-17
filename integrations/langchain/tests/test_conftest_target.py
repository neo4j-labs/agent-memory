"""The adapter must not wipe an implicit test database."""

from types import SimpleNamespace

from conftest import memory
from support.missing_target import missing_target


def test_memory_needs_a_target(missing_target, tmp_path):
    with missing_target:
        next(memory.__wrapped__(SimpleNamespace(param="neo4j"), tmp_path))
