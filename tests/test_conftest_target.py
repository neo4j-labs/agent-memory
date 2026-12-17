"""No implicit database for the library fixtures or the kit."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import open_neo4j
from support.missing_target import missing_target
from sync_support import fresh_store


async def test_async_store_needs_a_target(missing_target):
    with missing_target:
        await open_neo4j()


def test_sync_store_needs_a_target(missing_target, tmp_path):
    with missing_target:
        fresh_store("neo4j", tmp_path)


async def test_kit_adapter_needs_a_target(missing_target, monkeypatch):
    # Test the plugin separately from the unmodified kit, whose Relate run forbids importing neo4j.
    pytest.importorskip("tck")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from conformance.tck_plugin import adapter

    request = SimpleNamespace(config=SimpleNamespace(getoption=lambda name: "neo4j"))
    with missing_target:
        await anext(adapter.__wrapped__(request, None))
