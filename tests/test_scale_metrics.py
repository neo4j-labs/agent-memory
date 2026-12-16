"""The scale meter observes calls at the store boundary, before any engine retries."""

from unittest.mock import AsyncMock
from weakref import ref

import pytest

from neo4j_agent_memory.stores import GraphStore
from neo4j_agent_memory.stores.base import GuardRefused, fulltext_limits_of, is_read_only, write_guarded
from support.scale_metrics import MeteredStore


async def test_counts_statements_and_read_rows_without_splitting_a_batch():
    inner = AsyncMock(spec=GraphStore)
    found, empty = [{"id": 1}, {"id": 2}], []
    inner.read.side_effect = [found, empty]
    store = MeteredStore(inner)
    assert isinstance(store, GraphStore)
    assert await store.read("find", {"ids": [1, 2]}) is found
    assert await store.read("find", {"ids": []}) is empty
    await store.write("add", {"id": 3, "vector": [0.1, 0.2, 0.3]})
    ops = [("update", {"ids": [1]}), ("delete", {"ids": [2, 3]})]
    await store.write_batch(ops)
    inner.write.assert_awaited_once_with("add", {"id": 3, "vector": [0.1, 0.2, 0.3]})
    inner.write_batch.assert_awaited_once_with(ops)
    assert (store.statements, store.rows) == (5, 2)
    assert store.list_lengths == {"ids": [2, 0, 1, 2], "vector": [3]}

    store.reset()
    assert (store.statements, store.rows, store.list_lengths) == (0, 0, {})
    await store.close()
    inner.close.assert_awaited_once()


async def test_counts_native_guards_in_the_same_transaction_and_preserves_refusal():
    inner = AsyncMock(spec=GraphStore)
    refusal = GuardRefused(1, "changed")
    inner.write_guarded = AsyncMock(side_effect=refusal)
    store = MeteredStore(inner)
    guards = [("check", {"ids": [1, 2]}), ("check", {"ids": [3]})]
    ops = [("change", {"ids": [1, 2, 3]})]
    with pytest.raises(GuardRefused) as error:
        await write_guarded(store, guards, ops, reasons=("changed",))
    assert error.value is refusal
    inner.write_guarded.assert_awaited_once_with(guards, ops)
    inner.write_batch.assert_not_awaited()
    assert (store.statements, store.rows, store.list_lengths) == (3, 0, {"ids": [2, 1, 3]})


async def test_optional_capabilities_and_private_statement_paths():
    inner = AsyncMock(spec=GraphStore)
    store = MeteredStore(inner)
    for name in ("write_guarded", "read_only", "fulltext_limits",
                 "_read_bounded", "_write_bounded", "_write_returning"):
        assert not hasattr(store, name)

    inner.read_only = True
    inner.fulltext_limits = lambda n: (12, 12 // n)
    assert is_read_only(store)
    assert fulltext_limits_of(store, 2) == (12, 6)
    inner._read_bounded = AsyncMock(return_value=[{"id": 1}])
    inner._write_bounded = AsyncMock(return_value=None)
    inner._write_returning = AsyncMock(return_value=[{"claimed": True}])
    assert await store._read_bounded("read", {}, timeout=2) is inner._read_bounded.return_value
    inner._read_bounded.assert_awaited_once_with("read", {}, timeout=2)
    await store._write_bounded("update", {}, 3)
    inner._write_bounded.assert_awaited_once_with("update", {}, 3)
    assert await store._write_returning("claim", {}) is inner._write_returning.return_value
    assert (store.statements, store.rows) == (3, 1)


async def test_meter_releases_results_and_parameters_before_reset():
    class Vector(list):
        pass

    class Store:
        async def read(self, cypher, params):
            return [{"vector": Vector([0.5] * 1536)}]

    store = MeteredStore(Store())
    vector = Vector([0.1] * 1536)
    rows = await store.read("similar", {"vector": vector})
    sent, returned = ref(vector), ref(rows[0]["vector"])
    del rows, vector
    assert sent() is None and returned() is None
    assert store.list_lengths == {"vector": [1536]}
