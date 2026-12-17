"""Store instrumentation shared by the scale run and row-bound tests."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from neo4j_agent_memory.stores import GraphStore


class MeteredStore:
    """Count statements submitted to a store and rows returned by reads.

    Reset before each operation. A batch counts all submitted guards and writes,
    even if the transaction fails. Only list parameter names and lengths survive.
    """

    def __init__(self, inner: GraphStore) -> None:
        self.inner = inner
        self.reset()

    def reset(self) -> None:
        self.statements = 0
        self.rows = 0
        self.list_lengths: dict[str, list[int]] = {}

    def _count(self, params: Mapping[str, Any]) -> None:
        self.statements += 1
        for key, value in params.items():
            if isinstance(value, list):
                self.list_lengths.setdefault(key, []).append(len(value))

    def _batch(self, ops: Sequence[tuple[str, Mapping[str, Any]]]) -> None:
        for _, params in ops:
            self._count(params)

    async def read(self, cypher: str, params: Mapping[str, Any]) -> list[dict[str, Any]]:
        self._count(params)
        rows = await self.inner.read(cypher, params)
        self.rows += len(rows)
        return rows

    async def write(self, cypher: str, params: Mapping[str, Any]) -> None:
        self._count(params)
        return await self.inner.write(cypher, params)

    async def write_batch(self, ops: Sequence[tuple[str, Mapping[str, Any]]]) -> None:
        self._batch(ops)
        return await self.inner.write_batch(ops)

    async def close(self) -> None:
        await self.inner.close()

    def __getattr__(self, name: str) -> Any:
        # Keep optional methods absent on stores that use the library's fallbacks.
        member = getattr(self.inner, name)
        if callable(member) and name == "write_guarded":
            async def guarded(guards, ops):
                self._batch(guards)
                self._batch(ops)
                return await member(guards, ops)

            return guarded
        if callable(member) and name in ("_read_bounded", "_write_bounded", "_write_returning"):
            async def single(cypher, params, *args, **kwargs):
                self._count(params)
                result = await member(cypher, params, *args, **kwargs)
                if name == "_read_bounded":
                    self.rows += len(result)
                return result

            return single
        return member


async def profile(store, text, params):
    """Run the real statement and inspect operator rows, which GraphStore does not expose."""
    query = "PROFILE " + text
    if hasattr(store, "_driver"):
        result = await store._driver.execute_query(query, params, database_=store.database)
        return [r.data() for r in result.records], result.summary.profile

    def work():
        result = store._execute(query, params)
        return [r.data() for r in result], result.consume().plan["root"]

    return await store._retrying(work)
