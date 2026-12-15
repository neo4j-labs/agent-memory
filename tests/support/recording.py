"""Recording what the library sends to a store, and dumping a store, for the tests that compare
calls or stores: the "off means unchanged" recordings and the write tests."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping, Sequence

from neo4j_agent_memory import Memory, MemoryConfig


class RecordingStore:
    """Passes every call to the store underneath and records it."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.calls: list[list[Any]] = []

    async def read(self, cypher: str, params: Mapping[str, Any]) -> list[dict[str, Any]]:
        self.calls.append(["read", cypher, dict(params)])
        return await self.inner.read(cypher, params)

    async def write(self, cypher: str, params: Mapping[str, Any]) -> None:
        self.calls.append(["write", cypher, dict(params)])
        await self.inner.write(cypher, params)

    async def write_batch(self, ops: Sequence[tuple[str, Mapping[str, Any]]]) -> None:
        self.calls.append(["write_batch", [[cypher, dict(params)] for cypher, params in ops]])
        await self.inner.write_batch(ops)

    async def close(self) -> None:
        await self.inner.close()



class BrokenLimits(RecordingStore):
    """A store whose optional fulltext limit declaration raises."""

    def fulltext_limits(self, properties: int) -> tuple[int, int]:
        raise RuntimeError("no limits here")


def assert_scoped_discovery(
    calls: Sequence[Sequence[Any]],
    unscoped: set[str],
    scoped: set[str],
    user_id: str,
    conversation_id: str | None = None,
) -> None:
    """Assert that discovery used every expected scoped query, with only the selected scope's parameters."""
    reads = [call for call in calls if call[0] == "read"]
    assert not any(call[1] in unscoped for call in reads)
    discovery = [call for call in reads if call[1] in scoped]
    assert {call[1] for call in discovery} == scoped
    assert all(
        call[2]["userId"] == user_id and call[2]["conversationId"] == conversation_id
        for call in discovery
    )


def plain(value: Any) -> Any:
    """JSON-ready, with datetimes as ISO text and floats rounded."""
    if isinstance(value, datetime):
        return {"$datetime": value.astimezone(timezone.utc).isoformat()}
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, Mapping):
        return {str(k): plain(v) for k, v in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


async def dump(store: Any) -> dict[str, Any]:
    nodes = await store.read("MATCH (n) RETURN labels(n) AS labels, properties(n) AS props", {})
    rels = await store.read(
        "MATCH (a)-[r]->(b) RETURN labels(a) AS a, coalesce(a.id, a.toolName) AS aid, type(r) AS type, "
        "properties(r) AS props, labels(b) AS b, coalesce(b.id, b.toolName) AS bid",
        {},
    )
    as_nodes = sorted((plain({"labels": sorted(n["labels"]), "props": n["props"]}) for n in nodes), key=json.dumps)
    as_rels = sorted(
        (plain({**r, "a": sorted(r["a"]), "b": sorted(r["b"])}) for r in rels), key=json.dumps
    )
    return {"nodes": as_nodes, "relationships": as_rels}


@asynccontextmanager
async def unchanged(store: Any):
    """Check that a refused operation leaves every node and relationship unchanged."""
    before = await dump(store)
    yield
    assert await dump(store) == before


async def recording_memory(store: Any, embedder: Any, config: MemoryConfig, start: datetime) -> Memory:
    """A set-up Memory over `store` whose calls are recorded (`memory.store.calls`), with a clock
    that starts at `start` and moves on one second at each read."""
    ticks = iter(range(1_000_000))
    memory = Memory(RecordingStore(store), embedder, config, clock=lambda: start + timedelta(seconds=next(ticks)))
    await memory.setup()
    return memory


def writes(memory: Memory) -> list[Any]:
    """The write calls a `recording_memory` has sent since its calls were last cleared."""
    return [call for call in memory.store.calls if call[0] != "read"]
