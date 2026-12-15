"""Bound local refresh and expiry transactions, including high-degree deletes."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory._slice_format import encoded, require
from neo4j_agent_memory._write_batch import Op

# Relate 1.2 logs typed elements, including every zero of a vector. The
# measured worst case was 9x the compact encoding against a 64 MiB cap.
MAX_BYTES = 4 * 1024 * 1024
MAX_ROWS = 1024


def _pages(ops: Iterable[Op]) -> Iterator[tuple[Op, int, int]]:
    for query, params in ops:
        if "rows" not in params:
            yield (query, params), len(encoded(params)), 1
            continue
        # The newline charged per row covers the separating comma. This
        # overcounts the last row by one byte and includes the full envelope.
        overhead = size = len(encoded(dict(params, rows=[])))
        page = []
        for row in params["rows"]:
            cost = len(encoded(row))
            if page and (len(page) == MAX_ROWS or size + cost > MAX_BYTES):
                yield (query, dict(params, rows=page)), size, len(page)
                size, page = overhead, []
            page.append(row)
            size += cost
        if page:
            yield (query, dict(params, rows=page)), size, len(page)


def plan(ops: Iterable[Op]) -> list[list[Op]]:
    """Plan complete transactions before mutation, including singleton writes."""
    result = []
    batch = []
    size = count = 0
    for op, cost, rows in _pages(ops):
        require(cost <= MAX_BYTES, "a slice record exceeds the local transaction byte limit")
        if batch and (size + cost > MAX_BYTES or count + rows > MAX_ROWS):
            result.append(batch)
            size, count, batch = 0, 0, []
        batch.append(op)
        size += cost
        count += rows
    if batch:
        result.append(batch)
    return result


async def delete(store, match: str) -> None:
    """Drain a stable set of nodes named n. Even one can have unbounded degree."""
    params = {"limit": MAX_ROWS}
    for pattern, page in (
        (match + " MATCH (n)-[r]-()", " WITH DISTINCT r LIMIT $limit DELETE r"),
        (match, " WITH n LIMIT $limit DELETE n"),
    ):
        while await store.read(pattern + " RETURN 1 AS found LIMIT 1", {}):
            await store.write_batch([(pattern + page, params)])


async def evict(store) -> None:
    # Removing each input edge with the version change makes replay of the
    # page safe. Only conversations surviving eviction need invalidation.
    while await store.read(Q.SUMMARY_CACHE_HAS_INPUTS, {}):
        await store.write_batch([(Q.SUMMARY_INVALIDATE_CACHE, {"limit": max(1, MAX_ROWS // 2)})])
    await delete(store, "MATCH (n) WHERE n.syncState IN ['pulled','derived'] "
                        "AND NOT n:Tombstone AND NOT n:Withdrawal AND NOT n:PipelineMeta")


async def unowned_history(store) -> None:
    # Only edges on revisions with no owner are removed, so paging cannot
    # change the ownership test for any surviving revision.
    await delete(store, "MATCH (n:MemoryRevision) WHERE NOT EXISTS { MATCH ()-[:EARLIER_REVISION]->(n) }")
