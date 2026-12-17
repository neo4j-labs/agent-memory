"""Bound list parameters and coordinate independent store reads."""

import asyncio
from contextlib import asynccontextmanager
from itertools import islice
from typing import AsyncIterator, Iterable, Iterator, TypeVar

T = TypeVar("T")
BATCH_SIZE = 1000


def batches(items: Iterable[T]) -> Iterator[list[T]]:
    """Bound workbench lookups and updates to 1,000 items per statement."""
    iterator = iter(items)
    while batch := list(islice(iterator, BATCH_SIZE)):
        yield batch


@asynccontextmanager
async def read_group() -> AsyncIterator[asyncio.TaskGroup]:
    """Join sibling reads on failure or cancellation and expose the original error."""
    try:
        async with asyncio.TaskGroup() as group:
            yield group
    except ExceptionGroup as errors:
        raise errors.exceptions[0] from None
