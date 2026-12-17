"""Bound list parameters for portable store statements."""

from itertools import islice
from typing import Iterable, Iterator, TypeVar

T = TypeVar("T")
BATCH_SIZE = 1000


def batches(items: Iterable[T]) -> Iterator[list[T]]:
    """Bound workbench lookups and updates to 1,000 items per statement."""
    iterator = iter(items)
    while batch := list(islice(iterator, BATCH_SIZE)):
        yield batch
