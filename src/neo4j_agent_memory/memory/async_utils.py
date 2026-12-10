"""Small async helpers shared by memory jobs."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Sequence
from typing import TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


async def retry_async(
    call: Callable[[], Awaitable[T]], what: str, *, retries: int
) -> T | None:
    """Run an async call, retrying failures; return None when it never succeeds."""
    for attempt in range(1, retries + 1):
        try:
            return await call()
        except Exception as exc:  # noqa: BLE001 - provider errors vary; all are retried
            if attempt == retries:
                logger.warning("%s failed after %d attempts: %s", what, attempt, exc)
                return None
            await asyncio.sleep(2.0 * attempt)
    return None


async def gather_bounded(
    jobs: Sequence[Callable[[], Awaitable[T]]],
    max_concurrency: int,
    on_progress: Callable[[int, int], None] | None,
) -> list[T]:
    """Gather async jobs with a bound on how many are in flight."""
    semaphore = asyncio.Semaphore(max(1, max_concurrency))
    done = 0

    async def run(job: Callable[[], Awaitable[T]]) -> T:
        nonlocal done
        async with semaphore:
            result = await job()
        done += 1
        if on_progress is not None:
            on_progress(done, len(jobs))
        return result

    return list(await asyncio.gather(*(run(job) for job in jobs)))
