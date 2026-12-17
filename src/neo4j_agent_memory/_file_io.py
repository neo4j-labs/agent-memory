"""File operations that must finish before their caller releases a resource."""

from __future__ import annotations

import asyncio
from contextlib import AbstractContextManager, ExitStack
from typing import Callable, ParamSpec, TypeVar

P = ParamSpec("P")
T = TypeVar("T")


async def finish(worker: asyncio.Task[T]) -> T:
    """Join an in-flight operation even if the caller is cancelled repeatedly."""
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        while not worker.done():
            try:
                await asyncio.shield(worker)
            except asyncio.CancelledError:
                continue
        worker.result()
        raise


async def file_call(call: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs) -> T:
    """Cancellation cannot stop a worker. Wait before closing its file or removing its directory."""
    return await finish(asyncio.create_task(asyncio.to_thread(call, *args, **kwargs)))


async def enter_file(
    files: ExitStack, opener: Callable[P, AbstractContextManager[T]], /, *args: P.args, **kwargs: P.kwargs,
) -> T:
    """Register cleanup on the worker before cancellation can lose the return value."""
    return await file_call(lambda: files.enter_context(opener(*args, **kwargs)))
