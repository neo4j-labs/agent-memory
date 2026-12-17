"""File operations that must finish before their caller releases a resource."""

from __future__ import annotations

import asyncio
from contextlib import AbstractContextManager, ExitStack, asynccontextmanager
from typing import AsyncIterator, Callable, ParamSpec, TypeVar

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


@asynccontextmanager
async def file_context(
    opener: Callable[P, AbstractContextManager[T]], /, *args: P.args, **kwargs: P.kwargs,
) -> AsyncIterator[T]:
    """Join both worker operations and keep an entry or body error primary."""
    files = ExitStack()
    try:
        yield await enter_file(files, opener, *args, **kwargs)
    except BaseException as error:
        try:
            await file_call(files.close)
        except BaseException as cleanup:
            error.add_note(f"Private file cleanup also failed with {type(cleanup).__name__}.")
        raise
    else:
        await file_call(files.close)
