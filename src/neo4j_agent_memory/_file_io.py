"""File operations that must finish before their caller releases a resource."""

from __future__ import annotations

import asyncio
from typing import Callable, ParamSpec, TypeVar

P = ParamSpec("P")
T = TypeVar("T")


async def file_call(call: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs) -> T:
    """Cancellation cannot stop a worker. Wait before closing its file or removing its directory."""
    worker = asyncio.create_task(asyncio.to_thread(call, *args, **kwargs))
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        await worker
        raise
