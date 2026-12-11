"""Lifecycle helpers for MCP servers running over stdio.

When an MCP client crashes or is killed without closing its end of the stdio
pipe, a directly spawned server can be reparented to ``init``/``launchd`` and
keep holding its Neo4j connection, file handles, and memory. The watchdog in
this module detects that parent transition and cancels the server so its
lifespan can release resources.

The watchdog is only meaningful for stdio. Network transports are intended to
outlive their starter. Wrapper processes such as ``uvx`` can change parent
relationships, so stdio EOF remains the primary lifecycle signal.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import os
import signal
import sys
from collections.abc import Awaitable, Iterator
from typing import Any

logger = logging.getLogger(__name__)


def _is_windows() -> bool:
    return sys.platform == "win32"


async def _parent_death_loop(poll_interval: float) -> None:
    """Return when a direct parent exits and the process is reparented to PID 0/1.

    Starting under PID 0/1 is not itself evidence of orphaning: containers and
    service managers commonly use that arrangement. In that case the watcher
    stays dormant because there is no safe parent transition to detect.

    Args:
        poll_interval: Seconds between parent-process checks. Must be positive.
    """
    initial_ppid = os.getppid()
    logger.debug("MCP parent-death watcher started (initial ppid=%d)", initial_ppid)
    if initial_ppid in (0, 1):
        logger.debug("MCP parent-death watcher disabled: initial ppid=%d", initial_ppid)
        await asyncio.Future()
        return

    while True:
        await asyncio.sleep(poll_interval)
        ppid = os.getppid()
        if ppid != initial_ppid and ppid in (0, 1):
            logger.warning(
                "MCP parent process exited (ppid=%d); initiating self-termination",
                ppid,
            )
            return


@contextlib.contextmanager
def _cancel_signal_handlers(
    loop: asyncio.AbstractEventLoop,
    target: asyncio.Task[None],
) -> Iterator[None]:
    """Cancel ``target`` on termination signals and restore prior handlers afterward.

    Args:
        loop: Event loop on which to install the handlers.
        target: Server task to cancel on SIGTERM, SIGHUP, or SIGPIPE.
    """
    installed: list[signal.Signals] = []
    # Signal handlers are an interpreter boundary with a platform-dependent shape.
    previous: dict[signal.Signals, Any] = {}
    if not _is_windows():
        for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGPIPE):
            try:
                previous[sig] = signal.getsignal(sig)
                loop.add_signal_handler(sig, target.cancel)
            except (NotImplementedError, RuntimeError, ValueError):
                # Subinterpreters and non-main threads may reject signal handlers.
                previous.pop(sig, None)
                logger.debug("Could not install handler for signal %s", sig)
            else:
                installed.append(sig)

    try:
        yield
    finally:
        for sig in reversed(installed):
            try:
                loop.remove_signal_handler(sig)
                signal.signal(sig, previous[sig])
            except (NotImplementedError, RuntimeError, ValueError):
                logger.debug("Could not restore handler for signal %s", sig)


async def run_with_watchdog(
    server_coro: Awaitable[None],
    *,
    poll_interval: float = 5.0,
    install_signals: bool = True,
) -> None:
    """Run a stdio server alongside a parent-death watchdog.

    Normal server completion and signal-triggered cancellation return cleanly.
    Server exceptions propagate. Parent death cancels the server so its lifespan
    can clean up. Windows uses the server coroutine unchanged.

    Args:
        server_coro: Stdio server coroutine to run.
        poll_interval: Seconds between parent checks; finite and greater than 0.
        install_signals: Whether to temporarily cancel the server on
            SIGTERM/SIGHUP/SIGPIPE, restoring the previous handlers afterward.

    Raises:
        ValueError: If ``poll_interval`` is not finite and greater than 0.
    """
    if not math.isfinite(poll_interval) or poll_interval <= 0:
        raise ValueError("poll_interval must be finite and greater than 0")
    if _is_windows():
        await server_coro
        return

    server_task = asyncio.create_task(_await(server_coro), name="mcp-server")
    watchdog_task = asyncio.create_task(
        _parent_death_loop(poll_interval), name="mcp-parent-death-watchdog"
    )
    loop = asyncio.get_running_loop()

    try:
        signal_context = (
            _cancel_signal_handlers(loop, server_task)
            if install_signals
            else contextlib.nullcontext()
        )
        with signal_context:
            done, _ = await asyncio.wait(
                {server_task, watchdog_task},
                return_when=asyncio.FIRST_COMPLETED,
            )

        if server_task in done:
            if server_task.cancelled():
                return
            server_task.result()
            return

        logger.info("MCP server self-terminated: parent process is gone")
    finally:
        for task in (server_task, watchdog_task):
            if not task.done():
                task.cancel()
        await asyncio.gather(server_task, watchdog_task, return_exceptions=True)


async def _await(coro: Awaitable[None]) -> None:
    """Adapt a generic Awaitable to the coroutine accepted by ``create_task``."""
    await coro
