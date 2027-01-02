"""Plumbing more than one notebook uses: hosting an ASGI application on the notebook's
own event loop, searching stored properties for text, and printing refusals. None of it
makes the calls the notebooks teach."""

from __future__ import annotations

import asyncio
import contextlib
import socket
from typing import Any, Awaitable, Iterable, Iterator, Mapping, Sequence

from neo4j_agent_memory import AgentMemoryError


class LoopbackServer:
    """Serve an ASGI application on 127.0.0.1, on a port the system picks, as a task on the
    running event loop (a Jupyter kernel's included), so later cells can call it.

    `endpoint` is the base URL while it runs and `None` otherwise; it is not printed. `stop()` may
    be called any number of times; `start()` after `stop()` serves again on a new port."""

    def __init__(self, app: Any) -> None:
        self.app = app
        self.endpoint: str | None = None
        self._server: Any = None
        self._task: asyncio.Task | None = None
        self._socket: socket.socket | None = None

    async def start(self, *, timeout: float = 10.0) -> None:
        import uvicorn

        class _Server(uvicorn.Server):
            def capture_signals(self):  # leave the kernel's own interrupt handling alone
                return contextlib.nullcontext()

        await self.stop()
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(("127.0.0.1", 0))
        config = uvicorn.Config(self.app, log_level="warning", access_log=False, lifespan="off")
        server = _Server(config)
        task = asyncio.create_task(server.serve(sockets=[sock]))
        self._server, self._task, self._socket = server, task, sock
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        try:
            while not server.started:
                if task.done():
                    task.result()
                    raise RuntimeError("the server stopped before it started")
                if loop.time() > deadline:
                    raise TimeoutError("the server did not start")
                await asyncio.sleep(0.02)
        except BaseException:  # a failure or a cancellation before the server is ready
            await self.stop()
            raise
        self.endpoint = f"http://127.0.0.1:{sock.getsockname()[1]}"

    async def stop(self) -> None:
        server, task, sock = self._server, self._task, self._socket
        self._server = self._task = self._socket = None
        self.endpoint = None
        if server is not None:
            server.should_exit = True
        try:
            if task is not None:
                try:
                    await task
                except asyncio.CancelledError:
                    current = asyncio.current_task()
                    if current is not None and current.cancelling():
                        raise  # the caller was cancelled, not only the server task
        finally:
            if sock is not None:
                sock.close()


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _strings(item)
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _strings(item)


def _names(row: Mapping[str, Any], needle: str) -> bool:
    needle = needle.lower()
    return any(needle in text.lower() for text in _strings(row["props"]))


def find_text(rows: Sequence[Mapping[str, Any]], needles: Iterable[str]) -> dict[str, int]:
    """For rows of `MATCH (n) RETURN labels(n) AS labels, properties(n) AS props`: for each
    needle, the number of nodes with a string property (or a string inside a list or map
    property) that contains it, ignoring case. Vectors, numbers and dates are skipped."""
    return {needle: sum(1 for row in rows if _names(row, needle)) for needle in needles}


async def refused(label: str, call: Awaitable[Any], *, hide: Sequence[str] = ()) -> AgentMemoryError | None:
    """Await `call`. When the library refuses it, print `<label>: refused, <Type>: <message>`
    (each string in `hide` shown as `<id>`) and return the error; otherwise print
    `<label>: allowed` and return None."""
    try:
        await call
    except AgentMemoryError as error:
        message = str(error)
        for text in hide:
            message = message.replace(text, "<id>")
        print(f"{label}: refused, {type(error).__name__}: {message}")
        return error
    print(f"{label}: allowed")
    return None
