"""Optional asynchronous HTTP transport for syncing local stores."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Sequence

try:
    import httpx
except ImportError as exc:
    raise ImportError("Install neo4j-agent-memory[sync] to use HttpRemote") from exc

from neo4j_agent_memory._file_io import file_call, finish
from neo4j_agent_memory._http import _HTTP, _base_url, _bearer_key
from neo4j_agent_memory.errors import LocalStoreError, RemoteError
from neo4j_agent_memory.remote import (
    API_REVISION, Ack, JournalRequestLimit, PullRequest, RemoteInfo, journal_payload,
)

if TYPE_CHECKING:
    from neo4j_agent_memory.outbox import JournalEntry
    from neo4j_agent_memory.slices import SliceInfo


@asynccontextmanager
async def _download_file(directory: Path):
    opening = asyncio.create_task(asyncio.to_thread(NamedTemporaryFile, dir=directory, delete=False))
    try:
        yield await finish(opening)
    finally:
        # Even when finish re-raises cancellation, the completed task owns the open file.
        file = opening.result()
        try:
            if not file.closed:
                await file_call(file.close)
        finally:
            await file_call(Path(file.name).unlink, missing_ok=True)


class SyncRemote(_HTTP):
    """The sync protocol over HTTP, for the reference server or a compatible service."""

    # Only remember protocol compatibility. Never reuse metadata or grants.
    _identified = False

    async def identify(self) -> RemoteInfo:
        self._identified = False
        data = await self._request("GET", "meta")
        try:
            info = RemoteInfo.from_dict(data)
        except (ValueError, KeyError, TypeError):
            raise RemoteError("Invalid metadata from the server") from None
        if info.api_revision.removeprefix("v").partition(".")[0] != API_REVISION.partition(".")[0]:
            raise RemoteError(f"Unsupported API revision {info.api_revision!r}")
        self._identified = True
        return info

    async def _handshake(self) -> None:
        """Check the API revision before the first transfer."""
        if not self._identified:
            await self.identify()

    async def pull(self, request: PullRequest, target: Path) -> SliceInfo:
        from neo4j_agent_memory.slices import read_info

        await self._handshake()
        target = Path(target)
        async with self._response("POST", "slices", json=request.to_dict()) as response:
            async with _download_file(target.parent) as file:
                temporary = Path(file.name)
                async for chunk in response.aiter_bytes(chunk_size=64 * 1024):
                    await file_call(file.write, chunk)
                await file_call(file.close)
                try:
                    info = await file_call(read_info, temporary)
                except LocalStoreError:
                    raise RemoteError("Invalid or incomplete slice from the server") from None
                await file_call(os.replace, temporary, target)
                return info

    async def push(self, entries: Sequence[JournalEntry]) -> list[Ack]:
        if any(b.seq <= a.seq for a, b in zip(entries, entries[1:])):
            raise ValueError("journal entries must be in increasing seq order")
        try:
            body = journal_payload(entries)
        except JournalRequestLimit as error:
            raise RemoteError(str(error), status=413) from None
        await self._handshake()
        data = await self._request("POST", "journal", content=body, headers={"Content-Type": "application/json"})
        try:
            if not isinstance(data, list):
                raise ValueError
            acks = [Ack.from_dict(item) for item in data]
        except (TypeError, ValueError, KeyError):
            raise RemoteError("Invalid journal acknowledgements") from None
        if [ack.entry_id for ack in acks] != [entry.id for entry in entries]:
            raise RemoteError("Journal acknowledgements did not match the entries in order")
        return acks


class HttpRemote(SyncRemote):
    """Sync a local store over HTTP using an explicit endpoint and bearer key."""

    def __init__(self, endpoint: str, api_key: str, *, transport: httpx.AsyncBaseTransport | None = None) -> None:
        base = _base_url(endpoint)
        key = _bearer_key(api_key, "api_key must be a nonempty printable ASCII token without spaces")
        # HTTPX proxy discovery would otherwise enumerate the entire environment.
        super().__init__(base, key, transport=transport, trust_env=False)
