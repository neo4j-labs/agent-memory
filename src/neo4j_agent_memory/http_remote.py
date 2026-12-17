"""Optional asynchronous HTTP transport for syncing local stores."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Any, AsyncIterator, Sequence
from urllib.parse import urlsplit

try:
    import httpx
except ImportError as exc:
    raise ImportError("Install neo4j-agent-memory[sync] to use HttpRemote") from exc

from neo4j_agent_memory._file_io import file_call, finish
from neo4j_agent_memory.errors import ConfigError, LocalStoreError, RemoteError
from neo4j_agent_memory.remote import (
    API_REVISION, LIBRARY_VERSION, VERSION_HEADER, Ack, JournalRequestLimit, PullRequest, RemoteInfo, journal_payload,
)

if TYPE_CHECKING:
    from neo4j_agent_memory.outbox import JournalEntry
    from neo4j_agent_memory.slices import SliceInfo


def _json(response: httpx.Response) -> Any:
    try:
        return response.json()
    except ValueError:
        raise RemoteError("The server did not return JSON", status=response.status_code) from None


def _base_url(endpoint: str, name: str = "endpoint") -> str:
    if not isinstance(endpoint, str) or not endpoint:
        raise ConfigError(f"{name} must be a nonempty HTTP(S) base URL")
    try:
        url = urlsplit(endpoint)
        url.port  # force port validation before constructing the client
    except ValueError:
        raise ConfigError(f"{name} must be a valid HTTP(S) URL") from None
    if url.scheme not in ("http", "https") or not url.hostname or url.username is not None or url.query or url.fragment:
        raise ConfigError(f"{name} must be an HTTP(S) base URL without credentials, query or fragment")
    base = endpoint.rstrip("/")
    return (base if base.endswith("/v1") else base + "/v1") + "/"


def _bearer_key(api_key: str | None, error: str) -> str:
    if not isinstance(api_key, str) or not api_key or not api_key.isascii() or not api_key.isprintable() or " " in api_key:
        raise ConfigError(error)
    return api_key


class _HTTP:
    """A client owns its connection pool. Bearer credentials stay on the configured origin."""

    def __init__(self, base_url: str, api_key: str, *, transport: httpx.AsyncBaseTransport | None,
                 trust_env: bool = True) -> None:
        self._key = api_key
        self._client = httpx.AsyncClient(base_url=base_url, transport=transport, follow_redirects=False,
                                         trust_env=trust_env,
                                         headers={"Authorization": "Bearer " + api_key, VERSION_HEADER: LIBRARY_VERSION})

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info: Any) -> None:
        await self.close()

    async def close(self) -> None:
        await self._client.aclose()

    @asynccontextmanager
    async def _response(self, method: str, path: str, **kwargs: Any) -> AsyncIterator[httpx.Response]:
        try:
            async with self._client.stream(method, path, **kwargs) as response:
                if not response.is_success:
                    await response.aread()
                    try:
                        body = response.json()
                    except ValueError:
                        body = response.text
                    if isinstance(body, dict):
                        body = body.get("message") or body.get("detail") or body.get("error")
                    message = str(body or response.reason_phrase).replace(self._key, "<redacted>")
                    if response.status_code in (401, 403):
                        message = f"{response.reason_phrase}: {message}"
                    raise RemoteError(message, status=response.status_code)
                yield response
        except httpx.HTTPError as exc:
            raise RemoteError(f"HTTP transport failed ({type(exc).__name__})") from None

    async def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        async with self._response(method, path, **kwargs) as response:
            await response.aread()
            return _json(response) if response.content else None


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


class _SyncRemote(_HTTP):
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

    async def pull(self, request: PullRequest, target: Path) -> SliceInfo:
        from neo4j_agent_memory.slices import read_info

        if not self._identified:
            await self.identify()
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
        if not self._identified:
            await self.identify()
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


class HttpRemote(_SyncRemote):
    """Sync a local store over HTTP using an explicit endpoint and bearer key."""

    def __init__(self, endpoint: str, api_key: str, *, transport: httpx.AsyncBaseTransport | None = None) -> None:
        base = _base_url(endpoint)
        key = _bearer_key(api_key, "api_key must be a nonempty printable ASCII token without spaces")
        # HTTPX proxy discovery would otherwise enumerate the entire environment.
        super().__init__(base, key, transport=transport, trust_env=False)
