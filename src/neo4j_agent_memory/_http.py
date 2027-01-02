"""HTTP plumbing shared by the sync transport and the hosted client."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, AsyncIterator
from urllib.parse import urlsplit

import httpx

from neo4j_agent_memory.errors import ConfigError, RemoteError
from neo4j_agent_memory.remote import LIBRARY_VERSION, VERSION_HEADER


def _json(response: httpx.Response) -> Any:
    try:
        return response.json()
    except ValueError:
        raise RemoteError("The server did not return JSON", status=response.status_code) from None


def _base_url(endpoint: object, name: str = "endpoint") -> str:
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
