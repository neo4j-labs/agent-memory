"""Optional hosted REST client and its environment-configured sync transport."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

try:
    import httpx
except ImportError as exc:
    raise ImportError("Install neo4j-agent-memory[nams] to use the HTTP client") from exc

from neo4j_agent_memory._hosted import HostedAPI, HostedReasoning, HostedShortTerm
from neo4j_agent_memory.errors import ConfigError
from neo4j_agent_memory.http_remote import _HTTP, _SyncRemote, _base_url, _bearer_key

if TYPE_CHECKING:
    from neo4j_agent_memory.api import MemoryAPI


def _credentials(endpoint: str | None, api_key: str | None) -> tuple[str, str]:
    if endpoint is None:
        endpoint = os.getenv("MEMORY_ENDPOINT")
    if not isinstance(endpoint, str) or not endpoint:
        raise ConfigError("Set MEMORY_ENDPOINT or pass endpoint")
    base = _base_url(endpoint, "MEMORY_ENDPOINT")
    if api_key is None:
        memory_key = os.getenv("MEMORY_API_KEY")
        nams_key = os.getenv("NAMS_API_KEY")
        if memory_key and nams_key and memory_key != nams_key:
            raise ConfigError("Conflicting MEMORY_API_KEY and NAMS_API_KEY")
        api_key = memory_key or nams_key
    return base, _bearer_key(api_key, "Set MEMORY_API_KEY or NAMS_API_KEY or pass api_key")


class NamsRemote(_SyncRemote):
    """The sync protocol over HTTP, for the reference server or a compatible service."""

    def __init__(self, endpoint: str | None = None, api_key: str | None = None, *,
                 transport: httpx.AsyncBaseTransport | None = None) -> None:
        super().__init__(*_credentials(endpoint, api_key), transport=transport)


class MemoryClient(_HTTP):
    """Asynchronous hosted REST client. Direct database connections use Memory."""

    def __init__(self, endpoint: str | None = None, api_key: str | None = None, *,
                 transport: httpx.AsyncBaseTransport | None = None, **legacy: Any) -> None:
        direct = {"uri", "auth", "username", "password", "database", "settings", "neo4j", "backend"}
        if (direct.intersection(legacy) or (endpoint is not None and not isinstance(endpoint, str))
                or (isinstance(endpoint, str) and endpoint.lower().startswith(("bolt:", "bolt+", "neo4j:", "neo4j+")))):
            raise ConfigError(
                "For direct database access 1.0 uses Memory over Neo4jStore. "
                "See docs/modules/ROOT/pages/how-to/migrate-from-0-8.adoc"
            )
        if legacy:
            raise TypeError(f"Unexpected MemoryClient argument {next(iter(legacy))!r}")
        super().__init__(*_credentials(endpoint, api_key), transport=transport)
        self.short_term = HostedShortTerm(self)
        self.reasoning = HostedReasoning(self)

    def api(self) -> MemoryAPI:
        """Return a conversation-scoped view for adapters. Unavailable routes raise NotImplementedError."""
        return HostedAPI(self)
