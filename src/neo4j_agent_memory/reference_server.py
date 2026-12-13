"""Three authenticated sync endpoints over a single, operator-owned Memory."""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import hmac
import json
import logging
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import tomllib
from typing import Any
from uuid import uuid4

try:
    import uvicorn
    from starlette.applications import Starlette
    from starlette.requests import Request
    from starlette.responses import JSONResponse, Response, StreamingResponse
    from starlette.routing import Route
except ImportError as exc:
    raise ImportError("Install neo4j-agent-memory[server] to run the reference server") from exc

from neo4j_agent_memory._slice_format import string as valid_identity
from neo4j_agent_memory.config import AgentsConfig, EmbeddingConfig, MemoryConfig
from neo4j_agent_memory.errors import ConfigError, ScopeError, VisibilityError
from neo4j_agent_memory.memory import Memory
from neo4j_agent_memory.remote import API_REVISION, LIBRARY_VERSION, VERSION_HEADER, PullRequest, RemoteInfo
from neo4j_agent_memory.schema import manager
from neo4j_agent_memory.scope import Grant, Principal, SessionContext

_LOG = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class _Token:
    digest: str
    principal: Principal
    grants: tuple[Grant, ...]
    team: str | None

    @property
    def users(self) -> tuple[str, ...]:
        return tuple(sorted({g.space[5:] for g in self.grants
                             if g.permission == "write" and g.space.startswith("user:")}))

    def session(self, origin: str) -> SessionContext:
        return SessionContext(session_id=uuid4().hex, user_id="", agent_id=self.principal.id, team_id=self.team,
                              origin=origin, principal=self.principal, grants=self.grants)


def _load_tokens(path: Path) -> list[_Token]:
    """Validate the entire file. Suppress config contents even on parse errors."""
    try:
        with path.open("rb") as file:
            data = tomllib.load(file)
        if set(data) - {"tokens"} or not isinstance(data.get("tokens", []), list):
            raise ValueError
    except (OSError, ValueError):
        raise ConfigError("Cannot read token file as a TOML list of tokens") from None

    tokens: list[_Token] = []
    for position, row in enumerate(data.get("tokens", []), 1):
        try:
            if not isinstance(row, dict) or set(row) - {"hash", "principal", "grants", "team"}:
                raise ValueError
            if not re.fullmatch("sha256:[0-9a-f]{64}", row["hash"]):
                raise ValueError
            if any(t.digest == row["hash"] for t in tokens) or not isinstance(row["grants"], list):
                raise ValueError
            principal = Principal(**row["principal"])
            if principal.kind != "agent" or not valid_identity(principal.id):
                raise ValueError
            if "team" in row and not valid_identity(row["team"]):
                raise ValueError
            token = _Token(row["hash"], principal, tuple(Grant(**g) for g in row["grants"]), row.get("team"))
            token.session("store:validation")
        except (KeyError, TypeError, ValueError):
            raise ConfigError(f"Invalid token at position {position} in token file") from None
        tokens.append(token)
    return tokens


def _authenticate(tokens: list[_Token], request: Request) -> _Token | None:
    values = request.headers.getlist("authorization")
    if len(values) != 1:
        return None
    scheme, _, key = values[0].partition(" ")
    if scheme.casefold() != "bearer" or not key or any(c.isspace() for c in key):
        return None
    digest = "sha256:" + hashlib.sha256(key.encode()).hexdigest()
    match = None
    for token in tokens:
        if hmac.compare_digest(token.digest, digest):
            match = token
    return match


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"message": message}, status_code=status,
                        headers={"WWW-Authenticate": "Bearer"} if status == 401 else None)


async def _pull(session: Any, selection: PullRequest, audit: dict[str, Any]) -> Response:
    directory = TemporaryDirectory()
    path = Path(directory.name) / "slice.jsonl"
    try:
        info = await session.slices.export(users=selection.users, personal_vectors=selection.personal_vectors,
                                           pinned=selection.pinned, budget=selection.budget, path=path)
        audit.update(nodes=info.nodes, relationships=info.relationships, withdrawn=len(info.withdrawn))
    except BaseException:
        directory.cleanup()
        raise

    async def chunks():
        try:
            with path.open("rb") as file:
                while chunk := file.read(64 * 1024):
                    yield chunk
        finally:
            directory.cleanup()

    return StreamingResponse(chunks(), media_type="application/x-ndjson")


async def _push(memory: Memory, token: _Token, data: Any, audit: dict[str, Any]) -> Response:
    from neo4j_agent_memory import outbox

    if not isinstance(data, list):
        return _error(400, "Expected a list of journal entries")
    entries = []
    users = set()
    previous = 0
    for item in data:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str) or not item["id"].strip():
            return _error(400, "A journal entry needs an id to acknowledge")
        seq = item.get("seq")
        if type(seq) is int and seq > 0:
            if seq <= previous:
                return _error(400, "Journal entries must be in increasing sequence order")
            previous = seq
        try:
            entry = outbox.JournalEntry.from_dict(item)
        except (KeyError, TypeError, ValueError, OverflowError):
            # Replay acknowledges a malformed operation individually. Never
            # discard unexpected fields and turn it into a valid write.
            entries.append(item)
        else:
            entries.append(entry)
            user = entry.scope.get("user_id")
            if isinstance(user, str) and user:
                users.add(user)
    audit.update(entries=len(entries), users=sorted(users))
    # apply checks every entry's grants and constructs its own user-bound session.
    acks = await outbox.apply(memory, token.principal, token.grants, entries, team_id=token.team)
    audit.update(acks=dict(Counter(ack.result for ack in acks)))
    return JSONResponse([ack.to_dict() for ack in acks])


def create_app(memory: Memory, token_file: str | Path) -> Starlette:
    """Build an ASGI application. The caller sets up and closes the supplied memory."""
    if not memory.origin or not memory.config.agents.enabled:
        raise ConfigError("Set agents.enabled and call memory.setup() before creating the reference server")
    if memory.config.local.enabled:
        raise ConfigError("The reference server needs a workspace store")
    origin = memory.origin
    path = Path(token_file)
    _load_tokens(path)  # Refuse to start with a malformed configuration.

    async def dispatch(request: Request) -> Response:
        # Authenticate against a fresh, complete snapshot, including requests on
        # existing connections. Never fall back to stale grants on a failed read.
        try:
            tokens = await asyncio.to_thread(_load_tokens, path)
        except ConfigError:
            return _error(503, "Token configuration unavailable")
        token = _authenticate(tokens, request)
        if token is None:
            return _error(401, "Missing or invalid bearer token")
        try:
            session = memory.session(token.session(origin))
        except ScopeError:
            return _error(403, "Agent unavailable")
        if request.method == "HEAD":
            return _error(405, "Use GET for metadata")
        if request.method == "GET":
            # A reopened workspace may have a recorded model even when the
            # operator omitted it. Report the same schema as the slice header.
            record = await manager._read_record(memory.store)
            if (record is None or record.version != manager.CURRENT_VERSION
                    or record.draft is not None or not record.embedding_dimensions):
                return _error(503, "Workspace schema unavailable")
            info = RemoteInfo(LIBRARY_VERSION, API_REVISION, record.version, record.embedding_model,
                              record.embedding_dimensions, origin, token.principal.id, token.users)
            return JSONResponse(info.to_dict(), headers={VERSION_HEADER: LIBRARY_VERSION})
        operation = "pull" if request.url.path.endswith("/slices") else "push"
        audit = {"time": datetime.now(timezone.utc).isoformat(), "operation": operation, "agent": token.principal.id,
                 "users": ()}
        try:
            try:
                data = await request.json()
            except ValueError:
                return _error(400, "Invalid JSON")
            if operation == "push":
                return await _push(memory, token, data, audit)
            if not isinstance(data, dict):
                return _error(400, "Expected a slice request")
            # A client-supplied identity has no bearing on the token's session.
            # Keep all other unknown fields subject to strict request validation.
            data.pop("agent_id", None)
            try:
                selection = PullRequest.from_dict(data)
            except (ValueError, TypeError):
                return _error(400, "Invalid slice request")
            if "*" not in token.users and not set(selection.users).issubset(token.users):
                return _error(403, "User outside token grants")
            audit.update(users=selection.users)
            try:
                return await _pull(session, selection, audit)
            except ValueError:
                return _error(400, "Invalid slice request")
        except (VisibilityError, ScopeError):
            return _error(403, "Operation outside token grants")
        finally:
            _LOG.info("%s", json.dumps(audit))

    app = Starlette(routes=[
        Route("/v1/meta", dispatch, methods=["GET"]),
        Route("/v1/slices", dispatch, methods=["POST"]),
        Route("/v1/journal", dispatch, methods=["POST"]),
    ])
    app.router.redirect_slashes = False
    return app


async def _serve(args: argparse.Namespace) -> None:
    from neo4j_agent_memory.stores import Neo4jStore, RelateStore

    config = MemoryConfig(agents=AgentsConfig(enabled=True),
                          embedding=EmbeddingConfig(model=args.embedding_model, dimensions=args.embedding_dimensions))
    if args.relate:
        store = await RelateStore.open(args.relate)
    else:
        if not os.environ.get("NEO4J_PASSWORD"):
            raise ConfigError("Set NEO4J_PASSWORD for the Neo4j connection")
        store = Neo4jStore.connect(args.neo4j_uri, (os.getenv("NEO4J_USERNAME", "neo4j"), os.environ["NEO4J_PASSWORD"]),
                                   args.database)
    memory = Memory(store, config=config)
    try:
        await memory.setup()
        app = create_app(memory, args.token_file)
        await uvicorn.Server(uvicorn.Config(app, host=args.host, port=args.port, access_log=False)).serve()
    finally:
        await memory.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    store = parser.add_mutually_exclusive_group(required=True)
    store.add_argument("--relate", type=Path)
    store.add_argument("--neo4j-uri")
    parser.add_argument("--database", default="neo4j")
    parser.add_argument("--embedding-model")
    parser.add_argument("--embedding-dimensions", type=int, default=EmbeddingConfig().dimensions)
    parser.add_argument("--token-file", required=True, type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    asyncio.run(_serve(args))


if __name__ == "__main__":
    main()
