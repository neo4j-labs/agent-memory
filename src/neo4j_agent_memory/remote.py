"""Wire types shared by sync transports. No HTTP package is needed here."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Mapping, Protocol, Self, Sequence, runtime_checkable

from neo4j_agent_memory.scope import _literal_id

if TYPE_CHECKING:
    from neo4j_agent_memory.outbox import JournalEntry
    from neo4j_agent_memory.slices import SliceBudget, SliceInfo

API_REVISION = "1.0"
LIBRARY_VERSION = version("neo4j-agent-memory")
VERSION_HEADER = "X-Agent-Memory-Version"
MAX_JOURNAL_ENTRIES = 1_000
MAX_REQUEST_BYTES = 16 * 1024 * 1024


def _ids(name: str, values: Any) -> tuple[str, ...]:
    if not isinstance(values, (list, tuple)) or not all(isinstance(v, str) and v for v in values):
        raise ValueError(f"{name} must be an array of nonempty strings")
    return tuple(values)


@dataclass(frozen=True, slots=True)
class PullRequest:
    """Selection for an agent's next slice. Its authenticated key determines the agent."""

    users: tuple[str, ...] = ()
    personal_vectors: bool = False
    pinned: tuple[str, ...] = ()
    budget: SliceBudget | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "users", _ids("users", self.users))
        for user in self.users:
            _literal_id(user)
        object.__setattr__(self, "pinned", _ids("pinned", self.pinned))
        if not isinstance(self.personal_vectors, bool):
            raise ValueError("personal_vectors must be a boolean")
        if self.budget is not None:
            from neo4j_agent_memory.slices import SliceBudget

            if not isinstance(self.budget, SliceBudget):
                raise ValueError("budget must be a SliceBudget or None")

    def to_dict(self) -> dict[str, Any]:
        return {"users": list(self.users), "personal_vectors": self.personal_vectors,
                "pinned": list(self.pinned), "budget": asdict(self.budget) if self.budget is not None else None}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PullRequest:
        values = dict(data)
        if values.get("budget") is not None:
            from neo4j_agent_memory.slices import SliceBudget

            values["budget"] = SliceBudget(**values["budget"])
        return cls(**values)


@dataclass(frozen=True, slots=True)
class RemoteInfo:
    """Store metadata and authenticated agent binding. A wildcard user means every user."""

    library_version: str
    api_revision: str
    schema_version: int
    embedding_model: str | None
    embedding_dimensions: int
    origin: str
    agent_id: str
    users: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "users", _ids("users", self.users))
        for name in ("library_version", "api_revision", "origin", "agent_id"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError(f"{name} must be a nonempty string")
        _literal_id(self.agent_id)
        for user in self.users:
            if user != "*":  # Metadata may describe an explicit wildcard grant.
                _literal_id(user)
        for value in (self.schema_version, self.embedding_dimensions):
            if type(value) is not int or value <= 0:
                raise ValueError("expected a positive schema version and embedding dimensions")
        if self.embedding_model is not None and not isinstance(self.embedding_model, str):
            raise ValueError("embedding_model must be a string or None")

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "users": list(self.users)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RemoteInfo:
        # A newer minor release can add fields independently.
        return cls(**{name: data[name] for name in cls.__dataclass_fields__})


@dataclass(frozen=True, slots=True)
class JournalOperation:
    """The six protocol fields of one offline operation."""

    id: str
    seq: int
    op: str
    scope: dict[str, Any]
    args: dict[str, Any]
    created_at: datetime

    def to_dict(self) -> dict[str, Any]:
        """Return only the six allowed wire fields."""
        return dict(id=self.id, seq=self.seq, op=self.op, scope=self.scope, args=self.args,
                    created_at=self.created_at.isoformat())

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        """Reject injected acknowledgement state, provenance and invalid sequence numbers."""
        if set(data) != {"id", "seq", "op", "scope", "args", "created_at"}:
            raise ValueError("invalid journal entry fields")
        if any(not isinstance(data[k], str) or not data[k].strip() for k in ("id", "op", "created_at")):
            raise ValueError("invalid journal entry id, operation or time")
        if type(data["seq"]) is not int or data["seq"] < 1:
            raise ValueError("invalid journal sequence")
        if not all(isinstance(data[k], dict) for k in ("scope", "args")):
            raise ValueError("invalid journal arguments")
        created = datetime.fromisoformat(data["created_at"])
        if created.utcoffset() is None:
            raise ValueError("journal time must be timezone-aware")
        return cls(data["id"], data["seq"], data["op"], data["scope"], data["args"], created)


def journal_json(operation: JournalOperation) -> bytes:
    return json.dumps(operation.to_dict(), ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


class JournalRequestLimit(ValueError):
    """The encoded journal does not fit in a single transport request."""


class JournalSize:
    """Account for an ordered journal array without retaining its encoded entries."""

    def __init__(self) -> None:
        self._count = 0
        self._size = 2  # array brackets

    def append(self, operation: JournalOperation) -> bytes:
        if self._count >= MAX_JOURNAL_ENTRIES:
            raise JournalRequestLimit("too many journal entries in one request")
        part = journal_json(operation)
        size = self._size + len(part) + bool(self._count)
        if size > MAX_REQUEST_BYTES:
            raise JournalRequestLimit("journal request exceeds the byte limit")
        self._size = size
        self._count += 1
        return part


class JournalRequest:
    """Encode an ordered request using the planner's framing and limits."""

    def __init__(self) -> None:
        self._size = JournalSize()
        self._parts: list[bytes] = []

    def append(self, operation: JournalOperation) -> None:
        self._parts.append(self._size.append(operation))

    def encode(self) -> bytes:
        return b"[" + b",".join(self._parts) + b"]"


def journal_payload(entries: Sequence[JournalOperation]) -> bytes:
    if len(entries) > MAX_JOURNAL_ENTRIES:
        raise JournalRequestLimit("too many journal entries in one request")
    request = JournalRequest()
    for operation in entries:
        request.append(operation)
    return request.encode()


@dataclass(frozen=True, slots=True)
class Ack:
    """The server's decision on one journal entry."""

    entry_id: str
    result: Literal["applied", "duplicate", "rejected", "blocked"]
    reason: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.entry_id, str) or not self.entry_id:
            raise ValueError("missing entry id")
        if self.result not in ("applied", "duplicate", "rejected", "blocked"):
            raise ValueError("unknown acknowledgement result")
        if self.accepted:
            if self.reason is not None:
                raise ValueError("an accepted acknowledgement cannot have a reason")
        elif not isinstance(self.reason, str) or not self.reason:
            raise ValueError("a failed acknowledgement requires a reason")

    @property
    def accepted(self) -> bool:
        return self.result in ("applied", "duplicate")

    def to_dict(self) -> dict[str, str | None]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Ack:
        return cls(data["entry_id"], data["result"], data.get("reason"))


@runtime_checkable
class MemoryRemote(Protocol):
    """A remote service for identification, a full slice and ordered journal replay."""

    async def identify(self) -> RemoteInfo: ...

    async def pull(self, request: PullRequest, target: Path) -> SliceInfo: ...

    async def push(self, entries: Sequence[JournalEntry]) -> list[Ack]: ...
