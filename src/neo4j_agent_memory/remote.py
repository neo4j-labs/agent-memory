"""Wire types shared by sync transports. No HTTP package is needed here."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, Sequence, runtime_checkable

if TYPE_CHECKING:
    from neo4j_agent_memory.outbox import JournalEntry
    from neo4j_agent_memory.slices import SliceBudget, SliceInfo

API_REVISION = "1.0"
LIBRARY_VERSION = version("neo4j-agent-memory")
VERSION_HEADER = "X-Agent-Memory-Version"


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
        if self.reason is not None and not isinstance(self.reason, str):
            raise ValueError("invalid acknowledgement reason")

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
