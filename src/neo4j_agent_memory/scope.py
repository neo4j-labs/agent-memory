"""Scope: whose memory a read or write is about (DESIGN.md section 6.1)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass(frozen=True, slots=True)
class Scope:
    """A required argument on every read and write.

    `user_id` is NAMS's per-user partition; an empty string means shared, and
    shared items are stored with no `userId` at all, as NAMS stores them.
    The workspace is chosen by which database the store points at;
    `workspace_id` is also written where NAMS writes it. `namespace` is
    reserved for procedural memory (DESIGN.md section 8); no query filters on
    it yet, so a Scope with one is refused rather than ignored.
    """

    user_id: str
    conversation_id: str | None = None
    workspace_id: str | None = None
    namespace: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.user_id, str):
            raise TypeError(f"Scope.user_id must be a string ('' for shared), got {type(self.user_id).__name__}")
        for name in ("conversation_id", "workspace_id", "namespace"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError(f"Scope.{name} must be a non-empty string or None, got {value!r}")
        if self.namespace is not None:
            raise ValueError("Scope.namespace is not enforced by any query yet (it comes with procedural memory); leave it None")

    @property
    def shared(self) -> bool:
        return self.user_id == ""

    def params(self) -> dict[str, Any]:
        """Query parameters under the stored (camelCase) names."""
        return {
            "userId": self.user_id or None,
            "conversationId": self.conversation_id,
            "workspaceId": self.workspace_id,
        }


def _string(name: str, value: str, *, empty: bool = False, choices: tuple[str, ...] = ()) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if not empty and not value:
        raise ValueError(f"{name} must not be empty")
    if choices and value not in choices:
        raise ValueError(f"{name} must be one of {choices}")


@dataclass(frozen=True, slots=True)
class Principal:
    """The person or program identified by the application."""

    id: str
    kind: Literal["human", "agent", "system"]

    def __post_init__(self) -> None:
        _string("Principal.id", self.id)
        _string("Principal.kind", self.kind, choices=("human", "agent", "system"))


@dataclass(frozen=True, slots=True)
class Grant:
    """A permission the application assigns to this principal in one space or pattern."""

    space: str
    permission: Literal["read", "write", "forget", "share"]
    part: str | None = None

    def __post_init__(self) -> None:
        _string("Grant.space", self.space)
        _string("Grant.permission", self.permission, choices=("read", "write", "forget", "share"))
        if self.part is not None:
            _string("Grant.part", self.part)


@dataclass(frozen=True, slots=True)
class SessionContext:
    """Identity, conversation and grants supplied by the application, never by the model."""

    session_id: str
    user_id: str
    agent_id: str
    origin: str
    principal: Principal
    grants: tuple[Grant, ...] = ()
    team_id: str | None = None
    consent: Literal["explicit", "implicit", "terms", "none"] | None = None

    def __post_init__(self) -> None:
        _string("session_id", self.session_id)
        _string("user_id", self.user_id, empty=True)
        _string("agent_id", self.agent_id, empty=True)
        _string("origin", self.origin)
        if not isinstance(self.principal, Principal):
            raise TypeError("principal must be a Principal")
        if self.principal.kind == "agent" and self.principal.id != self.agent_id:
            raise ValueError("an agent principal's id must equal agent_id")
        if not isinstance(self.grants, (tuple, list)) or not all(isinstance(g, Grant) for g in self.grants):
            raise TypeError("grants must be a tuple or list of Grant objects")
        object.__setattr__(self, "grants", tuple(dict.fromkeys(self.grants)))
        if self.team_id is not None:
            _string("team_id", self.team_id)
        if self.consent is not None:
            _string("consent", self.consent, choices=("explicit", "implicit", "terms", "none"))


@dataclass(frozen=True, slots=True, kw_only=True)
class _SessionScope(Scope):
    """Carry the binding with this call only, even when sessions share one Memory."""

    _session: SessionContext = field(repr=False)
