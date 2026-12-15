"""Scope: whose memory a read or write is about (DESIGN.md section 6.1)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from neo4j_agent_memory.errors import ConfigError, ScopeError, VisibilityError

if TYPE_CHECKING:
    from neo4j_agent_memory.config import MemoryConfig


@dataclass(frozen=True, slots=True)
class Scope:
    """A required argument on every read and write.

    `user_id` is NAMS's per-user partition; an empty string means shared, and
    shared items are stored with no `userId` at all, as NAMS stores them.
    The workspace is chosen by which database the store points at;
    `workspace_id` is also written where NAMS writes it.
    """

    user_id: str
    conversation_id: str | None = None
    workspace_id: str | None = None
    agent_id: str | None = None
    team_id: str | None = None
    _wide: Literal["agent", "workspace"] | None = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.user_id, str):
            raise TypeError(f"Scope.user_id must be a string ('' for shared), got {type(self.user_id).__name__}")
        _literal_id(self.user_id)
        for name in ("conversation_id", "workspace_id"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError(f"Scope.{name} must be a non-empty string or None, got {value!r}")

        for name in ("agent_id", "team_id"):
            value = getattr(self, name)
            if value is not None:
                _string("Scope." + name, value)
                _literal_id(value)

    @classmethod
    def agent(cls, agent_id: str) -> Scope:
        """Read across the agent's runs. The empty string selects Unassigned."""
        _string("agent_id", agent_id, empty=True)
        _literal_id(agent_id)
        scope = cls("")
        object.__setattr__(scope, "_wide", "agent")
        object.__setattr__(scope, "agent_id", agent_id)
        return scope

    @classmethod
    def workspace(cls) -> Scope:
        """Read across the workspace as a workbench member."""
        scope = cls("")
        object.__setattr__(scope, "_wide", "workspace")
        return scope

    @property
    def shared(self) -> bool:
        return self.user_id == "" and self._wide is None

    def _check_enabled(self, config: MemoryConfig) -> None:
        if not config.agents.enabled and (self.agent_id is not None or self.team_id is not None or self._wide):
            raise ConfigError("agent_id, team_id and wide scopes require agents.enabled")

    def _check_write(self, config: MemoryConfig) -> None:
        self._check_enabled(config)
        if self._wide:
            raise VisibilityError("a wide scope cannot write memory")

    def _statement_space(self, config: MemoryConfig, level: str | None, *, preference: bool = False) -> str:
        """Derive the single destination for an explicit statement. No caller supplies a key."""
        self._check_write(config)
        if not config.agents.enabled:
            if level is not None:
                raise ConfigError("level requires agents.enabled")
            return "user:" + self.user_id if self.user_id else "org:"
        if level not in (None, "personal", "agent", "team", "workspace"):
            raise ValueError("level must be personal, agent, team, workspace or None")
        if level == "workspace" or (level is None and self.shared):
            if not config.curation.direct_writes:
                raise VisibilityError("workspace statements require curation.direct_writes")
            return "org:"
        if not self.user_id:
            raise VisibilityError("cannot write a statement without a user or at the workspace level")
        if level == "agent":
            if preference:
                raise ValueError("an agent-level preference is not allowed")
            if not self.agent_id:
                raise ScopeError("agent level requires a scope with agent_id")
            return "agent:" + self.agent_id
        if level == "team":
            if not self.team_id:
                raise ScopeError("team level requires a scope with team_id")
            return "team:" + self.team_id
        return "user:" + self.user_id

    def _statement_properties(self, space: str) -> dict[str, Any]:
        """Agent writes bind visibility to the user. Team writes record the user only for erasure."""
        if space == "org:":
            # Callers use this branch only in the workbench. Preserve shared
            # statements from the default configuration without an extra mark.
            return {"space": space, "curated": True}
        if space.startswith("agent:"):
            return {"space": space, "agentId": self.agent_id or "", "boundUserId": self.user_id}
        if space.startswith("team:"):
            return {"space": space, "teamId": self.team_id or "", "forUserId": self.user_id}
        return {}

    def params(self) -> dict[str, Any]:
        """Query parameters under the stored (camelCase) names."""
        return {
            "userId": self.user_id or None,
            "conversationId": self.conversation_id,
            "workspaceId": self.workspace_id,
            **({"agentId": self.agent_id} if self.agent_id is not None else {}),
            **({"teamId": self.team_id} if self.team_id is not None else {}),
            **({"wide": self._wide} if self._wide else {}),
        }


def _literal_id(value: object) -> None:
    """Reserve the wildcard for grant patterns. Optional ids may be absent."""
    if isinstance(value, str) and "*" in value:
        raise ValueError("an id cannot contain '*'")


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
        if self.kind == "agent":
            _literal_id(self.id)


def _validate_space(space: str) -> None:
    """Only the first colon separates the kind. A value may itself contain colons."""
    _string("space", space)
    kind, sep, value = space.partition(":")
    if (not sep or kind not in {"user", "agent", "team", "org"}
            or (kind == "org" and value) or (kind in {"user", "team"} and not value)):
        raise ValueError("expected a space key or user:*, agent:* or team:*")
    if value != "*":
        _literal_id(value)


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
            _string("Grant.part", self.part, choices=("runs", "numbers"))
            if self.permission != "read" or not self.space.startswith("user:"):
                raise ValueError("Grant.part applies only to read grants on user spaces")
        _validate_space(self.space)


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
        for identifier in (self.user_id, self.agent_id, self.team_id):
            _literal_id(identifier)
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
    _agents_enabled: bool = field(repr=False)
    # Populated on the copy dispatched for one call, never on the session.
    _retired: frozenset[str] | None = field(default=None, repr=False)
