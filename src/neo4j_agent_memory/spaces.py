"""Session permissions and the readable spaces shared by all read paths (ADR 0287)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, AbstractSet

from neo4j_agent_memory.errors import ConfigError, ScopeError, VisibilityError
from neo4j_agent_memory.scope import Grant, Scope, SessionContext, _SessionScope, _literal_id, _string, _validate_space

if TYPE_CHECKING:
    from neo4j_agent_memory.session import MemorySession
    from neo4j_agent_memory.stores.base import GraphStore


@dataclass(frozen=True, slots=True)
class ReadableSpace:
    """An exact key or pattern, its readable part and the users whose bound items it includes."""

    space: str
    part: str | None
    bound_to: tuple[str, ...] = ()


def sole_supporting_user(users: AbstractSet[str | None]) -> str | None:
    """Bind an agent item only when its evidence identifies a single user."""
    return next(iter(users)) if len(users) == 1 else None


def _access(spaces: tuple[ReadableSpace, ...], space: str):
    return next((s for s in spaces if s.part is None and
                 s.space in (space, space.partition(":")[0] + ":*")), None)


async def _check_agents(store: GraphStore, agent: str | None, spaces: tuple[ReadableSpace, ...] = ()) -> frozenset[str]:
    """Check the acting agent even without a grant. Wildcards retain review access."""
    from neo4j_agent_memory.queries import RETIRED_AGENTS

    ids = {s.space[6:] for s in spaces if s.space.startswith("agent:") and s.space not in ("agent:", "agent:*")}
    if agent:
        ids.add(agent)
    if not ids:
        return frozenset()
    rows = await store.read(RETIRED_AGENTS, {"agentIds": sorted(ids)})
    retired = frozenset(row["id"] for row in rows)
    if agent in retired:
        raise ScopeError("the agent is retired")
    return retired


def _key(kind: str, identifier: str) -> str:
    _string(kind, identifier, empty=kind == "agent")
    _literal_id(identifier)
    return f"{kind}:{identifier}"


def _team(team: str | None) -> tuple[Grant, ...]:
    return () if team is None else (Grant(_key("team", team), "read"),)


def grants_org_read() -> tuple[Grant, ...]:
    """Read the workspace's shared memory."""
    return (Grant("org:", "read"),)


def grants_user(user: str, team: str | None = None) -> tuple[Grant, ...]:
    """A user's personal session, optionally reading a team."""
    space = _key("user", user)
    return (Grant(space, "write"), Grant(space, "forget"), *grants_org_read(), *_team(team))


def grants_user_agent(user: str, agent: str, team: str | None = None) -> tuple[Grant, ...]:
    """An agent serving one end user."""
    space = _key("user", user)
    return (Grant(space, "write"), Grant(space, "forget"), Grant(_key("agent", agent), "write"),
            *grants_org_read(), *_team(team))


def grants_agent_wide(agent: str, team: str | None = None) -> tuple[Grant, ...]:
    """The agent's wide read, with run numbers only."""
    return (Grant(_key("agent", agent), "read"), Grant("user:*", "read", "numbers"),
            *grants_org_read(), *_team(team))


def grants_workspace() -> tuple[Grant, ...]:
    """Workbench member. Can review shared memory and see runs across users."""
    return (
        Grant("user:*", "read", "runs"), Grant("agent:*", "read"), Grant("org:", "read"),
        Grant("org:", "share"), Grant("user:*", "share"), Grant("agent:*", "forget"),
        Grant("agent:*", "share"), Grant("team:*", "read"), Grant("team:*", "share"),
        Grant("team:*", "forget"),
    )


def grant_admin() -> tuple[Grant, ...]:
    """The administrator's direct workspace write permission."""
    return (Grant("org:", "write"),)


def grants_workspace_admin() -> tuple[Grant, ...]:
    """Workbench member with workspace write and forget permissions."""
    return (*grants_workspace(), *grant_admin(), Grant("org:", "forget"))


def grants_team_writer(team: str) -> tuple[Grant, ...]:
    """Write to one team. Combine with the caller's other grants."""
    return (Grant(_key("team", team), "write"),)


def _allows(context: SessionContext, permission: str, space: str) -> bool:
    pattern = space.partition(":")[0] + ":*"
    return any(
        g.space in (space, pattern)
        and (g.permission == permission or (permission == "read" and g.permission == "write"))
        for g in context.grants
    )


def check(session: MemorySession | SessionContext | _SessionScope, permission: str, space: str) -> None:
    """Raise VisibilityError for a missing permission. A read may still have a restricted part."""
    if isinstance(session, _SessionScope):
        context = session._session
    elif isinstance(session, SessionContext):
        context = session
    else:
        context = session._context
    _check(context, permission, space, from_record=False)


def _check_record(scope: _SessionScope, permission: str, space: str) -> None:
    """The store supplied this key. A wildcard grant does not name its members."""
    _check(scope._session, permission, space, from_record=True)


def _check(context: SessionContext, permission: str, space: str, *, from_record: bool) -> None:
    _validate_space(space)
    _string("permission", permission, choices=("read", "write", "forget", "share"))
    if not _allows(context, permission, space):
        kind, _, key = space.partition(":")
        known = (not from_record or kind == "org"
                 or key == getattr(context, kind + "_id")
                 or any(grant.space == space for grant in context.grants))
        raise VisibilityError(f"{permission} permission required on {kind} space",
                              permission=permission, space=space if known else kind)


def _program(scope: Scope) -> tuple[Grant, ...]:
    if scope._wide == "workspace":
        return grants_workspace()
    if scope._wide == "agent":
        return grants_agent_wide(scope.agent_id)
    if scope.shared:
        return grants_org_read()
    if scope.agent_id is not None:
        return grants_user_agent(scope.user_id, scope.agent_id, scope.team_id)
    return grants_user(scope.user_id, scope.team_id)


# At one key, a full read subsumes a run read, which subsumes a numbers read.
_PARTS = ("numbers", "runs", None)


def _readable(grants: tuple[Grant, ...]) -> tuple[ReadableSpace, ...]:
    parts: dict[str, str | None] = {}
    for grant in grants:
        if grant.permission in ("read", "write"):
            if grant.space not in parts or _PARTS.index(grant.part) > _PARTS.index(parts[grant.space]):
                parts[grant.space] = grant.part
    bound = tuple(key[5:] for key, part in parts.items() if key.startswith("user:") and part != "numbers")
    if "*" in bound:
        bound = ("*",)
    result = []
    for key, part in parts.items():
        kind, _, value = key.partition(":")
        pattern = kind + ":*"
        if value != "*" and pattern in parts and _PARTS.index(parts[pattern]) >= _PARTS.index(part):
            continue
        result.append(ReadableSpace(key, part, bound if kind == "agent" else ()))
    return tuple(result)


def _agent_wide(context: SessionContext) -> bool:
    """A finite list of user grants never confers access to the agent's own records."""
    return any(s.space == "user:*" for s in _readable(context.grants))


def readable(caller: MemorySession | Scope, *, enabled: bool = True) -> tuple[ReadableSpace, ...]:
    """Describe what a session or a trusted scope can read, without querying the store.

    Sessions take the switch from their memory. For a program scope use enabled=False
    when agents are off. In that mode calls operate on exactly one legacy partition.
    """
    if not isinstance(caller, Scope):
        caller = caller._scope
    if isinstance(caller, _SessionScope):
        enabled = caller._agents_enabled
        grants = caller._session.grants
    else:
        if enabled:
            return _readable(_program(caller))
        if caller._wide or caller.agent_id is not None or caller.team_id is not None:
            raise ConfigError("agent_id, team_id and wide scopes require agents.enabled")
        key = "org:" if caller.shared else _key("user", caller.user_id)
        return (ReadableSpace(key, None),)
    if enabled:
        return _readable(grants)
    key = "org:" if caller.shared else _key("user", caller.user_id)
    pattern = key.partition(":")[0] + ":*"
    return _readable(tuple(Grant(key, g.permission, g.part) for g in grants if g.space in (key, pattern)))
