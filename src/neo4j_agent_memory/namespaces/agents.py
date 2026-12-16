"""Workspace agent registry and immutable criteria history."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Sequence

from neo4j_agent_memory._local_policy import local_read, local_unsupported
from neo4j_agent_memory import keys
from neo4j_agent_memory.errors import ConflictError, IdConflictError, NotFoundError, VisibilityError
from neo4j_agent_memory.models import Agent, CriteriaRevision, camel
from neo4j_agent_memory.namespaces._args import _by_arg, _text_arg
from neo4j_agent_memory.namespaces._ids import required_id
from neo4j_agent_memory.queries import Workbench as W
from neo4j_agent_memory.scope import Scope, _SessionScope
from neo4j_agent_memory.spaces import _agent_wide, check

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory


def workspace(scope: Scope) -> None:
    if isinstance(scope, _SessionScope):
        check(scope, "share", "org:")
    elif scope._wide != "workspace":
        raise VisibilityError("share permission required on org space")


def _read_agent(scope: Scope, agent_id: str) -> None:
    required_id(agent_id, "agent_id")
    if isinstance(scope, _SessionScope):
        check(scope, "read", "agent:" + agent_id)
        if _agent_wide(scope._session):
            return
    elif scope._wide == "workspace" or (scope._wide == "agent" and scope.agent_id == agent_id):
        return
    raise VisibilityError("read permission required on agent records")


def _values(changes: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for key, value in changes.items():
        if key in ("expected_tools", "criteria"):
            if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
                raise TypeError(f"{key} must be a sequence of strings")
            if key == "criteria" and len(value) > 20:
                raise ValueError("at most 20 criteria")
            if not all(isinstance(x, str) and x.strip() for x in value):
                raise ValueError(f"{key} must contain non-empty strings")
            value = list(value)
        elif key == "judge_on_complete":
            if not isinstance(value, bool):
                raise TypeError("judge_on_complete must be a bool")
        elif key in ("name", "description", "domain", "framework", "slug", "workspace_id"):
            value = _text_arg(value, key)
            if key == "name" and not value:
                raise ValueError("name must be non-empty")
        else:
            raise ValueError(f"unknown agent field {key}")
        out[camel(key)] = value
    return out


def _agent(row: dict) -> Agent:
    return Agent(row["id"], row["name"], row.get("description"), row.get("workspaceId"), row.get("slug"),
                 row.get("domain"), row.get("framework"), row["status"], row.get("deletedAt"),
                 row["judgeOnComplete"], tuple(row.get("expectedTools") or ()), row["criteriaRevision"],
                 row["createdAt"], row["updatedAt"])


async def agent_record(memory: Memory, agent_id: str) -> dict | None:
    rows = await memory._read("MATCH (a:Agent {id: $agentId}) RETURN properties(a) AS agent", {"agentId": agent_id})
    return rows[0]["agent"] if rows else None


class AgentsMemory:
    """The records managed by a workspace. An agent id survives retirement."""

    def __init__(self, memory: Memory) -> None:
        self._m = memory

    @local_unsupported
    async def create(
        self, scope: Scope, agent_id: str, *, name: str, description: str | None = None,
        domain: str | None = None, framework: str | None = None, judge_on_complete: bool = False,
        expected_tools: Sequence[str] = (), criteria: Sequence[str] = (), by: str | None = None,
        slug: str | None = None, workspace_id: str | None = None,
    ) -> Agent:
        """Register one agent. An identical retry returns the existing record."""
        workspace(scope)
        values = _values(dict(name=name, description=description, domain=domain, framework=framework,
                              judge_on_complete=judge_on_complete, expected_tools=expected_tools, criteria=criteria,
                              slug=slug, workspace_id=workspace_id))
        return await self._save(scope, agent_id, values, by, create=True)

    @local_unsupported
    async def update(self, scope: Scope, agent_id: str, *, by: str | None = None, **changes: Any) -> Agent:
        """Update named agent fields and append a revision if the criteria changed."""
        workspace(scope)
        return await self._save(scope, agent_id, _values(changes), by, create=False)

    async def _save(self, scope: Scope, agent_id: str, values: dict, by: str | None, *, create: bool) -> Agent:
        agent_id = required_id(agent_id, "agent_id")
        by = _by_arg(by)
        self._m._writable()
        async with self._m._serial("workbench:agents"):
            old = await agent_record(self._m, agent_id)
            criteria = values.pop("criteria", None)
            if old and old["status"] == "deleted":
                if create:
                    raise IdConflictError("a deleted agent id cannot be reused")
                raise ConflictError("cannot update a deleted agent")
            # A peer may have wiped and recreated an id we retired. Even an
            # identical create retry has now verified the old deletion is gone.
            self._m._retired_agents.discard(agent_id)
            if not old and not create:
                raise NotFoundError(f"unknown agent {agent_id}")
            previous = old["criteriaRevision"] if old else 0
            changed = {name: value for name, value in values.items() if not old or old.get(name) != value}
            current = await self._criteria(agent_id, previous) if criteria is not None and previous else None
            revise = criteria is not None and tuple(criteria) != (current.criteria if current else ())
            if old and not changed and not revise:
                return _agent(old)
            if old and create:
                raise IdConflictError("agent id already has different values")
            now = self._m._now()
            changed.update(updatedAt=now, criteriaRevision=previous + int(revise))
            if create:
                changed.update(createdAt=now, status="active")
            ops = [(W.AGENT_CREATE if create else W.AGENT_UPDATE, {"agentId": agent_id, "props": changed})]
            if revise:
                actor = scope._session.principal if isinstance(scope, _SessionScope) else None
                props = dict(agentId=agent_id, criteria=criteria, revision=previous + 1, createdAt=now,
                             createdBy=actor.id if actor else by, createdByKind=actor.kind if actor else None)
                ops.append((W.CRITERIA, {"agentId": agent_id, "id": keys.new_id(), "props": props}))
                if not create:
                    marker = dict(agentId=agent_id, kind="criteria_changed", label="Criteria changed", at=now, createdAt=now)
                    ops.append((W.MARKER, {"id": keys.new_id(), "props": marker}))
            await self._m._write_metadata(ops)
            return _agent({**(old or {}), "id": agent_id, **changed})

    @local_read
    async def get(self, scope: Scope, agent_id: str) -> Agent | None:
        """Look up one agent, including a retired agent."""
        _read_agent(scope, agent_id)
        row = await agent_record(self._m, agent_id)
        return _agent(row) if row else None

    @local_read
    async def list(self, scope: Scope, *, include_deleted: bool = False) -> list[Agent]:
        """List the registered agents by id."""
        workspace(scope)
        rows = await self._m._read(
            "MATCH (a:Agent) WHERE $deleted OR a.status = 'active' RETURN properties(a) AS agent ORDER BY a.id",
            {"deleted": include_deleted},
        )
        return [_agent(row["agent"]) for row in rows]

    async def _criteria(self, agent_id: str, revision: int | None) -> CriteriaRevision | None:
        rows = await self._m._read(
            "MATCH (a:Agent {id: $agentId})-[:HAS_CRITERIA]->(r:CriteriaRevision) "
            "WHERE r.revision = coalesce($revision, a.criteriaRevision) RETURN properties(r) AS revision",
            {"agentId": agent_id, "revision": revision},
        )
        if not rows:
            return None
        row = rows[0]["revision"]
        return CriteriaRevision(row["id"], agent_id, row["revision"], tuple(row.get("criteria") or ()),
                                row["createdAt"], row.get("createdBy"), row.get("createdByKind"))

    @local_read
    async def criteria(self, scope: Scope, agent_id: str, revision: int | None = None) -> CriteriaRevision | None:
        """Read the latest revision or a specific revision number."""
        _read_agent(scope, agent_id)
        return await self._criteria(agent_id, revision)

    @local_unsupported
    async def delete(self, scope: Scope, agent_id: str) -> Agent:
        """Retire the record and return its runs to Unassigned."""
        workspace(scope)
        required_id(agent_id, "agent_id")
        self._m._writable()
        async with self._m._serial("workbench:agents"):
            old = await agent_record(self._m, agent_id)
            if not old:
                raise NotFoundError(f"unknown agent {agent_id}")
            if old["status"] != "deleted":
                now = self._m._now()
                changes = dict(status="deleted", updatedAt=now, deletedAt=now)
                await self._m._write_metadata([
                    (W.AGENT_UPDATE, {"agentId": agent_id, "props": changes}),
                    (W.DELETE_AGENT, {"agentId": agent_id}),
                ])
                self._m._retired_agents.add(agent_id)
                old.update(changes)
            return _agent(old)
