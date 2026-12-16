"""Requested distillation, draft review, publication and drift checks."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Sequence

from neo4j_agent_memory._local_policy import local_read, local_unsupported
from neo4j_agent_memory._scope_filter import skill_ids
from neo4j_agent_memory import keys
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.checks import check_count
from neo4j_agent_memory.errors import NotFoundError, VisibilityError
from neo4j_agent_memory.models import DistillJob, SkillInfo
from neo4j_agent_memory.namespaces._args import _text_arg
from neo4j_agent_memory.namespaces._ids import required_id
from neo4j_agent_memory.namespaces._run_read import batches
from neo4j_agent_memory.scope import Scope, _SessionScope
from neo4j_agent_memory.spaces import ReadableSpace, _access, _check_record, check, readable

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory


def _holder(scope: Scope, agent_id: str | None) -> str:
    if isinstance(scope, _SessionScope):
        agent = scope._session.agent_id if agent_id is None else agent_id
    elif scope._wide == "workspace":
        if agent_id is None:
            raise ValueError("give agent_id to select the agent that holds the draft")
        agent = agent_id
    elif scope._wide == "agent":
        if agent_id is not None:
            raise ValueError("agent_id is already set by Scope.agent()")
        agent = scope.agent_id
    else:
        raise VisibilityError("distill needs an agent or workspace scope")
    if agent != "":
        required_id(agent, "agent_id")
    if isinstance(scope, _SessionScope):
        check(scope, "read", "agent:" + agent)
    return agent


async def _load_job(memory: Memory, scope: Scope, job_id: str) -> dict[str, Any]:
    spaces = await memory._reader(scope).store.spaces()
    rows = await memory._read(Q.WorkbenchSkills.JOB, {"id": required_id(job_id, "job_id")})
    if not rows or _access(spaces, "agent:" + rows[0]["job"]["agentId"]) is None:
        raise NotFoundError("no such distillation job")
    return rows[0]["job"]


class SkillsMemory:
    """Distil and manage skills owned by agents."""

    def __init__(self, memory: Memory):
        self._m = memory

    @local_unsupported
    async def distill(self, scope: Scope, *, conversation_ids: Sequence[str] | None = None, name: str | None = None,
                      max_runs: int = 12, agent_id: str | None = None) -> DistillJob:
        """Request one draft for flush() or direct execution by engine.run_stage."""
        from neo4j_agent_memory.namespaces.agents import agent_record
        from neo4j_agent_memory.write.skills import checked_stage

        agent = _holder(scope, agent_id)
        check_count(max_runs, "max_runs", maximum=12)
        name = _text_arg(name, "name")
        ids = None
        if conversation_ids is not None:
            if isinstance(conversation_ids, (str, bytes)) or not isinstance(conversation_ids, Sequence):
                raise TypeError("conversation_ids must be a sequence of ids")
            ids = list(dict.fromkeys(required_id(cid, "conversation_id") for cid in conversation_ids))
            if not ids:
                raise ValueError("conversation_ids must not be empty")
        self._m._writable()
        checked_stage(self._m)
        if agent:  # The empty id denotes the built-in Unassigned bucket.
            record = await agent_record(self._m, agent)
            if not record or record["status"] == "deleted":
                raise NotFoundError("no such agent")
        wide = any(s.space == "user:*" and s.part != "numbers" for s in readable(scope))
        if ids and not wide:
            rows = await self._m._read(Q.WorkbenchSkills.REQUESTABLE, {"ids": ids, "agentId": agent})
            if len(rows) != len(ids):
                raise NotFoundError("a conversation is unavailable to this agent")
        job_id = keys.new_identifier()
        props = {"id": job_id, "agentId": agent, "stage": "selecting", "conversationIds": ids, "name": name,
                 "maxRuns": max_runs, "workspaceSelection": wide, "createdAt": self._m._now()}
        await self._m._write_metadata([(Q.WorkbenchSkills.CREATE_JOB, {"props": props})])
        return DistillJob(job_id, "selecting", None, None)

    @local_read
    async def job(self, scope: Scope, job_id: str) -> DistillJob:
        """The stage, skill id and error code only."""
        row = await _load_job(self._m, scope, job_id)
        return DistillJob(row["id"], row["stage"], row.get("skillId"), row.get("error"))

    async def _rows(self, spaces: tuple[ReadableSpace, ...], ids: list[str]) -> list[dict]:
        result = []
        for group in batches(ids):
            details = await self._m._read(Q.WorkbenchSkills.SKILLS, {"ids": group})
            by_id = {r["skill"]["id"]: r for r in details}
            for skill_id in group:
                row = by_id.get(skill_id)
                if not row or row["version"].get("emptied") or not _access(spaces, row["skill"]["space"]):
                    raise NotFoundError("no such skill")
                result.append(row)
        return result

    async def _row(self, spaces: tuple[ReadableSpace, ...], skill_id: str) -> dict:
        return (await self._rows(spaces, [required_id(skill_id, "skill_id")]))[0]

    def _info(self, spaces: tuple[ReadableSpace, ...], row: dict, *, review: bool = True) -> SkillInfo:
        skill, version, steps = row["skill"], row["version"], row["steps"]
        owner = _access(spaces, "agent:" + skill["agentId"])
        member = bool(owner and owner.bound_to == ("*",))
        published = skill.get("status") == "published"
        text = published or (review and member)
        return SkillInfo(
            skill["id"], skill["agentId"], skill["space"], skill.get("status") or "draft",
            version["id"], len(steps), version.get("coverage", 0.0),
            skill.get("driftStatus", "unknown"), skill.get("driftReason"),
            skill.get("name") if text else None, skill.get("description") if text else None,
            tuple(s["description"] for s in steps) if text else (),
            tuple(version.get("qualityWarnings") or ()) if text else (),
            tuple(sorted(row["traces"])) if review and member else (),
            skill.get("publishedAt"), skill.get("publishedBy") if text else None,
            skill.get("publishedByKind") if text else None,
        )

    @local_read
    async def list(self, scope: Scope, *, limit: int = 100) -> list[SkillInfo]:
        """Most recently created skills first, with draft text for reviewers only."""
        from neo4j_agent_memory._levels import filters

        check_count(limit, "limit")
        spaces = await self._m._reader(scope).store.spaces()
        f = filters(spaces, await self._m._forget.excluded_users(), None)
        query = skill_ids(f)
        rows = await self._m._read(query, {**f.params, "limit": limit})
        details = await self._rows(spaces, [required_id(row["id"], "skill_id") for row in rows])
        return [self._info(spaces, row) for row in details]

    @local_read
    async def get(self, scope: Scope, skill_id: str) -> SkillInfo:
        """Return one skill. Only a workbench reviewer receives draft text."""
        spaces = await self._m._reader(scope).store.spaces()
        return self._info(spaces, await self._row(spaces, skill_id))

    @local_unsupported
    async def check_drift(self, scope: Scope, skill_id: str) -> SkillInfo:
        """Check the latest version's tools against later runs."""
        self._m._writable()
        spaces = await self._m._reader(scope).store.spaces()
        row = await self._row(spaces, skill_id)
        skill = row["skill"]
        agent = skill["agentId"]
        if not _access(spaces, "agent:" + agent):
            raise VisibilityError("read permission required on the skill's agent space")
        tools = [s["tool"] for s in row["steps"] if s.get("tool")]
        calls = await self._m._read(Q.WorkbenchSkills.LATER_CALLS, {
            "agentId": agent, "tools": tools, "since": row["version"]["distilledAt"],
        })
        status, reason = ("fresh" if calls else "unknown"), None
        for tool in tools:
            outcomes = [c["status"] for c in calls if c["tool"] == tool]
            if any(s in ("failure", "error", "timeout", "cancelled") for s in outcomes):
                status, reason = "stale", "unexpected_tool_status"
                break
            if len(outcomes) >= self._m.config.learn.tool_failures and "success" not in outcomes:
                status, reason = "stale", "no_success"
                break
        await self._m._write_metadata([(Q.WorkbenchSkills.DRIFT, {"id": skill_id, "status": status, "reason": reason})])
        return self._info(spaces, await self._row(spaces, skill_id), review=False)

    @local_read
    async def recall(self, scope: Scope, task: str, *, k: int = 3) -> list[SkillInfo]:
        """Rank published skills with the skill search used by recall_procedures."""
        from neo4j_agent_memory.recall import _fused
        from neo4j_agent_memory.search import query_embedding, run_legs

        check_count(k, "k")
        if not _text_arg(task, "task"):
            raise ValueError("task must not be empty")
        reader = self._m._reader(scope)
        spaces = await reader.store.spaces()
        embedding = await query_embedding(reader.embedder, reader.config, task, reader.calls)
        legs, _ = await run_legs(reader.store, reader.config, task, scope, "skill",
                                 max(k, reader.config.procedures.pool), embedding)
        result = []
        for item, _ in _fused(legs, reader.config.procedures.rrf_k):
            try:
                row = await self._row(spaces, item["id"])
            except NotFoundError:
                continue
            if row["skill"].get("status") == "published":
                result.append(self._info(spaces, row, review=False))
                if len(result) == k:
                    break
        return result

    @local_unsupported
    async def publish(self, scope: Scope, skill_id: str, *, audience: str, by: str | None = None) -> SkillInfo:
        """Publish to the agent or move the one current version to the workspace."""
        if audience not in ("agent", "workspace"):
            raise ValueError("audience must be 'agent' or 'workspace'")
        return await self._publication(scope, skill_id, audience, by)

    @local_unsupported
    async def unpublish(self, scope: Scope, skill_id: str, *, by: str | None = None) -> SkillInfo:
        """Stop recall and return a workspace publication to its owning agent."""
        return await self._publication(scope, skill_id, None, by)

    async def _publication(self, scope: Scope, skill_id: str, audience: str | None, by: str | None) -> SkillInfo:
        from neo4j_agent_memory.forgetting import withdrawal_op

        self._m._writable()
        if isinstance(scope, _SessionScope):
            # Refuse sessions without publication rights before looking up any id.
            if audience == "workspace":
                check(scope, "share", "org:")
            elif not any(g.permission == "share" and
                         (g.space.startswith("agent:") or (audience is None and g.space == "org:"))
                         for g in scope._session.grants):
                raise VisibilityError("share permission required for skill publication")
        elif scope._wide != "workspace":
            raise VisibilityError("publication needs the workspace scope")
        async with self._m._serial("publication:" + skill_id):
            spaces = await self._m._reader(scope).store.spaces()
            row = await self._row(spaces, skill_id)
            skill = row["skill"]
            space = "org:" if audience == "workspace" else "agent:" + skill["agentId"]
            if isinstance(scope, _SessionScope):
                _check_record(scope, "share", space if audience else skill["space"])
            identity = keys.mint("publish", scope=scope, by=by)
            if audience is None and skill.get("status") != "published":
                return self._info(spaces, row)
            actor = identity["stamp"]
            principal, kind = actor["principalId"], actor["principalKind"]
            params = {**identity, "id": skill_id, "space": space, "by": principal, "byKind": kind,
                      "now": self._m._now(), "status": "published" if audience else "unpublished"}
            ops = [(Q.WorkbenchSkills.PUBLISH, params)]
            if skill["space"] == "org:" and space != "org:":
                ops.append(await withdrawal_op(self._m, identifier=skill["identifier"], rev=skill["rev"],
                                               space="org:", by=principal, by_kind=kind))
            await self._m._write_metadata(ops)
            # A reviewer may withdraw a workspace publication without holding a
            # read grant on the agent to which it returns.
            skill.update(space=space, status=params["status"], publishedAt=params["now"],
                         publishedBy=principal, publishedByKind=kind)
            return self._info(spaces, row)
