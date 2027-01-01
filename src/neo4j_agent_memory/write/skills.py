"""On-demand skill distillation. Only the worker reads the selected runs."""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Sequence

from neo4j_agent_memory import forgetting, keys
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory._scope_filter import PENDING_SKILL_JOBS
from neo4j_agent_memory.errors import ConfigError
from neo4j_agent_memory.models import StageReport
from neo4j_agent_memory.namespaces.skills import _load_job
from neo4j_agent_memory.schema.erasure_records import erasure_id
from neo4j_agent_memory.scope import Scope, _SessionScope
from neo4j_agent_memory.spaces import _access
from neo4j_agent_memory.stores.base import GuardRefused, write_guarded
from neo4j_agent_memory.write import learn
from neo4j_agent_memory.write.families import Family, LearnTrace
from neo4j_agent_memory.write.flush_budget import FlushBudget
from neo4j_agent_memory.write.redaction import redact_text
from neo4j_agent_memory.write.runner import check_stages
from neo4j_agent_memory.write.stage_run import StageRun

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory


class SkillsStage(learn.LearnStage):
    name = "skills"


def _progress(job_id: str, stage: str, **props: Any):
    return Q.WorkbenchSkills.PROGRESS, {"id": job_id, "props": {"stage": stage, **props}}


async def _select(memory: Memory, job: dict) -> dict[str, str]:
    ids = job.get("conversationIds")
    limit = job["maxRuns"]
    if ids:
        selected = await memory._read(Q.WorkbenchSkills.SELECT_IDS, {
            "ids": ids, "agentId": job["agentId"], "workspace": job.get("workspaceSelection", False),
        })
        eligible = {row["id"]: row for row in selected}
        selected = [eligible[cid] for cid in ids if cid in eligible][:limit]
    else:
        selected = await memory._read(Q.WorkbenchSkills.SELECT, {"agentId": job["agentId"], "limit": limit})
    return {row["id"]: row["userId"] or "" for row in selected}


async def _family(memory: Memory, owners: dict[str, str], job: dict) -> Family | None:
    # Re-check held-out membership before reading any of the trace text.
    rows = await memory._read(Q.WorkbenchSkills.TRACES, {
        "judged": memory.config.learn.judged_outcomes,
        "ids": list(owners), "agentId": job["agentId"], "workspace": job.get("workspaceSelection", False),
    })
    traces = {}
    users = {}
    for row in rows:
        if owners.get(row["conversationId"]) != (row["userId"] or ""):
            return None
        trace = LearnTrace(row["id"], row["conversationId"], row["task"] or "", None, row["success"],
                           row["outcome"], row["startedAt"], row["completedAt"],
                           judged_succeeded=row["judgedVerdict"] == "succeeded")
        traces[trace.id] = trace
        users.setdefault(row["userId"], []).append(trace.id)
    for user, trace_ids in users.items():
        for step in await memory._read(Q.TRACES_STEPS, {"ids": trace_ids, "userId": user}):
            traces[step["traceKey"]].steps.append(step)
    return Family(list(traces.values()))


def _lint(done: learn.Distilled, selected: list[str], threshold: float):
    """A dependency precedes the current step in every conversation grounding it."""
    conversations = {trace.id: trace.conversation_id for trace in done.plan.family.traces}
    order = {id(ref): tuple(map(int, key.split("."))) for key, ref in done.rendered.refs.items()}
    sources = []
    for step in done.result.steps:
        positions: dict[str, list[tuple]] = {}
        for ref in step.sources:
            positions.setdefault(conversations[ref.trace_id], []).append(order[id(ref)])
        sources.append(positions)
    warnings = []
    metrics = []
    for i, positions in enumerate(sources):
        coverage = len(positions) / len(selected)
        if coverage < threshold:
            warnings.append(f"Step {i + 1} has coverage {coverage:.0%}, below {threshold:.0%}.")
        earlier = [j for j, other in enumerate(sources) if i != j and
                   all(cid in other and max(other[cid]) < min(calls) for cid, calls in positions.items())]
        metrics.append({"coverage": coverage, "dependsOn": earlier})
    warnings += _tool_warnings(done)
    supported = set().union(*(set(positions) for positions in sources))
    if len(supported) < len(sources):
        warnings.append("Fewer runs ground this draft than it has steps.")
    return metrics, warnings, len(supported) / len(selected)


def _tool_warnings(done: learn.Distilled) -> list[str]:
    """A step that names a tool should cite, in each run it cites, a call of that tool: a step's
    citation shows the tools of the calls it made, a call's citation its own tool."""
    called: dict[int, set[str]] = {}  # id of a step's ref -> the tools its calls used
    step_refs = {key: ref for key, ref in done.rendered.refs.items() if ref.label == "AgentStep"}
    for key, ref in done.rendered.refs.items():
        if ref.label == "ToolCall" and ref.tool:
            owner = step_refs.get(key.rsplit(".", 1)[0])
            if owner is not None:
                called.setdefault(id(owner), set()).add(ref.tool)
    warnings = []
    for i, step in enumerate(done.result.steps):
        if not step.tool:
            continue
        runs: dict[str, bool] = {}
        for ref in step.sources:
            if ref.label not in ("AgentStep", "ToolCall"):
                continue
            shows = ref.tool == step.tool if ref.label == "ToolCall" else step.tool in called.get(id(ref), ())
            runs[ref.trace_id] = runs.get(ref.trace_id, False) or shows
        missing = sum(1 for shows in runs.values() if not shows)
        if missing:
            runs_text = "1 run" if missing == 1 else f"{missing} runs"
            warnings.append(f"Step {i + 1} names the tool {step.tool}, but its sources in {runs_text} "
                            f"show no call of {step.tool}.")
    return warnings


def _redact_draft(result: learn.Validated, hook) -> None:
    """Transform the validated draft before deriving Markdown and the vector.

    Grounding references, claim identifiers and structured metrics stay intact.
    """
    def apply(value: str) -> str:
        return redact_text(hook, value, "curation.redact failed on a skill draft")

    for obj, fields in [
        (result, ("name", "description", "intent")),
        *((step, ("name", "description", "why", "tool", "done_when")) for step in result.steps),
        *((component, ("content",)) for component in result.components),
    ]:
        for field in fields:
            value = getattr(obj, field)
            if value is not None:
                setattr(obj, field, apply(value))
    result.topics = list(map(apply, result.topics))


async def _draft(run: StageRun, job: dict, selected: list[str], done: learn.Distilled):
    memory = run.memory
    agent, job_id = job["agentId"], job["id"]
    if job.get("name"):
        done.result.name = job["name"]
    hook = memory.config.curation.redact
    if hook is not None:
        _redact_draft(done.result, hook)
    if hook is not None or job.get("name"):
        done.skill_embedding, = await run.embed([learn.signature_text(done.result)])
    metrics, warnings, coverage = _lint(done, selected, memory.config.skills.coverage_min)
    # Use exactly the same step, component and grounding ids and links as learn.
    ops = await learn._family_ops(run, done, Scope.agent(agent), job_id, memory._now(), job_id=job_id)
    writes = []
    for query, params in ops:
        if query == Q.SKILL_WRITE:
            query = Q.WorkbenchSkills.DRAFT
            skill, = params["skills"]
            skill.update(keys.mint("skills", run.stage.prompt, run.model))
            skill["props"].update(space="agent:" + agent, agentId=agent, driftStatus="unknown")
            for key in ("status", "publishedVersionId", "retiredAt", "retiredReason"):
                skill["props"].pop(key, None)
            sid = skill["id"]
        elif query == Q.SKILL_VERSION_WRITE:
            query = Q.WorkbenchSkills.VERSION
            params["version"].update(redacted=hook is not None, coverage=coverage, qualityWarnings=warnings, agentId=agent, publishedAt=None)
        elif query == Q.SKILL_STEPS_WRITE:
            for step, values in zip(params["steps"], metrics):
                step["props"].update(agentId=agent, **values)
        elif query == Q.SKILL_COMPONENTS_WRITE:
            for component in params["components"]:
                component["props"]["agentId"] = agent
        elif query == Q.SKILL_MEMBERS_WRITE:
            query = Q.WorkbenchSkills.MEMBERS
        writes.append((query, params))
    writes.append(_progress(job_id, "done", skillId=sid))
    return writes


def checked_stage(memory: Memory) -> SkillsStage:
    stage = SkillsStage(replace(memory.config.learn, decisions=False, rules=False, grounding=True))
    check_stages(memory, [stage])
    return stage


async def pending(memory: Memory, scope: Scope | None, budget: FlushBudget) -> StageReport | None:
    scope = scope or Scope.workspace()
    agent = scope.agent_id
    # A shared program scope names the agent for jobs only. Keep session grants intact.
    if scope.shared and agent is not None and not isinstance(scope, _SessionScope):
        scope = Scope.agent(agent)
    if scope._wide != "workspace":
        if agent is None or not _access(await memory._reader(scope).store.spaces(), "agent:" + agent):
            return None
    rows = await memory._read(PENDING_SKILL_JOBS, {"agentId": agent})
    if rows:
        return await execute(memory, scope, [row["id"] for row in rows], budget)
    return None


async def _claim(memory: Memory, job: dict, *, no_model: bool = False) -> bool:
    """Move only a still-pending job, under the same lock as the stage test."""
    guard = Q.WorkbenchSkills.CLAIM, {"id": job["id"], "agentId": job["agentId"]}
    move = _progress(job["id"], "failed", error="no_model") if no_model else _progress(job["id"], "grounding")
    ops = await memory._prepare_batch([move], "metadata")
    try:
        await write_guarded(memory.store, [guard], ops, reasons=("changed",))
    except GuardRefused:
        return False
    return True


async def _fail_job(run: StageRun, job_id: str, code: str) -> None:
    await run.memory._write_metadata([_progress(job_id, "failed", error=code)])
    run.fail(code, code)


async def execute(memory: Memory, scope: Scope, job_ids: Sequence[str], budget: FlushBudget | None = None) -> StageReport:
    """Run requested jobs under the caller's flush lock and erasure barrier."""
    if isinstance(job_ids, (str, bytes)) or not job_ids:
        raise ValueError("the skills stage needs job ids")
    memory._writable()
    try:
        stage = checked_stage(memory)
    except ConfigError:
        if budget is not None:
            return StageReport("skills", notes=(f"{len(job_ids)} pending skill job(s) without a usable model",))
        for job_id in job_ids:
            job = await _load_job(memory, scope, job_id)
            if job["stage"] == "selecting":
                await _claim(memory, job, no_model=True)
        raise
    config = stage.config
    run = StageRun(memory, stage, asyncio.Semaphore(1), budget=budget)
    started = None
    for job_id in job_ids:
        if not run.checkpoint():
            break
        if started is None:
            started = memory._timer()
        job = await _load_job(memory, scope, job_id)
        if job["stage"] != "selecting" or not await _claim(memory, job):
            continue
        run.windows += 1
        before = run.written.copy()
        try:
            owners = await _select(memory, job)
            users = set(owners.values())
            # Snapshot generations before reading any trace text or calling the model.
            jobs = await forgetting.job_versions(memory, users)
            selected = list(owners)
            await memory._write_metadata([_progress(job_id, "grounding", conversationIds=selected)])
            family = await _family(memory, owners, job) if jobs is not None else None
            if family is None:
                await _fail_job(run, job_id, "source_erased")
                continue
            if not family.traces:
                await _fail_job(run, job_id, "no_completed_traces")
                continue
            if not family.has_success:
                await _fail_job(run, job_id, "no_grounded_skill")
                continue
            await memory._write_metadata([_progress(job_id, "deriving")])
            done = await learn._distil(run, learn.Plan(family, None, True), config, Scope.agent(job["agentId"]))
            await memory._write_metadata([_progress(job_id, "linting")])
            if not done.result.usable:
                await _fail_job(run, job_id, "no_grounded_skill")
                continue
            ops = await _draft(run, job, selected, done)
            sources = [{"id": t.id, "conversationId": t.conversation_id, "userId": owners[t.conversation_id]}
                       for t in family.traces]
            guards = [(forgetting.GUARD_JOBS, {"jobs": jobs}), (Q.WorkbenchSkills.CHECK_TRACES, {
                "sources": sources, "agentId": job["agentId"], "workspace": job.get("workspaceSelection", False),
            })]
            batch = await memory._prepare_batch(ops, "metadata")
            # Hold local locks only at commit. The store guards also cover peer workers.
            async with AsyncExitStack() as stack:
                for user in sorted(users):
                    await stack.enter_async_context(memory._serial(erasure_id(user)))
                if any(memory._forget.interrupted(user) for user in users):
                    raise GuardRefused(None, "erased")
                await write_guarded(memory.store, guards, batch, reasons=("erased",))
        except GuardRefused:
            run.written = before
            await _fail_job(run, job_id, "source_erased")
        except Exception as error:
            run.written = before
            await _fail_job(run, job_id, type(error).__name__)
    return run.report(started=started)
