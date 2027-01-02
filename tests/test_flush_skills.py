"""Skill jobs run on demand or during a flush, with a single claim per job."""

import asyncio

import pytest

from neo4j_agent_memory import ConfigError, FlushResult, Memory, NotFoundError, ProcessingError, Scope, engine
from neo4j_agent_memory._scope_filter import PENDING_SKILL_JOBS
from neo4j_agent_memory.spaces import grants_user, grants_user_agent, grants_workspace
from support.recording import RecordingStore, dump
from support.skill_scenarios import A, W, run, session, setup


async def test_pending_read_without_windows_and_no_read_with_agents_off(store, config):
    memory = await setup(store, config)
    recording = RecordingStore(store)
    assert await Memory(recording, config=config).flush() == FlushResult()
    assert not recording.calls
    assert await Memory(recording, config=memory.config).flush() == FlushResult()
    assert recording.calls == [["read", PENDING_SKILL_JOBS, {"agentId": None}]]


@pytest.mark.parametrize("scope", [A, Scope("u", agent_id="a"), Scope("", agent_id="a"), "session", W, None])
async def test_job_scope_and_reporting(store, config, scope):
    memory = await setup(store, config)
    await memory.agents.create(W, "b", name="B")
    for agent in "ab":
        await run(memory, agent, agent=agent)
    user = session(memory, grants_user_agent("u", "a"))
    own = await user.skills.distill()
    other = await memory.skills.distill(Scope.agent("b"))
    assert not (await memory.flush(Scope("u"))).stages
    assert not (await memory.flush(Scope(""))).stages
    assert not (await session(memory, grants_user("u")).flush()).stages
    assert not memory.llm.calls
    with pytest.raises(NotFoundError):
        await user.skills.job(other.id)
    result = await user.flush() if scope == "session" else await memory.flush(scope)
    report = result.stage("skills")
    both = scope in (None, W)
    assert result.complete and not result.failed
    assert report.windows == report.model_calls == report.written["skills"] == (2 if both else 1)
    assert (await user.skills.job(own.id)).stage == "done"
    assert (await memory.skills.job(W, other.id)).stage == ("done" if both else "selecting")


@pytest.mark.parametrize("direct", [False, True])
async def test_racing_workers_claim_the_same_job_once(store, config, monkeypatch, direct):
    from neo4j_agent_memory.write import skills

    first = await setup(store, config)
    await run(first, "s")
    job = await first.skills.distill(A)
    peer = Memory(store, config=first.config, llm=first.llm)
    barrier = asyncio.Barrier(2)
    original = skills._claim

    async def together(*args, **kwargs):
        await asyncio.wait_for(barrier.wait(), timeout=10)
        return await original(*args, **kwargs)

    monkeypatch.setattr(skills, "_claim", together)
    second = engine.run_stage(peer, "skills", A, [job.id]) if direct else peer.flush()
    left, right = await asyncio.gather(first.flush(), second)
    reports = left.stage("skills"), right if direct else right.stage("skills")
    assert sum(r.windows for r in reports) == sum(r.model_calls for r in reports) == 1
    assert len(first.llm.of("Learned")) == 1
    assert (await first.skills.job(A, job.id)).stage == "done"


async def test_success_and_failure_reported_between_windows_and_analyses(store, config):
    memory = await setup(store, config.with_values({"outcome.enabled": True, "retention.enabled": True, "retention.by_age": True}))
    await run(memory, "done")
    success = await memory.skills.distill(A)
    failed = await memory.skills.distill(W, agent_id="")
    with pytest.raises(ProcessingError) as exc:
        await memory.flush()
    result = exc.value.result
    assert result.failed and [r.stage for r in result.stages] == ["outcome", "skills", "retention"]
    report = result.stage("skills")
    assert report.windows == 2 and report.model_calls == 1 and report.failed == ("no_completed_traces",)
    assert (await memory.skills.job(W, failed.id)).error == "no_completed_traces"
    assert (await memory.skills.job(W, success.id)).stage == "done"
    assert (await memory.flush()).stage("skills") is None


async def test_distill_refusals_write_nothing(store, config):
    memory = await setup(store, config)
    await memory.agents.create(W, "gone", name="Gone")
    await memory.agents.delete(W, "gone")
    reviewer = session(memory, grants_workspace())
    before = await dump(store)
    for agent in ("unknown", "gone"):
        with pytest.raises(NotFoundError, match="no such agent"):
            await memory.skills.distill(Scope.agent(agent))
        with pytest.raises(NotFoundError, match="no such agent"):
            await reviewer.skills.distill(agent_id=agent)
    for llm in (None, object(), {"other": memory.llm}):
        with pytest.raises(ConfigError):
            await Memory(store, config=memory.config, llm=llm).skills.distill(A)
    assert await dump(store) == before


async def test_existing_v2_job_without_stage_index_still_runs(store, config):
    memory = await setup(store, config)
    await run(memory, "s")
    job = await memory.skills.distill(A)
    await store.write("DROP INDEX idx_distillationrun_stage", {})
    await memory.setup()
    assert (await memory.flush()).stage("skills").windows == 1
    assert (await memory.skills.job(A, job.id)).stage == "done"


async def test_no_model_defers_flush_but_fails_explicit_jobs(store, config):
    memory = await setup(store, config)
    jobs = [await memory.skills.distill(A) for _ in range(2)]
    worker = Memory(store, config=memory.config)
    before = await dump(store)
    report = (await worker.flush()).stage("skills")
    assert not report.failed and not report.windows and "2 pending" in report.notes[0]
    assert await dump(store) == before
    with pytest.raises(ConfigError, match="skills calls a model"):
        await engine.run_stage(worker, "skills", A, [jobs[0].id])
    failed = await memory.skills.job(A, jobs[0].id)
    assert failed.stage == "failed" and failed.error == "no_model"
    assert (await memory.skills.job(A, jobs[1].id)).stage == "selecting"


async def test_agent_job_needs_recorded_or_current_judged_success(store, config):
    from test_learn_judged import judge

    memory = await setup(store, config.with_values({"learn.judged_outcomes": True}))
    trace = await run(memory, "s")
    await memory.reasoning.complete_trace(Scope("u", "s", agent_id="a"), trace, success=None)
    await judge(store, trace, "cannot_tell")
    refused = await memory.skills.distill(A)
    with pytest.raises(ProcessingError) as exc:
        await memory.flush()
    assert exc.value.result.stage("skills").failed == ("no_grounded_skill",)
    assert (await memory.skills.job(A, refused.id)).stage == "failed"
    assert not memory.llm.calls
    await judge(store, trace, "succeeded")
    await memory.skills.distill(A)
    assert (await memory.flush()).stage("skills").written["skills"] == 1


async def test_job_budget_stops_before_claiming_next_job(store, config):
    memory = await setup(store, config.with_values({"flush.max_model_calls": 1}))
    await run(memory, "s")
    await memory.skills.distill(A)
    second = await memory.skills.distill(A)
    first = await memory.flush()
    assert first.deferred and first.stage("skills").model_calls == 1
    assert (await memory.skills.job(A, second.id)).stage == "selecting"
    assert (await memory.flush()).stage("skills").model_calls == 1


def test_lint_gives_an_ungrounded_step_no_dependencies():
    from types import SimpleNamespace as NS

    from neo4j_agent_memory.write import skills

    trace = NS(id="t1", conversation_id="c1")
    ref = NS(trace_id="t1", position=(1, 0), label="AgentStep", tools=frozenset())
    done = NS(plan=NS(family=NS(traces=[trace])),
              result=NS(steps=[NS(sources=[ref], tool=None), NS(sources=[], tool=None)]))
    metrics, _, _ = skills._lint(done, ["c1"], 0.0)
    assert [m["dependsOn"] for m in metrics] == [[], []]
