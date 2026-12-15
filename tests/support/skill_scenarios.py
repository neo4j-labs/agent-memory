"""Scripted skill authoring shared by workbench, erasure and sync tests."""

from datetime import datetime, timedelta, timezone
from itertools import count

from neo4j_agent_memory import Memory, Principal, Scope, SessionContext, engine
from write_fakes import ScriptedLLM, learned, skill_, step_

A = Scope.agent("a")
W = Scope.workspace()


def session(memory, grants):
    return memory.session(SessionContext("s", "u", "a", memory.origin, Principal("operator", "human"), grants=grants))


async def run(memory, cid, agent="a", status="success"):
    scope = Scope("u", cid, agent_id=agent)
    trace = await memory.reasoning.start_trace(scope, f"Book a room for {cid}")
    for tool in ("search", "book"):
        step = await memory.reasoning.add_step(scope, trace.id, action=f"Call {tool}")
        await memory.reasoning.record_tool_call(scope, step.id, tool, {}, result=cid, status=status)
    await memory.reasoning.complete_trace(scope, trace.id, success=status == "success")
    await memory.runs.complete(scope, success=status == "success")
    return trace.id


async def setup(store, config):
    llm = ScriptedLLM(lambda _: learned(skill_("booking", [
        step_("search", ["1.1.1", "2.1.1"], "search"), step_("book", ["1.2.1"], "book")
    ])))
    memory = Memory(store, config=config.with_values({"agents.enabled": True}), llm=llm, clock=_clock())
    await memory.setup()
    await memory.agents.create(W, "a", name="A")
    return memory


async def finish(memory, scope, job):
    assert job.stage == "selecting" and not job.skill_id and not job.error
    result = await engine.run_stage(memory, "skills", scope, [job.id])
    assert not result.failed
    done = await memory.skills.job(scope, job.id)
    assert done.stage == "done"
    return done.skill_id

def _clock():
    start = datetime(2026, 3, 1, 9, tzinfo=timezone.utc)
    ticks = count()
    return lambda: start + timedelta(seconds=next(ticks))


async def draft_skill(store, config, *, agent, conversations):
    memory = await setup(store, config)
    if agent != "a":
        await memory.agents.create(W, agent, name=agent.upper())
    traces = tuple([await run(memory, cid, agent=agent) for cid in conversations])
    scope = Scope.agent(agent)
    skill = await finish(memory, scope, await memory.skills.distill(scope, conversation_ids=list(conversations)))
    return memory, skill, traces
