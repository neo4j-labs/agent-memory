"""Requested distillation, visibility and publication, with scripted models on each engine."""

import pytest

from neo4j_agent_memory import (
    ConfigError, Grant, Memory, NotFoundError, Principal, Scope, SessionContext, VisibilityError, engine,
)
from neo4j_agent_memory.spaces import grants_agent_wide, grants_user_agent, grants_workspace
from support.recording import dump
from test_learn import ticking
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
    memory = Memory(store, config=config.with_values({"agents.enabled": True}), llm=llm, clock=ticking())
    await memory.setup()
    return memory


async def finish(memory, scope, job):
    assert job.stage == "selecting" and not job.skill_id and not job.error
    result = await engine.run_stage(memory, "skills", scope, [job.id])
    assert not result.failed
    done = await memory.skills.job(scope, job.id)
    assert done.stage == "done"
    return done.skill_id


async def test_held_out_drafts_and_publication(store, config):
    memory = await setup(store, config)
    traces = [await run(memory, cid) for cid in ("first", "second")]
    await run(memory, "excluded")
    await store.write_batch([("MATCH (c:Conversation {id:'excluded'}) CREATE (:RunSet {id:'s',heldOut:true})"
                              "-[:INCLUDES]->(c)", {})])
    job = await memory.skills.distill(A, conversation_ids=["first", "second", "excluded"])
    sid = await finish(memory, A, job)
    full = await memory.skills.get(W, sid)
    assert full.status == "draft" and full.space == "agent:a" and full.name == "booking"
    assert full.steps == ("Do search.", "Do book.") and sorted(traces) == list(full.grounding)
    assert full.quality_warnings and full.coverage == 1.0
    assert "excluded" not in str(memory.llm.of("Learned"))
    rows = await store.read("MATCH (s:SkillStep) RETURN s.dependsOn AS deps, s.coverage AS coverage, "
                            "s.position AS step ORDER BY step", {})
    assert rows == [{"step": 0, "deps": [], "coverage": 1.0}, {"step": 1, "deps": [0], "coverage": 0.5}]
    assert await store.read("MATCH (sk:Skill)-[:HAS_VERSION]->(v) RETURN sk.status AS status, v.stage AS stage", {}) == [
        {"status": None, "stage": "skills"}]
    assert await memory.skills.list(W) == [full]
    assert (await memory.skills.get(A, sid)).name is None
    assert not (await memory.skills.list(A))[0].steps
    assert not await memory.skills.list(Scope.agent("b"))
    with pytest.raises(NotFoundError):
        await memory.skills.get(Scope.agent("b"), sid)
    (identity,) = await store.read("MATCH (sk:Skill) RETURN sk.identifier AS id", {})
    for scope in [W, A, Scope("u", agent_id="a")]:
        with pytest.raises(NotFoundError):
            await memory.lookup(scope, identity["id"])
        assert not await memory.skills.recall(scope, "booking")
        assert not (await memory.recall_procedures("booking", scope)).text
    with pytest.raises(VisibilityError):
        await memory.skills.publish(A, sid, audience="workspace")
    published = await memory.skills.publish(W, sid, audience="agent", by="reviewer")
    assert published.published_by == "reviewer" and published.published_by_kind is None
    for scope in [A, Scope("u", agent_id="a")]:
        assert (await memory.skills.recall(scope, "booking"))[0].name == "booking"
        assert "booking" in (await memory.recall_procedures("booking", scope)).text
    assert not await memory.skills.recall(Scope.agent("b"), "booking")
    assert (await memory.skills.publish(W, sid, audience="workspace")).space == "org:"
    assert (await memory.skills.recall(Scope.agent("b"), "booking"))[0].name == "booking"
    assert await store.read("MATCH (s:Skill)-[:HAS_VERSION]->(v) RETURN s.stage AS stage, v.stage AS saved", {}) == [
        {"stage": "publish", "saved": "skills"}]
    draft = await memory.skills.unpublish(W, sid)
    assert draft.version == full.version and draft.space == "agent:a"
    with pytest.raises(NotFoundError):
        await memory.lookup(W, identity["id"])
    assert not await memory.skills.recall(W, "booking")
    assert await store.read("MATCH (w:Withdrawal) RETURN w.space AS space", {}) == [{"space": "org:"}]
    assert (await memory.skills.check_drift(A, sid)).drift_status == "unknown"
    await run(memory, "later", status="timeout")
    stale = await memory.skills.check_drift(A, sid)
    assert stale.drift_status == "stale" and stale.drift_reason and not stale.steps


async def test_session_authorization(store, config):
    memory = await setup(store, config)
    await run(memory, "r")
    member = session(memory, grants_workspace())
    wide = session(memory, grants_agent_wide("a"))
    user = session(memory, grants_user_agent("u", "a"))
    with pytest.raises(VisibilityError):
        await wide.skills.distill(agent_id="b")
    job = await member.skills.distill(agent_id="a")
    sid = await finish(memory, W, job)
    assert (await member.skills.get(sid)).steps
    for target in (wide, user):
        assert (await target.skills.get(sid)).name is None
        before = await dump(store)
        with pytest.raises(VisibilityError):
            await target.skills.publish(sid, audience="agent")
        assert await dump(store) == before
    with pytest.raises(ValueError):
        await member.skills.publish(sid, audience="agent", by="forged")
    result = await member.skills.publish(sid, audience="agent")
    assert result.published_by == "operator" and result.published_by_kind == "human"
    assert (await wide.skills.list())[0].name == "booking"
    await member.skills.unpublish(sid)
    assert not (await wide.skills.get(sid)).steps


@pytest.mark.parametrize(("audience", "space", "other"), [
    ("agent", "agent:a", "org:"),
    ("workspace", "org:", "agent:a"),
])
async def test_unpublish_checks_the_current_space_before_changing_anything(store, config, audience, space, other):
    memory = await setup(store, config)
    await run(memory, "r")
    sid = await finish(memory, A, await memory.skills.distill(A))
    published = await memory.skills.publish(W, sid, audience=audience)
    assert published.space == space
    read, share = Grant(space, "read"), Grant(space, "share")
    before = await dump(store)
    for grants, error in [
        (grants_agent_wide("a"), VisibilityError),
        (grants_user_agent("u", "a"), VisibilityError),
        ((read, Grant(other, "share")), VisibilityError),
        ((read, Grant("agent:b", "share")), VisibilityError),
        ((share,), NotFoundError),
        ((share, Grant(other, "read")), NotFoundError),
    ]:
        with pytest.raises(error):
            await session(memory, grants).skills.unpublish(sid)
        assert await dump(store) == before
    with pytest.raises(VisibilityError):
        await memory.skills.unpublish(A, sid)
    assert await dump(store) == before
    assert (await memory.skills.recall(W, "booking"))[0].id == sid

    # Read and share on the current space suffice, even if the reviewer
    # cannot read the agent space to which a workspace publication returns.
    reviewer = session(memory, (read, share))
    result = await reviewer.skills.unpublish(sid)
    assert result.status == "unpublished" and result.space == "agent:a"
    assert not result.steps and result.name is None
    assert not await memory.skills.recall(W, "booking")
    assert await store.read("MATCH (w:Withdrawal) RETURN w.space AS space", {}) == (
        [{"space": "org:"}] if audience == "workspace" else [])
    if audience == "workspace":
        with pytest.raises(NotFoundError):
            await reviewer.skills.get(sid)


async def test_validation_and_empty_job(store, config):
    with pytest.raises(ConfigError):
        _ = Memory(store, config=config).skills
    memory = await setup(store, config)
    before = await dump(store)
    with pytest.raises(ConfigError, match="skills.distill"):
        await memory.learn(A)
    with pytest.raises(ValueError):
        await memory.skills.distill(W)
    with pytest.raises(ValueError):
        await memory.skills.distill(A, agent_id="a")
    with pytest.raises(ValueError):
        await memory.skills.distill(A, max_runs=13)
    assert before == await dump(store)
    job = await memory.skills.distill(W, agent_id="")
    result = await engine.run_stage(memory, "skills", W, [job.id])
    assert result.failed
    assert (await memory.skills.job(W, job.id)).stage == "failed"


async def test_retirement_hides_private_skill_from_existing_users(store, config):
    memory = await setup(store, config)
    await memory.agents.create(W, "a", name="A")
    await run(memory, "first")
    await run(memory, "second")
    user = session(memory, grants_user_agent("u", "a"))
    job = await memory.skills.distill(A)
    sid = await finish(memory, W, job)
    await memory.skills.publish(W, sid, audience="agent")
    assert (await user.skills.get(sid)).name == "booking"
    await memory.agents.delete(W, "a")
    for target, args in ((memory, (Scope("u", agent_id="a"),)), (user, ())):
        assert not await target.skills.list(*args)
        with pytest.raises(NotFoundError):
            await target.skills.get(*args, sid)
        assert not await target.skills.recall(*args, "booking")
    assert (await memory.skills.get(W, sid)).name == "booking"


async def test_explicit_selection_is_rechecked_after_assignment(store, config):
    memory = await setup(store, config)
    await memory.agents.create(W, "b", name="B")
    await run(memory, "moving")
    job = await memory.skills.distill(A, conversation_ids=["moving"])
    await memory.runs.assign(W, ["moving"], agent_id="b")
    assert (await engine.run_stage(memory, "skills", A, [job.id])).failed
    assert (await memory.skills.job(A, job.id)).error == "no_completed_traces"
    assert not memory.llm.of("Learned")
    assert not await memory.skills.list(W)


async def test_erased_source_cannot_reappear_while_distilling(store, config, monkeypatch):
    memory = await setup(store, config)
    await run(memory, "first")
    await run(memory, "second")
    job = await memory.skills.distill(A)
    invoke = memory.llm.ainvoke

    async def erase_between_read_and_write(*args, **kwargs):
        response = await invoke(*args, **kwargs)
        await memory.forget(Scope("u"))
        return response

    monkeypatch.setattr(memory.llm, "ainvoke", erase_between_read_and_write)
    result = await engine.run_stage(memory, "skills", A, [job.id])
    assert result.failed and not result.written
    assert (await memory.skills.job(W, job.id)).error == "source_erased"
    assert not await memory.skills.list(W)


async def test_forgotten_version_is_hidden_and_cannot_be_republished(store, config):
    memory = await setup(store, config)
    await run(memory, "first")
    await run(memory, "second")
    sid = await finish(memory, W, await memory.skills.distill(A))
    await memory.skills.publish(W, sid, audience="workspace")
    [version] = await store.read(
        "MATCH (s:Skill {id:$sid})-[:HAS_VERSION]->(v:SkillVersion) "
        "RETURN s.identifier AS identifier, v.rev AS rev", {"sid": sid})
    await memory.forget_memory(W, version["identifier"], rev=version["rev"], reason="user_request")
    assert not await memory.skills.list(W)
    before = await dump(store)
    for method in (memory.skills.get, memory.skills.check_drift, memory.skills.unpublish):
        with pytest.raises(NotFoundError):
            await method(W, sid)
    with pytest.raises(NotFoundError):
        await memory.skills.publish(W, sid, audience="agent")
    assert before == await dump(store)
