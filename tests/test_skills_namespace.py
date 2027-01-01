"""Requested distillation, visibility and publication, with scripted models on each engine."""

from datetime import timedelta, timezone

import pytest

from neo4j_agent_memory import (ConfigError, Grant, Memory, NotFoundError, ProcessingError, Scope, ScopeError,
                                VisibilityError, engine, queries as Q)
from neo4j_agent_memory.spaces import grants_agent_wide, grants_user_agent, grants_workspace
from support.recording import dump
from support.skill_scenarios import A, W, finish, run, session, setup
from write_fakes import ScriptedLLM, learned, skill_, step_


@pytest.mark.parametrize(("book_sources", "warning"), [
    (["1.2", "2.2.1"], None),  # a step's citation shows its calls; a call's citation its tool
    (["1.2.1", "2.1"], "Step 2 names the tool book, but its sources in 1 run show no call of book."),
    (["1.1", "2.1.1"], "Step 2 names the tool book, but its sources in 2 runs show no call of book."),
])
async def test_a_step_must_cite_a_call_of_its_tool(store, config, book_sources, warning):
    memory = await setup(store, config)
    memory.llm = ScriptedLLM(lambda _: learned(skill_("booking", [
        step_("search", ["1.1.1", "2.1.1"], "search"), step_("book", book_sources, "book")])))
    for cid in ("first", "second"):
        await run(memory, cid)
    sid = await finish(memory, A, await memory.skills.distill(A, conversation_ids=["first", "second"]))
    draft = await memory.skills.get(W, sid)
    assert draft.coverage == 1.0
    assert [w for w in draft.quality_warnings if "names the tool" in w] == ([warning] if warning else [])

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
    for call in (user.skills.list, lambda: user.skills.get(sid), lambda: user.skills.recall("booking")):
        with pytest.raises(ScopeError, match="the agent is retired"):
            await call()
    scope = Scope("u", agent_id="a")
    assert not await memory.skills.list(scope)
    with pytest.raises(NotFoundError):
        await memory.skills.get(scope, sid)
    assert not await memory.skills.recall(scope, "booking")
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


@pytest.mark.parametrize("worker", ["stage", "flush"])
@pytest.mark.parametrize("event", ["reply", "completed", "pending", "conversation", "generation", "instant",
                                    "equivalent", "unrelated"])
async def test_peer_erasure_at_skill_commit(store, config, monkeypatch, worker, event):
    memory = await setup(store, config)
    peer = Memory(store, config=memory.config)
    await peer.setup()
    if event in ("generation", "instant", "equivalent"):
        await memory.forget(Scope("u"))
    traces = [await run(memory, cid) for cid in ("first", "second")]
    job = await memory.skills.distill(A)
    observed = []

    async def intervene():
        observed.append(event)
        if event == "pending":
            async def interrupt(user):
                raise RuntimeError("interrupted after starting erasure")

            monkeypatch.setattr(peer._forget, "wait_for_leases", interrupt)
            with pytest.raises(RuntimeError, match="interrupted after starting"):
                await peer.forget(Scope("u"))
        elif event == "conversation":
            await peer.forget(Scope("u", "second"))
        elif event == "generation":
            await store.write("MATCH (j:PipelineMeta {id:'forget:u'}) SET j.eraseGeneration=j.eraseGeneration+1", {})
        elif event in ("instant", "equivalent"):
            [row] = await store.read("MATCH (j:PipelineMeta {id:'forget:u'}) RETURN j.erasedAt AS at", {})
            at = row["at"]
            at = at + timedelta(microseconds=1) if event == "instant" else at.astimezone(timezone(timedelta(hours=3)))
            await store.write("MATCH (j:PipelineMeta {id:'forget:u'}) SET j.erasedAt=$at", {"at": at})
        else:
            await peer.forget(Scope("other" if event == "unrelated" else "u"))

    if event == "reply":
        invoke = memory.llm.ainvoke

        async def erase_after_reply(*args, **kwargs):
            response = await invoke(*args, **kwargs)
            await intervene()
            return response

        monkeypatch.setattr(memory.llm, "ainvoke", erase_after_reply)
    else:
        # Intervene after all worker-side reads, immediately before the write transaction.
        def interrupt_commit(write):
            async def wrapped(*args):
                if any(query == Q.WorkbenchSkills.DRAFT for query, _ in args[-1]):
                    await intervene()
                return await write(*args)
            return wrapped

        for name in ("write_batch", "write_guarded"):
            monkeypatch.setattr(store, name, interrupt_commit(getattr(store, name)))

    allowed = event in ("equivalent", "unrelated")
    if worker == "stage":
        report = await engine.run_stage(memory, "skills", A, [job.id])
    elif allowed:
        report = (await memory.flush()).stage("skills")
    else:
        with pytest.raises(ProcessingError) as exc:
            await memory.flush()
        report = exc.value.result.stage("skills")
    assert observed == [event] and report.model_calls == 1
    result = await peer.skills.job(W, job.id)
    if allowed:
        assert not report.failed and report.written["skills"] == 1 and result.stage == "done"
        published = await memory.skills.publish(W, result.skill_id, audience="workspace")
        assert published.grounding == tuple(sorted(traces))
        assert (await peer.skills.recall(Scope.agent("b"), "booking"))[0].id == result.skill_id
    else:
        assert report.failed == ("source_erased",) and not report.written
        assert result.stage == "failed" and result.error == "source_erased" and result.skill_id is None
        assert not await store.read("MATCH (n:Skill|SkillVersion|SkillStep|SkillComponent) RETURN n", {})
        assert not await peer.skills.list(W)
        assert not await peer.skills.recall(A, "booking")


async def test_pending_source_blocks_skill_model_call(store, config):
    memory = await setup(store, config)
    await run(memory, "first")
    job = await memory.skills.distill(A, conversation_ids=["first"])
    await store.write(Q.FORGET_JOB_START, {"jobId": "forget:u"})
    report = await engine.run_stage(memory, "skills", A, [job.id])
    assert report.failed == ("source_erased",) and not report.written
    assert not memory.llm.calls
    assert (await memory.skills.job(W, job.id)).error == "source_erased"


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


async def test_skill_list_statement_count_and_ownership(store, config):
    from support.scale_metrics import MeteredStore

    meter = MeteredStore(store)
    m = await setup(meter, config)
    await store.write(
        "CREATE (:Skill {id:'other', space:'agent:b', agentId:'b', latestVersionId:'v-other'})"
        "-[:HAS_VERSION]->(:SkillVersion {id:'v-other'}), "
        "(:Skill {id:'forgotten', space:'agent:a', agentId:'a', retiredReason:'forgotten'})", {})
    wide = session(m, grants_agent_wide("a"))
    counts = []
    for start, size in ((1, 5), (6, 500)):
        await store.write(
            "UNWIND range($start, $size) AS i WITH toString(i) AS n "
            "CREATE (s:Skill {id:n, name:n, agentId:'a', space:'agent:a', createdAt:$now, latestVersionId:'v'+n})"
            "-[:HAS_VERSION]->(v:SkillVersion {id:'v'+n}) "
            "CREATE (v)-[:HAS_STEP]->(:SkillStep {id:'step'+n, position:1, description:'do '+n}) "
            "CREATE (v)-[:DISTILLED_FROM]->(:ReasoningTrace {id:'trace'+n})",
            {"start": start, "size": size, "now": m._now()})
        meter.reset()
        items = await m.skills.list(A, limit=size + 1)
        counts.append(meter.statements)
        assert len(items) == size
        assert await wide.skills.list(limit=size + 1) == items
        assert all(item.agent_id == "a" and item.name is None and not item.steps and not item.grounding for item in items)
        assert items[0] == await m.skills.get(A, items[0].id)
        # A reviewer can inspect the same selected drafts with their own steps and sources.
        listed = await session(m, grants_workspace()).skills.list(limit=size + 1)
        full = [s for s in listed if s.agent_id == "a"]
        assert len(listed) == size + 1
        assert [s.id for s in full] == [s.id for s in items]
        assert all(s.name == s.id and s.version == "v" + s.id and s.steps == ("do " + s.id,)
                   and s.grounding == ("trace" + s.id,) for s in full)
    assert counts[0] == counts[1]
