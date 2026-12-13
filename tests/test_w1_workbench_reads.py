"""Check tokens in workbench objects against independent scope and session expectations."""

import json

import pytest

from neo4j_agent_memory import Memory, NotFoundError, Scope, VisibilityError, engine
from neo4j_agent_memory.spaces import grants_agent_wide
from test_w1_isolation import bind, matrix
from test_write_resolve import BAND, Names, naming
from write_fakes import ScriptedLLM, learned, skill_, step_

W = Scope.workspace()
PAIR = {"tokPairLisbon", "tokPairLisboa"}
DRAFT = {"tokdraftonly", "tokDraftStep"}
PUBLISHED = {"tokpublishedskill", "tokPublishedStep"}
VERDICT = {"tokVerdictNoteVA", "tokVerdictReasonVA"}
OBSERVATION = {"tokObservationVA"}
TOKENS = PAIR | DRAFT | PUBLISHED | VERDICT | OBSERVATION
QUERY = " ".join(sorted(TOKENS))


def tokens(value):
    return {token for token in TOKENS if token in str(value)}


async def seed(memory):
    await memory.setup()
    await memory.agents.create(W, "A", name="Support", criteria=["Track shipment"])
    va = Scope("V", "va", agent_id="A")
    await memory.runs.start(va)
    for city in ("tokPairLisbon", "tokPairLisboa"):
        await memory.short_term.add_message(va, "user", f"Check {city}.")
        assert (await memory.flush()).complete
    trace = await memory.reasoning.start_trace(va, "Find parcel")
    step = await memory.reasoning.add_step(va, trace.id, action="Locate")
    await memory.reasoning.record_tool_call(va, step.id, "track", {}, result="in transit", status="success")
    await memory.reasoning.complete_trace(va, trace.id, success=True)
    await memory.runs.complete(va, success=True)
    await memory.verdicts.request_judge(va)
    assert (await memory.flush()).complete
    ids = []
    for name, desc in (("tokdraftonly", "tokDraftStep"), ("tokpublishedskill", "tokPublishedStep")):
        memory.llm.by_format["Learned"] = lambda _, n=name, d=desc: learned(
            skill_(n, [step_("track", ["1.1.1"], "track", d)]))
        job = await memory.skills.distill(W, agent_id="A")
        assert not (await engine.run_stage(memory, "skills", W, [job.id])).failed
        sid = (await memory.skills.job(W, job.id)).skill_id
        [item] = await memory.store.read("MATCH (s:Skill {id:$id}) RETURN s.identifier AS identifier", {"id": sid})
        ids.append((sid, item["identifier"], job.id))
    await memory.skills.publish(W, ids[1][0], audience="agent")
    [obs] = await memory.store.read("MATCH (o:Observation) RETURN o.identifier AS identifier", {})
    return ids, obs["identifier"]


async def exercise(memory, scope, ctx, records, *, shared):
    ids, obs = records
    target, args = (memory.session(ctx), ()) if ctx else (memory, (scope,))
    workspace = scope == W
    agent_a = scope.agent_id == "A"
    user_v = scope.user_id == "V"
    allowed = set()
    found = set()
    if workspace:
        allowed.update(PAIR | DRAFT)
    if user_v or workspace:
        allowed.update(VERDICT)
    if (user_v and agent_a) or workspace:
        allowed.update(OBSERVATION)
    if shared or workspace or agent_a:
        allowed.update(PUBLISHED)

    def check(name, result, expected):
        seen = tokens(result)
        assert seen <= expected, (scope, bool(ctx), name, seen - expected)
        found.update(seen)

    if workspace:
        [pair] = await target.review.pending(*args)
        check("pending", pair, PAIR)
    else:
        with pytest.raises(VisibilityError):
            await target.review.pending(*args)
    if workspace or scope.user_id:
        run_scope = Scope(scope.user_id, "va", agent_id=scope.agent_id) if not workspace else W
        pos, kw = ((run_scope,), {}) if not ctx and not workspace else (
            (() if ctx else (W,)), {"conversation_id": "va"})
        for method in (target.verdicts.list, target.verdicts.effective):
            if user_v or workspace:
                check("verdict", await method(*pos, **kw), VERDICT)
            else:
                with pytest.raises(NotFoundError):
                    await method(*pos, **kw)
    else:
        with pytest.raises(VisibilityError):
            await target.verdicts.list(*args, conversation_id="va")
    if workspace or (scope.user_id and scope.agent_id):
        check("observations", await target.runs.observations(*args), allowed & OBSERVATION)
    else:
        with pytest.raises(VisibilityError):
            await target.runs.observations(*args)
    if allowed & OBSERVATION:
        check("lookup observation", await target.lookup(*args, obs), OBSERVATION)
    else:
        with pytest.raises(NotFoundError):
            await target.lookup(*args, obs)
    visible = allowed & (DRAFT | PUBLISHED)
    check("list", await target.skills.list(*args), visible)
    for idx, (sid, identifier, job_id) in enumerate(ids):
        # The job stays with its agent when the resulting skill moves.
        if workspace or agent_a:
            job = await target.skills.job(*args, job_id)
            assert job.skill_id == sid
            check("job", job, set())
        else:
            with pytest.raises(NotFoundError):
                await target.skills.job(*args, job_id)
        if workspace or agent_a or (shared and idx):
            check("get", await target.skills.get(*args, sid), visible)
        else:
            with pytest.raises(NotFoundError):
                await target.skills.get(*args, sid)
        if idx and visible & PUBLISHED:
            check("lookup", await target.lookup(*args, identifier), PUBLISHED)
        else:
            with pytest.raises(NotFoundError):
                await target.lookup(*args, identifier)
    check("recall", await target.skills.recall(*args, QUERY), visible & PUBLISHED)
    check("procedures", await target.recall_procedures(QUERY, *args), visible & PUBLISHED)
    # Entity names are shared, unlike the review pair that contains them.
    check("context", await target.context(QUERY, *args), (allowed - DRAFT) | PAIR)
    assert found >= allowed, (scope, bool(ctx), allowed - found)
    return found


async def test_workbench_read_matrix(store, config):
    response = {"value": "success", "score": 1, "rationale": "tokVerdictReasonVA",
                "criteria": [{"index": 1, "met": True, "note": "tokVerdictNoteVA"}]}
    llm = ScriptedLLM(by_format={
        "Extracted": naming(*[(city, "location") for city in sorted(PAIR)]),
        "CriteriaJudgement": lambda _: json.dumps(response),
        "Summary": lambda _: json.dumps({"summary": "tokObservationVA"}),
    })
    cfg = config.with_values({
        "agents.enabled": True, "outcome.runs": True, "extract.enabled": True, "resolve.enabled": True,
        "summarize.enabled": True, "summarize.stretch_targets": 2, "summarize.levels": ["observation"],
        "procedures.recall": True,
    })
    memory = Memory(store, Names({"tokPair" + name: vector for name, vector in BAND.items()}), cfg, llm=llm)
    records = await seed(memory)
    for shared in (False, True):
        if shared:
            await memory.skills.publish(W, records[0][1][0], audience="workspace")
        for scope, grants, _ in matrix(False):
            expected = await exercise(memory, scope, None, records, shared=shared)
            assert await exercise(memory, scope, bind(memory, scope, grants), records, shared=shared) == expected
            if scope._wide == "agent":
                ctx = bind(memory, scope, grants_agent_wide(scope.agent_id, "T"), team="T")
                assert await exercise(memory, scope, ctx, records, shared=shared) == expected
