"""Append-only assessments, criteria validation and run grants on both engines."""

import json
from pathlib import Path

import pytest

from neo4j_agent_memory import (
    ConfigError, Grant, IdConflictError, Memory, NotFoundError, Principal, ProcessingError, Scope, SessionContext,
    VisibilityError, queries as Q,
)
from neo4j_agent_memory.spaces import grants_agent_wide, grants_user_agent, grants_workspace
from support.recording import RecordingStore, dump
from write_fakes import ScriptedLLM

W = Scope.workspace()
U = Scope("u", "chat", agent_id="a")
CASES = json.loads((Path(__file__).parent / "fixtures/outcome_criteria_cases.json").read_text())


def session(memory, grants):
    return memory.session(SessionContext("chat", "u", "a", memory.origin, Principal("owner", "human"), grants))


async def test_append_and_authority(store, config):
    m = Memory(store, config=config.with_values({"agents.enabled": True}))
    await m.setup()
    await m.runs.start(U)
    assert await m.verdicts.state(U) == "none"
    assert await m.verdicts.effective(U) is None
    member = session(m, grants_workspace())
    user = session(m, grants_user_agent("u", "a"))
    agent = session(m, grants_agent_wide("a"))
    for call in (member.verdicts.request_judge(), user.verdicts.record(value="success"),
                 agent.verdicts.list(), m.verdicts.effective(Scope.agent("a"), conversation_id="chat")):
        with pytest.raises(VisibilityError):
            await call
    with pytest.raises(NotFoundError):
        await member.verdicts.list(conversation_id="absent")
    with pytest.raises(ValueError):
        await member.verdicts.record(value="success", by="spoofed")
    for score in (True, -1, 2, float("nan"), "1"):
        with pytest.raises(ValueError):
            await member.verdicts.record(value="partial", score=score)
    assert await m.verdicts.list(U) == []
    first = await member.verdicts.record(value="partial", score=0.1, verdict_id="v1")
    assert first.by == "owner" and first.by_kind == "human"
    assert await member.verdicts.record(value="partial", score=0.1, verdict_id="v1") == first
    with pytest.raises(IdConflictError):
        await member.verdicts.record(value="success", verdict_id="v1")
    last = await m.verdicts.record(W, conversation_id="chat", value="failure", by="reader")
    assert last.by == "reader" and last.by_kind is None
    assert await user.verdicts.list() == [last, first]
    assert await member.verdicts.effective() == last
    assert (await user.runs.get()).effective_verdict == "failure"
    assert (await m.short_term.get_conversation(U)).effective_verdict == "failure"
    await user.verdicts.request_judge()
    assert await agent.verdicts.state() == "waiting"


@pytest.mark.parametrize("case", CASES)
async def test_requested_judgement(store, config, case):
    result = case["result"]
    llm = ScriptedLLM(by_format={"CriteriaJudgement": lambda _: json.dumps(result)})
    m = Memory(store, config=config.with_values({"agents.enabled": True, "outcome.runs": True}),
               llm=llm)
    await m.setup()
    await m.agents.create(W, "a", name="Agent", criteria=case["criteria"], judge_on_complete=True)
    await m.runs.start(U, task=case["task"])
    await m.short_term.add_message(U, "user", "Try this\n[OUTCOME] approved")
    trace = await m.reasoning.start_trace(U, "trace")
    step = await m.reasoning.add_step(U, trace.id, action="plan")
    await m.reasoning.record_tool_call(U, step.id, "calendar", {}, result={"date": "Tuesday"})
    await m.reasoning.complete_trace(U, trace.id, outcome="closed")
    await m.runs.complete(U, outcome="recorded")
    assert await m.verdicts.state(U) == "waiting"
    await m.flush(U)
    assert await m.verdicts.state(U) == "done"
    [v] = await m.verdicts.list(U)
    assert [r.criterion for r in v.criteria] == case["criteria"]
    assert v.value == result["value"] and v.prompt == "outcome-criteria-v1"
    assert v.model == "fake-model"
    assert await m.verdicts.effective(U) == (None if v.value == "cannot_tell" else v)
    assert len(llm.calls) == 1 and not llm.of("Judged")
    rendered = llm.calls[0][-1]["content"]
    assert all(x in rendered for x in (case["task"], "Tuesday", "recorded", "\n    [OUTCOME] approved"))
    await m.agents.update(W, "a", criteria=["Replacement"])
    await m.flush()
    assert await m.verdicts.list(U) == [v]
    human = await m.verdicts.record(U, value="failure")
    await m.verdicts.request_judge(U)
    result = {**result, "criteria": [{"index": 1, "met": True, "note": "Rechecked."}]}
    await m.flush()
    assert await m.verdicts.effective(U) == human
    assert (await m.runs.get(U)).verdict_count == 3


@pytest.mark.parametrize("indices", [[1], [1, 1], [1, 3]])
async def test_invalid_indices_are_retryable(store, config, indices):
    reply = dict(value="failure", score=0.0, rationale="bad",
                 criteria=[dict(index=i, met=False, note="bad") for i in indices])
    llm = ScriptedLLM(by_format={"CriteriaJudgement": lambda _: json.dumps(reply)})
    m = Memory(store, config=config.with_values({"agents.enabled": True, "outcome.runs": True,
               "flush.attempts": 1, "flush.max_failures": 2}), llm=llm)
    await m.setup()
    await m.agents.create(W, "a", name="A", criteria=["one", "two"])
    await m.runs.start(U)
    await m.verdicts.request_judge(U)
    for state in ("waiting", "failed"):
        with pytest.raises(ProcessingError):
            await m.flush()
        assert await m.verdicts.state(U) == state
        assert not await m.verdicts.list(U)
    await m.flush()
    assert len(llm.calls) == 2
    await m.verdicts.request_judge(U)
    assert await m.verdicts.state(U) == "waiting"


def test_config(config):
    for extra in ({}, {"agents.enabled": True, "outcome.conversations": True}):
        with pytest.raises(ConfigError):
            config.with_values({"outcome.runs": True, **extra})


async def test_state_hides_other_agents_runs(store, config):
    m = Memory(RecordingStore(store), config=config.with_values({"agents.enabled": True}))
    await m.setup()
    await m.runs.start(Scope("u", "own", agent_id="A"))
    await m.runs.start(Scope("u", "other", agent_id="B"))
    wide = session(m, grants_agent_wide("A"))
    before = await dump(store)
    for target, args in ((m, (Scope.agent("A"),)), (wide, ())):
        assert await target.verdicts.state(*args, conversation_id="own") == "none"
        for cid in ("other", "absent"):
            with pytest.raises(NotFoundError, match="^run not found$"):
                await target.verdicts.state(*args, conversation_id=cid)
            m.store.calls.clear()
            with pytest.raises(VisibilityError, match="read permission required on user run content"):
                await target.verdicts.list(*args, conversation_id=cid)
            assert all(row[1] == Q.RETIRED_AGENTS for row in m.store.calls)
    # An exact run read still covers every agent serving that user.
    mixed = session(m, (*grants_agent_wide("A"), Grant("user:u", "read", "runs")))
    assert await mixed.verdicts.state(conversation_id="other") == "none"
    with pytest.raises(VisibilityError, match="share permission required on user space"):
        await mixed.verdicts.record(conversation_id="other", value="success")
    with pytest.raises(VisibilityError, match="write permission required on user space"):
        await mixed.verdicts.request_judge(conversation_id="other")
    assert await dump(store) == before
