"""Recovery contracts for conflicts, redaction and the synchronous and async tools."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from neo4j_agent_memory import (
    AgentMemoryError, ConfigError, ConflictError, HookError, IdConflictError, Memory, ProcessingError,
    Scope, ScopeError, StaleError, VisibilityError, engine, tools,
)
from neo4j_agent_memory.outbox import entries
from neo4j_agent_memory.write.skills import _redact_draft
from support import skill_scenarios as skills
from support.curation_scenarios import W, differing, evidence, reviewer, scripted
from support.recording import dump, unchanged
from support.sync_cases import RUN, pair as pair

A = Scope("sam", "run", agent_id="a")


@pytest.fixture
async def workbench(store, config):
    memory = Memory(store, config=config.with_values({"agents.enabled": True}))
    await memory.setup()
    return memory


def test_error_hierarchy():
    for error in (ConflictError, StaleError, HookError, ConfigError):
        assert issubclass(error, AgentMemoryError) and issubclass(error, ValueError)
    assert issubclass(StaleError, ConflictError)
    assert issubclass(IdConflictError, ScopeError) and not issubclass(IdConflictError, ConflictError)
    assert not issubclass(HookError, ConflictError)


async def test_decision_and_relationship_conflicts(store, config):
    memory = Memory(store, config=config)
    await memory.setup()
    scope = Scope("user", "run")
    fact = await memory.long_term.add_fact(scope, "train", "arrives", "today", statement_id="same")
    await memory.short_term.add_message(scope, "user", "when?", message_id=fact.id)
    await store.write("CREATE (:Statement:Decision {id:'stage', userId:'user', origin:'distill'})", {})
    a = await memory.long_term.add_entity(scope, "NY", "place")
    b = await memory.long_term.add_entity(scope, "New York", "place")
    await memory.long_term.merge_duplicate_entities(scope, a.id, b.id)
    async with unchanged(store):
        for options, message in [
            ({"decision_id": fact.id}, "another kind"),
            ({"decision_id": "stage"}, "written by a write stage"),
            ({"based_on": [fact.id]}, "names both a Message and a Statement"),
            ({"entities": [a.id]}, f"merged into {b.id}"),
            ({"rules": [fact.id]}, "is not a policy rule"),
        ]:
            with pytest.raises(ConflictError, match=message) as conflict:
                await memory.reasoning.record_decision(scope, chosen="train", **options)
            assert type(conflict.value) is ConflictError
        with pytest.raises(ConflictError, match="has already been merged"):
            await memory.long_term.merge_duplicate_entities(scope, a.id, b.id)
        with pytest.raises(ConflictError, match=f"relate {b.id} instead"):
            await memory.long_term.add_relationship(scope, a.id, b.id, "near")
        with pytest.raises(ConflictError, match="rev is not held"):
            await memory.forget_memory(scope, fact.identifier, rev="missing", reason="error")
        with pytest.raises(ValueError, match="into itself") as bad:
            await memory.long_term.merge_duplicate_entities(scope, b.id, b.id)
        assert type(bad.value) is ValueError


async def test_unmerge_requires_a_live_survivor(store, workbench):
    a = await workbench.long_term.add_entity(A, "NY", "place")
    with pytest.raises(ConflictError, match="not a merged entity"):
        await workbench.review.unmerge(W, a.id)
    await store.write("MATCH (e:Entity {id:$id}) SET e.mergedInto='missing'", {"id": a.id})
    with pytest.raises(ConflictError, match="not a live entity"):
        await workbench.review.unmerge(W, a.id)


async def test_agent_and_run_conflicts(store, workbench):
    await workbench.agents.create(W, "retired", name="Old")
    await workbench.agents.delete(W, "retired")
    at = datetime(2026, 1, 1, tzinfo=timezone.utc)
    await workbench.short_term.add_message(A, "user", "hello", created_at=at)
    async with unchanged(store):
        with pytest.raises(ConflictError, match="cannot update a deleted agent"):
            await workbench.agents.update(W, "retired", name="New")
        with pytest.raises(IdConflictError):
            await workbench.agents.create(W, "retired", name="New")
        with pytest.raises(ConflictError, match="runs absent from agent"):
            await workbench.run_sets.create(W, agent_id="b", name="test", conversation_ids=[A.conversation_id])
        with pytest.raises(ConflictError, match="after the first message"):
            await workbench.runs.start(A, started_at=at + timedelta(seconds=1))
        with pytest.raises(ConflictError, match="before the start or last message"):
            await workbench.runs.complete(A, completed_at=at - timedelta(seconds=1))


async def test_only_failed_outbox_entries_can_change(pair):
    memory, _, remote = pair
    await memory.slices.pull(remote, users=["sam"])
    await memory.runs.start(RUN)
    [pending] = await entries(memory, ["pending"])
    for change in (memory.outbox.retry, memory.outbox.discard):
        with pytest.raises(ConflictError, match="only rejected and blocked"):
            await change([pending.id])


async def test_curation_conflicts_and_required_hook(store, config):
    memory = Memory(store, config=config.with_values({"agents.enabled": True, "curation.enabled": True}))
    await memory.setup()
    team = Scope("sam", team_id="blue")
    fact = await memory.long_term.add_fact(A, "Park", "opens", "daily", level="agent")
    private = await memory.long_term.add_fact(team, "user", "likes", "trains", level="team")
    await store.write("CREATE (:Observation {id:'summary', space:'team:blue', curated:true, rev:'one'})", {})
    async with unchanged(store):
        with pytest.raises(ConflictError, match="promotion requires current team items"):
            await memory.curation.promote(W, [fact.id])
        with pytest.raises(ConflictError, match="demotion requires an unchanged"):
            await memory.curation.demote(W, [fact.id], reason="withdraw")
        with pytest.raises(ConflictError, match="remove requires a curated item"):
            await memory.curation.remove(W, [fact.id])
        with pytest.raises(ConflictError, match="ineligible team statement"):
            await memory.curation.promote(W, [private.id])
        with pytest.raises(ConfigError, match="team summaries require a redaction hook"):
            await memory.curation.promote(W, ["summary"])
    await store.write("CREATE (:Observation {id:$id, space:'team:blue', curated:true, rev:'one'})", {"id": fact.id})
    with pytest.raises(ConflictError, match="ambiguous memory id"):
        await memory.curation.remove(W, [fact.id])


def broken(text):
    # Even if the caller raises the library's own error, discard all its data.
    raise HookError("secret exception " + text, hook="secret hook")


def wrong_type(text):
    return {"secret result": text}


def assert_safe(error, message):
    assert error.hook == "curation.redact" and error.args == (message,)
    assert error.__cause__ is None and error.__context__ is None


@pytest.mark.parametrize("hook", [broken, wrong_type])
async def test_failed_promotion_keeps_only_a_fixed_review_reason(store, config, hook):
    memory, row = await differing(store, config, extra={"curation.redact": hook})
    reason = "redaction failed during promotion"
    with pytest.raises(HookError) as raised:
        await reviewer(memory).review.decide(row.id, "promote", text="secret input")
    assert_safe(raised.value, reason if hook is broken else "curation.redact must return text")
    [pending] = await memory.review.pending(W, kind="promotion")
    assert pending.id == row.id and pending.reason == reason
    assert "secret" not in repr(await dump(store))


@pytest.mark.parametrize("hook", [broken, wrong_type])
async def test_skill_hook_and_worker_report(store, config, hook):
    draft = SimpleNamespace(name="secret input", steps=[], components=[])
    with pytest.raises(HookError) as raised:
        _redact_draft(draft, hook)
    assert_safe(raised.value, "curation.redact failed on a skill draft" if hook is broken
                else "curation.redact must return text")
    memory = await skills.setup(store, config.with_values({"curation.redact": hook}))
    for cid in ("one", "two"):
        await skills.run(memory, cid)
    job = await memory.skills.distill(skills.A, conversation_ids=["one", "two"])
    if hook is broken:
        report = await engine.run_stage(memory, "skills", skills.A, [job.id])
    else:
        with pytest.raises(ProcessingError) as failure:
            await memory.flush()
        report = failure.value.result.stage("skills")
    assert report.failed == ("HookError",)
    failed = await memory.skills.job(skills.A, job.id)
    assert failed.error == "HookError" and failed.stage == "failed" and not failed.skill_id
    assert "secret" not in repr(report) + repr(await dump(store))
    assert not await store.read("MATCH (s:Skill) RETURN s.id", {})


async def test_non_text_summary_raises_before_review(store, config):
    memory = await scripted(store, config, extra={"summarize.enabled": True, "curation.redact": lambda _: None})
    memory.llm.by_format["Summary"] = lambda _: '{"summary":"sensitive"}'
    await evidence(memory, "sam", "a")
    with pytest.raises(HookError) as raised:
        await memory.flush()
    assert_safe(raised.value, "curation.redact must return text")
    with pytest.raises(HookError) as raised:
        await engine.run_stage(memory, "curation", W)
    assert_safe(raised.value, "curation.redact must return text")
    assert not await memory.review.pending(W, kind="promotion")


@pytest.mark.parametrize(("error", "text"), [
    (ConflictError("cannot update a deleted agent"), "ConflictError: cannot update a deleted agent"),
    (StaleError("review item is no longer pending"), "StaleError: review item is no longer pending"),
    (HookError("curation.redact must return text", hook="curation.redact"), "HookError: curation.redact must return text"),
    (ConfigError("team summaries require a redaction hook"), "ConfigError: team summaries require a redaction hook"),
    (VisibilityError("read permission required on team space", permission="read", space="team:private"),
     "VisibilityError: read permission required on team space"),
])
async def test_tools_render_type_and_message_only(error, text):
    args = (Scope("u", "c"), "memory_search", {"query": "x"})
    assert await tools.call_tool(SimpleNamespace(search=AsyncMock(side_effect=error)), *args) == {"error": text}
    assert tools.call_tool_sync(SimpleNamespace(search=Mock(side_effect=error)), *args) == {"error": text}
