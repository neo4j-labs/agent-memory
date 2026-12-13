"""Per-agent UTC budgets. A rejected write leaves no domain data or partial charge."""

from datetime import datetime, timedelta, timezone

import pytest

from neo4j_agent_memory import Memory, ProcessingError, QuotaError, Scope
from support.recording import dump
from write_fakes import ScriptedLLM, ent, extract_reply


async def test_explicit_quota(store, config):
    now = datetime(2026, 1, 1, 23, 59, tzinfo=timezone.utc)
    memory = Memory(store, config=config.with_values({"agents.enabled": True, "agents.max_items_per_day": 2}),
                    clock=lambda: now)
    await memory.setup()
    a = Scope("u", agent_id="a")
    fact = await memory.long_term.add_fact(a, "Delta", "is", "public", level="agent", statement_id="first")
    await memory.long_term.add_entity(a, "Delta", "company", description="First")
    await memory.long_term.add_entity(a, "Delta", "company", description="First")
    before = await dump(store)
    assert await memory.long_term.add_fact(a, "Delta", "is", "public", level="agent", statement_id="first") == fact
    with pytest.raises(QuotaError):
        await memory.long_term.add_entity(a, "Delta", "company", description="Second")
    with pytest.raises(QuotaError):
        await memory.reasoning.record_decision(Scope("v", agent_id="a"), level="agent", chosen="Go")
    assert await dump(store) == before
    await memory.long_term.add_fact(a, "I", "like", "Delta")
    await memory.long_term.add_fact(Scope("u", agent_id="b"), "Delta", "is", "public", level="agent")
    now += timedelta(minutes=1)
    await memory.long_term.add_entity(a, "Delta", "company", description="Second")


async def test_window_quota(store, config):
    llm = ScriptedLLM(extract_reply([ent("Ada", description="An engineer"), ent("Jane", description="A lawyer")]))
    cfg = config.with_values({"agents.enabled": True, "agents.max_items_per_day": 1, "extract.enabled": True})
    memory = Memory(store, config=cfg, llm=llm)
    await memory.setup()
    await memory.remember(Scope("u", "run"), [{"role": "user", "content": "Ada and Jane are good friends."}])
    with pytest.raises(ProcessingError, match="QuotaError") as failure:
        await memory.flush()
    assert failure.value.result.failed
    assert not await store.read("MATCH (e:Entity) RETURN e.id", {})
    assert not await store.read("MATCH (p:PipelineMeta) WHERE p.used IS NOT NULL RETURN p.id", {})
