"""The public single-stage entries in `neo4j_agent_memory.engine`."""

from __future__ import annotations

import pytest

from neo4j_agent_memory import FlushResult, ProcessingError, Scope, StageReport, engine
from neo4j_agent_memory.write.llm import ModelCallError, OutputError, WindowAbandoned


async def test_public_entries_refuse_a_stage_object(monkeypatch):
    async def unexpected(*args):
        raise AssertionError("the internal runner must not receive a stage object")

    monkeypatch.setattr(engine.runner, "run_stage", unexpected)
    monkeypatch.setattr(engine.runner, "reset_stage", unexpected)
    with pytest.raises(TypeError, match="stage name"):
        await engine.run_stage(object(), object(), Scope("u", conversation_id="c"), ["m"])
    with pytest.raises(TypeError, match="stage name"):
        await engine.reset_stage(object(), object(), Scope("u"))


@pytest.mark.parametrize("failure", [
    ModelCallError("distill", "model", ValueError("unavailable")),
    OutputError("distill: unreadable reply"),
    WindowAbandoned("distill"),
])
async def test_run_stage_adapts_model_failures(monkeypatch, failure):
    async def fail(*args):
        raise failure

    monkeypatch.setattr(engine.runner, "run_stage", fail)
    with pytest.raises(ProcessingError) as caught:
        await engine.run_stage(object(), "distill", Scope("u", conversation_id="c"), ["m"])

    assert caught.value.__cause__ is failure
    assert caught.value.result == FlushResult(
        stages=(StageReport(stage="distill", failed=(str(failure),)),),
    )
