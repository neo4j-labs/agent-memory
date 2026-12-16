"""Flush timing, record cardinality and the privacy boundary of every package log field."""

import logging
from dataclasses import replace

import pytest

from neo4j_agent_memory import FlushResult, Memory, MemoryConfig, ProcessingError, Scope, StageReport
from neo4j_agent_memory.write import curation, runner, salience
from neo4j_agent_memory.write.leases import FlushLeases
from support import skill_scenarios
from write_fakes import ScriptedLLM, distill_reply, ent, extract_reply

SCOPE = Scope("private-user", "private-conversation")
MESSAGE = {"role": "user", "content": "My name is private-message."}


@pytest.fixture(autouse=True)
def package_logs(caplog):
    caplog.set_level(logging.DEBUG, logger="neo4j_agent_memory")
    yield
    for record in caplog.get_records("call"):
        if record.name.startswith("neo4j_agent_memory"):
            assert "private-" not in record.getMessage()
            assert "private-" not in repr(vars(record))  # includes msg, args and every extra
            assert record.exc_info is None and record.stack_info is None


def records(caplog):
    return [record for record in caplog.records if record.name == "neo4j_agent_memory.write"]


def fields(record):
    standard = vars(logging.makeLogRecord({})).keys() | {"message", "asctime"}
    return {key: value for key, value in vars(record).items() if key not in standard}


def test_durations_do_not_affect_equality():
    stage = StageReport("distill")
    result = FlushResult((stage,))
    assert stage.elapsed_seconds is result.elapsed_seconds is None
    timed = replace(stage, elapsed_seconds=1.5)
    assert stage == timed
    assert result == FlushResult((timed,), elapsed_seconds=3.0)


async def test_interleaved_stages_and_call_totals(store, monkeypatch, caplog):
    config = MemoryConfig().with_values({"distill.enabled": True, "extract.enabled": True})
    llm = ScriptedLLM(by_format={"Distilled": distill_reply, "Extracted": extract_reply([ent("private-reply")])})
    memory = Memory(store, config=config, llm=llm)
    await memory.setup()
    await memory.remember(SCOPE, [MESSAGE])
    now = 10.0
    memory._timer = lambda: now
    window_pass, release = runner._window_pass, FlushLeases.release
    visits = []

    async def timed_pass(run, *args):
        nonlocal now
        visits.append(run.stage.name)
        now += 2 if run.stage.name == "distill" else 3
        return await window_pass(run, *args)

    async def timed_release(leases):
        nonlocal now
        now += 7  # part of the whole call only
        await release(leases)

    monkeypatch.setattr(runner, "_window_pass", timed_pass)
    monkeypatch.setattr(FlushLeases, "release", timed_release)
    result = await memory.flush()
    assert visits == ["distill", "extract"] * 2
    assert [report.elapsed_seconds for report in result.stages] == [4.0, 6.0]
    assert result.elapsed_seconds == 17.0
    first, second, call = records(caplog)
    for record, stage in zip((first, second), result.stages):
        assert record.levelno == logging.INFO
        assert fields(record) == {
            "stage": stage.stage, "windows": 1, "model_calls": 1,
            "written": sum(stage.written.values()), "dropped": sum(stage.dropped.values()),
            "failed": 0, "skipped": 0, "elapsed_seconds": stage.elapsed_seconds,
        }
    assert call.levelno == logging.INFO
    assert fields(call) == {"passes": 1, "deferred": False, "held": 0, "elapsed_seconds": 17.0}


async def test_window_and_user_failures_keep_details_in_reports_only(store, monkeypatch, caplog):
    config = MemoryConfig().with_values({"distill.enabled": True, "salience.enabled": True, "flush.attempts": 2})
    now = 0.0

    def fail_window(text):
        nonlocal now
        now += 1
        raise RuntimeError(f"private-error quoting private-reply and {text}")

    async def fail_user(memory, user):
        nonlocal now
        now += 5
        raise ValueError(f"private-analysis {user} private-statement")

    monkeypatch.setattr(runner, "RETRY_BACKOFF_SECONDS", 0)
    monkeypatch.setattr(salience, "degree_scores", fail_user)
    memory = Memory(store, config=config, llm=ScriptedLLM(fail_window, model_name="private-model"))
    await memory.setup()
    await memory.remember(SCOPE, [MESSAGE])
    await memory.long_term.add_fact(SCOPE, "user", "likes", "private-statement")
    memory._timer = lambda: now
    with pytest.raises(ProcessingError) as caught:
        await memory.flush()
    result = caught.value.result
    assert "private-error" in result.stage("distill").failed[0]
    assert "private-analysis" in result.stage("salience").failed[0]
    assert [report.elapsed_seconds for report in result.stages] == [2.0, 5.0]
    assert result.elapsed_seconds == 7.0
    window, distill, user, analysis, call = records(caplog)
    assert window.levelno == user.levelno == logging.WARNING
    assert fields(window) == {"stage": "distill", "error_type": "ModelCallError"}
    assert fields(user) == {"stage": "salience", "error_type": "ValueError"}
    assert distill.levelno == analysis.levelno == call.levelno == logging.INFO
    assert distill.model_calls == 2
    assert distill.failed == analysis.failed == 1
    assert call.elapsed_seconds == result.elapsed_seconds


async def test_skills_curation_and_hook_privacy(store, config, monkeypatch, caplog):
    now = 0.0
    inputs = []

    def redact(text):
        nonlocal now
        inputs.append(text)
        now += 1
        return "private-hook-output"

    catalogue = curation._catalogue

    async def timed_catalogue(*args, **kwargs):
        nonlocal now
        now += 5
        return await catalogue(*args, **kwargs)

    monkeypatch.setattr(curation, "_catalogue", timed_catalogue)
    config = config.with_values({"agents.enabled": True, "curation.enabled": True, "curation.redact": redact})
    memory = await skill_scenarios.setup(store, config)
    await skill_scenarios.run(memory, "private-conversation")
    await memory.skills.distill(skill_scenarios.A, name="private-hook-input")
    memory._timer = lambda: now
    result = await memory.flush()
    assert "private-hook-input" in inputs
    assert result.stage("skills").elapsed_seconds == len(inputs)
    assert result.stage("curation").elapsed_seconds == 5.0
    assert result.elapsed_seconds == len(inputs) + 5.0
    skills, curate, call = records(caplog)
    assert (skills.stage, curate.stage) == ("skills", "curation")
    assert call.elapsed_seconds == result.elapsed_seconds


async def test_off_and_unrun_steps_have_no_duration_or_log(store, caplog):
    assert (await Memory(store).flush()).elapsed_seconds is None
    assert not [r for r in caplog.records if r.name.startswith("neo4j_agent_memory")]
    config = MemoryConfig().with_values({"salience.enabled": True})
    memory = Memory(store, config=config)
    await memory.setup()
    await memory.remember(SCOPE, [MESSAGE])
    result = await memory.flush(SCOPE)
    assert result.stage("salience").elapsed_seconds is None
    call, = records(caplog)
    assert call.passes == 0


async def test_held_work_is_only_a_count_in_logs(store, monkeypatch, caplog):
    async def held(leases, stage, row):
        leases.held[stage, row["id"]] = None
        return None

    monkeypatch.setattr(FlushLeases, "conversation", held)
    config = MemoryConfig().with_values({"distill.enabled": True})
    memory = Memory(store, config=config, llm=ScriptedLLM(distill_reply))
    await memory.setup()
    await memory.remember(SCOPE, [MESSAGE])
    result = await memory.flush()
    assert result.held == (("distill", "private-conversation"),)
    stage, call = records(caplog)
    assert stage.windows == 0
    assert call.deferred and call.held == 1
