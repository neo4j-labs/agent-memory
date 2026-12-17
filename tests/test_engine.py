"""The public single-stage entries in `neo4j_agent_memory.engine`."""

from __future__ import annotations

import pytest

from graph_seed import entity, groups, say
from neo4j_agent_memory import ConfigError, FlushResult, Memory, MemoryConfig, ProcessingError, Scope, StageReport, engine
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.write import communities
from neo4j_agent_memory.write.llm import ModelCallError, OutputError, WindowAbandoned
from support.recording import RecordingStore, assert_scoped_discovery
from write_fakes import ScriptedLLM, distill_reply


async def test_direct_stage_and_analysis_durations(store, monkeypatch):
    from neo4j_agent_memory.write import salience

    now = 1.0
    degree_scores = salience.degree_scores

    def answer(text):
        nonlocal now
        now += 2.5
        return distill_reply(text)

    async def scores(memory, user):
        nonlocal now
        now += 4.5
        return await degree_scores(memory, user)

    monkeypatch.setattr(salience, "degree_scores", scores)
    config = MemoryConfig().with_values({"distill.enabled": True, "salience.enabled": True})
    memory = Memory(store, config=config, llm=ScriptedLLM(answer))
    memory._timer = lambda: now
    await memory.setup()
    scope = Scope("u1", "c1")
    message, = await memory.remember(scope, [{"role": "user", "content": "I live in Lisbon."}])
    assert (await engine.run_stage(memory, "distill", scope, [message.id])).elapsed_seconds == 2.5
    assert (await engine.run_analysis(memory, "salience", Scope("u1"))).elapsed_seconds == 4.5


class NoStore:
    """A store that fails if a configuration-only check tries to use it."""

    async def read(self, cypher, params):
        from neo4j_agent_memory import queries as Q

        if cypher == Q.FORGET_JOB:
            return []
        raise AssertionError("no read expected")

    async def write(self, cypher, params):
        raise AssertionError("no write expected")

    async def write_batch(self, ops):
        raise AssertionError("no write expected")

    async def close(self):
        return None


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


@pytest.mark.parametrize(("step", "values"), [
    ("entity_structure", {"resolve.enabled": True, "resolve.structure": True}),
    ("node_similarity", {"resolve.enabled": True, "resolve.node_similarity": True}),
    ("resolve_structure", {"resolve.enabled": True, "resolve.structure": True}),
    ("communities", {"communities.enabled": True}),
    ("community_summaries", {"communities.summaries": True}),
    ("salience", {"salience.enabled": True}),
    ("structural", {"structural.enabled": True}),
    ("path_embeddings", {"path_embeddings.enabled": True}),
    ("link_prediction", {"link_prediction.enabled": True}),
    ("betweenness", {"betweenness.enabled": True}),
    ("retention", {"retention.enabled": True}),
])
async def test_run_analysis_accepts_every_enabled_step(monkeypatch, step, values):
    memory = Memory(NoStore(), config=MemoryConfig().with_values(values))
    seen = {}

    def check(mem, steps):
        seen["check"] = [s.name for s in steps]

    async def preflight(mem, steps):
        seen["preflight"] = [s.name for s in steps]

    async def run(mem, steps, semaphore, selection=None):
        seen["run"] = ([s.name for s in steps], selection.scope)
        return [StageReport(steps[0].name)]

    monkeypatch.setattr(engine.runner, "check_stages", check)
    monkeypatch.setattr(engine.analyse, "preflight", preflight)
    monkeypatch.setattr(engine.analyse, "run_after_pass", run)
    scope = Scope("u1")
    assert await engine.run_analysis(memory, step, scope) == StageReport(step)
    assert seen == {"check": [step], "preflight": [step], "run": ([step], scope)}


@pytest.mark.parametrize(("step", "values", "scoped_queries"), [
    ("communities", {"communities.enabled": True},
     {Q.COMMUNITY_USER_SIZES_IN_SCOPE, Q.COMMUNITY_RUNS_IN_SCOPE}),
    ("community_summaries", {"communities.summaries": True}, {Q.COMMUNITY_SUMMARY_TARGETS_IN_SCOPE}),
    ("retention", {"retention.enabled": True}, {Q.RETENTION_REFERENCES_IN_SCOPE}),
])
async def test_run_analysis_never_reads_store_wide_candidates(store, monkeypatch, step, values, scoped_queries):
    recording = RecordingStore(store)
    memory = Memory(recording, config=MemoryConfig().with_values(values), llm=ScriptedLLM(lambda _: "{}"))
    await memory.setup()

    async def no_gds_preflight(mem, steps):
        return None

    monkeypatch.setattr(engine.analyse, "preflight", no_gds_preflight)
    recording.calls.clear()
    assert (await engine.run_analysis(memory, step, Scope("u1"))).failed == ()
    unscoped = {Q.COMMUNITY_USER_SIZES, Q.COMMUNITY_RUNS, Q.COMMUNITY_SUMMARY_TARGETS, Q.RETENTION_REFERENCES}
    assert_scoped_discovery(recording.calls, unscoped, scoped_queries, "u1")


async def test_run_analysis_raises_processing_error_for_a_failed_community_summary(store):
    recording = RecordingStore(store)
    config = MemoryConfig().with_values({"communities.summaries": True, "flush.attempts": 1})
    memory = Memory(recording, config=config, llm=ScriptedLLM(lambda _: "not json"))
    await memory.setup()
    ids = await groups(memory, "u1", [["Ana", "Bruno", "Carla"]])
    await communities.write_partition(memory, "u1", [[ids[name] for name in ("Ana", "Bruno", "Carla")]])
    recording.calls.clear()

    with pytest.raises(ProcessingError) as caught:
        await engine.run_analysis(memory, "community_summaries", Scope("u1"))

    result = caught.value.result
    assert [report.stage for report in result.stages] == ["community_summaries"]
    assert result.stages[0].failed and not result.complete
    assert_scoped_discovery(
        recording.calls,
        {Q.COMMUNITY_SUMMARY_TARGETS},
        {Q.COMMUNITY_SUMMARY_TARGETS_IN_SCOPE},
        "u1",
    )


async def test_run_analysis_rejects_unknown_disabled_and_conversation_scopes():
    memory = Memory(NoStore(), config=MemoryConfig())
    with pytest.raises(ConfigError, match="configuration values"):
        await engine.run_analysis(memory, "unknown", Scope("u1"))
    with pytest.raises(ConfigError, match="salience.enabled"):
        await engine.run_analysis(memory, "salience", Scope("u1"))
    with pytest.raises(ValueError, match="conversation scope"):
        await engine.run_analysis(memory, "salience", Scope("u1", conversation_id="c1"))
    with pytest.raises(TypeError, match="step name"):
        await engine.run_analysis(memory, object(), Scope("u1"))


@pytest.mark.parametrize(("step", "values", "prerequisite"), [
    ("resolve_structure", {"resolve.enabled": True, "resolve.structure": True, "resolve.node_similarity": True},
     "node_similarity"),
    ("community_summaries", {"communities.enabled": True, "communities.summaries": True}, "communities"),
])
async def test_run_analysis_refuses_a_missing_same_pass_prerequisite(monkeypatch, step, values, prerequisite):
    memory = Memory(NoStore(), config=MemoryConfig().with_values(values))

    async def unexpected(*args, **kwargs):
        raise AssertionError("a dependent step must not run or substitute an empty handoff")

    monkeypatch.setattr(engine.analyse, "preflight", unexpected)
    monkeypatch.setattr(engine.analyse, "run_after_pass", unexpected)
    with pytest.raises(ConfigError, match=prerequisite):
        await engine.run_analysis(memory, step, Scope("u1"))


@pytest.mark.parametrize("failure", [
    ModelCallError("salience", "model", ValueError("unavailable")),
    OutputError("salience: unreadable reply"),
    WindowAbandoned("salience"),
])
async def test_run_analysis_adapts_model_failures(monkeypatch, failure):
    memory = Memory(NoStore(), config=MemoryConfig().with_values({"salience.enabled": True}))

    async def preflight(*args):
        return None

    async def fail(*args, **kwargs):
        raise failure

    monkeypatch.setattr(engine.analyse, "preflight", preflight)
    monkeypatch.setattr(engine.analyse, "run_after_pass", fail)
    with pytest.raises(ProcessingError) as caught:
        await engine.run_analysis(memory, "salience", Scope("u1"))

    assert caught.value.__cause__ is failure
    assert caught.value.result == FlushResult(
        stages=(StageReport(stage="salience", failed=(str(failure),)),),
    )


async def test_run_analysis_scopes_salience_to_one_user_on_relate(tmp_path):
    from neo4j_agent_memory.stores import RelateStore

    recording = RecordingStore(await RelateStore.open(tmp_path / "analysis.rl"))
    config = MemoryConfig().with_values({"salience.enabled": True})
    memory = Memory(recording, config=config)
    try:
        await memory.setup()
        ana = await entity(memory, "u1", "Ana")
        await say(memory, "u1", "Ana called", [ana])
        bruno = await entity(memory, "u2", "Bruno", salience=0.25)
        await memory.store.write(
            "CREATE (:PipelineMeta {id: 'analysis:salience:u2', workspaceId: '', step: 'salience', userId: 'u2', "
            "runConfig: 'untouched', runSize: 1, runHash: 'untouched'})", {}
        )
        recording.calls.clear()

        report = await engine.run_analysis(memory, "salience", Scope("u1"))
        assert report.written["users_run"] == 1
        reads = [call for call in recording.calls if call[0] == "read"]
        unscoped = {Q.COMMUNITY_USER_SIZES, Q.ANALYSIS_MESSAGE_COUNTS, Q.ANALYSIS_STATEMENT_COUNTS,
                    Q.ANALYSIS_SAME_AS_COUNTS, Q.ANALYSIS_RECORDS}
        scoped = {Q.COMMUNITY_USER_SIZES_IN_SCOPE, Q.ANALYSIS_MESSAGE_COUNTS_IN_SCOPE,
                  Q.ANALYSIS_STATEMENT_COUNTS_IN_SCOPE, Q.ANALYSIS_SAME_AS_COUNTS_IN_SCOPE}
        assert_scoped_discovery(recording.calls, unscoped, scoped, "u1")
        record_reads = [call for call in reads if call[1] == Q.ANALYSIS_RECORD]
        assert len(record_reads) == 1 and record_reads[0][2]["recordId"] == "analysis:salience:u1"
        records = await memory.store.read(
            "MATCH (p:PipelineMeta) WHERE p.id STARTS WITH 'analysis:' RETURN p.id AS id, p.runConfig AS config ORDER BY id",
            {},
        )
        assert [row["id"] for row in records] == ["analysis:salience:u1", "analysis:salience:u2"]
        assert records[0]["config"] not in (None, "untouched")
        assert records[1]["config"] == "untouched"
        scores = await memory.store.read(
            "MATCH (e:Entity) WHERE e.salience IS NOT NULL RETURN e.id AS id, e.userId AS user, e.salience AS score",
            {},
        )
        assert {(row["id"], row["user"]) for row in scores} == {(ana, "u1"), (bruno, "u2")}
        assert next(row["score"] for row in scores if row["id"] == bruno) == 0.25

        recording.calls.clear()
        current = await engine.run_analysis(memory, "salience", Scope("u1"))
        assert current.written == {"users_current": 1}
        assert not [call for call in recording.calls if call[0] != "read"]

        disabled = Memory(recording, config=MemoryConfig())
        with pytest.raises(ConfigError, match="salience.enabled"):
            await engine.run_analysis(disabled, "salience", Scope("u1"))
    finally:
        await memory.close()
