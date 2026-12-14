"""Whole-user forget coordinates outstanding direct and delayed writes."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from conftest import DIM, axis
from neo4j_agent_memory import EmbeddingConfig, Memory, MemoryConfig, Scope, ScopeError
from neo4j_agent_memory import engine, queries as Q
from neo4j_agent_memory.write.windows import WindowSpec
from support.recording import RecordingStore


@pytest.mark.parametrize("wrapped", [False, True])
async def test_guard_refusal_preserves_reason_and_rejects_invalid_cardinality(store, wrapped):
    from neo4j_agent_memory.errors import StoreError
    from neo4j_agent_memory.stores.base import GuardRefused, write_guarded

    target = RecordingStore(store) if wrapped else store
    await Memory(target).setup()
    reasons = ("erased", "superseded", "changed")
    ops = [("CREATE (:Message {id:'guarded'})", {})]
    for reason in reasons:
        with pytest.raises(GuardRefused) as error:
            await write_guarded(target, [("WITH $reason AS outcome RETURN outcome", {"reason": reason})],
                                ops, reasons=reasons)
        assert error.value.reason == reason
    for rows in ([], ["committed", "committed"], [None]):
        with pytest.raises(StoreError, match="Invalid write guard result"):
            await write_guarded(target, [("UNWIND $rows AS outcome RETURN outcome", {"rows": rows})],
                                ops, reasons=reasons)
    assert await store.read("MATCH (m:Message {id:'guarded'}) RETURN m.id AS id", {}) == []


class DelayedStage:
    name = "distill"
    model = None
    prompt = "test"
    calls_model = False
    structured_output = False
    embeds = False
    windows = WindowSpec()

    def __init__(self, statement_id: str) -> None:
        self.statement_id = statement_id
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def run(self, run, window):
        self.started.set()
        await self.release.wait()
        return None

    async def write(self, run, window, output):
        return [("CREATE (:Statement {id: $id, userId: $userId})",
                 {"id": self.statement_id, "userId": window.conversation.user_id})]



async def test_forget_does_not_wait_for_a_delayed_flush_and_the_window_writes_nothing(store):
    from neo4j_agent_memory.write import runner

    memory = Memory(store)
    await memory.setup()
    scope = Scope("u-flush", conversation_id="c-flush")
    await memory.remember(scope, [{"role": "user", "content": "process me"}])
    stage = DelayedStage("late-write")
    flushing = asyncio.create_task(runner.flush(memory, stages=[stage]))
    await stage.started.wait()

    await asyncio.wait_for(memory.forget(Scope("u-flush")), timeout=5)
    assert not flushing.done()
    stage.release.set()
    result = await flushing
    report = result.stage("distill")
    assert report.windows == 0 and report.written == {}
    assert report.dropped == {"the user is being forgotten": 1}
    assert await store.read("MATCH (n) WHERE n.userId = 'u-flush' RETURN count(n) AS n", {}) == [{"n": 0}]



async def test_forget_wins_a_delayed_direct_run_stage(store):
    from neo4j_agent_memory.write import runner

    memory = Memory(store)
    await memory.setup()
    scope = Scope("u-direct-stage", conversation_id="c")
    await memory.remember(scope, [{"id": "m-direct", "role": "user", "content": "process me"}])
    stage = DelayedStage("late-direct-stage")
    running = asyncio.create_task(runner.run_stage(memory, stage, scope, ["m-direct"]))
    await stage.started.wait()

    await asyncio.wait_for(memory.forget(Scope("u-direct-stage")), timeout=5)
    assert not running.done()
    stage.release.set()
    report = await running

    assert report.windows == 0 and report.written == {}
    assert report.dropped == {"the user is being forgotten": 1}
    assert await store.read("MATCH (n) WHERE n.userId = 'u-direct-stage' RETURN count(n) AS n", {}) == [{"n": 0}]



async def test_forget_waits_for_every_overlapping_delayed_write(store):
    """One writer finishing must not open the barrier while another writer is still blocked."""
    from neo4j_agent_memory.write import analyse

    user = "u-concurrent"
    started, release = asyncio.Event(), asyncio.Event()

    class BlockingStore(RecordingStore):
        async def write_batch(self, ops):
            if any(params.get("id") == "late-b" for _, params in ops):
                started.set()
                await release.wait()
            await super().write_batch(ops)

    memory = Memory(BlockingStore(store))
    await memory.setup()
    record = analyse.record_id("salience", user)
    late = asyncio.create_task(memory._write_for_user(user, [
        analyse.lock_op(memory, "salience", user),
        analyse.record_op(memory, "salience", user, "{}", 1, "late"),
        ("CREATE (:Statement {id: $id, userId: $userId, text: 'late'})", {"id": "late-b", "userId": user}),
    ]))
    await started.wait()
    # A finishes while B remains in its store transaction. A's completion must not release forget.
    assert await memory._write_for_user(user, [
        ("CREATE (:Statement {id: $id, userId: $userId, text: 'first'})", {"id": "first-a", "userId": user}),
    ])
    forgetting = asyncio.create_task(memory.forget(Scope(user)))
    await asyncio.sleep(0.05)
    assert not forgetting.done()
    release.set()
    await asyncio.wait_for(forgetting, timeout=5)
    await late

    assert await store.read("MATCH (n) WHERE n.userId = $userId RETURN count(n) AS n", {"userId": user}) == [{"n": 0}]
    assert await store.read(Q.ANALYSIS_RECORD, {"step": "salience", "recordId": record}) == []



async def assert_no_delayed_user_write(store: Any, user: str, step: str) -> None:
    from neo4j_agent_memory.write import analyse

    assert await store.read("MATCH (n) WHERE n.userId = $userId RETURN count(n) AS n", {"userId": user}) == [{"n": 0}]
    assert await store.read(Q.ANALYSIS_RECORD, {
        "step": step, "recordId": analyse.record_id(step, user)}) == []



async def test_forget_wins_a_delayed_salience_after_pass(store, monkeypatch):
    from neo4j_agent_memory.write import salience

    memory = Memory(store, config=MemoryConfig().with_values({"salience.enabled": True}))
    await memory.setup()
    await memory.remember(Scope("u-salience", conversation_id="c"), [{"role": "user", "content": "process me"}])
    started, release = asyncio.Event(), asyncio.Event()
    original = salience.degree_scores

    async def delayed(*args):
        started.set()
        await release.wait()
        return await original(*args)

    monkeypatch.setattr(salience, "degree_scores", delayed)
    flushing = asyncio.create_task(memory.flush())
    await started.wait()
    await asyncio.wait_for(memory.forget(Scope("u-salience")), timeout=5)
    assert not flushing.done()
    release.set()
    result = await flushing
    report = result.stage("salience")
    assert report.windows == 0 and "users_run" not in report.written
    assert report.dropped == {"the user is being forgotten": 1}
    await assert_no_delayed_user_write(store, "u-salience", "salience")



async def test_forget_wins_a_delayed_direct_run_analysis(store, monkeypatch):
    from neo4j_agent_memory.write import salience

    memory = Memory(store, config=MemoryConfig().with_values({"salience.enabled": True}))
    await memory.setup()
    await memory.remember(Scope("u-direct-analysis", conversation_id="c"), [{"role": "user", "content": "process me"}])
    started, release = asyncio.Event(), asyncio.Event()
    original = salience.degree_scores

    async def delayed(*args):
        started.set()
        await release.wait()
        return await original(*args)

    monkeypatch.setattr(salience, "degree_scores", delayed)
    running = asyncio.create_task(engine.run_analysis(memory, "salience", Scope("u-direct-analysis")))
    await started.wait()
    await asyncio.wait_for(memory.forget(Scope("u-direct-analysis")), timeout=5)
    assert not running.done()
    release.set()
    report = await running

    assert report.windows == 0 and "users_run" not in report.written
    assert report.dropped == {"the user is being forgotten": 1}
    await assert_no_delayed_user_write(store, "u-direct-analysis", "salience")



async def test_forget_wins_a_delayed_community_write(store, monkeypatch):
    from neo4j_agent_memory.write import analyse, communities, runner

    memory = Memory(store, config=MemoryConfig().with_values({"communities.enabled": True}))
    await memory.setup()
    await store.write(
        "CREATE (:Entity {id: 'e1', userId: 'u-community', name: 'One', normName: 'one', type: 'person'}), "
        "(:Entity {id: 'e2', userId: 'u-community', name: 'Two', normName: 'two', type: 'person'})", {})
    started, release = asyncio.Event(), asyncio.Event()

    def graph(entities, *args):
        return [row["id"] for row in entities], [[0.0, 1.0, 1.0]]

    async def delayed(*args):
        started.set()
        await release.wait()
        return {0: [0, 1]}

    async def no_preflight(*args):
        return None

    monkeypatch.setattr(runner, "_after_pass_steps", lambda m: [communities.CommunitiesStep()])
    monkeypatch.setattr(analyse, "preflight", no_preflight)
    monkeypatch.setattr(communities, "build_graph", graph)
    monkeypatch.setattr(communities, "partition", delayed)
    flushing = asyncio.create_task(memory.flush())
    await started.wait()
    await asyncio.wait_for(memory.forget(Scope("u-community")), timeout=5)
    assert not flushing.done()
    release.set()
    result = await flushing
    report = result.stage("communities")
    assert report.windows == 0 and "users_run" not in report.written
    assert report.dropped == {"the user is being forgotten": 1}
    await assert_no_delayed_user_write(store, "u-community", "communities")



async def test_forget_wins_a_delayed_direct_run_user_communities(store, monkeypatch):
    from neo4j_agent_memory.write import communities

    memory = Memory(store)
    await memory.setup()
    await store.write(
        "CREATE (:Entity {id: 'e1', userId: 'u-direct-community', name: 'One', normName: 'one', type: 'person'}), "
        "(:Entity {id: 'e2', userId: 'u-direct-community', name: 'Two', normName: 'two', type: 'person'})", {})
    started, release = asyncio.Event(), asyncio.Event()

    def graph(entities, *args):
        return [row["id"] for row in entities], [[0.0, 1.0, 1.0]]

    async def delayed(*args):
        started.set()
        await release.wait()
        return {0: [0, 1]}

    async def no_gds(*args):
        return None

    monkeypatch.setattr(communities, "require_gds", no_gds)
    monkeypatch.setattr(communities, "build_graph", graph)
    monkeypatch.setattr(communities, "partition", delayed)
    running = asyncio.create_task(communities.run_user_communities(memory, "u-direct-community", force=True))
    await started.wait()
    await asyncio.wait_for(memory.forget(Scope("u-direct-community")), timeout=5)
    assert not running.done()
    release.set()
    report = await running

    assert report.windows == 0 and "users_run" not in report.written
    assert report.dropped == {"the user is being forgotten": 1}
    await assert_no_delayed_user_write(store, "u-direct-community", "communities")



async def test_forget_wins_a_delayed_resolve_structure_write(store, monkeypatch):
    from neo4j_agent_memory.write import resolve_structure, runner

    memory = Memory(store, config=MemoryConfig().with_values({"resolve.enabled": True, "resolve.structure": True}))
    await memory.setup()
    await store.write(
        "CREATE (:Entity {id: 'e1', userId: 'u-structure', name: 'One', normName: 'one', type: 'person'}), "
        "(:Entity {id: 'e2', userId: 'u-structure', name: 'Two', normName: 'two', type: 'person'})", {})
    started, release = asyncio.Event(), asyncio.Event()

    async def delayed(*args):
        started.set()
        await release.wait()
        return True

    monkeypatch.setattr(runner, "_after_pass_steps", lambda m: [resolve_structure.ResolveStructureStep(m)])
    monkeypatch.setattr(resolve_structure, "decide_user", delayed)
    flushing = asyncio.create_task(memory.flush())
    await started.wait()
    await asyncio.wait_for(memory.forget(Scope("u-structure")), timeout=5)
    assert not flushing.done()
    release.set()
    result = await flushing
    report = result.stage("resolve_structure")
    assert report.windows == 0 and "users_run" not in report.written
    assert report.dropped == {"the user is being forgotten": 1}
    await assert_no_delayed_user_write(store, "u-structure", "resolve_structure")



@pytest.mark.parametrize(("completed", "drops"), [(True, 2), (False, 1)])
async def test_forget_wins_a_nested_resolve_structure_write(store, monkeypatch, completed, drops):
    from neo4j_agent_memory.write import resolve_structure

    memory = Memory(store, config=MemoryConfig().with_values({"resolve.enabled": True, "resolve.structure": True}))
    await memory.setup()
    await store.write(
        "CREATE (:Entity {id: 'e1', userId: 'u-nested', name: 'One', normName: 'one', type: 'person'}), "
        "(:Entity {id: 'e2', userId: 'u-nested', name: 'Two', normName: 'two', type: 'person'})", {})
    started, release = asyncio.Event(), asyncio.Event()

    async def delayed(run, resolver, user, handed):
        started.set()
        await release.wait()
        assert not await run.write_for_user(user, [
            ("CREATE (:Statement {id: 'late-inner', userId: $userId})", {"userId": user}),
        ])
        return completed

    monkeypatch.setattr(resolve_structure, "decide_user", delayed)
    running = asyncio.create_task(engine.run_analysis(memory, "resolve_structure", Scope("u-nested")))
    await started.wait()
    await asyncio.wait_for(memory.forget(Scope("u-nested")), timeout=5)
    assert not running.done()
    release.set()
    report = await running

    # A deferred decision writes no outer analysis record, so only the inner drop is reported.
    assert report.windows == 0 and "users_run" not in report.written
    assert report.dropped == {"the user is being forgotten": drops}
    await assert_no_delayed_user_write(store, "u-nested", "resolve_structure")



async def test_forget_wins_a_delayed_outcome_write(store, monkeypatch):
    from neo4j_agent_memory.write.outcome import OutcomeStage
    from write_fakes import ScriptedLLM

    llm = ScriptedLLM(by_format={"Judged": lambda content:
                      '{"verdict":"succeeded","score":1,"reason":"Scripted verdict."}'})
    memory = Memory(store, config=MemoryConfig().with_values({"outcome.enabled": True, "outcome.conversations": True}), llm=llm)
    await memory.setup()
    scope = Scope("u-outcome", conversation_id="c")
    await memory.remember(scope, [{"role": "user", "content": "Finish this"}, {"role": "assistant", "content": "Done"}])
    started, release = asyncio.Event(), asyncio.Event()
    original = OutcomeStage._attempt

    async def delayed(self, run, unit):
        judged = await original(self, run, unit)
        started.set()
        await release.wait()
        return judged

    monkeypatch.setattr(OutcomeStage, "_attempt", delayed)
    flushing = asyncio.create_task(memory.flush())
    await started.wait()
    await asyncio.wait_for(memory.forget(Scope("u-outcome")), timeout=5)
    assert not flushing.done()
    release.set()
    result = await flushing
    report = result.stage("outcome")
    assert report.windows == 0 and report.written == {}
    assert report.dropped == {"the user is being forgotten": 1}
    assert await store.read("MATCH (n) WHERE n.userId = 'u-outcome' RETURN count(n) AS n", {}) == [{"n": 0}]



async def test_forget_wins_a_delayed_summarize_write(store, monkeypatch):
    from neo4j_agent_memory.write.summarize import SummarizeStage
    from write_fakes import ScriptedLLM

    llm = ScriptedLLM(by_format={"Summary": lambda content: '{"summary":"A late summary."}'})
    memory = Memory(store, config=MemoryConfig().with_values({"summarize.enabled": True}), llm=llm)
    await memory.setup()
    scope = Scope("u-summarize", conversation_id="c")
    await memory.remember(scope, [{"role": "user", "content": "Summarize this"}])
    started, release = asyncio.Event(), asyncio.Event()
    original = SummarizeStage._ask

    async def delayed(self, run, prompt, user):
        summary = await original(self, run, prompt, user)
        started.set()
        await release.wait()
        return summary

    monkeypatch.setattr(SummarizeStage, "_ask", delayed)
    flushing = asyncio.create_task(memory.flush())
    await started.wait()
    await asyncio.wait_for(memory.forget(Scope("u-summarize")), timeout=5)
    assert not flushing.done()
    release.set()
    result = await flushing
    report = result.stage("summarize")
    assert report.windows == 0 and report.written == {}
    assert report.dropped == {"the user is being forgotten": 1}
    assert await store.read("MATCH (n) WHERE n.userId = 'u-summarize' RETURN count(n) AS n", {}) == [{"n": 0}]



async def test_forget_rejects_a_message_prepared_before_the_erase(store):
    started, release = asyncio.Event(), asyncio.Event()

    class DelayedEmbedder:
        def embed_query(self, text: str) -> list[float]:
            return axis(0)

        async def async_embed_query(self, text: str) -> list[float]:
            started.set()
            await release.wait()
            return axis(0)

    config = MemoryConfig(embedding=EmbeddingConfig(model="test", dimensions=DIM))
    memory = Memory(store, DelayedEmbedder(), config)
    await memory.setup()
    scope = Scope("u-ingest", conversation_id="c-ingest")
    writing = asyncio.create_task(memory.remember(scope, [{"role": "user", "content": "old input"}]))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        await asyncio.wait_for(memory.forget(Scope(scope.user_id)), timeout=5)
    finally:
        release.set()
    with pytest.raises(ScopeError, match="being forgotten"):
        await writing
    assert await memory.short_term.get_conversation(scope) is None
    assert await memory.remember(scope, [{"role": "user", "content": "new input"}])


async def test_unscoped_outcome_leaves_pending_users_out_of_model_calls(store):
    from write_fakes import ScriptedLLM

    llm = ScriptedLLM(by_format={"Judged": lambda _: '{"verdict":"succeeded","score":1,"reason":"Done."}'})
    memory = Memory(store, config=MemoryConfig().with_values({"outcome.enabled": True}), llm=llm)
    await memory.setup()
    for user in ("pending", "visible"):
        scope = Scope(user, conversation_id=f"c-{user}")
        trace = await memory.reasoning.start_trace(scope, f"{user} task")
        await memory.reasoning.complete_trace(scope, trace.id, outcome=f"{user} result")
    await store.write(Q.FORGET_JOB_START, {"jobId": "forget:pending"})

    result = await memory.flush()

    assert result.complete
    calls = llm.of("Judged")
    assert len(calls) == 1
    assert "visible task" in calls[0][-1]["content"]
    assert "pending task" not in calls[0][-1]["content"]


@pytest.mark.parametrize("dispatch", ["call", "metered"])
@pytest.mark.parametrize("entry", ["direct", "unit"])
async def test_stage_drops_a_model_request_queued_before_forget(store, dispatch, entry):
    from neo4j_agent_memory.write import runner
    from neo4j_agent_memory.write.probe import ProbeOutput
    from write_fakes import ScriptedLLM

    class QueuedStage(DelayedStage):
        calls_model = True
        structured_output = True
        units = entry == "unit"
        upstreams = ()

        async def resolve_unit(self, run, unit, after, through):
            await self.run(run, unit)

        async def run(self, run, window):
            messages = [{"role": "user", "content": "private input"}]
            async with run.semaphore:
                if dispatch == "call":
                    request = run.call(messages, ProbeOutput)
                else:
                    request = run.metered(
                        {"messages": messages},
                        lambda: run.llm.ainvoke(messages),
                        lambda content, reply: (content, None),
                    )
                queued = asyncio.create_task(request)
                self.started.set()
                await self.release.wait()
            return await queued

    llm = ScriptedLLM()
    config = MemoryConfig().with_values({"flush.concurrency": 1})
    memory = Memory(store, config=config, llm=llm)
    await memory.setup()
    scope = Scope("queued-user", conversation_id="queued-conversation")
    await memory.remember(scope, [{"id": "queued-message", "role": "user", "content": "private input"}])
    stage = QueuedStage("unexpected-write")

    async def execute():
        if entry == "unit":
            return (await runner.flush(memory, stages=[stage])).stage(stage.name)
        return await runner.run_stage(memory, stage, scope, ["queued-message"])

    running = asyncio.create_task(execute())
    try:
        await asyncio.wait_for(stage.started.wait(), timeout=5)
        await asyncio.wait_for(memory.forget(Scope(scope.user_id)), timeout=5)
    finally:
        stage.release.set()

    report = await asyncio.wait_for(running, timeout=5)
    assert report.windows == report.model_calls == 0
    assert report.dropped == {"the user is being forgotten": 1}
    assert llm.calls == []
