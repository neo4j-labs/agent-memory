"""Whole-user forget hides its scope at once and deletes in resumable batches."""

from __future__ import annotations

import asyncio
from typing import Any, Mapping, Sequence

import pytest

from neo4j_agent_memory import FlushResult, Memory, MemoryConfig, Scope, ScopeError, StoreError
from neo4j_agent_memory import engine
from neo4j_agent_memory import queries as Q
from support.recording import RecordingStore


class BatchStore:
    """A store wrapper that counts bounded delete transactions and can fail after one commits."""

    def __init__(self, inner: Any, fail_after: int | None = None) -> None:
        self.inner = inner
        self.fail_after = fail_after
        self.batches = 0
        self.largest_message_batch = 0

    @property
    def supports_forget_jobs(self) -> bool:
        return getattr(self.inner, "supports_forget_jobs", False)

    async def read(self, cypher: str, params: Mapping[str, Any]) -> list[dict[str, Any]]:
        return await self.inner.read(cypher, params)

    async def write(self, cypher: str, params: Mapping[str, Any]) -> None:
        await self.inner.write(cypher, params)

    async def write_batch(self, ops: Sequence[tuple[str, Mapping[str, Any]]]) -> None:
        bounded = any("$batchNodes" in cypher and " RETURN count(" not in cypher for cypher, _ in ops)
        before = 0
        params = ops[0][1] if ops else {}
        if bounded:
            before = await self._messages(params)
        await self.inner.write_batch(ops)
        if bounded:
            self.batches += 1
            self.largest_message_batch = max(self.largest_message_batch, before - await self._messages(params))
            if self.fail_after == self.batches:
                raise RuntimeError("crash after the batch committed")

    async def _messages(self, params: Mapping[str, Any]) -> int:
        if "userId" not in params:
            return 0
        rows = await self.inner.read("MATCH (m:Message {userId: $userId}) RETURN count(m) AS n", params)
        return int(rows[0]["n"])

    async def close(self) -> None:
        await self.inner.close()


async def seed_messages(store: Any, user: str, count: int) -> None:
    await Memory(store).setup()
    await store.write(
        "CREATE (c:Conversation {id: $conversationId, userId: $userId}) "
        "WITH c UNWIND range(1, $count) AS i "
        "CREATE (c)-[:HAS_MESSAGE]->(:Message {id: $userId + '-m-' + toString(i), userId: $userId, "
        "conversationId: $conversationId, role: 'user', content: 'message', index: i})",
        {"userId": user, "conversationId": f"{user}-c", "count": count},
    )


@pytest.mark.w0_exit
async def test_forgets_50000_messages_in_bounded_transactions(store):
    await seed_messages(store, "u-large", 50_000)
    wrapped = BatchStore(store)
    memory = Memory(wrapped, None, MemoryConfig().with_values({"forget.batch_nodes": 1000}))

    await memory.forget(Scope("u-large"))

    assert wrapped.batches >= 50
    assert wrapped.largest_message_batch <= 1000
    assert await store.read("MATCH (n) WHERE n.userId = 'u-large' RETURN count(n) AS n", {}) == [{"n": 0}]
    assert await store.read(Q.FORGET_JOB, {"jobId": "forget:u-large"}) == []


async def test_a_committed_crash_leaves_a_job_that_forget_and_reclaim_finish(store):
    await seed_messages(store, "u-crash", 2500)
    await seed_messages(store, "u-reclaim", 1500)
    config = MemoryConfig().with_values({"forget.batch_nodes": 1000})
    crashed = BatchStore(store, fail_after=1)
    with pytest.raises(RuntimeError, match="crash after"):
        await Memory(crashed, None, config).forget(Scope("u-crash"))
    assert await store.read(Q.FORGET_JOB, {"jobId": "forget:u-crash"})

    await Memory(store, None, config).forget(Scope("u-crash"))
    assert await store.read(Q.FORGET_JOB, {"jobId": "forget:u-crash"}) == []

    # Leave the second user's job at its first committed batch too, then finish every job at once.
    crashed = BatchStore(store, fail_after=1)
    with pytest.raises(RuntimeError, match="crash after"):
        await Memory(crashed, None, config).forget(Scope("u-reclaim"))
    assert await engine.reclaim(Memory(store, None, config)) == 1
    assert await store.read(Q.FORGET_JOBS, {}) == []
    assert await store.read("MATCH (n) WHERE n.userId STARTS WITH 'u-' RETURN count(n) AS n", {}) == [{"n": 0}]


async def test_pending_job_hides_reads_and_refuses_writes(store):
    await seed_messages(store, "u-pending", 2)
    memory = Memory(store)
    scope = Scope("u-pending", conversation_id="u-pending-c")
    await store.write(Q.FORGET_JOB_START, {"jobId": "forget:u-pending"})

    assert (await memory.search("message", scope)).hits == ()
    for leg in (await memory.search("message", scope)).legs:
        assert leg.status == "skipped" and leg.reason == "the user is being forgotten"
    assert (await memory.context("message", scope)).text == ""
    assert (await memory.recall_procedures("task", scope)).text == ""
    assert (await memory.recall_traces("task", scope)).text == ""
    assert await memory.short_term.get_conversation(scope) is None
    assert await memory.short_term.list_sessions(scope) == []
    assert await memory.long_term.get_entity_by_name(scope, "nobody") is None
    assert await memory.long_term.get_related_entities(scope, "nobody") == []
    assert await memory.reasoning.get_trace_with_steps(scope, "nobody") is None
    assert await memory.reasoning.list_traces(scope) == []
    assert await memory.reasoning.get_tool_stats(scope) == []
    assert await memory.retention.archived(scope) == []

    writes = [
        memory.remember(scope, [{"role": "user", "content": "no"}]),
        memory.short_term.delete_message(scope, "u-pending-m-1"),
        memory.short_term.clear_session(scope),
        memory.forget(scope),
        memory.long_term.add_entity(scope, "Nobody", "person"),
        memory.long_term.add_fact(scope, "a", "is", "b"),
        memory.reasoning.start_trace(scope, "no"),
        memory.reasoning.record_decision(scope, chosen="no"),
        memory.retention.reinstate(scope, ["u-pending-m-1"]),
        memory.retention.release(scope, ["u-pending-m-1"]),
        memory.retention.clear(scope),
        memory.flush(Scope("u-pending")),
    ]
    for call in writes:
        with pytest.raises(ScopeError, match="^this user is being forgotten; write again after forget\\(\\) returns$"):
            await call
    # Disabled learn returns before the pending-forget guard, without touching the store.
    assert await memory.learn(Scope("u-pending")) == FlushResult((), 0, 0)
    assert await store.read("MATCH (m:Message {userId: 'u-pending'}) RETURN count(m) AS n", {}) == [{"n": 2}]


async def test_forget_does_not_wait_for_a_delayed_flush_and_the_window_writes_nothing(store):
    from neo4j_agent_memory.write import runner
    from neo4j_agent_memory.write.windows import WindowSpec

    class DelayedStage:
        name = "distill"
        model = None
        prompt = "test"
        calls_model = False
        structured_output = False
        embeds = False
        windows = WindowSpec()

        def __init__(self) -> None:
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        async def run(self, run, window):
            self.started.set()
            await self.release.wait()
            return None

        async def write(self, run, window, output):
            return [("CREATE (:Statement {id: 'late-write', userId: $userId})",
                     {"userId": window.conversation.user_id})]

    memory = Memory(store)
    await memory.setup()
    scope = Scope("u-flush", conversation_id="c-flush")
    await memory.remember(scope, [{"role": "user", "content": "process me"}])
    stage = DelayedStage()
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
    from neo4j_agent_memory.write.windows import WindowSpec

    class DelayedStage:
        name = "distill"
        model = None
        prompt = "test"
        calls_model = False
        structured_output = False
        embeds = False
        windows = WindowSpec()

        def __init__(self) -> None:
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        async def run(self, run, window):
            self.started.set()
            await self.release.wait()
            return None

        async def write(self, run, window, output):
            return [("CREATE (:Statement {id: 'late-direct-stage', userId: $userId})",
                     {"userId": window.conversation.user_id})]

    memory = Memory(store)
    await memory.setup()
    scope = Scope("u-direct-stage", conversation_id="c")
    await memory.remember(scope, [{"id": "m-direct", "role": "user", "content": "process me"}])
    stage = DelayedStage()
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

    class BlockingStore(BatchStore):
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


async def test_failed_forget_outside_flush_leaves_only_the_pending_job(store):
    await seed_messages(store, "u-failed", 2)
    memory = Memory(BatchStore(store, fail_after=1), config=MemoryConfig().with_values({"forget.batch_nodes": 1}))

    with pytest.raises(RuntimeError, match="crash after"):
        await memory.forget(Scope("u-failed"))

    assert memory._forgotten_during_flush == set()
    assert await store.read(Q.FORGET_JOB, {"jobId": "forget:u-failed"})
    with pytest.raises(ScopeError, match="being forgotten"):
        await memory.remember(Scope("u-failed", conversation_id="u-failed-c"), [{"role": "user", "content": "no"}])
    assert await engine.reclaim(memory) == 1
    assert memory._forgotten_during_flush == set()
    await memory.remember(Scope("u-failed", conversation_id="u-failed-c"), [{"role": "user", "content": "yes"}])


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (
            {"context.statements": True, "context.entity_leg": True, "context.community_leg": True},
            {
                ("message", "vector"), ("message", "fulltext"), ("message", "entity"),
                ("message", "community"), ("statement", "vector"), ("statement", "fulltext"),
                ("statement", "entity"), ("statement", "community"), ("entity", "fulltext"),
            },
        ),
        (
            {"context.outline_leg": True},
            {("message", "vector"), ("message", "fulltext")},
        ),
        (
            {"context.outline": True, "context.outline_leg": True},
            {("message", "vector"), ("message", "fulltext"), ("message", "outline")},
        ),
        (
            {
                "context.fusion": "rrf", "context.entities": True, "context.anchor_names": True,
                "context.entity_leg": True, "context.statements": True, "context.traces": True,
                "context.community_leg": True, "context.communities": True, "context.spread_leg": True,
                "context.pagerank_leg": True, "context.structural_leg": True, "context.structural_feature": True,
                "context.path_leg": True, "context.paths": True, "context.salience": True,
                "context.betweenness_feature": True, "context.outline": True, "context.outline_leg": True,
            },
            {
                ("message", "vector"), ("message", "fulltext"), ("message", "entity"), ("message", "outline"),
                ("statement", "vector"), ("statement", "fulltext"), ("statement", "entity"),
                ("entity", "fulltext"), ("entity", "name"), ("trace", "vector"), ("trace", "fulltext"),
                ("path", "connect"), ("community", "route"),
                *((kind, leg) for kind in ("message", "statement") for leg in (
                    "community", "spread", "pagerank", "structural", "path", "salience", "structural_feature",
                    "betweenness",
                )),
            },
        ),
    ],
)
async def test_pending_context_reports_every_enabled_leg_without_user_reads(store, values, expected):
    await Memory(store).setup()
    await store.write(Q.FORGET_JOB_START, {"jobId": "forget:u-pending"})
    recording = RecordingStore(store)
    memory = Memory(recording, None, MemoryConfig().with_values(values))

    found = await memory.context("message", Scope("u-pending"))

    assert {(leg.kind, leg.leg) for leg in found.legs} == expected
    assert all(leg.status == "skipped" and leg.reason == "the user is being forgotten" for leg in found.legs)
    assert found.text == "" and found.sections == () and found.tokens == 0
    assert [call[1] for call in recording.calls] == [Q.FORGET_JOB]


@pytest.mark.parametrize("value", [0, -1, 1.5, True, "1000"])
def test_forget_batch_nodes_must_be_a_positive_integer(value):
    from neo4j_agent_memory import ConfigError

    with pytest.raises(ConfigError):
        MemoryConfig().with_values({"forget.batch_nodes": value})


def test_forget_batch_nodes_defaults_to_10000():
    assert MemoryConfig().forget.batch_nodes == 10_000


async def test_forget_job_capability_is_declared_and_forwarded(store):
    from neo4j_agent_memory.stores.base import supports_forget_jobs

    assert store.supports_forget_jobs is True
    assert supports_forget_jobs(store) and supports_forget_jobs(RecordingStore(store))
    assert supports_forget_jobs(BatchStore(store))
    assert supports_forget_jobs(object()) is False

    class Wrong(BatchStore):
        supports_forget_jobs = "yes"

    with pytest.raises(StoreError, match=r"^Wrong\.supports_forget_jobs must be a bool, got 'yes'$"):
        Memory(Wrong(store))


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
