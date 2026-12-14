"""Cross-worker flush coordination on both stores, with scripted model calls only."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys

import pytest

from conftest import NEO4J_AUTH, NEO4J_DATABASE, NEO4J_URI
from neo4j_agent_memory import ConfigError, Memory, MemoryConfig, ProcessingError, Scope
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.stores import Neo4jStore
from neo4j_agent_memory.write.leases import FlushLeases
from write_fakes import ScriptedLLM, distill_reply


T0 = datetime(2026, 12, 10, tzinfo=timezone.utc)
CONFIG = MemoryConfig().with_values({"distill.enabled": True, "distill.window_size": 1,
                                      "distill.overlap": 0, "flush.attempts": 1})
A = Scope("alice", conversation_id="a")
B = Scope("bob", conversation_id="b")


class Paused(ScriptedLLM):
    def __init__(self):
        super().__init__(distill_reply)
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    async def ainvoke(self, *args, **kwargs):
        self.entered.set()
        await self.release.wait()
        return await super().ainvoke(*args, **kwargs)


async def seed(memory, scope=A, n=1):
    await memory.remember(scope, [{"role": "user", "content": f"My destination for trip {i} is {scope.user_id}."}
                                  for i in range(n)])


async def active(store):
    return await store.read("MATCH (p:PipelineMeta) WHERE p.leaseHolder IS NOT NULL OR p.leaseUntil IS NOT NULL "
                            "RETURN p.id AS id, p.leaseHolder AS holder, p.leaseUntil AS expires ORDER BY id", {})


def test_duration_is_a_positive_number_of_seconds():
    assert CONFIG.flush.lease_seconds == 300
    for value in (None, 0, -1, False, 0.5, "300"):
        with pytest.raises(ConfigError, match="flush.lease_seconds"):
            CONFIG.with_values({"flush.lease_seconds": value})


async def test_two_memories_share_windows_and_skip_only_the_held_conversation(store):
    paused, other = Paused(), ScriptedLLM(distill_reply)
    first, second = Memory(store, config=CONFIG, llm=paused), Memory(store, config=CONFIG, llm=other)
    await first.setup()
    await seed(first, n=3)
    await seed(first, B, 2)
    task = asyncio.create_task(first.flush(A))
    try:
        await asyncio.wait_for(paused.entered.wait(), 10)
        result = await second.flush()
        assert result.complete and result.deferred and result.held == (("distill", "a"),)
        assert result.stage("distill").windows == len(other.calls) == 2
        assert [r["id"] for r in await active(store)] == ["stage:distill:a"]
    finally:
        paused.release.set()
        await task
    assert not task.result().deferred and len(paused.calls) == 3
    assert not (await second.flush()).deferred
    assert len(other.calls) == 2 and await active(store) == []


async def test_crashed_holder_expires_and_old_cleanup_cannot_release_successor(store):
    now = T0
    model = ScriptedLLM(distill_reply)
    memory = Memory(store, config=CONFIG.with_values({"flush.lease_seconds": 4}), llm=model, clock=lambda: now)
    await memory.setup()
    await seed(memory)
    row = (await store.read(Q.FLUSH_CONVERSATIONS, {}))[0]
    dead, successor = FlushLeases(memory), FlushLeases(memory)
    assert await dead.conversation("distill", row) is not None
    now += timedelta(seconds=3)
    held = await memory.flush()
    assert held.deferred and held.held == (("distill", "a"),) and not model.calls
    now += timedelta(seconds=1)
    assert await successor.conversation("distill", row) is not None
    await dead.release()
    assert await active(store) == [{"id": "stage:distill:a", "holder": successor.holder,
                                    "expires": now + timedelta(seconds=4)}]
    now += timedelta(seconds=4)
    assert (await memory.flush()).stage("distill").windows == len(model.calls) == 1
    assert await active(store) == []


@pytest.mark.parametrize("work", ["window", "analysis"])
async def test_superseded_worker_cannot_commit_and_keeps_successors_claim(store, work):
    now = T0
    memory = Memory(store, config=CONFIG.with_values({"flush.lease_seconds": 1}), clock=lambda: now)
    await memory.setup()
    await seed(memory)
    row = (await store.read(Q.FLUSH_CONVERSATIONS, {}))[0]
    old, new = FlushLeases(memory), FlushLeases(memory)

    async def claim(worker):
        if work == "analysis":
            return await worker.analysis("salience", "alice")
        return await worker.conversation("distill", row)

    assert await claim(old) is not None
    now += timedelta(seconds=2)
    assert await claim(new) is not None
    ops = [("CREATE (:Statement {id:'old-output', userId:'alice'})", {})]
    async with memory._forget.flush(old):
        fence = old.fence("salience" if work == "analysis" else "distill", "alice",
                          conversation=None if work == "analysis" else row["id"])
        assert not await memory._write_for_user("alice", ops, fence=fence)
    await old.release()
    assert [r["holder"] for r in await active(store)] == [new.holder]
    assert await store.read("MATCH (n:Statement {id:'old-output'}) RETURN n.id AS id", {}) == []
    await new.release()


async def test_cancellation_releases_the_lease_only_cursor_and_later_flush_resumes(store):
    model = Paused()
    memory = Memory(store, config=CONFIG, llm=model)
    await memory.setup()
    await seed(memory)
    task = asyncio.create_task(memory.flush())
    await asyncio.wait_for(model.entered.wait(), 10)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert await active(store) == []
    assert await store.read(Q.STAGE_CURSORS, {"stage": "distill"}) == []
    model.release.set()
    assert (await memory.flush()).stage("distill").windows == 1


async def test_failure_releases_the_lease_and_preserves_failure_progress(store):
    model = ScriptedLLM(distill_reply, fail=lambda _: True)
    memory = Memory(store, config=CONFIG, llm=model)
    await memory.setup()
    await seed(memory)
    with pytest.raises(ProcessingError):
        await memory.flush()
    assert await active(store) == []
    assert (await store.read(Q.STAGE_CURSORS, {"stage": "distill"}))[0]["lastError"]


async def test_per_user_analysis_claims_and_ceilings_are_independent(store):
    memory = Memory(store, config=MemoryConfig().with_values({"salience.enabled": True}))
    await memory.setup()
    await seed(memory)
    await seed(memory, B)
    other = FlushLeases(memory)
    await other.analysis("salience", "alice")
    held = await memory.flush()
    assert held.deferred and held.held == (("salience", "alice"),)
    assert held.stage("salience").written["users_run"] == 1
    await other.release()
    assert (await memory.flush()).stage("salience").written["users_run"] == 1
    limited = Memory(store, config=CONFIG.with_values({"flush.max_model_calls": 1, "flush.batch_windows": 1}),
                     llm=ScriptedLLM(distill_reply))
    stopped = await limited.flush()
    assert stopped.deferred and stopped.held == () and "flush.max_model_calls" in stopped.stage("distill").notes[0]
    assert await active(store) == []


async def test_outcome_guards_each_conversation_in_a_same_user_batch(store):
    now = T0

    judge = Paused()
    judge.answer = lambda _: '{"verdict":"succeeded","score":1.0,"reason":"old worker"}'
    config = MemoryConfig().with_values({"flush.lease_seconds": 1, "outcome.enabled": True,
                                         "outcome.conversations": True, "outcome.min_messages": 1})
    memory = Memory(store, config=config, llm=judge, clock=lambda: now)
    await memory.setup()
    await seed(memory)
    await seed(memory, Scope("alice", conversation_id="b"))
    task = asyncio.create_task(memory.flush())
    successor = FlushLeases(memory)
    try:
        await asyncio.wait_for(judge.entered.wait(), 10)
        now += timedelta(seconds=2)
        assert await successor.conversation("outcome", {"id": "a", "userId": "alice"})
        await store.write(Q.OUTCOME_CONVERSATION_WRITE, {"conversationId": "a", "judged": {"judgedReason": "peer"}})
        judge.release.set()
        result = await asyncio.wait_for(task, 30)
        assert result.deferred and result.held == (("outcome", "a"),)
        assert result.stage("outcome").windows == 1
        assert await store.read("MATCH (c:Conversation) RETURN c.id AS id, c.judgedReason AS reason ORDER BY id", {}) == [
            {"id": "a", "reason": "peer"}, {"id": "b", "reason": "old worker"}]
    finally:
        judge.release.set()
        await asyncio.gather(task, return_exceptions=True)
        await successor.release()


async def test_racing_claims_on_an_existing_cursor_have_one_winner(store):
    memory = Memory(store, config=CONFIG, llm=ScriptedLLM(distill_reply))
    await memory.setup()
    await seed(memory)
    await memory.flush()
    row = (await store.read(Q.FLUSH_CONVERSATIONS, {}))[0]
    workers = [FlushLeases(memory) for _ in range(4)]
    results = await asyncio.gather(*(worker.conversation("distill", row) for worker in workers))
    winner, = [result for result in results if result is not None]
    assert winner["throughIndex"] == 0
    assert sum(bool(worker.held) for worker in workers) == 3
    await asyncio.gather(*(worker.release() for worker in workers))
    assert await active(store) == []


async def test_claim_rechecks_erasure_after_discovery_and_finds_shared_leases(store):
    memory = Memory(store)
    await memory.setup()
    shared = Scope("", conversation_id="shared")
    await seed(memory, shared)
    row = (await store.read(Q.FLUSH_CONVERSATIONS, {}))[0]
    leases = FlushLeases(memory)
    await store.write(Q.FORGET_JOB_START, {"jobId": "forget:"})
    assert await leases.conversation("distill", row) is None
    assert not leases.held
    assert await store.read(Q.FLUSH_USER_LEASES, shared.params())
    assert not await store.read(Q.FLUSH_USER_LEASES, A.params())
    await leases.release()


async def test_graph_snapshot_preserves_progress_but_no_worker_claims(store, tmp_path):
    from neo4j_agent_memory.snapshot import snapshot_graph

    memory = Memory(store, config=CONFIG, llm=ScriptedLLM(distill_reply))
    await memory.setup()
    await seed(memory)
    await memory.flush()
    await seed(memory, B)
    claims = FlushLeases(memory)
    for row in await store.read(Q.FLUSH_CONVERSATIONS, {}):
        await claims.conversation("distill", row)
    path = tmp_path / "snapshot.jsonl"
    await snapshot_graph(store, path)
    cursors = [item["cursor"] for line in path.read_text().splitlines() if "cursor" in (item := json.loads(line))]
    assert len(cursors) == 1 and cursors[0]["throughIndex"] == 0
    assert "leaseHolder" not in cursors[0] and "leaseUntil" not in cursors[0]
    await claims.release()


@pytest.mark.parametrize("step", ["distill", "outcome", "community_summaries", "summarize"])
async def test_peer_released_between_discovery_and_claim_does_not_repeat_model_calls(store, monkeypatch, step):
    from test_community_summaries import ON as summaries, llm, partitioned
    from test_write_summarize import ON, model, say

    if step == "community_summaries":
        config, fake = summaries, llm()
    elif step == "summarize":
        config, fake = ON.with_values({"summarize.period_conversations": 1, "summarize.min_conversations": 1}), model()
    elif step == "outcome":
        config = MemoryConfig().with_values({"outcome.enabled": True, "outcome.conversations": True,
                                             "outcome.min_messages": 1})
        fake = ScriptedLLM(lambda _: '{"verdict":"succeeded","score":1.0,"reason":"Done."}')
    else:
        config, fake = CONFIG, ScriptedLLM(distill_reply)
    first, peer = Memory(store, config=config, llm=fake), Memory(store, config=config, llm=fake)
    await first.setup()
    if step == "community_summaries":
        await partitioned(first)
    elif step == "summarize":
        await say(first, "alice", "a", 2)
        await say(first, "alice", "b", 2)
    else:
        await seed(first)
    original = FlushLeases._claim
    completed = None

    async def interleave(self, key, record, identity):
        nonlocal completed
        prefix = "analysis:" if step in ("community_summaries", "summarize") else "stage:"
        if self.memory is first and completed is None and record.startswith(prefix + step + ":"):
            before = len(fake.calls)
            await peer.flush()
            completed = len(fake.calls)
            assert completed > before
        return await original(self, key, record, identity)

    monkeypatch.setattr(FlushLeases, "_claim", interleave)
    await first.flush()
    assert completed and completed == len(fake.calls)
    assert await active(store) == []


async def _finish_analysis_before_claim(first, peer, monkeypatch, step):
    original = FlushLeases._claim
    completed = []

    async def interleave(self, key, record, identity):
        if self.memory is first and not completed and record.startswith(f"analysis:{step}:"):
            completed.append((await peer.flush()).stage(step))
        return await original(self, key, record, identity)

    monkeypatch.setattr(FlushLeases, "_claim", interleave)
    result = (await first.flush()).stage(step)
    assert len(completed) == 1 and completed[0].windows == 1
    assert result.windows == 0
    return result


async def test_retention_rechecks_an_analysis_completed_after_discovery(store, monkeypatch):
    from test_retention import AGE, days, memory_of, message

    first, peer = memory_of(store, AGE), memory_of(store, AGE)
    await first.setup()
    await message(first, "alice", "old", days(600))
    await message(first, "alice", "new", days(0))
    result = await _finish_analysis_before_claim(first, peer, monkeypatch, "retention")
    assert not result.written.get("demoted") and not result.written.get("archived")


async def test_communities_recheck_a_partition_completed_after_discovery(neo4j_store, monkeypatch):
    from graph_seed import groups
    from test_communities import ON, TWO_GROUPS

    first, peer = Memory(neo4j_store, config=ON), Memory(neo4j_store, config=ON)
    await first.setup()
    await groups(first, "alice", TWO_GROUPS)
    result = await _finish_analysis_before_claim(first, peer, monkeypatch, "communities")
    assert result.written == {"users_current": 1}


async def test_processes_share_a_neo4j_store(neo4j_store):
    model = Paused()
    first = Memory(neo4j_store, config=CONFIG, llm=model)
    await first.setup()
    await seed(first, n=2)
    await seed(first, B)
    task = asyncio.create_task(first.flush(A))
    try:
        await asyncio.wait_for(model.entered.wait(), 15)
        proc = await asyncio.create_subprocess_exec(sys.executable, str(Path(__file__).resolve()),
                                                     stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        try:
            out, err = await asyncio.wait_for(proc.communicate(), 90)
        except BaseException:
            proc.kill()
            await proc.wait()
            raise
        assert not proc.returncode, err.decode()
        assert json.loads(out) == {"held": [["distill", "a"]], "calls": 1, "deferred": True}
    finally:
        model.release.set()
        await task
    assert len(model.calls) == 2 and await active(neo4j_store) == []


async def _worker():
    # Never call open_neo4j() here. The parent owns and prepared this disposable store.
    model = ScriptedLLM(distill_reply)
    store = Neo4jStore.connect(NEO4J_URI, NEO4J_AUTH, NEO4J_DATABASE)
    try:
        result = await Memory(store, config=CONFIG, llm=model).flush()
        print(json.dumps({"held": result.held, "calls": len(model.calls), "deferred": result.deferred}))
    finally:
        await store.close()


if __name__ == "__main__":
    asyncio.run(_worker())
