"""Whole-user forget hides its scope at once and deletes in resumable batches."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping, Sequence

import pytest

from neo4j_agent_memory import FlushResult, Memory, MemoryConfig, Scope, ScopeError
from neo4j_agent_memory import engine
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory._write_batch import WRITE_GUARD_REASONS
from support.recording import RecordingStore
from neo4j_agent_memory.stores.base import abort_on_refusal


class BatchStore:
    """A store wrapper that counts bounded delete transactions and can fail after one commits."""

    def __init__(self, inner: Any, user: str, fail_after: int | None = None) -> None:
        self.inner = inner
        self.user = user
        self.fail_after = fail_after
        self.batches = 0
        self.largest_message_batch = 0

    async def read(self, cypher: str, params: Mapping[str, Any]) -> list[dict[str, Any]]:
        return await self.inner.read(cypher, params)

    async def write(self, cypher: str, params: Mapping[str, Any]) -> None:
        await self.inner.write(cypher, params)

    async def write_batch(self, ops: Sequence[tuple[str, Mapping[str, Any]]]) -> None:
        bounded = any("batchNodes" in params and query in {step.bounded for step in Q.user_forget_steps()}
                      for query, params in ops)
        before = await self._messages()
        await self.inner.write_batch(ops)
        self.largest_message_batch = max(self.largest_message_batch, before - await self._messages())
        if bounded:
            self.batches += 1
            if self.fail_after == self.batches:
                raise RuntimeError("crash after the batch committed")

    async def _messages(self) -> int:
        rows = await self.inner.read("MATCH (m:Message {userId: $userId}) RETURN count(m) AS n", {"userId": self.user})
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
    wrapped = BatchStore(store, "u-large")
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
    crashed = BatchStore(store, "u-crash", fail_after=1)
    with pytest.raises(RuntimeError, match="crash after"):
        await Memory(crashed, None, config).forget(Scope("u-crash"))
    assert await store.read(Q.FORGET_JOB, {"jobId": "forget:u-crash"})

    await Memory(store, None, config).forget(Scope("u-crash"))
    assert await store.read(Q.FORGET_JOB, {"jobId": "forget:u-crash"}) == []

    # Leave the second user's job at its first committed batch too, then finish every job at once.
    crashed = BatchStore(store, "u-reclaim", fail_after=1)
    with pytest.raises(RuntimeError, match="crash after"):
        await Memory(crashed, None, config).forget(Scope("u-reclaim"))
    assert await engine.reclaim(Memory(store, None, config)) == 1
    assert await store.read(Q.FORGET_JOBS, {}) == []
    assert await store.read("MATCH (n) WHERE n.userId STARTS WITH 'u-' RETURN count(n) AS n", {}) == [{"n": 0}]


async def erasure_record(store, user):
    [row] = await store.read(
        "MATCH (j:PipelineMeta {id:$id, workspaceId:''}) RETURN properties(j) AS props",
        {"id": "forget:" + user},
    )
    return row["props"]


@pytest.mark.parametrize("batch_nodes", [1, None])
@pytest.mark.parametrize("resume", ["reclaim", "default", "conflicting", "saved-default"])
async def test_request_survives_recovery(store, config, monkeypatch, batch_nodes, resume):
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    scope = Scope("alice")
    config = config.with_values({"forget.batch_nodes": batch_nodes})
    memory = Memory(store, config=config, clock=lambda: now)
    await memory.setup()
    facts = [await memory.long_term.add_fact(scope, "alice", "likes", thing) for thing in ("tea", "coffee")]
    reason, actor = ("user_request", None) if resume == "saved-default" else ("legal", "dpo-officer")
    write = memory._forget.write_erasure

    async def interrupt(job, ops, **kwargs):
        if batch_nodes is None:
            raise RuntimeError("interrupt before the transaction")
        await write(job, ops, **kwargs)
        if any(q == Q.TOMBSTONE_RECORD for q, _ in ops):
            raise RuntimeError("interrupt after the first tombstone")

    with monkeypatch.context() as patch:
        patch.setattr(memory._forget, "write_erasure", interrupt)
        with pytest.raises(RuntimeError, match="interrupt"):
            await memory.forget(scope, reason=reason, by=actor)
    pending = await erasure_record(store, "alice")
    assert pending["eraseRequestedAt"] == now and pending["eraseRequestedReason"] == reason
    assert pending.get("eraseRequestedBy") == actor and "erasedAt" not in pending
    expected = {"at": now, "reason": reason, "actor": actor, "kind": None}
    query = ("MATCH (t:Tombstone) RETURN t.identifier AS id, t.forgottenAt AS at, t.reason AS reason, "
             "t.forgottenBy AS actor, t.forgottenByKind AS kind ORDER BY id")
    records = [dict(expected, id=key) for key in sorted(f.identifier for f in facts)]
    before = await store.read(query, {})
    assert len(before) == (0 if batch_nodes is None else 1)
    assert all(row in records for row in before)

    peer = Memory(store, config=config, clock=lambda: now + timedelta(days=1))
    if resume == "reclaim":
        assert await engine.reclaim(peer) == 1
    elif resume == "default":
        await peer.forget(scope)
    else:
        await peer.forget(scope, reason="error", by="retrying-operator")
    assert await store.read(query, {}) == records
    finished = await erasure_record(store, "alice")
    assert finished["erasedAt"] == now and finished["erasureReason"] == reason
    assert finished.get("erasedBy") == actor and finished.get("erasedByKind") is None
    assert finished["eraseGeneration"] == pending["eraseGeneration"]
    assert not any(k.startswith("eraseRequested") or k in ("nextStatement", "erasePage") for k in finished)


@pytest.mark.parametrize("batch_nodes", [1, None])
@pytest.mark.parametrize("reclaim", [False, True])
async def test_legacy_erasure_has_no_requester(store, config, batch_nodes, reclaim):
    memory = Memory(store, config=config.with_values({"forget.batch_nodes": batch_nodes}))
    await memory.setup()
    scope = Scope("alice")
    fact = await memory.long_term.add_fact(scope, "alice", "likes", "tea")
    await store.write("CREATE (:PipelineMeta {id:'forget:alice', workspaceId:'', nextStatement:0})", {})
    if reclaim:
        assert await engine.reclaim(memory) == 1
    else:
        await memory.forget(scope, reason="legal", by="retrying-operator")
    finished = await erasure_record(store, "alice")
    assert finished["erasureReason"] == "user_request" and "erasedBy" not in finished
    assert await store.read(
        "MATCH (t:Tombstone) RETURN t.identifier AS id, t.reason AS reason, t.forgottenBy AS actor", {}
    ) == [dict(id=fact.identifier, reason="user_request", actor=None)]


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


async def test_failed_forget_outside_flush_leaves_only_the_pending_job(store):
    await seed_messages(store, "u-failed", 2)
    memory = Memory(BatchStore(store, "u-failed", fail_after=1), config=MemoryConfig().with_values({"forget.batch_nodes": 1}))

    with pytest.raises(RuntimeError, match="crash after"):
        await memory.forget(Scope("u-failed"))

    assert await store.read(Q.FORGET_JOB, {"jobId": "forget:u-failed"})
    with pytest.raises(ScopeError, match="being forgotten"):
        await memory.remember(Scope("u-failed", conversation_id="u-failed-c"), [{"role": "user", "content": "no"}])
    assert await engine.reclaim(memory) == 1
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
            {"context.skills": True, "procedures.slots": ("procedure", "precedent")},
            {(kind, leg) for kind in ("message", "skill", "decision") for leg in ("vector", "fulltext")},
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


async def test_a_custom_store_uses_the_explicit_transaction_strategy(store):
    user = "u-custom"
    await seed_messages(store, user, 2)
    config = MemoryConfig().with_values({"forget.batch_nodes": None})
    recording = RecordingStore(store)
    await Memory(recording, config=config).forget(Scope(user))
    writes = [call for call in recording.calls if call[0] != "read"]
    assert writes[0][0] == "write_batch"
    [guard, start] = writes[0][1]
    assert guard == [abort_on_refusal(Q.FORGET_PUBLICATION_GUARD, ("publishing",)), {"jobId": "forget:u-custom"}]
    assert start[0] == Q.FORGET_JOB_START_REQUEST
    assert start[1]["jobId"] == "forget:u-custom" and start[1]["jobGeneration"] == 1
    assert start[1]["reason"] == "user_request" and start[1]["at"] is not None
    assert len(writes) == 2 and writes[1][0] == "write_batch"
    assert [query for query, _ in writes[1][1]] == [
        abort_on_refusal(Q.FORGET_JOB_GUARD, WRITE_GUARD_REASONS),
        Q.ERASE_RELATION_SOURCES["run"], Q.ERASE_SETS, Q.ERASE_VERDICTS,
        *Q.forget_statements(Scope(user)), Q.FORGET_JOB_DELETE, Q.FORGET_JOB_ADVANCE]
    assert not await store.read(Q.FORGET_JOBS, {})


async def test_transactional_erasure_is_hidden_and_reclaimed_after_interruption(store, monkeypatch):
    user = "stopped-erasure"
    await seed_messages(store, user, 2)
    config = MemoryConfig().with_values({"forget.batch_nodes": None})
    original = store._write_guarded

    async def interrupt(guards, ops):
        if any(query == Q.FORGET_JOB_DELETE for query, _ in ops):
            raise RuntimeError("interrupted before erasure committed")
        await original(guards, ops)

    eraser = Memory(store, config=config)
    with monkeypatch.context() as patch:
        patch.setattr(store, "_write_guarded", interrupt)
        with pytest.raises(RuntimeError, match="interrupted"):
            await eraser.forget(Scope(user), reason="legal", by="officer")
    peer = Memory(store, config=config)
    with pytest.raises(ScopeError, match="being forgotten"):
        await peer.short_term.add_message(Scope(user, "new-conversation"), "user", "wait")
    assert await engine.reclaim(peer) == 1
    assert not await store.read(Q.FORGET_JOBS, {})
    assert not await store.read("MATCH (m:Message {userId:$user}) RETURN m.id AS id", {"user": user})
    assert await store.read(
        "MATCH (j:PipelineMeta {id:$id}) RETURN j.erasureReason AS reason, j.erasedBy AS requester, "
        "j.eraseRequestedAt AS pending", {"id": "forget:" + user},
    ) == [{"reason": "legal", "requester": "officer", "pending": None}]
    assert await peer.short_term.add_message(Scope(user, "new-conversation"), "user", "after")


@pytest.mark.parametrize("batch_nodes", [None, 2])
async def test_stale_reclaim_does_not_start_another_erasure(store, monkeypatch, batch_nodes):
    user = "resume-once"
    await seed_messages(store, user, 2)
    await store.write(Q.FORGET_JOB_START, {"jobId": "forget:" + user})
    config = MemoryConfig().with_values({"forget.batch_nodes": batch_nodes})
    first, second = Memory(store, config=config), Memory(store, config=config)
    selected, continue_recovery = asyncio.Event(), asyncio.Event()
    erase = second._erase_user

    async def pause(scope, *, generation):
        selected.set()
        await continue_recovery.wait()
        return await erase(scope, generation=generation)

    monkeypatch.setattr(second, "_erase_user", pause)
    recovery = asyncio.create_task(engine.reclaim(second))
    try:
        await asyncio.wait_for(selected.wait(), timeout=5)
        assert await engine.reclaim(first) == 1
        kept = await first.short_term.add_message(Scope(user, "fresh"), "user", "keep this")
    finally:
        continue_recovery.set()
        result = await asyncio.wait_for(recovery, timeout=5)
    assert result == 0
    assert await store.read("MATCH (m:Message {id:$id}) RETURN m.id AS id", {"id": kept.id}) == [{"id": kept.id}]


@pytest.mark.parametrize("wrapped", [False, True])
async def test_direct_write_admitted_before_peer_erasure_cannot_commit(store, monkeypatch, wrapped):
    user = "admitted-before-erase"
    await seed_messages(store, user, 1)
    config = MemoryConfig().with_values({"forget.batch_nodes": None})
    writer_store = BatchStore(store, user) if wrapped else store
    writer, eraser = Memory(writer_store, config=config), Memory(store, config=config)
    entered, continue_write = asyncio.Event(), asyncio.Event()
    original = store._write_guarded

    async def pause(guards, ops):
        if guards and guards[0][0] == Q.FORGET_WRITE_GUARD:
            entered.set()
            await continue_write.wait()
        await original(guards, ops)

    if wrapped:
        send = writer_store.write_batch

        async def pause_batch(ops):
            if ops and ops[0][0] == abort_on_refusal(Q.FORGET_WRITE_GUARD, WRITE_GUARD_REASONS):
                entered.set()
                await continue_write.wait()
            await send(ops)

        monkeypatch.setattr(writer_store, "write_batch", pause_batch)
    else:
        monkeypatch.setattr(store, "_write_guarded", pause)
    pending = asyncio.create_task(writer.short_term.add_message(Scope(user, "stale"), "user", "old"))
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        await eraser.forget(Scope(user))
    finally:
        continue_write.set()
        with pytest.raises(ScopeError, match="being forgotten"):
            await asyncio.wait_for(pending, timeout=5)
    assert not await store.read("MATCH (m:Message {userId:$user}) RETURN m.id AS id", {"user": user})


async def test_reclaim_advances_through_bounded_pages(store, monkeypatch):
    from neo4j_agent_memory import _forget

    monkeypatch.setattr(_forget, "_JOB_PAGE", 2)
    memory = Memory(RecordingStore(store))
    await memory.setup()
    for user in ("a", "b", "c"):
        await store.write(Q.FORGET_JOB_START, {"jobId": f"forget:{user}"})
    assert await engine.reclaim(memory) == 3
    assert await store.read(Q.FORGET_JOBS, {}) == []
    assert [call[2] for call in memory.store.calls if call[:2] == ["read", Q.FORGET_JOBS_PAGE]] == [
        {"after": None, "limit": 2},
        {"after": "forget:b", "limit": 2},
    ]


async def test_conversation_forget_checks_admission_before_committing_one_batch(store):
    await seed_messages(store, "u-conversation", 1)
    recording = RecordingStore(store)
    scope = Scope("u-conversation", conversation_id="u-conversation-c")
    await Memory(recording).forget(scope)

    *reads, batch = recording.calls
    assert all(call[0] == "read" for call in reads)
    admission = (Q.FORGET_WRITE_ADMISSION, Q.ERASE_PROGRESS, Q.FORGET_CONVERSATION_FOUND, Q.META_READ)
    assert [call[1] for call in reads if call[1] in admission] == list(admission)
    assert batch[0] == "write_batch"
    assert [query for query, _ in batch[1]] == [
        abort_on_refusal(Q.FORGET_WRITE_GUARD, WRITE_GUARD_REASONS),
        abort_on_refusal(Q.ERASE_PROGRESS_GUARD, WRITE_GUARD_REASONS),
        Q.ERASE_RELATION_SOURCES["run"], Q.ERASE_SETS, Q.ERASE_VERDICTS,
        *Q.forget_statements(scope)]


async def test_parallel_bounded_page_keeps_tombstones_for_the_actual_targets(store, monkeypatch):
    from neo4j_agent_memory._forget import EraseJob
    from neo4j_agent_memory import forgetting

    user = "overlapping-pages"
    await seed_messages(store, user, 1)
    config = MemoryConfig().with_values({"forget.batch_nodes": 1})
    first, second = Memory(store, config=config), Memory(store, config=config)
    scope = Scope(user)
    head = await first.long_term.add_fact(scope, "user", "HAS_NOTE", "one", statement_id="head-a")
    revision_id = head.identifier + ":historical"
    other = await first.long_term.add_fact(scope, "user", "HAS_NOTE", "two", statement_id=revision_id)
    await store.write(
        "MATCH (s:Statement {id:'head-a'}) CREATE (s)-[:EARLIER_REVISION]->"
        "(:MemoryRevision {id:$id, identifier:$identifier, rev:'historical', kind:'Fact', head:false})",
        {"id": revision_id, "identifier": head.identifier},
    )
    facts = [head, other]
    step = next(step for step in Q.user_forget_steps() if step.statement == Q.DELETE_SCOPE_STATEMENTS)
    read = store.read
    interleaved = False

    async def read_then_advance(query, params):
        nonlocal interleaved
        rows = await read(query, params)
        if query == step.remaining and rows[0]["n"] and not interleaved:
            interleaved = True
            selected = rows[0]
            context = await forgetting.deletion_context(second, scope, "user_request", None)
            await second._forget.write_erasure(EraseJob({"jobId": "forget:" + user}, 1), [
                (step.bounded, {**params, "batchRows": selected["batchRows"]}),
                forgetting.record_op(selected["refs"], **context),
            ])
        return rows

    monkeypatch.setattr(store, "read", read_then_advance)
    await first.forget(scope)
    assert interleaved
    assert await read("MATCH (s:Statement {userId:$user}) RETURN s.id AS id", {"user": user}) == []
    assert not await read("MATCH (r:MemoryRevision {identifier:$identifier, rev:'historical'}) RETURN r.id AS id",
                          {"identifier": head.identifier})
    rows = await read("MATCH (t:Tombstone) RETURN t.identifier AS id", {})
    assert {fact.identifier for fact in facts} <= {row["id"] for row in rows}


async def test_user_contributions_resume_after_committed_batch(store, config, monkeypatch):
    from test_forget_levels import references

    memory = Memory(store, config=config.with_values({"agents.enabled": True, "forget.batch_nodes": 1}))
    await memory.setup()
    for name in ("First", "Second"):
        await memory.long_term.add_entity(Scope("bob", agent_id="desk"), name, "product", description="Spare")
        await memory.long_term.add_entity(Scope("alice", agent_id="desk"), name, "product", description="Replace")
    query = "MATCH (c:EntityContribution {forUserId:'alice'}) RETURN c.rev AS rev"
    revisions = {r["rev"] for r in await store.read(query, {})}
    assert len(revisions) == 2
    write = memory._forget.write_erasure

    async def crash(job, ops, **kwargs):
        await write(job, ops, **kwargs)
        if any(q == Q.CONTRIBUTIONS_DELETE for q, _ in ops):
            raise RuntimeError("after committing the contribution")

    with monkeypatch.context() as patch:
        patch.setattr(memory._forget, "write_erasure", crash)
        with pytest.raises(RuntimeError, match="after committing"):
            await memory.forget(Scope("alice"), reason="legal", by="operator")
    [remaining] = await store.read(query, {})
    assert {r["rev"] for r in await references(store)} == revisions - {remaining["rev"]}
    assert await engine.reclaim(Memory(store, config=memory.config)) == 1
    assert not await store.read(query, {})
    assert {(r["rev"], r["reason"], r["actor"]) for r in await references(store)} == {
        (rev, "legal", "operator") for rev in revisions}
    assert await store.read("MATCH (e:Entity) RETURN e.description AS value", {}) == [{"value": "Spare"}] * 2


async def test_team_erasure_reclaims_with_a_tombstone_for_each_removal(store, config, monkeypatch):
    from test_forget_levels import references

    memory = Memory(store, config=config.with_values({"agents.enabled": True, "forget.batch_nodes": 1}))
    await memory.setup()
    scope = Scope("alice", team_id="desk")
    items = [await memory.long_term.add_fact(scope, name, "uses", "rail", level="team") for name in ("A", "B")]
    expected = [dict(id=key, space="team:desk", rev=None, actor="admin", reason="legal")
                for key in sorted(item.identifier for item in items)]
    write = memory._forget.write_erasure

    async def interrupt(job, ops, **kwargs):
        await write(job, ops, **kwargs)
        if any(q == Q.TOMBSTONE_RECORD for q, _ in ops):
            raise RuntimeError("after first team batch")

    with monkeypatch.context() as patch:
        patch.setattr(memory._forget, "write_erasure", interrupt)
        with pytest.raises(RuntimeError, match="first team batch"):
            await memory.forget(Scope("alice"), reason="legal", by="admin")
    query = "MATCH (s:Statement) RETURN s.identifier AS id"
    [remaining] = await store.read(query, {})
    assert await references(store) == [r for r in expected if r["id"] != remaining["id"]]
    assert await engine.reclaim(Memory(store, config=memory.config)) == 1
    assert not await store.read(query, {})
    assert await references(store) == expected
