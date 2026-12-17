"""`forget` is complete (ADR 0100) and takes the user-level reflections drawn from a forgotten
conversation (ADR 0101), on both backends. The store is filled with every stage and `learn` on,
through scripted fakes, then forgotten through a `Memory` with the default configuration, every
switch off. No real model is called; the communities are put in place with `write_partition`, so
no Graph Data Science is needed."""

from __future__ import annotations

import asyncio
from datetime import timedelta
from typing import Any, Mapping, Sequence

import pytest

from graph_seed import groups
from graph_seed import say as mention
from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.write import communities as C
from test_write_read_integration import BASE, EVERY_STAGE, GROUPS, T0, count, models, ticking
from test_learn import BOOKING, Embedder, record
from support.recording import dump

# Every stage that writes, with every summary level and periods of one conversation each, so
# each conversation has its own period and the recurring reflection draws on both.
FILL = EVERY_STAGE.with_values({
    "summarize.levels": ["observation", "conversation", "period", "recurring"],
    "summarize.period_conversations": 1, "summarize.min_conversations": 1, "summarize.reflect_min_observations": 1,
})
ORDER = [("find_order", {"id": 1}, "success"), ("cancel_order", {"ok": True}, "success")]


class Recorder:
    """A store that records what it is sent and does nothing."""

    def __init__(self) -> None:
        self.batches: list[list[tuple[str, dict[str, Any]]]] = []

    async def read(self, cypher: str, params: Mapping[str, Any]) -> list[dict[str, Any]]:
        # First check whether the store holds anything of the conversation.
        if cypher == Q.FORGET_JOB_REQUEST:
            return [{"at": None, "reason": "user_request", "by": None, "by_kind": None,
                     **next(params for batch in self.batches for query, params in batch if query == Q.FORGET_JOB_START_REQUEST)}]
        if cypher == Q.FORGET_CONVERSATION_FOUND and params["conversationId"] is not None:
            return [{"n": 1}]
        if cypher == Q.META_READ:  # a new Memory's check for the schema record before its first write
            return [{"schemaVersion": 2, "schemaDraft": None, "embeddingModel": None, "embeddingDimensions": 8}]
        if "RETURN m.origin AS origin" in cypher:
            return [{"origin": "store:test"}]
        if " RETURN " in cypher and "DELETE " not in cypher:
            return []  # no dependent records or memory identifiers
        raise AssertionError(f"forget() read: {cypher}")

    async def write(self, cypher: str, params: Mapping[str, Any]) -> None:
        raise AssertionError(f"forget() wrote outside a batch: {cypher}")

    async def write_guarded(self, guards, ops) -> None:
        await self.write_batch([*guards, *ops])

    async def write_batch(self, ops: Sequence[tuple[str, Mapping[str, Any]]]) -> None:
        self.batches.append([(cypher, dict(params)) for cypher, params in ops])

    async def close(self) -> None:
        pass


async def fill(store: Any, user: str, prefix: str) -> dict[str, str]:
    """`user`'s memory from every stage, in two conversations `<prefix>1` and `<prefix>2`:
    messages naming entities, two communities with summaries, observations, conversation,
    period and recurring reflections, distilled statements, a learned skill drawn from runs
    of both conversations and one drawn only from the second, learned decisions; then the
    things a write stage would put there by Cypher: relations with sourceMessages, and
    verbatim rules grounded in messages."""
    c1, c2 = f"{prefix}1", f"{prefix}2"
    memory = Memory(store, Embedder(), FILL, llm=models(), clock=ticking())
    await memory.setup()
    ids = await groups(memory, user, GROUPS, conversation=c1)
    ids["m:c2:a"] = await mention(memory, user, "Dmitri moved to Porto", [ids["Dmitri"]], conversation=c2,
                                  at=T0 + timedelta(days=1))
    ids["m:c2:b"] = await mention(memory, user, "Eva plays chess on Sundays", [ids["Eva"]], conversation=c2,
                                  at=T0 + timedelta(days=1, hours=1))
    await C.write_partition(memory, user, [[ids[n] for n in g] for g in GROUPS])
    await record(memory, user, c1, "Change booking", BOOKING)
    await record(memory, user, c2, "Change booking again", BOOKING)
    await record(memory, user, c2, "Cancel an order", ORDER)
    result = await memory.flush()
    assert result.complete, result
    assert (await memory.learn(Scope(user))).complete
    first = (await store.read("MATCH (m:Message {conversationId: $c}) RETURN m.id AS id ORDER BY id LIMIT 1", {"c": c1}))[0]["id"]
    ids["m:c1"] = first
    # Relations as extraction writes them: sources in both conversations, in c1 only; and an
    # explicit relation with no sourceMessages.
    await store.write(
        "MATCH (a:Entity {id: $a}), (b:Entity {id: $b}), (c:Entity {id: $c}) "
        "MERGE (a)-[r:KNOWS]->(b) SET r.id=$a + ':knows', r.sourceMessages = [$m1, $m2] "
        "MERGE (a)-[q:LIVES_WITH]->(c) SET q.id=$a + ':lives', q.sourceMessages = [$m1] "
        "MERGE (b)-[s:WORKS_WITH]->(c) SET s.id=$b + ':works'",
        {"a": ids["Dmitri"], "b": ids["Eva"], "c": ids["Femi"], "m1": first, "m2": ids["m:c2:a"]})
    # Verbatim rules as ADR 0103 writes them: one from c1's message only, one from messages of
    # both conversations, and one grounded in nothing (left as it is).
    await store.write(
        "CREATE (:Statement:Rule {id: $only, identifier: $only, userId: $u, text: 'only in the first'}) "
        "CREATE (:Statement:Rule {id: $both, identifier: $both, userId: $u, text: 'in both'}) "
        "CREATE (:Statement:Rule {id: $none, identifier: $none, userId: $u, text: 'grounded in nothing'})",
        {"u": user, "only": f"rule-only-{user}", "both": f"rule-both-{user}", "none": f"rule-none-{user}"})
    await store.write(Q.STATEMENT_GROUNDING_TO_MESSAGE, {"links": [
        {"sourceId": f"rule-{rule}-{user}", "targetId": message, "props": {"sourceType": "Message"}}
        for rule, message in (("only", first), ("both", first), ("both", ids["m:c2:a"]))
    ]})
    return ids


async def skill_tools(store: Any, user: str) -> list[list[str]]:
    rows = await store.read("MATCH (sk:Skill {userId: $u}) RETURN sk.toolChain AS tools ORDER BY sk.id", {"u": user})
    return sorted(row["tools"] for row in rows)


async def user_reflections(store: Any, user: str) -> list[tuple[str, list[str]]]:
    """Each user-level reflection: its kind and the conversations whose summaries it is grounded in."""
    rows = await store.read(
        "MATCH (r:Reflection) WHERE r.conversationId IS NULL AND r.userId = $u "
        "OPTIONAL MATCH (r)-[:GROUNDED_IN]->(x) OPTIONAL MATCH (c:Conversation)-[:HAS_OBSERVATION|HAS_REFLECTION]->(x) "
        "RETURN r.id AS id, r.kind AS kind, collect(DISTINCT c.id) AS conversations", {"u": user})
    return sorted((row["kind"], sorted(row["conversations"])) for row in rows)


async def test_forget_sends_one_list_whatever_the_switches():
    """ADR 0100: the statements depend only on the shape of the scope."""
    async def sent(cfg: Any, scope: Scope) -> list[list[str]]:
        recorder = Recorder()
        await Memory(recorder, None, cfg.with_values({"forget.batch_nodes": None})).forget(scope)
        return [[cypher for cypher, _ in batch] for batch in recorder.batches]

    if True:
        on = FILL.with_values({"extract.enabled": True, "resolve.enabled": True, "communities.enabled": True})
        for scope in (Scope("u1", conversation_id="c1"), Scope("u1"), Scope("", conversation_id="c1"), Scope("")):
            expected = [list(Q.forget_statements(scope))]
            if scope.conversation_id is None:
                expected[0].insert(0, Q.FORGET_JOB_GUARD)
                expected[0].append(Q.FORGET_JOB_DELETE)
                expected[0].append(Q.FORGET_JOB_ADVANCE)
                expected.insert(0, [Q.FORGET_PUBLICATION_GUARD, Q.FORGET_JOB_START_REQUEST])
            else:
                expected[0][:0] = [Q.FORGET_WRITE_GUARD, Q.ERASE_PROGRESS_GUARD]
            assert await sent(BASE, scope) == expected == await sent(on, scope), scope
        # 19 and 15 of the decisions track, then the graph rows' five deletes (merged 2026-11-27) and
        # rows 21a, 21b and G6's three (suggestions, betweenness, neighbourhood embeddings; ADR 0100).
        assert len(Q.ANALYSIS_FORGET) == 8
        # Rows 22 and 23 add one to the conversation list (FORGET_RETENTION_COVERS, ADR 0113's dated note),
        # and schema version 2 one to both (DELETE_USER_ALIASES, ADR 0250; like DELETE_SCOPE_ALIASES it
        # does nothing when the scope has a conversation).
        assert len(Q.forget_statements(Scope("u1", conversation_id="c1"))) == 19 + 1 + 1 + len(Q.ANALYSIS_FORGET)
        assert len(Q.forget_statements(Scope("u1"))) == 15 + 1 + len(Q.ANALYSIS_FORGET)
        assert Q.FORGET_MENTION_COUNTS_SHARED in Q.forget_statements(Scope("", conversation_id="c1"))
        assert Q.RECONCILE_UNTIL_REPAIR_SHARED in Q.forget_statements(Scope("", conversation_id="c1"))


async def test_forget_conversation_with_every_switch_off_after_they_wrote(store):
    ids = await fill(store, "u1", "c")
    await fill(store, "u2", "d")
    assert await skill_tools(store, "u1") == [["find_booking", "change_booking"], ["find_order", "cancel_order"]]
    before = await user_reflections(store, "u1")
    assert before == [("period", ["c1"]), ("period", ["c2"]), ("recurring", [])], before
    summaries = "MATCH (c:Community {userId: 'u1'}) WHERE c.summary IS NOT NULL RETURN count(c) AS n"
    assert await count(store, summaries) == 2
    u2_before = await dump(store)

    await Memory(store, Embedder(), BASE).forget(Scope("u1", conversation_id="c1"))

    # Nothing is left that holds c1's id.
    assert await count(store, "MATCH (n) WHERE n.conversationId = 'c1' OR n.id = 'c1' RETURN count(n) AS n") == 0
    # The period drawn from c1 and the recurring reflection drawn through it are gone; c2's stays.
    after = await user_reflections(store, "u1")
    assert after == [("period", ["c2"])], after
    # The skill with a version distilled from c1's run is gone whole; the one drawn only from c2 stays.
    assert await skill_tools(store, "u1") == [["find_order", "cancel_order"]]
    assert await count(store, "MATCH (sv:SkillVersion)-[:DISTILLED_FROM]->(rt:ReasoningTrace) "
                              "WHERE rt.conversationId = 'c1' RETURN count(sv) AS n") == 0
    assert await count(store, "MATCH (sv:SkillVersion) WHERE NOT EXISTS { MATCH (:Skill)-[:HAS_VERSION]->(sv) } "
                              "RETURN count(sv) AS n") == 0
    # The rule copied only from c1 is gone; the one with a source left in c2 and the one
    # grounded in nothing stay.
    rules = await store.read("MATCH (s:Statement:Rule {userId: 'u1'}) RETURN s.id AS id ORDER BY id", {})
    assert [r["id"] for r in rules] == ["rule-both-u1", "rule-none-u1"]
    assert await count(store, "MATCH (:Statement {id: 'rule-both-u1'})-[:GROUNDED_IN]->(m) RETURN count(m) AS n") == 1
    # Every community summary of the user cleared, the Community nodes kept; entities kept.
    assert await count(store, summaries) == 0
    assert await count(store, "MATCH (c:Community {userId:'u1'}), (t:Tombstone) "
                              "WHERE t.identifier=c.identifier AND t.rev IN c.parentRevs RETURN count(t) AS n") == 2
    assert await count(store, "MATCH (c:Community {userId: 'u1'}) RETURN count(c) AS n") == 2
    assert await count(store, "MATCH (e:Entity {userId: 'u1'}) RETURN count(e) AS n") == 7
    # Stage cursors of c1 gone, c2's kept.
    cursors = await store.read("MATCH (p:PipelineMeta) WHERE p.userId = 'u1' AND p.stage IS NOT NULL "
                               "RETURN DISTINCT p.conversationId AS c", {})
    assert {row["c"] for row in cursors} == {"c2"}
    # u2's memory is untouched.
    u2_after = await dump(store)

    def of_u2(d: dict[str, Any]) -> list[Any]:
        return [n for n in d["nodes"] if n["props"].get("userId") == "u2"]

    assert of_u2(u2_after) == of_u2(u2_before)


async def test_team_erasure_with_agents_off_keeps_unattributed_writes(store, config):
    from test_forget_levels import references

    memory = Memory(store, config=config.with_values({"agents.enabled": True}))
    await memory.setup()
    scope = Scope("alice", team_id="desk")
    legacy = await memory.long_term.add_fact(scope, "Desk", "uses", "rail", level="team")
    await store.write("MATCH (s:Statement {id:$id}) REMOVE s.forUserId", {"id": legacy.id})
    new = await memory.long_term.add_fact(scope, "Desk", "uses", "road", level="team")
    await Memory(store, config=config).forget(Scope("alice"), reason="error", by="admin")
    assert await store.read("MATCH (s:Statement) RETURN s.id AS id", {}) == [{"id": legacy.id}]
    assert await references(store) == [
        dict(id=new.identifier, space="team:desk", rev=None, actor="admin", reason="error")]
    await memory.forget_memory(scope, legacy.identifier, reason="user_request")
    assert not await store.read("MATCH (s:Statement) RETURN s.id", {})


async def test_forget_user_with_every_switch_off_after_they_wrote(store):
    await fill(store, "u1", "c")
    await fill(store, "u2", "d")
    await store.write("CREATE (:Skill {id: 'nams-skill', name: 'a NAMS skill', namespace: 'x'})", {})
    shared = Memory(store, Embedder(), FILL, llm=models(), clock=ticking())
    await record(shared, "", "s1", "Change booking shared", BOOKING)
    assert (await shared.learn(Scope(""))).complete
    before = await dump(store)

    off = Memory(store, Embedder(), BASE)
    await off.forget(Scope("u1"))
    assert await count(store, "MATCH (n) WHERE n.userId = 'u1' RETURN count(n) AS n") == 0
    for label in ("Observation", "SkillVersion", "SkillStep", "SkillComponent", "Community", "Reflection"):
        assert await count(store, f"MATCH (n:{label}) WHERE n.userId = 'u1' OR n.conversationId IN ['c1', 'c2'] "
                                  "RETURN count(n) AS n") == 0, label
    assert await count(store, "MATCH (sv:SkillVersion) WHERE NOT EXISTS { MATCH (:Skill)-[:HAS_VERSION]->(sv) } "
                              "RETURN count(sv) AS n") == 0
    after = await dump(store)

    def not_u1(d: dict[str, Any]) -> list[Any]:
        return [n for n in d["nodes"] if n["props"].get("userId") == "u2"]

    assert not_u1(after) == not_u1(before)
    assert await count(store, "MATCH (t:Tool) RETURN count(t) AS n") > 0
    # The shared scope: its learned skill goes, NAMS's skill (no origin, no userId) stays.
    await off.forget(Scope(""))
    rows = await store.read("MATCH (sk:Skill) WHERE sk.userId IS NULL RETURN sk.id AS id", {})
    assert [r["id"] for r in rows] == ["nams-skill"]


async def test_mention_count_after_a_conversation_is_forgotten(store):
    memory = Memory(store, Embedder(), BASE, clock=ticking())
    await memory.setup()
    ana = (await memory.long_term.add_entity(Scope("u1"), "Ana", "person")).id
    tomb = (await memory.long_term.add_entity(Scope("u1"), "Ana M", "person")).id
    bob = (await memory.long_term.add_entity(Scope("u1"), "Bob", "person")).id
    await store.write("MATCH (t:Entity {id: $t}) SET t.mergedInto = $a", {"t": tomb, "a": ana})
    await mention(memory, "u1", "Ana is here", [ana], conversation="c1")
    await mention(memory, "u1", "Ana M again", [tomb], conversation="c1")
    await mention(memory, "u1", "Ana in the other", [ana], conversation="c2")
    await mention(memory, "u1", "Bob only in the other", [bob], conversation="c2")
    await store.write("MATCH (e:Entity) WHERE e.id IN [$a, $b] SET e.mentionCount = CASE e.id WHEN $a THEN 3 ELSE 1 END",
                      {"a": ana, "b": bob})
    await memory.forget(Scope("u1", conversation_id="c1"))
    rows = await store.read("MATCH (e:Entity) WHERE e.id IN [$a, $b] RETURN e.id AS id, e.mentionCount AS n",
                            {"a": ana, "b": bob})
    assert {r["id"]: r["n"] for r in rows} == {ana: 1, bob: 1}


async def test_relation_sources_after_a_conversation_is_forgotten(store):
    ids = await fill(store, "u1", "c")
    await Memory(store, Embedder(), BASE).forget(Scope("u1", conversation_id="c1"))
    rows = await store.read("MATCH (:Entity)-[r]->(:Entity) WHERE type(r) IN ['KNOWS', 'LIVES_WITH', 'WORKS_WITH'] "
                            "RETURN type(r) AS type, r.sourceMessages AS src ORDER BY type", {})
    assert [(r["type"], r["src"]) for r in rows] == [
        ("KNOWS", [ids["m:c2:a"]]), ("LIVES_WITH", []), ("WORKS_WITH", None)]


async def test_learn_after_forget_rebuilds(store):
    await fill(store, "u1", "c")
    await Memory(store, Embedder(), BASE).forget(Scope("u1", conversation_id="c1"))
    assert await skill_tools(store, "u1") == [["find_order", "cancel_order"]]
    memory = Memory(store, Embedder(), FILL, llm=models(), clock=ticking(T0 + timedelta(days=5)))
    result = await memory.learn(Scope("u1"))
    assert result.stage("learn").written.get("skills") == 1
    assert await skill_tools(store, "u1") == [["find_booking", "change_booking"], ["find_order", "cancel_order"]]
    # And the next flush rebuilds the recurring reflection from what remains (ADR 0101).
    assert (await memory.flush()).complete
    assert [kind for kind, _ in await user_reflections(store, "u1")][0] == "period"


@pytest.mark.parametrize("batch_nodes", [1, None])
async def test_forget_twice_changes_nothing(store, batch_nodes):
    await fill(store, "u1", "c")
    off = Memory(store, Embedder(), BASE.with_values({"forget.batch_nodes": batch_nodes}), clock=ticking(T0))
    for scope in (Scope("u1", conversation_id="c1"), Scope("u1")):
        await off.forget(scope, reason="legal", by="dpo-officer")
        once = await dump(store)
        await off.forget(scope, reason="error", by="supervisor")
        after = await dump(store)
        if not scope.conversation_id:
            def erasure(nodes):
                return next(n["props"] for n in nodes if n["props"].get("id") == "forget:u1")
            first_job, second_job = erasure(once["nodes"]), erasure(after["nodes"])
            assert (first_job.pop("erasureReason"), first_job.pop("erasedBy")) == ("legal", "dpo-officer")
            assert (second_job.pop("erasureReason"), second_job.pop("erasedBy")) == ("error", "supervisor")
            assert second_job.pop("erasedAt")["$datetime"] > first_job.pop("erasedAt")["$datetime"]
            assert second_job.pop("eraseGeneration") == first_job.pop("eraseGeneration") + 1
        assert after == once


@pytest.mark.parametrize("batch_nodes", [1, None])
async def test_requester_kind_survives_recovery_and_clears_on_new_request(store, batch_nodes):
    from test_forget_user_batched import erasure_record

    memory = Memory(store, config=BASE.with_values({"forget.batch_nodes": batch_nodes}), clock=ticking(T0))
    await memory.setup()
    scope = Scope("alice")
    await memory.long_term.add_fact(scope, "alice", "likes", "tea")
    await store.write(Q.FORGET_JOB_START_REQUEST, {
        "jobId": "forget:alice", "jobGeneration": 1, "at": T0,
        "reason": "legal", "by": "dpo-officer", "byKind": "human",
    })
    await memory.forget(scope)
    record = await erasure_record(store, "alice")
    assert (record["erasedBy"], record["erasedByKind"]) == ("dpo-officer", "human")
    assert "eraseRequestedByKind" not in record
    assert await store.read("MATCH (t:Tombstone) RETURN t.forgottenByKind AS kind", {}) == [{"kind": "human"}]
    await memory.forget(scope)
    latest = await erasure_record(store, "alice")
    assert latest["erasedAt"] > record["erasedAt"] and latest["erasureReason"] == "user_request"
    assert "erasedBy" not in latest and "erasedByKind" not in latest


async def test_forget_takes_the_flush_lock(store):
    recorder = Recorder()
    memory = Memory(recorder, None, BASE.with_values({"forget.batch_nodes": None}))
    async with memory._flush_lock():
        task = asyncio.ensure_future(memory.forget(Scope("u1", conversation_id="c1")))
        await asyncio.sleep(0.05)
        assert not task.done() and recorder.batches == []
    await task
    assert len(recorder.batches) == 1


@pytest.mark.parametrize("scope", [Scope("u1", conversation_id="c1"), Scope("u1")])
async def test_a_read_only_memory_refuses_forget(store, scope):
    from neo4j_agent_memory import ReadOnlyError

    with pytest.raises(ReadOnlyError):
        await Memory(store, None, BASE, read_only=True).forget(scope)


async def test_forget_waits_for_a_different_memorys_live_lease(store):
    from test_forget_write_barrier import DelayedStage
    from neo4j_agent_memory.write import runner

    worker, eraser = Memory(store), Memory(store)
    await worker.setup()
    await worker.remember(Scope("alice", conversation_id="a"), [{"role": "user", "content": "delayed work"}])
    stage = DelayedStage("late")
    processing = asyncio.create_task(runner.flush(worker, stages=[stage]))
    await asyncio.wait_for(stage.started.wait(), 10)
    erasing = asyncio.create_task(eraser.forget(Scope("alice")))
    try:
        async with asyncio.timeout(10):
            while not await store.read(Q.FORGET_JOB, {"jobId": "forget:alice"}):
                await asyncio.sleep(0.01)
        # The user is already hidden, but no deletion may discard the peer's lease.
        await asyncio.sleep(0.1)
        assert not erasing.done()
        assert await store.read(Q.FLUSH_USER_LEASES, {"userId": "alice"})
    finally:
        stage.release.set()
        await asyncio.wait_for(asyncio.gather(processing, erasing), 30)
    assert await store.read("MATCH (n {userId: 'alice'}) RETURN count(n) AS n", {}) == [{"n": 0}]


async def test_single_transaction_erase_protects_cross_level_deletion_plan(store, monkeypatch):
    from test_forget_write_barrier import DelayedStage
    from neo4j_agent_memory.write import runner

    class CrossLevelStage(DelayedStage):
        async def write(self, run, window, output):
            return [("CREATE (:Statement:Fact {id:'late', boundUserId:'alice', space:'agent:a'})", {})]

    now = T0
    config = BASE.with_values({"agents.enabled": True, "flush.lease_seconds": 1, "forget.batch_nodes": None})
    worker = Memory(store, config=config, clock=lambda: now)
    eraser = Memory(store, config=config, clock=lambda: now)
    await worker.setup()
    await worker.remember(Scope("alice", conversation_id="c", agent_id="a"), [
        {"role": "user", "content": "delayed work"}])
    stage = CrossLevelStage("late")
    processing = asyncio.create_task(runner.flush(worker, stages=[stage]))
    prepare = eraser._forget_transaction_ops

    async def interleave(scope, context):
        ops = await prepare(scope, context)
        # The erase has already enumerated dependencies and their tombstones.
        stage.release.set()
        await asyncio.wait_for(processing, 10)
        return ops

    monkeypatch.setattr(eraser, "_forget_transaction_ops", interleave)
    try:
        await asyncio.wait_for(stage.started.wait(), 10)
        now += timedelta(seconds=2)
        await asyncio.wait_for(eraser.forget(Scope("alice")), 30)
    finally:
        stage.release.set()
        await asyncio.gather(processing, return_exceptions=True)
    assert not await store.read("MATCH (s:Statement {boundUserId:'alice'}) RETURN s.id AS id", {})
    assert not await store.read(Q.FORGET_JOBS, {})


@pytest.mark.parametrize("batch_nodes", [None, 3])
async def test_expired_worker_cannot_publish_after_peer_erases_user(store, batch_nodes):
    from test_forget_write_barrier import DelayedStage
    from neo4j_agent_memory.write import runner

    now = T0
    config = BASE.with_values({"flush.lease_seconds": 1, "forget.batch_nodes": batch_nodes})
    worker = Memory(store, config=config, clock=lambda: now)
    eraser = Memory(store, config=config, clock=lambda: now)
    await worker.setup()
    await worker.remember(Scope("alice", conversation_id="c"), [{"role": "user", "content": "delayed work"}])
    stage = DelayedStage("late")
    processing = asyncio.create_task(runner.flush(worker, stages=[stage]))
    try:
        await asyncio.wait_for(stage.started.wait(), 10)
        now += timedelta(seconds=2)
        await asyncio.wait_for(eraser.forget(Scope("alice")), 30)
        assert not processing.done()
        assert not await store.read(Q.FLUSH_USER_LEASES, {"userId": "alice"})
    finally:
        stage.release.set()
        result = await asyncio.wait_for(processing, 10)
    assert await store.read("MATCH (n {userId: 'alice'}) RETURN count(n) AS n", {}) == [{"n": 0}]
    assert result.stage("distill").windows == 0


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("first", ["owner", "member"])
async def test_erasure_recounts_a_curated_group_even_with_every_switch_off(store, config, batched, first):
    """Members can support a proposal without supporting the published wording."""
    import json

    memory = Memory(store, config=config.with_values({"agents.enabled": True, "curation.direct_writes": True}))
    await memory.setup()
    owner = await memory.long_term.add_fact(Scope(""), "Harbor", "opens", "daily")
    member = await memory.long_term.add_fact(Scope("v", agent_id="b"), "Harbor", "opens", "daily", level="agent")
    for user, agent, fact in (("u", "a", owner), ("v", "b", member)):
        scope = Scope(user, "run-" + user, agent_id=agent)
        m = await memory.short_term.add_message(scope, "user", "Harbor opens daily")
        await store.write_batch([(
            "MATCH (s:Statement {id:$id}), (m:Message {id:$message}) SET s.conversationId=$run "
            "MERGE (s)-[:EXTRACTED_FROM]->(m)", {"id": fact.id, "message": m.id, "run": scope.conversation_id})])
    await store.write_batch([
        (Q.CURATION_MERGE_MEMBERS, {"id": owner.id, "ids": [member.id]}),
        ("MATCH (s:Statement {id:$id}) SET s.promotedFrom='a' "
         "CREATE (p:Proposal {id:'published',status:'promoted',kind:'fact',itemId:$id,"
         "supportIds:$ids,supportRevs:$revs,inputs:$inputs,reviewText:'private text'})-[:PROPOSES]->(s)",
         {"id": owner.id, "ids": [owner.id, member.id], "revs": [owner.rev, member.rev],
          "inputs": json.dumps({"runs": 2, "users": 2})}),
    ])
    eraser = Memory(store, config=config.with_values({"forget.batch_nodes": 2 if batched else None}))
    await eraser.setup()
    await eraser.forget(Scope("u" if first == "owner" else "v"))
    [row] = await store.read("MATCH (p:Proposal) RETURN properties(p) AS data", {})
    if first == "owner":
        assert row["data"]["status"] == "erased"
        assert row["data"]["inputs"] == "{}" and "private text" not in str(await dump(store))
        assert await store.read("MATCH (s:Statement) RETURN s.id AS id, s.mergedInto AS owner", {}) == [
            {"id": member.id, "owner": None}]
    else:
        inputs = json.loads(row["data"]["inputs"])
        assert inputs["runs"] == inputs["users"] == inputs["agents"] == 1
        assert inputs["agent_ids"] == ["a"]
        assert row["data"]["status"] == "promoted"
        assert len(await memory.lookup(Scope(""), owner.identifier)) == 1
    await eraser.forget(Scope("v" if first == "owner" else "u"))
    assert not await store.read("MATCH (s:Statement) RETURN s.id", {})
    [row] = await store.read("MATCH (p:Proposal) RETURN properties(p) AS data", {})
    assert row["data"]["status"] == "erased"
    assert row["data"]["inputs"] == "{}" and not row["data"].get("reviewText")
    erased = await store.read("MATCH (t:Tombstone) WHERE t.rev IS NULL RETURN t.identifier AS id", {})
    assert {r["id"] for r in erased} == {owner.identifier, member.identifier}


@pytest.mark.parametrize("through_session", [False, True], ids=["program", "session"])
async def test_forget_sole_workspace_source(store, config, through_session):
    from neo4j_agent_memory import Principal, SessionContext
    from neo4j_agent_memory.spaces import grants_user_agent

    memory = Memory(store, config=config.with_values({"agents.enabled": True}))
    await memory.setup()
    actor = memory.session(SessionContext("chat", "alice", "support", memory.origin,
                                         Principal("support", "agent"), grants_user_agent("alice", "support")))
    args = ("Alice Example", "person")
    description = "Customer; lives at 12 Elm St"
    if through_session:
        item = await actor.long_term.add_entity(*args, description=description)
    else:
        item = await memory.long_term.add_entity(Scope("alice", agent_id="support"), *args, description=description)
    [row] = await store.read("MATCH (c:EntityContribution) RETURN c.rev AS rev", {})
    await memory.forget(Scope("alice"), reason="legal", by="operator")
    assert not await store.read("MATCH (n) WHERE n:Entity OR n:EntityContribution RETURN labels(n) AS labels", {})
    records = await store.read("MATCH (t:Tombstone {identifier:$id}) RETURN t.rev AS rev, t.reason AS reason, "
                               "t.forgottenBy AS actor, t.space AS space", {"id": item.identifier})
    assert {(t["rev"], t["reason"], t["actor"], t["space"]) for t in records} == {
        (rev, "legal", "operator", "org:") for rev in (row["rev"], None)}
    assert description not in str(await dump(store))
