"""Bounded decisions on the directed workspace review queue."""

import asyncio

import pytest

from neo4j_agent_memory import Grant, Memory, Scope, StaleError, VisibilityError, _batching, keys, queries as Q
from neo4j_agent_memory.spaces import grants_workspace
from support.entity_merges import pair_row, seed_pairs, session
from support.recording import RecordingStore
from support.scale_metrics import MeteredStore

W = Scope.workspace()


async def queue(store, config, size):
    memory = Memory(store, config=config.with_values({"agents.enabled": True}))
    await memory.setup()
    now = memory._now()
    pairs = [pair_row(i, now, confidence=.95 if i == 0 else .8, method="semantic", evidence="match")
             for i in range(size)]
    await seed_pairs(store, pairs)
    ids = [p["props"]["itemId"] for p in pairs]
    return memory, [ids[0], *sorted(ids[1:])]


async def test_many_rejections(store, config, monkeypatch):
    meter = MeteredStore(store)
    size = 2 * _batching.BATCH_SIZE + 3
    memory, ids = await queue(meter, config, size)
    pages = []
    read = store.read

    async def observe(query, params):
        rows = await read(query, params)
        if query == Q.REVIEW_BULK:
            assert len(rows) <= _batching.BATCH_SIZE
            pages.append([row["itemId"] for row in rows])
        return rows

    monkeypatch.setattr(store, "read", observe)
    meter.reset()
    assert await memory.review.decide_many(W, min_similarity=.8, decision="reject", by="editor") == size
    assert pages == list(_batching.batches(ids))
    assert meter.statements == 9  # A page read, a guard and one update per transaction.
    assert meter.list_lengths["reviewPairs"] == [1000, 1000, 1000, 1000, 3, 3]
    assert meter.rows == size
    assert await memory.review.counts(W) == dict(pending=0, rejected=size, confirmed=0, auto_merged=0)
    history = await memory.review.history(W, limit=size)
    assert {item.id for item in history} == set(ids)
    for item in history:
        assert item.id == keys.review_item_id(item.source_id, item.target_id)
        assert (item.method, item.evidence, item.reason) == ("semantic", "match", None)
        assert item.decided_at and (item.decided_by, item.decided_by_kind) == ("editor", None)


@pytest.mark.parametrize("cancel", [False, True])
async def test_partial_rejection_and_retry(store, config, monkeypatch, cancel):
    monkeypatch.setattr(_batching, "BATCH_SIZE", 2)
    memory, ids = await queue(store, config, 5)
    review = session(memory, grants_workspace()).review
    commit = store.write_guarded
    attempts = []

    async def interrupt(guards, ops):
        attempts.append([row["itemId"] for row in guards[0][1]["reviewPairs"]])
        if len(attempts) == 2:
            if cancel:
                raise asyncio.CancelledError
            # A uniqueness violation *after* the second page's update must roll it back.
            ops = [*ops, ("CREATE (:PipelineMeta {id:'store', workspaceId:''})", {})]
        await commit(guards, ops)

    with monkeypatch.context() as patch:
        patch.setattr(store, "write_guarded", interrupt)
        error = (pytest.raises(asyncio.CancelledError) if cancel else
                 pytest.raises(Exception, match=r"(?i)pipeline_meta_key|uniqueness|already exists"))
        with error:
            await review.decide_many(min_similarity=.8, decision="reject")
    assert attempts == [ids[:2], ids[2:4]]
    assert {item.id for item in await review.history()} == set(ids[:2])
    assert {item.id for item in await review.pending()} == set(ids[2:])
    assert await review.decide_many(min_similarity=.8, decision="reject") == 3
    assert await review.decide_many(min_similarity=.8, decision="reject") == 0
    assert await review.counts() == dict(pending=0, rejected=5, confirmed=0, auto_merged=0)
    assert {(p.decided_by, p.decided_by_kind) for p in await review.history()} == {("member", "human")}


@pytest.mark.parametrize("decision", ["confirm", "reject"])
async def test_changed_before_commit(store, config, monkeypatch, decision):
    monkeypatch.setattr(_batching, "BATCH_SIZE", 2)
    # The four-method fallback must preserve the same guarded write semantics.
    wrapper = RecordingStore(store)
    memory, ids = await queue(wrapper, config, 4)
    commit = wrapper.write_batch
    raced = False

    async def compete(ops):
        nonlocal raced
        if not raced and any(q == Q.REVIEW_DECISION for q, _ in ops):
            raced = True
            await store.write(
                "MATCH ()-[r:SAME_AS]->() WHERE r.itemId=$id "
                "SET r.status='rejected', r.reviewedBy='peer', r.reviewReason='different', r.reviewedAt=$now",
                {"id": ids[0], "now": memory._now()})
            await store.write("MATCH ()-[r:SAME_AS]->() WHERE r.itemId=$id SET r.confidence=.5", {"id": ids[1]})
        await commit(ops)

    monkeypatch.setattr(wrapper, "write_batch", compete)
    assert await memory.review.decide_many(W, min_similarity=.8, decision=decision, by="editor") == 2
    history = {p.id: p for p in await memory.review.history(W)}
    assert history[ids[0]].reason == "different" and history[ids[0]].decided_by == "peer"
    assert {key for key, item in history.items() if item.decided_by == "editor"} == set(ids[2:])
    assert [p.id for p in await memory.review.pending(W)] == ids[1:2]
    assert not await store.read("MATCH (e:Entity {id:'to-0'}) WHERE e.mergedInto IS NOT NULL RETURN e.id", {})


@pytest.mark.parametrize("decision", ["confirm", "reject"])
async def test_single_decision_loses_to_peer_at_commit(store, config, monkeypatch, decision):
    memory, [item_id] = await queue(store, config, 1)
    review = session(memory, grants_workspace()).review
    peer = Memory(RecordingStore(store), config=memory.config)
    commit = store.write_guarded

    async def compete(guards, ops):
        await peer.review.decide(W, item_id, "reject", by="peer")
        await commit(guards, ops)

    monkeypatch.setattr(store, "write_guarded", compete)
    with pytest.raises(StaleError, match="no longer pending"):
        await review.decide(item_id, decision)
    [item] = await review.history()
    assert (item.id, item.status, item.decided_by) == (item_id, "rejected", "peer")
    assert not await store.read("MATCH (e:Entity) WHERE e.mergedInto IS NOT NULL RETURN e.id", {})


@pytest.mark.parametrize("bound", [False, True])
async def test_ordered_overlapping_confirmations(store, config, monkeypatch, bound):
    monkeypatch.setattr(_batching, "BATCH_SIZE", 2)
    meter = MeteredStore(store)
    memory, ids = await queue(meter, config, 4)
    # The best pair merges to-0 into from-0. This invalidates the second
    # pair in the same page. All three remaining independent pairs still apply.
    await store.write(
        "MATCH (b:Entity {id:'to-0'}), (c:Entity {id:'from-1'}) "
        "CREATE (b)-[:SAME_AS {itemId:$id, confidence:0.9, status:'pending', createdAt:$now}]->(c)",
        {"id": keys.review_item_id("to-0", "from-1"), "now": memory._now()})
    for decision in ("confirm", "reject"):
        with pytest.raises(VisibilityError):
            await memory.review.decide_many(Scope("u"), min_similarity=.8, decision=decision)
        for permission in ("read", "share"):
            with pytest.raises(VisibilityError):
                await session(memory, (Grant("org:", permission),)).review.decide_many(
                    min_similarity=.8, decision=decision)
    assert (await memory.review.counts(W))["pending"] == 5
    meter.reset()
    if bound:
        review = session(memory, grants_workspace()).review
        assert await review.decide_many(min_similarity=.8, decision="confirm") == 4
    else:
        assert await memory.review.decide_many(W, min_similarity=.8, decision="confirm", by="editor") == 4
    # Three pages, four merges, one stale pair read and a grant lookup for the session.
    assert meter.statements == 3 + 4 * 11 + 1 + int(bound)
    assert meter.list_lengths["reviewPairs"] == [1, 1] * 4  # Each guard and decision covers one pair.
    assert await memory.review.counts(W) == dict(pending=0, confirmed=4, rejected=0, auto_merged=0)
    history = await memory.review.history(W)
    assert {item.id for item in history} == set(ids)
    assert {(p.decided_by, p.decided_by_kind) for p in history} == {("member", "human") if bound else ("editor", None)}
    assert all(p.status == "confirmed" and p.evidence == "match" and p.decided_at for p in history)
    assert await store.read("MATCH (e:Entity {id:'to-0'}) RETURN e.mergedInto AS target", {}) == [{"target": "from-0"}]


async def test_reject_only_the_directed_workspace_pair(store, config):
    memory, ids = await queue(store, config, 2)
    reverse = keys.review_item_id("to-0", "from-0")
    await store.write(
        "MATCH (a:Entity {id:'from-0'}), (b:Entity {id:'to-0'}), (c:Entity {id:'to-1'}) "
        "SET c.space='agent:a' "
        "CREATE (b)-[:SAME_AS {itemId:$id, status:'pending', createdAt:$now, confidence:0.7}]->(a)",
        {"id": reverse, "now": memory._now()})
    assert await memory.review.decide_many(W, min_similarity=.8, decision="reject") == 1
    assert [p.id for p in await memory.review.history(W)] == ids[:1]
    assert [p.id for p in await memory.review.pending(W)] == [reverse]
    [other] = await store.read(
        "MATCH ()-[r:SAME_AS]->() WHERE r.itemId=$id RETURN r.status AS status, r.reviewedAt AS time",
        {"id": ids[1]})
    assert other == {"status": "pending", "time": None}
