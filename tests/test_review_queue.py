"""Workspace and personal review share the resolver's merge path."""

from datetime import timedelta
from pathlib import Path

import pytest

from neo4j_agent_memory import (
    ConfigError, Grant, Memory, NotFoundError, Principal, Scope, ScopeError, SessionContext, StaleError, VisibilityError,
    keys, queries as Q,
)
from neo4j_agent_memory.spaces import grants_agent_wide, grants_workspace
from support.recording import dump
from support.scale_metrics import MeteredStore
from test_write_resolve import BAND, ON, Names, entities, make, naming, say
from write_fakes import ScriptedLLM

W = Scope.workspace()
A = Scope.agent("a")
U = Scope("u", "c", agent_id="a")


def session(memory, grants):
    return memory.session(SessionContext("s", "", "a", memory.origin, Principal("member", "human"), grants))


async def pending(store, *, agents=True, user="u"):
    llm = ScriptedLLM(naming(("Lisbon", "location"), ("Lisboa", "location")))
    memory = await make(store, cfg=ON.with_values({"agents.enabled": agents}), llm=llm, embedder=Names(BAND))
    for i, name in enumerate(BAND):
        await say(memory, user, "c", name, start=i)
        await memory.flush()
    [item] = await memory.review.pending(W if agents else Scope(user), min_similarity=.78)
    assert {item.source_name, item.target_name} == set(BAND)
    assert item.evidence and .78 <= item.similarity < .92
    return memory, item


async def test_confirm_and_unmerge(store):
    memory, item = await pending(store)
    before = await entities(memory)
    review = session(memory, grants_workspace()).review
    decided = await review.decide(item.id, "confirm", reason="same city")
    assert decided.status == "confirmed" and decided.reason == "same city"
    assert (decided.decided_by, decided.decided_by_kind) == ("member", "human")
    assert decided.decided_at and decided.evidence == item.evidence
    assert await review.pending() == []
    assert await review.history() == [decided]
    assert await review.counts() == {"pending": 0, "rejected": 0, "auto_merged": 0, "confirmed": 1}
    merged = await entities(memory)
    source, target = sorted(merged, key=lambda name: "mergedInto" not in merged[name])
    assert merged[source]["mergedInto"] == merged[target]["id"] and source in merged[target]["aliases"]
    assert merged[target]["rev"] != before[target]["rev"]
    assert (merged[target]["stage"], merged[target]["principalId"]) == ("review", "member")
    with pytest.raises(ValueError):
        await review.decide(item.id, "reject")
    await review.unmerge(merged[source]["id"])
    restored = await entities(memory)
    assert restored[target]["rev"] != merged[target]["rev"]
    assert restored[target]["stage"] == "review" and restored[source]["rev"] == before[source]["rev"]
    assert not restored[source].get("mergedInto") and not restored[target].get("aliases")
    await memory.flush()
    [rejected] = await review.history()
    assert rejected.id == decided.id == item.id
    assert rejected.status == "rejected" and rejected.decided_by == "member"
    assert not await review.pending()


async def test_pair_decision_after_a_second_reviewer(store):
    memory, item = await pending(store)
    other = session(memory, grants_workspace()).review
    assert [item] == await other.pending()
    decided = await other.decide(item.id, "reject")
    with pytest.raises(StaleError, match="review item is no longer pending"):
        await memory.review.decide(W, item.id, "confirm")
    assert await memory.review.history(W) == [decided]


async def test_refusals_and_rejection(store):
    memory, item = await pending(store)
    before = await dump(store)
    review = memory.review
    with pytest.raises(ValueError):
        await review.pending(W, kind="promotion")
    with pytest.raises(NotFoundError):
        await review.decide(W, "unknown", "confirm")
    with pytest.raises(ValueError, match="by"):
        await session(memory, grants_workspace()).review.decide(item.id, "reject", by="model")
    with pytest.raises(VisibilityError):
        await session(memory, grants_agent_wide("a")).review.decide(item.id, "confirm")
    for call in (review.pending(A), review.counts(A), review.history(A), review.decide(A, item.id, "reject"),
                 review.decide_many(A, min_similarity=.8, decision="confirm"), review.release(A, []),
                 review.unmerge(A, item.source_id)):
        with pytest.raises(VisibilityError):
            await call
    assert await dump(store) == before
    assert not await review.decide_many(W, min_similarity=.95, decision="reject")
    assert await review.decide_many(W, min_similarity=.8, decision="reject") == 1
    [rejected] = await review.history(W)
    assert rejected.status == "rejected" and rejected.decided_by is None and rejected.decided_by_kind is None


async def test_release_only_bound_statements(store, config):
    memory = Memory(store, config=config.with_values({"agents.enabled": True}))
    await memory.setup()
    fact = await memory.long_term.add_fact(U, "Guide", "knows", "Lisbon", level="agent")
    await store.write("CREATE (:Observation {id:'obs', space:'agent:a'})", {})
    review = session(memory, grants_workspace()).review
    assert not (await memory.search("Lisbon", A, kinds=("fact",))).hits
    released = await review.release(["absent", "obs", fact.id])
    assert released.released == (fact.id,)
    assert released.skipped == (("absent", "not_found"), ("obs", "not_a_statement"))
    assert (await review.release([fact.id])).skipped == ((fact.id, "not_bound"),)
    assert fact.id in {hit.id for hit in (await memory.search("Lisbon", A, kinds=("fact",))).hits}
    [row] = await store.read("MATCH (s:Statement) RETURN properties(s) AS s", {})
    assert row["s"]["releasedAt"] and "boundUserId" not in row["s"]
    assert (row["s"]["releasedBy"], row["s"]["releasedByKind"]) == ("member", "human")


async def test_a_reviewer_cannot_release_an_unreadable_binding(store, config):
    from neo4j_agent_memory import Grant

    memory = Memory(store, config=config.with_values({"agents.enabled": True}))
    await memory.setup()
    fact = await memory.long_term.add_fact(U, "Guide", "knows", "Lisbon", level="agent")
    reviewer = session(memory, (Grant("org:", "share"), Grant("org:", "read")))
    before = await dump(store)
    assert (await reviewer.review.release([fact.id])).skipped == ((fact.id, "not_found"),)
    assert await dump(store) == before


def user_review(memory, *grants):
    return memory.session(SessionContext("other", "u", "", memory.origin, Principal("alice", "human"), grants)).review


@pytest.mark.parametrize("decision", ["confirm", "reject"])
@pytest.mark.parametrize("bound", [False, True])
async def test_personal_pair_decision(store, decision, bound):
    memory, item = await pending(store, agents=False)
    user = Scope("u")
    reader = user_review(memory, Grant("user:u", "read"))
    assert await reader.pending() == [item]
    if bound:
        decided = await user_review(memory, Grant("user:u", "write")).decide(item.id, decision)
        assert (decided.decided_by, decided.decided_by_kind) == ("alice", "human")
    else:
        decided = await memory.review.decide(user, item.id, decision, by="editor")
        assert decided.decided_by == "editor"
    assert decided.status == {"confirm": "confirmed", "reject": "rejected"}[decision]
    assert not await reader.pending()
    assert sum(bool(e.get("mergedInto")) for e in (await entities(memory)).values()) == (decision == "confirm")


async def test_personal_pair_refusals(store):
    memory, item = await pending(store, agents=False)
    user = Scope("u")
    other = await memory.long_term.add_entity(Scope("v"), "Private", "location")
    await store.write(
        "MATCH (a:Entity {id:$source}), (b:Entity {id:$other}) "
        "CREATE (a)-[:SAME_AS {itemId:$outgoing, status:'pending', createdAt:$now}]->(b), "
        "(b)-[:SAME_AS {itemId:$incoming, status:'pending', createdAt:$now}]->(a)",
        {"source": item.source_id, "other": other.id, "now": memory._now(),
         "outgoing": keys.review_item_id(item.source_id, other.id),
         "incoming": keys.review_item_id(other.id, item.source_id)})
    before = await dump(store)
    assert await memory.review.pending(user) == [item]
    assert not await memory.review.pending(Scope("v"))
    writer = user_review(memory, Grant("user:*", "write"))
    assert await writer.pending() == [item]
    for source, target in ((item.source_id, other.id), (other.id, item.source_id)):
        with pytest.raises(NotFoundError):
            await writer.decide(keys.derived_id("same_as", source, target), "confirm")
    for grants in ((), (Grant("user:v", "write"),), (Grant("user:*", "read", "runs"),)):
        with pytest.raises(VisibilityError):
            await user_review(memory, *grants).pending()
    for decision in ("confirm", "reject"):
        with pytest.raises(VisibilityError):
            await user_review(memory, Grant("user:u", "read")).decide(item.id, decision)
    for scope in (W, A, Scope("")):
        with pytest.raises((ConfigError, VisibilityError)):
            await memory.review.pending(scope)
        with pytest.raises((ConfigError, VisibilityError)):
            await memory.review.decide(scope, item.id, "reject")
    with pytest.raises(ConfigError):
        await memory.review.pending(user, kind="promotion")
    for call in (memory.review.history(W), memory.review.counts(W), memory.review.release(W, []),
                 memory.review.unmerge(W, item.source_id), writer.history(), writer.counts(),
                 memory.review.decide_many(W, min_similarity=0, decision="reject")):
        with pytest.raises(ConfigError):
            await call
    assert await dump(store) == before
    await store.write(Q.FORGET_JOB_START, {"jobId": "forget:u"})
    assert not await writer.pending()
    with pytest.raises(ScopeError, match="being forgotten"):
        await writer.decide(item.id, "reject")


async def test_documented_pending_query_and_manual_merge(store):
    memory, item = await pending(store, agents=False, user="alice")
    user = Scope("alice")
    query = (Path(__file__).parents[1] / "docs/modules/ROOT/examples/cypher/pending-entity-pairs.cypher").read_text()
    [row] = await store.read(query, {})
    assert (row["source_id"], row["target_id"]) == (item.source_id, item.target_id)
    # Deferral changes neither entity. A manual merge names the survivor explicitly.
    for entity_id in (item.source_id, item.target_id):
        assert not (await memory.long_term.get_entity(user, entity_id)).merged_into
    assert await memory.review.pending(user) == [item]
    await memory.long_term.merge_duplicate_entities(user, row["source_id"], row["target_id"])
    assert (await memory.long_term.get_entity(user, item.source_id)).merged_into == item.target_id
    assert not await memory.review.pending(user)
    assert not await store.read(query, {})


async def seed_pairs(store, rows):
    """One entity on each end, with independent pair properties and a known directed id."""
    await store.write(
        "UNWIND $rows AS row "
        "CREATE (a:Entity {id:row.a, key:row.a, identifier:row.a, name:row.a, type:'place', space:'org:'}) "
        "CREATE (b:Entity {id:row.b, key:row.b, identifier:row.b, name:row.b, type:'place', space:'org:'}) "
        "CREATE (a)-[r:SAME_AS]->(b) SET r = row.props, a.mergedInto = row.merged",
        {"rows": rows})


def pair_row(i, created, *, merged=None, status="pending", **props):
    a, b = f"from-{i}", f"to-{i}"
    return dict(a=a, b=b, merged=merged, props=dict(itemId=keys.derived_id("same_as", a, b),
                                                   createdAt=created, status=status, **props))


async def test_pair_rows_are_bounded_across_populations(store, config, monkeypatch):
    meter = MeteredStore(store)
    memory = Memory(meter, config=config.with_values({"agents.enabled": True, "search.fulltext": False}))
    await memory.setup()
    reader = session(memory, grants_workspace()).review
    now = memory._now()
    rows = [pair_row(i, now if i < 12 else now - timedelta(days=1), confidence=.9) for i in range(2000)]
    expected = sorted(row["props"]["itemId"] for row in rows[:12])[:10]
    before = 0
    for size in (250, 2000):
        await seed_pairs(store, rows[before:size])
        before = size
        for review, args in ((memory.review, (W,)), (reader, ())):
            # Bound calls first check agent retirement, returning no rows here.
            statements = 1 if args else 2
            meter.reset()
            page = await review.pending(*args, limit=10)
            assert [p.id for p in page] == expected
            assert (meter.rows, meter.statements) == (10, statements)
            meter.reset()
            assert await review.counts(*args) == dict(pending=size, confirmed=0, rejected=0, auto_merged=0)
            assert (meter.rows, meter.statements) == (1, statements)

        lookups = []
        read = store.read

        async def observe(query, params):
            found = await read(query, params)
            if "SAME_AS" in query:
                lookups.append([(r["pair"]["itemId"], r["pair"]["status"]) for r in found])
            return found

        selected = rows[size - 1]["props"]["itemId"]
        with monkeypatch.context() as patch:
            patch.setattr(store, "read", observe)
            rejected = await reader.decide(selected, "reject")
        assert rejected.id == selected and rejected.status == "rejected"
        assert lookups == [[(selected, "pending")], [(selected, "rejected")]]
        assert await memory.review.counts(W) == dict(pending=size - 1, rejected=1, confirmed=0, auto_merged=0)
        if size == 250:
            # Restore the pending population for the larger trial.
            await store.write("MATCH (:Entity {id:$id})-[r:SAME_AS]->() SET r.status='pending' "
                              "REMOVE r.reviewedAt, r.reviewedBy, r.reviewedByKind", {"id": rows[size - 1]["a"]})


async def test_status_similarity_history_and_permissions(store, config):
    meter = MeteredStore(store)
    memory = Memory(meter, config=config.with_values({"agents.enabled": True}))
    await memory.setup()
    assert await memory.review.counts(W) == dict(pending=0, confirmed=0, rejected=0, auto_merged=0)
    now = memory._now()
    old = now - timedelta(hours=1)
    pairs = [
        pair_row(0, now, confidence=.8), pair_row(1, now, confidence=.7), pair_row(2, now),
        pair_row(3, now, merged="to-3", confidence=1.0),
        pair_row(4, now, status="confirmed", reviewedBy="judge", merged="to-4"),
        pair_row(5, old, status="confirmed", reviewedBy="resolver", reviewedAt=now),
        pair_row(6, now, status="rejected", reviewedBy="judge"),
        pair_row(7, old, status="confirmed", reviewedBy="judge", reviewedByKind="human"),
        pair_row(8, old, status="rejected", reviewedBy="resolver", reviewedByKind="agent"),
        pair_row(9, now, status="rejected", reviewedAt=old),
    ]
    await seed_pairs(store, pairs)
    ids = [p["props"]["itemId"] for p in pairs]
    review = session(memory, grants_workspace()).review
    assert await review.counts() == dict(pending=3, confirmed=1, rejected=2, auto_merged=2)
    assert [p.id for p in await review.pending()] == sorted(ids[:3])
    meter.reset()
    assert [p.id for p in await review.pending(min_similarity=.8)] == ids[:1]
    assert meter.rows == 1
    meter.reset()
    assert [p.id for p in await memory.review.history(W, limit=3)] == sorted(ids[4:7])
    assert meter.rows == 3
    assert [p.id for p in await review.history()] == sorted(ids[4:7]) + sorted(ids[7:])
    for absent in (ids[3], ids[0].upper(), 'a" OR *', keys.derived_id("missing")):
        with pytest.raises(NotFoundError, match="unknown review item"):
            await review.decide(absent, "reject")
    for grant in (Grant("org:", "read"), Grant("org:", "share")):
        denied = session(memory, (grant,)).review
        for call in (denied.pending(limit=0), denied.history(limit=0), denied.counts(), denied.decide(ids[0], "reject"),
                     denied.decide_many(min_similarity=.8, decision="reject")):
            with pytest.raises(VisibilityError):
                await call
    meter.reset()
    assert not await review.pending(limit=0) and not await review.history(limit=0)
    assert meter.rows == 0
    assert await review.decide_many(min_similarity=.8, decision="reject") == 1
    assert meter.rows == 1
    assert [p.id for p in await review.pending()] == sorted(ids[1:3])


async def test_promotion_pages_skip_stale_support_and_stop_when_full(store, config, monkeypatch):
    memory = Memory(store, config=config.with_values({"agents.enabled": True, "curation.enabled": True}))
    await memory.setup()
    await store.write(
        "UNWIND $rows AS row CREATE (s:Statement:Fact {id:row.id, agentId:'a', space:'agent:a', rev:'live', text:'fact'}) "
        "CREATE (p:Proposal {id:row.id, agentId:'a', kind:'fact', itemId:row.id, supportIds:[row.id], "
        "supportRevs:[row.rev], status:'proposed', inputs:'{}', createdAt:$now, stage:'curation', "
        "targetSpace:'org:', score:0.5})-[:PROPOSES]->(s)",
        {"rows": [dict(id=str(i), rev="old" if i in (0, 1, 3) else "live") for i in reversed(range(7))],
         "now": memory._now()})
    read = store.read
    pages = []

    async def observe(query, params):
        rows = await read(query, params)
        if query == Q.REVIEW_PROMOTIONS:
            pages.append([r["proposal"]["id"] for r in rows])
        return rows

    monkeypatch.setattr(store, "read", observe)
    review = session(memory, grants_workspace()).review
    assert await review.pending(kind="promotion", limit=0) == [] and pages == []
    with pytest.raises(ValueError, match="min_similarity"):
        await review.pending(kind="promotion", limit=0, min_similarity=.5)
    with pytest.raises(VisibilityError):
        await session(memory, (Grant("org:", "read"),)).review.pending(kind="promotion", limit=0)
    first = await review.pending(kind="promotion", limit=3)
    assert [(p.id, p.text) for p in first] == [("2", "fact"), ("4", "fact"), ("5", "fact")]
    assert pages == [["0", "1", "2"], ["3", "4"], ["5"]]
    pages.clear()
    assert [p.id for p in await memory.review.pending(W, kind="promotion", limit=5)] == ["2", "4", "5", "6"]
    assert pages == [["0", "1", "2", "3", "4"], ["5", "6"]]
