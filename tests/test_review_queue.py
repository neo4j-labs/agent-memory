"""Workspace and personal review share the resolver's merge path."""

from pathlib import Path

import pytest

from neo4j_agent_memory import (
    ConfigError, Grant, Memory, NotFoundError, Principal, Scope, ScopeError, SessionContext, VisibilityError,
    keys, queries as Q,
)
from neo4j_agent_memory.spaces import grants_agent_wide, grants_workspace
from support.recording import dump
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
    assert rejected.status == "rejected" and rejected.decided_by == "member"
    assert not await review.pending()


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
        "CREATE (a)-[:SAME_AS {status:'pending', createdAt:$now}]->(b), "
        "(b)-[:SAME_AS {status:'pending', createdAt:$now}]->(a)",
        {"source": item.source_id, "other": other.id, "now": memory._now()})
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
