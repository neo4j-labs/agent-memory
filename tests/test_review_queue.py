"""Workspace review uses the same merge and undo path as automated resolution."""

import pytest

from neo4j_agent_memory import (
    Memory, NotFoundError, Principal, Scope, SessionContext, VisibilityError,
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


async def pending(store):
    llm = ScriptedLLM(naming(("Lisbon", "location"), ("Lisboa", "location")))
    memory = await make(store, cfg=ON.with_values({"agents.enabled": True}), llm=llm, embedder=Names(BAND))
    for i, name in enumerate(BAND):
        await say(memory, "u", "c", name, start=i)
        await memory.flush()
    [item] = await memory.review.pending(W, min_similarity=.78)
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
