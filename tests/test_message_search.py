"""The message search constants honour every scope shape, on both backends."""

from __future__ import annotations

import pytest

from conftest import axis
from neo4j_agent_memory import Scope, setup
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.checks import sanitise_fulltext

VARIANTS = dict(
    user=Q.MESSAGE_VECTOR_SEARCH_USER,
    shared=Q.MESSAGE_VECTOR_SEARCH_SHARED,
    user_conversation=Q.MESSAGE_VECTOR_SEARCH_USER_CONVERSATION,
    shared_conversation=Q.MESSAGE_VECTOR_SEARCH_SHARED_CONVERSATION,
)

# S1's raw samples; four of them are rejected by Neo4j before sanitising.
RAW_QUERIES = [
    "what's my budget?", 'budget "6,200"', "C++ (templates)", "user:admin", "+budget -car", "budget AND",
    "foo~", "[bracket]", "budget/plan", "back\\slash", "wild*card", "",
]


@pytest.fixture
async def seeded(store, config):
    await setup(store, config)
    rows = []
    for user, base in (("alice", 0), ("bob", 3), (None, 6)):
        for conversation in ("c1", "c2"):
            for i in range(3):
                rows.append(
                    {
                        "id": f"{user or 'shared'}-{conversation}-{i}",
                        "props": {
                            "userId": user,
                            "conversationId": f"{user or 'shared'}-{conversation}",
                            "role": "user",
                            "content": f"{user or 'shared'} {conversation} budget note {i}",
                            "embedding": axis(base, tilt=0.05 * i),
                        },
                    }
                )
    await store.write("UNWIND $rows AS row MERGE (m:Message {id: row.id}) SET m += row.props", {"rows": rows})
    return store


SCOPES = [
    (Scope("alice"), {"userId": "alice"}),
    (Scope("bob", conversation_id="bob-c2"), {"userId": "bob", "conversationId": "bob-c2"}),
    (Scope(""), {"userId": None}),
    (Scope("", conversation_id="shared-c1"), {"userId": None, "conversationId": "shared-c1"}),
]


@pytest.mark.parametrize("scope, expected", SCOPES, ids=["user", "user+conversation", "shared", "shared+conversation"])
async def test_vector_search_stays_inside_the_scope(seeded, scope, expected):
    query = Q.for_scope(scope, **VARIANTS)
    # The query vector points at alice's messages, so any other scope has to be
    # served from inside the index rather than by filtering a global top-k.
    rows = await seeded.read(query, {**scope.params(), "embedding": axis(0), "k": 3, "fetch": 30})
    assert len(rows) == 3
    for row in rows:
        for key, value in expected.items():
            assert row[key] == value, row


@pytest.mark.parametrize("scope, expected", SCOPES, ids=["user", "user+conversation", "shared", "shared+conversation"])
async def test_fulltext_search_stays_inside_the_scope(seeded, config, scope, expected):
    k = 2
    params = {**scope.params(), "text": sanitise_fulltext("Budget?"), "k": k, "fetch": k * config.search.fulltext_overfetch}
    (page,) = await seeded.read(Q.MESSAGE_FULLTEXT_PAGED, params)
    rows = page["rows"]
    assert len(rows) == k
    for row in rows:
        for key, value in expected.items():
            assert row[key] == value, row


async def test_sanitised_raw_queries_are_accepted_by_the_engine(seeded):
    for raw in RAW_QUERIES:
        text = sanitise_fulltext(raw)
        if not text:
            continue  # the leg is skipped
        await seeded.read(Q.MESSAGE_FULLTEXT_PAGED, {**Scope("alice").params(), "text": text, "k": 3, "fetch": 30})
    (page,) = await seeded.read(
        Q.MESSAGE_FULLTEXT_PAGED, {**Scope("alice").params(), "text": sanitise_fulltext("what's my budget?"), "k": 3, "fetch": 30}
    )
    hits = page["rows"]
    assert hits and all(row["userId"] == "alice" for row in hits)
