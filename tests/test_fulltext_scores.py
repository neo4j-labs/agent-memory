"""`search()` returns a fulltext hit's reciprocal rank in its leg, not the engine's raw score
(ADR 0230; docs/candidates/28-w0-foundations.md, section 4), on both engines.

A BM25 score is computed with term weights and the average document length of the whole index,
every user's text included, so a raw score, or a ratio of two, tells a user how much other users
wrote, and roughly what. A reciprocal rank (1, 1/2, 1/3, ...) tells only what the order tells. The
order of a user's own hits still moves with other users' writes; that is the limit that remains
(the last test pins it), and only separate stores remove it.
"""

from __future__ import annotations

import pytest

from conftest import DIM, axis
from neo4j_agent_memory import EmbeddingConfig, Memory, MemoryConfig, Scope
from neo4j_agent_memory.search import FULLTEXT, VECTOR, query_embedding, run_legs

MALLORY = Scope("mallory", conversation_id="cm")
CONFIG = MemoryConfig(embedding=EmbeddingConfig(model="test-embedder", dimensions=DIM))


class Embedder:
    def embed_query(self, text: str) -> list[float]:
        return axis(len(text) % DIM, tilt=0.1)


async def say(memory: Memory, scope: Scope, texts: list[str], prefix: str) -> None:
    await memory.remember(scope, [{"id": f"{prefix}-{i}", "role": "user", "content": t} for i, t in enumerate(texts)])


def fulltext_values(result) -> list[float]:
    return [hit.scores[FULLTEXT] for hit in result.hits if FULLTEXT in hit.scores]


async def test_fulltext_values_are_ranks_and_do_not_move_with_other_users_writes(store):
    """The review's case: mallory's two hits of different lengths. Their raw scores' ratio moved
    with alice's and bob's writes (0.467, 0.837, 0.735 on Relate); the values returned do not."""
    m = Memory(store, None, CONFIG)
    await m.setup()
    await say(m, MALLORY, ["quokka", "a quokka was seen near the river at dawn by the old bridge"], "own")
    seen = [fulltext_values(await m.search("quokka", MALLORY, kinds=["message"]))]
    raw = [await raw_scores(m)]
    await say(m, Scope("alice", conversation_id="ca"), ["quokka " + "long words " * 30] * 20, "alice")
    seen.append(fulltext_values(await m.search("quokka", MALLORY, kinds=["message"])))
    raw.append(await raw_scores(m))
    await say(m, Scope("bob", conversation_id="cb"), ["wombat"] * 20, "bob")
    seen.append(fulltext_values(await m.search("quokka", MALLORY, kinds=["message"])))
    raw.append(await raw_scores(m))
    assert seen == [[1.0, 0.5]] * 3
    assert len({round(b / a, 6) for a, b in raw}) == 3  # what the ranks hide


async def raw_scores(m: Memory) -> list[float]:
    legs, _ = await run_legs(m.store, m.config, "quokka", MALLORY, "message", 10, None)
    return [row["score"] for row in dict(legs)[FULLTEXT]]


async def test_vector_scores_and_the_order_of_hits_are_what_the_legs_return(store):
    m = Memory(store, Embedder(), CONFIG)
    await m.setup()
    await say(m, MALLORY, ["quokka seen", "quokka quokka", "a quokka and a wombat", "the river"], "own")
    result = await m.search("quokka", MALLORY, kinds=["message"])
    embedding = await query_embedding(m.embedder, m.config, "quokka")
    legs, _ = await run_legs(m.store, m.config, "quokka", MALLORY, "message", 10, embedding)
    legs = dict(legs)
    vector = {row["id"]: row["score"] for row in legs[VECTOR]}
    assert all(hit.scores[VECTOR] == vector[hit.id] for hit in result.hits if VECTOR in hit.scores)
    ranks = {row["id"]: 1 / r for r, row in enumerate(legs[FULLTEXT], start=1)}
    assert all(hit.scores[FULLTEXT] == ranks[hit.id] for hit in result.hits if FULLTEXT in hit.scores)
    # The order is the merge of the two legs, rank by rank, as before.
    merged = list(dict.fromkeys(row["id"] for pair in zip(legs[VECTOR], legs[FULLTEXT]) for row in pair))
    assert [hit.id for hit in result.hits][: len(merged)] == merged


async def test_namespace_searches_and_get_precedents_return_ranks(store):
    m = Memory(store, None, CONFIG)
    await m.setup()
    await say(m, MALLORY, ["quokka", "quokka spotted again near the old bridge"], "own")
    assert fulltext_values(await m.short_term.search_messages(MALLORY, "quokka")) == [1.0, 0.5]
    await m.reasoning.record_decision(MALLORY, chosen="the quokka tour", reason="quokka")
    await m.reasoning.record_decision(MALLORY, chosen="the long quokka tour by the river and the bridge")
    assert fulltext_values(await m.reasoning.get_precedents(MALLORY, "quokka tour")) == [1.0, 0.5]


async def test_the_order_of_hits_still_reflects_other_users_writes(store):
    """The limit that remains: the order of mallory's own hits moves with which query words other
    users use more."""
    m = Memory(store, None, CONFIG)
    await m.setup()
    await say(m, MALLORY, ["quokka seen", "wombat seen"], "own")

    async def order() -> list[str]:
        return [hit.item.content for hit in (await m.search("quokka wombat", MALLORY, kinds=["message"])).hits]

    await say(m, Scope("alice", conversation_id="ca"), ["quokka"] * 10, "alice")
    assert await order() == ["wombat seen", "quokka seen"]
    await say(m, Scope("bob", conversation_id="cb"), ["wombat"] * 30, "bob")
    assert await order() == ["quokka seen", "wombat seen"]
