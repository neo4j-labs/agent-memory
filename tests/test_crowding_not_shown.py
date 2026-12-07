"""The `crowded` flag is for the application only (ADR 0228, as the owner narrowed it on
2026-12-05), on both engines.

A caller who chooses the query and `k` can read the flag as a count: with 137 other users each
storing a message with a word, a search for it is crowded until `k * search.fulltext_overfetch`
passes 137, so sweeping `k` tells how many rows of other users hold the word, to within the
overfetch. The flag and its reason note therefore stay in `search()`'s report and `Context.legs`,
for the application, and never reach what a model or an end user sees: the memory tools'
results and the neo4j-graphrag retrievers' items and metadata (the adapters build on those
and on `context()` text, and are tested in their own suites).

Each test below records what such an output holds, sweeping what the caller controls, before
and after 137 (or 250) other users store the word, and requires it to be the same. The user
herself holds no match, so the hits cannot differ either.

The `cut` flag (ADR 0259) is kept out of the same outputs by the same rule (`search.shown_reason`):
the tests at the end compare each output for a query cut at its index's limit with the same query
uncut.
"""

from __future__ import annotations

import pytest

from neo4j_agent_memory import EmbeddingConfig, Memory, MemoryConfig, Scope
from neo4j_agent_memory.search import FULLTEXT
from neo4j_agent_memory.tools import call_tool
from phase4_support import BACKENDS, sync_memory
from support.fulltext import crowd_messages

MALLORY = Scope("mallory", conversation_id="cm")
WORD = "zebrafever"
CONFIG = MemoryConfig(embedding=EmbeddingConfig(model="test-embedder", dimensions=8))


async def others_store(store, n: int) -> None:
    await crowd_messages(store, n, text=f"I have {WORD} again")


async def unchanged_by_other_rows(memory, sweep) -> None:
    """What `sweep()` returns is the same before and after 137 other users store the word."""
    before = await sweep()
    await others_store(memory.store, 137)
    assert await sweep() == before


@pytest.fixture
async def memory(store):
    m = Memory(store, None, CONFIG)
    await m.setup()
    await m.remember(MALLORY, [{"id": "own", "role": "user", "content": "Nothing about animals here."}])
    return m


async def test_the_application_can_read_the_flag_as_a_count(memory):
    """Why the flag is kept from models and end users: the sweep the reviewer ran."""
    await others_store(memory.store, 137)
    flags = [any(leg.crowded for leg in (await memory.search(WORD, MALLORY, kinds=["message"], k=k)).legs)
             for k in range(1, 20)]
    assert flags == [True] * 13 + [False] * 6  # 137 rows: crowded while 10 * k <= 137


async def test_the_memory_search_tool_result_does_not_move_with_other_users_rows(memory):
    async def sweep() -> list:
        return [await call_tool(memory, MALLORY, "memory_search", {"query": WORD, "limit": k}) for k in range(1, 20)]

    await unchanged_by_other_rows(memory, sweep)


async def test_the_memory_context_tool_and_context_text_do_not_move_with_other_users_rows(memory):
    async def sweep() -> list:
        out = []
        for depth in (1, 2, 5, 10, 13, 14, 20):
            m = Memory(memory.store, None, CONFIG.with_values({"context.leg_depth": depth}))
            ctx = await m.context(WORD, MALLORY)
            out.append((await call_tool(m, MALLORY, "memory_context", {"question": WORD}), ctx.text,
                        [(s.name, s.text, s.sources) for s in ctx.sections]))
        return out

    await unchanged_by_other_rows(memory, sweep)


async def test_the_query_cut_note_depends_only_on_the_query(memory):
    query = " ".join(f"w{i}" for i in range(1100)) + f" {WORD}"

    async def notes() -> list:
        return [leg.reason for k in (1, 5, 13, 14) for leg in
                (await memory.search(query, MALLORY, kinds=["message"], k=k)).legs if leg.leg == FULLTEXT]

    before = await notes()
    await others_store(memory.store, 137)
    after = await notes()
    assert before == ["query cut to 1024 of 1101 terms"] * 4
    # With other rows the leg may also say it is crowded; the cut note itself is unchanged.
    assert [reason.split("; ")[0] for reason in after] == before


async def test_the_cut_and_crowded_flags_are_separate(memory):
    """`cut` says the query was cut (ADR 0259), `crowded` that other rows may have filled the page
    (ADR 0228): each is set on its own, and `reason` joins their notes as readable text."""
    long = " ".join([WORD, *(f"w{i}" for i in range(1100))])

    async def flags(query: str) -> list:
        return [(leg.cut, leg.crowded, leg.reason) for leg in (await memory.search(query, MALLORY, kinds=["message"], k=5)).legs
                if leg.leg == FULLTEXT]

    assert await flags(WORD) == [(False, False, None)]
    assert await flags(long) == [(True, False, "query cut to 1024 of 1101 terms")]
    await others_store(memory.store, 137)
    assert await flags(WORD) == [(False, True, "possibly crowded: 0 of the index's first 50 rows are in scope")]
    assert await flags(long) == [(True, True, "query cut to 1024 of 1101 terms; "
                                              "possibly crowded: 0 of the index's first 50 rows are in scope")]


# --- The cut flag is for the application only too (ADR 0259, as ADR 0228's flag is) -------------
#
# A query cut at its index's limit and the same query uncut find the same rows here (the word comes
# first, and only it matches), so every output a model or an end user sees must be the same for the
# two; the application still reads `cut` on the report.

LONG = " ".join([WORD, *(f"w{i}" for i in range(1100))])  # cut on every index, the word kept


@pytest.fixture
async def own_match(store):
    m = Memory(store, None, CONFIG)
    await m.setup()
    await m.remember(MALLORY, [{"id": "own", "role": "user", "content": f"I saw a {WORD} once."}])
    return m


async def test_the_tools_and_context_text_do_not_carry_the_cut(own_match):
    async def outputs(query: str) -> tuple:
        ctx = await own_match.context(query, MALLORY)
        return (await call_tool(own_match, MALLORY, "memory_search", {"query": query}),
                await call_tool(own_match, MALLORY, "memory_context", {"question": query}),
                ctx.text, [(s.name, s.text, s.sources) for s in ctx.sections])

    assert any(leg.cut for leg in (await own_match.context(LONG, MALLORY)).legs)  # the application sees it
    assert await outputs(LONG) == await outputs(WORD)


def test_a_cut_legs_reason_is_not_shown():
    from neo4j_agent_memory.models import LegReport
    from neo4j_agent_memory.search import VECTOR, shown_reason

    assert shown_reason(LegReport("message", FULLTEXT, "ran", 1, reason="query cut to 3 of 7 terms", cut=True)) is None
    assert shown_reason(LegReport("message", FULLTEXT, "ran", 0, reason="possibly crowded", crowded=True)) is None
    assert shown_reason(LegReport("message", VECTOR, "skipped", reason="no embedder is configured")) == (
        "no embedder is configured")


@pytest.mark.parametrize("kind", BACKENDS)
def test_the_graphrag_retrievers_do_not_carry_the_flag(kind, tmp_path):
    from neo4j_agent_memory.graphrag import MemoryContextRetriever, MemorySearchRetriever

    sync = sync_memory(kind, tmp_path, name="retrievers")
    try:
        sync.remember(MALLORY, [{"role": "user", "content": "Nothing about animals here."}])

        def outputs_for(query: str) -> list:
            found = []
            for k in range(1, 20):
                result = MemorySearchRetriever(sync, MALLORY, kinds=["message"], top_k=k).get_search_results(query)
                found.append(([dict(r) for r in result.records], result.metadata))
            ctx = MemoryContextRetriever(sync, MALLORY).get_search_results(query)  # leg depth 20: fetch 200
            found.append(([dict(r) for r in ctx.records], ctx.metadata))
            return found

        before = outputs_for(WORD)
        assert any(leg.cut for leg in sync.context(LONG, MALLORY).legs)
        assert outputs_for(LONG) == outputs_for(WORD)  # nor the cut (ADR 0259)
        for i in range(250):  # past the context's 200 rows, so its message leg is crowded too
            sync.remember(Scope(f"other-{i}", conversation_id=f"c-{i}"), [{"role": "user", "content": f"I have {WORD} again"}])
        assert any(leg.crowded for leg in sync.context(WORD, MALLORY).legs)  # the application still sees it
        assert outputs_for(WORD) == before
    finally:
        sync.close()
