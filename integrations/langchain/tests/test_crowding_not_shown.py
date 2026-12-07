"""The `crowded` flag of a search's report is for the application only (ADR 0228): nothing the
adapter gives a model or a chain changes when other users' rows crowd a search, sweeping the `k`
a caller controls. Mallory holds no match for the word, so the hits cannot differ either."""

from __future__ import annotations

from neo4j_agent_memory import Scope
from neo4j_agent_memory_langchain import MemoryRetriever, memory_tools

MALLORY = Scope("mallory", conversation_id="cm")
WORD = "zebrafever"


def outputs(memory) -> list:
    found = []
    for k in range(1, 20):
        docs = MemoryRetriever(memory=memory, scope=MALLORY, mode="search", k=k).invoke(WORD)
        found.append([(d.id, d.page_content, d.metadata) for d in docs])
    docs = MemoryRetriever(memory=memory, scope=MALLORY).invoke(WORD)
    found.append([(d.page_content, d.metadata) for d in docs])
    tools = {t.name: t for t in memory_tools(memory, MALLORY)}
    found += [tools["memory_search"].invoke({"query": WORD, "limit": k}) for k in range(1, 20)]
    found.append(tools["memory_context"].invoke({"question": WORD}))
    return found


def test_the_retriever_and_the_tools_do_not_move_with_other_users_rows(memory):
    memory.remember(MALLORY, [{"role": "user", "content": "Nothing about animals here."}])
    before = outputs(memory)
    for i in range(250):  # past the context's 200 rows as well as every k's 10 * k
        memory.remember(Scope(f"other-{i}", conversation_id=f"c-{i}"), [{"role": "user", "content": f"I have {WORD} again"}])
    assert any(leg.crowded for leg in memory.search(WORD, MALLORY, kinds=["message"], k=3).legs)  # the application sees it
    assert outputs(memory) == before
