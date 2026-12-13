"""The LangChain reference adapter. The same code on both backends, through the `memory` fixture;
one test runs it over a stand-in with only the protocol's ten calls."""

from __future__ import annotations

import ast
import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.runnables.history import RunnableWithMessageHistory

from neo4j_agent_memory import EmbeddingConfig, MemoryConfig, Scope
from neo4j_agent_memory.tools import MEMORY_TOOLS
from neo4j_agent_memory_langchain import MemoryChatMessageHistory, MemoryRetriever, memory_tools
from protocol_doubles import SyncStandIn, UnitEmbedder

SOURCE = Path(__file__).parents[1] / "src" / "neo4j_agent_memory_langchain" / "__init__.py"
S = Scope("u1", conversation_id="c1")
BUDGET = "My budget is now $6,200."


def history_round_trip(memory):
    history = MemoryChatMessageHistory(memory, S)
    history.add_messages([HumanMessage(BUDGET), AIMessage("Noted."), SystemMessage("Be brief.")])
    got = history.messages
    assert [(type(m), m.content) for m in got] == [(HumanMessage, BUDGET), (AIMessage, "Noted."), (SystemMessage, "Be brief.")]
    assert all(m.id for m in got)
    assert [m.content for m in MemoryChatMessageHistory(memory, S, window=1).messages] == ["Be brief."]
    history.add_messages([ToolMessage("42", tool_call_id="t1"),
                          AIMessage("", tool_calls=[{"name": "calc", "args": {}, "id": "t1"}])])
    assert len(history.messages) == 3  # neither was stored
    with pytest.raises(ValueError):
        history.add_messages([HumanMessage("ok"), SimpleNamespace(type="function", content="no")])
    assert len(history.messages) == 3
    history.add_messages([AIMessage([{"type": "text", "text": "block one"}, {"type": "image_url"}, "two"])])
    assert history.messages[-1].content == "block one\ntwo"
    history.clear()
    assert history.messages == []


def retriever_modes(memory, budget_id):
    docs = MemoryRetriever(memory=memory, scope=Scope("u1")).invoke("budget")
    assert any("6,200" in d.page_content for d in docs) and any(budget_id in d.metadata["sources"] for d in docs)
    assert MemoryRetriever(memory=memory, scope=Scope("u2")).invoke("budget") == []
    search = MemoryRetriever(memory=memory, scope=Scope("u1"), mode="search", k=1)
    found = search.invoke("budget")
    assert [(d.id, d.metadata["kind"]) for d in found] == [(budget_id, "message")]
    again = asyncio.run(search.ainvoke("budget"))
    assert [(d.id, d.page_content) for d in again] == [(d.id, d.page_content) for d in found]


def tools_work(memory, offered):
    """`offered`: the default list this memory gets, which leaves out memory_recall_traces only
    when the memory says it has no embedder."""
    assert [t.name for t in memory_tools(memory, S)] == offered
    tools = memory_tools(memory, S, include=MEMORY_TOOLS)  # passed, even the constant: taken as written
    assert [t.name for t in tools] == ["memory_remember", "memory_search", "memory_context", "memory_recall_traces"]
    by_name = {t.name: t for t in tools}
    stored = json.loads(by_name["memory_remember"].invoke({"note": "The user's dentist is Dr Ito."}))
    assert stored["stored"] is True
    found = json.loads(by_name["memory_search"].invoke({"query": "dentist"}))
    assert stored["id"] in [r["id"] for r in found["results"]]
    ctx = json.loads(by_name["memory_context"].invoke({"question": "Who is the dentist?"}))
    assert "Ito" in ctx["context"]
    assert "error" in json.loads(by_name["memory_search"].invoke({"query": "x", "extra": 1}))
    # Neither memory here finds past runs (no embedder; the stand-in has no trace search): the tool says so.
    recalled = json.loads(by_name["memory_recall_traces"].invoke({"task": "Book the dentist"}))
    assert recalled["context"] == "" and len(recalled["unavailable"]) == 1
    assert "error" in json.loads(by_name["memory_recall_traces"].invoke({"task": "x", "limit": 11}))


def test_history_round_trip(memory):
    history_round_trip(memory)


def test_in_a_runnable(memory):
    seen = []

    def echo(inputs):
        seen.append([m.content for m in inputs["history"]])
        return AIMessage(f"echo: {inputs['question']}")

    # With history_messages_key the history arrives under its own key; without it,
    # LangChain prepends the history to inputs["question"], which becomes a message list.
    chain = RunnableWithMessageHistory(RunnableLambda(echo), lambda session_id: MemoryChatMessageHistory(memory, Scope("u1", session_id)),
                                       input_messages_key="question", history_messages_key="history")
    for question in ("first", "second"):
        chain.invoke({"question": question}, config={"configurable": {"session_id": "c1"}})
    assert [m.content for m in MemoryChatMessageHistory(memory, S).messages] == ["first", "echo: first", "second", "echo: second"]
    assert seen == [[], ["first", "echo: first"]]  # the second turn read the first back from memory


def test_the_retriever(memory):
    stored = memory.remember(S, [{"role": "user", "content": BUDGET}])
    retriever_modes(memory, stored[0].id)


def test_the_tools(memory):
    assert memory.embedder is None
    tools_work(memory, ["memory_remember", "memory_search", "memory_context"])


def test_the_default_tools_with_an_embedder(tmp_path):
    from neo4j_agent_memory import Memory
    from neo4j_agent_memory.stores import RelateStore
    from neo4j_agent_memory.sync import SyncMemory

    config = MemoryConfig(embedding=EmbeddingConfig(model="test-embedder", dimensions=8))
    with SyncMemory(Memory(RelateStore(str(tmp_path / "e.rl")), UnitEmbedder(), config)) as memory:
        assert [t.name for t in memory_tools(memory, S)] == list(MEMORY_TOOLS)


def test_the_retriever_and_history_need_a_sync_memory(memory):
    with pytest.raises((TypeError, ValueError)):
        MemoryRetriever(memory=memory.memory, scope=Scope("u1"))
    with pytest.raises(TypeError):
        MemoryChatMessageHistory(memory.memory, S)
    with pytest.raises(ValueError):
        MemoryChatMessageHistory(memory, Scope("u1"))


# --- 6. Against the protocol only ---------------------------------------------------------


def test_a_tool_the_memory_cannot_serve_is_refused_when_the_tools_are_built():
    """An implementation of the nine-call protocol cannot say whether it has an embedder, so the
    default list keeps memory_recall_traces: memory_tools() refuses it, through the core's
    default_tools, before any tool exists."""
    class Old(SyncStandIn):
        recall_traces = None

    with pytest.raises(TypeError, match=r"default_tools: the memory has no recall_traces\(\), which memory_recall_traces calls"):
        memory_tools(Old(), S)
    assert [t.name for t in memory_tools(Old(), S, include=["memory_search"])] == ["memory_search"]


def test_include_is_checked_as_the_core_checks_it(memory):
    """The core's default_tools checks include: a tool named twice is refused, as by the core's
    memory_tools() and the Pydantic AI adapter (this adapter used to accept it)."""
    with pytest.raises(ValueError, match="names a tool twice"):
        memory_tools(memory, S, include=["memory_search", "memory_search"])
    for include in ("memory_search", [], ["nope"]):
        with pytest.raises(ValueError):
            memory_tools(memory, S, include=include)


def test_against_the_protocol_only():
    standin = SyncStandIn()
    history_round_trip(standin)
    stored = standin.remember(S, [{"role": "user", "content": BUDGET}])
    retriever_modes(standin, stored[0].id)
    tools_work(standin, list(MEMORY_TOOLS))  # it cannot say whether it has an embedder


# --- 7 and 8: what it imports, and its size -------------------------------------------------


def test_what_it_imports():
    allowed_core = {"neo4j_agent_memory.api", "neo4j_agent_memory.scope", "neo4j_agent_memory.tools"}
    stdlib = set(sys.stdlib_module_names) | {"__future__"}
    for node in ast.walk(ast.parse(SOURCE.read_text())):
        names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) else []
        for name in names:
            top = name.split(".")[0]
            assert top in stdlib or top in ("langchain_core", "pydantic") or name in allowed_core, name


def test_size():
    assert len(SOURCE.read_text().splitlines()) < 150


def test_session_history_retrieval_and_tools(memory):
    from neo4j_agent_memory import Principal, SessionContext
    from neo4j_agent_memory.spaces import grants_user

    ctx = SessionContext("c1", "u1", "", memory.memory.origin, Principal("u1", "human"), grants_user("u1"))
    history = MemoryChatMessageHistory(memory, ctx)
    history.add_messages([HumanMessage(BUDGET)])
    assert [message.content for message in history.messages] == [BUDGET]
    for mode in ("search", "context"):
        [document] = MemoryRetriever(memory=memory, scope=ctx, mode=mode).invoke("budget")
        assert "6,200" in document.page_content
    memory.remember(Scope("u1", "other"), [{"role": "user", "content": "The train is late."}])
    remember, search, _ = memory_tools(memory, ctx)
    assert json.loads(remember.invoke({"note": "Book a room."}))["stored"]
    assert json.loads(search.invoke({"query": "train"}))["results"]
    assert len(history.messages) == 2
    history.clear()
    assert history.messages == []
    assert memory.short_term.get_conversation(Scope("u1", "other")) is not None
    with pytest.raises(TypeError, match="session"):
        MemoryChatMessageHistory(SyncStandIn(), ctx)
    with pytest.raises(TypeError, match="session"):
        memory_tools(SyncStandIn(), ctx)
