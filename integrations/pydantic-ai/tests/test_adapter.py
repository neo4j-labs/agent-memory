"""The Pydantic AI reference adapter. The same code on both backends through the `memory` fixture,
with the framework's own test models; one test runs it over a stand-in with only the protocol's
calls."""

from __future__ import annotations

import ast
import logging
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import BaseModel
from pydantic_ai import Agent, ModelRetry
from pydantic_ai.messages import (ModelRequest, ModelResponse, SystemPromptPart, TextPart, ToolCallPart,
                                  ToolReturnPart, UserPromptPart)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.tools import MEMORY_TOOLS, TOOL_SPECS
from neo4j_agent_memory_pydantic_ai import MemoryCapability, load_history, memory_toolset, save_messages
from protocol_doubles import AsyncStandIn, UnitEmbedder

pytestmark = pytest.mark.anyio
SOURCE = Path(__file__).parents[1] / "src" / "neo4j_agent_memory_pydantic_ai" / "__init__.py"
S = Scope("u1", conversation_id="c1")
BUDGET = "My budget is now $6,200."


def calls(model_turns):
    """A FunctionModel that answers with the given responses in turn, recording what it was sent:
    the messages, the instructions and the names of the function tools offered."""
    sent = []

    def respond(messages, info: AgentInfo):
        sent.append((list(messages), info.instructions, [tool.name for tool in info.function_tools]))
        return model_turns[min(len(sent), len(model_turns)) - 1]
    return FunctionModel(respond), sent


def weather_agent(capability, turns):
    model, sent = calls(turns)
    agent = Agent(model, capabilities=[capability], system_prompt="Be brief.")

    @agent.tool_plain
    def weather(city: str) -> str:
        return f"sunny in {city}"

    @agent.tool_plain
    def flaky(n: int) -> str:
        raise ModelRetry("try a smaller n")
    return agent, sent


TOOL_TURNS = [
    ModelResponse([TextPart("Checking."), ToolCallPart("weather", {"city": "Lisbon"}, tool_call_id="w1"),
                   ToolCallPart("flaky", {"n": 9}, tool_call_id="f1")]),
    ModelResponse([TextPart("It is sunny in Lisbon.")]),
]


def received(messages):
    """What a model was sent in the request parts, as (part kind, text) pairs; a part whose
    content is a list of items gives the text of its text items joined."""
    def text(content):
        if isinstance(content, str):
            return content
        items = content if isinstance(content, (list, tuple)) else ()
        return "".join(c if isinstance(c, str) else getattr(c, "content", "") for c in items
                       if isinstance(c, str) or isinstance(getattr(c, "content", None), str))
    return [(p.part_kind, text(getattr(p, "content", ""))) for m in messages if isinstance(m, ModelRequest) for p in m.parts]


async def count(memory):
    conversation = await memory.short_term.get_conversation(S)
    return 0 if conversation is None else len(conversation.messages)


# --- 1 and 2. History stored, loaded back, never twice -------------------------------------


async def test_a_run_is_stored_and_loaded_back(memory):
    agent, _ = weather_agent(MemoryCapability(memory, S, tools=(), context=False, trace=False), TOOL_TURNS)
    result = await agent.run("What is the weather?")
    stored = (await memory.short_term.get_conversation(S)).messages
    assert [(m.role, m.content) for m in stored] == [
        ("system", "Be brief."), ("user", "What is the weather?"), ("assistant", "Checking."),
        ("tool", "sunny in Lisbon"), ("tool", "try a smaller n"), ("assistant", "It is sunny in Lisbon.")]
    assert stored[2].metadata["tool_calls"] == [{"tool_name": "weather", "args": {"city": "Lisbon"}, "tool_call_id": "w1"},
                                                {"tool_name": "flaky", "args": {"n": 9}, "tool_call_id": "f1"}]
    assert [m.metadata["outcome"] for m in stored[3:5]] == ["success", "retried"]

    history = await load_history(memory, S)
    assert [type(m) for m in history] == [ModelRequest, ModelResponse, ModelRequest, ModelResponse]
    assert [type(p) for p in history[0].parts] == [SystemPromptPart, UserPromptPart]
    assert [(type(p), getattr(p, "tool_call_id", None)) for p in history[1].parts] == [
        (TextPart, None), (ToolCallPart, "w1"), (ToolCallPart, "f1")]
    assert history[1].parts[1].args == {"city": "Lisbon"}
    returns = history[2].parts
    assert [(p.tool_name, p.tool_call_id, p.content, p.outcome) for p in returns] == [
        ("weather", "w1", "sunny in Lisbon", "success"), ("flaky", "f1", "try a smaller n", "retried")]
    assert all(isinstance(p, ToolReturnPart) for p in returns)
    assert [p.content for p in result.new_messages()[-1].parts] == [history[-1].parts[0].content]

    # A second run given the history sees it, and stores only its own messages.
    agent2, sent = weather_agent(MemoryCapability(memory, S, tools=(), context=False, trace=False),
                                 [ModelResponse([TextPart("Still sunny.")])])
    await agent2.run("And now?", message_history=history)
    first_request = sent[0][0]
    assert any(isinstance(p, ToolCallPart) and p.tool_call_id == "w1" for m in first_request for p in m.parts)
    assert await count(memory) == 8
    assert (await load_history(memory, S, limit=2))[-1].parts[0].content == "Still sunny."


async def test_nothing_is_stored_twice(memory):
    agent, _ = weather_agent(MemoryCapability(memory, S, tools=(), context=False, trace=False, store=False), TOOL_TURNS)
    result = await agent.run("What is the weather?")
    assert await save_messages(memory, S, result.new_messages()) == 6
    await save_messages(memory, S, result.new_messages())
    await save_messages(memory, S, result.all_messages())
    assert await count(memory) == 6
    history = await load_history(memory, S)
    assert await save_messages(memory, S, history) == 0  # loaded messages are marked as stored
    assert await count(memory) == 6


async def test_notes_and_unknown_tool_messages_are_not_turns(memory):
    await memory.remember(S, [{"role": "user", "content": "hi"},
                              {"role": "assistant", "content": "a note", "metadata": {"source": "memory_remember"}},
                              {"role": "tool", "content": "no call id"}, {"role": "assistant", "content": "hello"}])
    history = await load_history(memory, S)
    assert [[getattr(p, "content", None) for p in m.parts] for m in history] == [["hi"], ["hello"]]
    assert await load_history(memory, Scope("u1", conversation_id="none")) == []


# --- 3. The memory context: as data at user authority by default, or as instructions ------


async def test_the_context_is_given_at_user_authority_by_default(memory):
    """The owner's decision E6 of 2026-11-28: remembered text reaches the model in the user's
    turn, framed by the framework as attached on the user's behalf, never as instructions."""
    await memory.remember(Scope("u1", conversation_id="c0"), [{"role": "user", "content": BUDGET}])
    expected = (await memory.context("What is my budget?", Scope("u1"))).text  # before the run stores anything
    assert "6,200" in expected
    agent, sent = weather_agent(MemoryCapability(memory, S, tools=()), TOOL_TURNS)
    result = await agent.run("What is my budget?")
    assert len(sent) == 2
    for messages, instructions, _ in sent:  # each request of the run
        assert instructions is None
        carrying = [kind for kind, text in received(messages) if expected in text]
        assert carrying == ["user-prompt"]  # once, in the user's turn
        assert not any("6,200" in text for kind, text in received(messages) if kind != "user-prompt")
    stored = (await memory.short_term.get_conversation(S)).messages
    assert not any("6,200" in m.content for m in stored)  # the memory text is never stored
    assert any(p.part_kind == "instruction-delta" for m in result.new_messages() for p in m.parts)  # the framework's record of it
    agent2, sent2 = weather_agent(MemoryCapability(memory, Scope("u2", conversation_id="c1"), tools=()), TOOL_TURNS)
    await agent2.run("What is my budget?")
    assert not any("6,200" in text for kind, text in received(sent2[0][0]))
    with pytest.raises(ValueError):
        MemoryCapability(memory, S, authority="admin")


async def test_the_context_as_instructions_at_operator_authority(memory):
    await memory.remember(Scope("u1", conversation_id="c0"), [{"role": "user", "content": BUDGET}])
    expected = (await memory.context("What is my budget?", Scope("u1"))).text
    agent, sent = weather_agent(MemoryCapability(memory, S, tools=(), authority="operator"), TOOL_TURNS)
    await agent.run("What is my budget?")
    assert [instructions for _, instructions, _ in sent] == [expected, expected]
    assert not any("6,200" in text for messages, _, _ in sent for _, text in received(messages))  # not in the user's turn
    stored = (await memory.short_term.get_conversation(S)).messages
    assert not any("6,200" in m.content for m in stored)  # the instructions are never stored


# --- 4. Tools --------------------------------------------------------------------------


async def test_the_memory_tools(memory):
    # This memory has no embedder, so the default list leaves memory_recall_traces out.
    assert memory.embedder is None and list(memory_toolset(memory, S).tools) == ["memory_remember", "memory_search", "memory_context"]
    toolset = memory_toolset(memory, S, include=MEMORY_TOOLS)  # passed, even the constant: taken as written
    assert list(toolset.tools) == ["memory_remember", "memory_search", "memory_context", "memory_recall_traces"]
    for name, tool in toolset.tools.items():
        schema = tool.function_schema.json_schema
        assert schema == TOOL_SPECS[name]["parameters"]
        assert not {"user", "user_id", "conversation", "conversation_id", "workspace", "workspace_id"} & set(schema["properties"])
    remember = ModelResponse([ToolCallPart("memory_remember", {"note": "The user's dentist is Dr Ito."}, tool_call_id="r1")])
    search = ModelResponse([ToolCallPart("memory_search", {"query": "dentist"}, tool_call_id="s1")])
    recall = ModelResponse([ToolCallPart("memory_recall_traces", {"task": "Book the dentist"}, tool_call_id="t1")])
    done = ModelResponse([TextPart("done")])
    model, sent = calls([remember, search, recall, done])

    @dataclass
    class Deps:
        scope: Scope

    agent = Agent(model, deps_type=Deps, capabilities=[MemoryCapability(memory, lambda deps: deps.scope, context=False,
                                                                        tools=MEMORY_TOOLS)])
    await agent.run("Remember my dentist", deps=Deps(S))
    stored_note = [m for m in (await memory.short_term.get_conversation(S)).messages if m.metadata.get("source") == "memory_remember"]
    assert [m.content for m in stored_note] == ["The user's dentist is Dr Ito."]
    found = [p.content for m in sent[2][0] for p in m.parts if isinstance(p, ToolReturnPart) and p.tool_name == "memory_search"]
    assert stored_note[0].id in [r["id"] for r in found[0]["results"]]
    assert sent[0][2] == list(MEMORY_TOOLS)  # the tools named are what the model is offered
    # Asked for by name over a memory with no embedder, the tool says so to the model.
    recalled = [p.content for m in sent[3][0] for p in m.parts if isinstance(p, ToolReturnPart) and p.tool_name == "memory_recall_traces"]
    assert recalled == [{"context": "", "unavailable": ["trace vector: no embedder is configured"]}]
    with pytest.raises(ValueError):
        memory_toolset(memory, S, include=("memory_search", "nope"))


# --- 5. The trace ----------------------------------------------------------------------


async def test_a_runs_tool_calls_are_its_trace(memory):
    agent, _ = weather_agent(MemoryCapability(memory, S, tools=(), context=False), TOOL_TURNS)
    await agent.run("What is the weather?")
    traces = await memory.reasoning.list_traces(S)
    assert len(traces) == 1
    full = await memory.reasoning.get_trace_with_steps(S, traces[0].id)
    assert full.task == "What is the weather?" and full.outcome == "It is sunny in Lisbon." and full.success is None
    assert full.completed_at is not None
    got = [(s.step_number, [(c.tool_name, c.arguments, c.status) for c in s.tool_calls]) for s in full.steps]
    assert got == [(1, [("weather", {"city": "Lisbon"}, "success")]), (2, [("flaky", {"n": 9}, "failure")])]
    assert full.steps[0].tool_calls[0].result == "sunny in Lisbon"
    assert all(isinstance(s.tool_calls[0].duration_ms, int) for s in full.steps)


async def test_output_tools_are_not_traced_and_a_failed_run_is(memory):
    class Out(BaseModel):
        answer: str

    agent = Agent(TestModel(), output_type=Out, capabilities=[MemoryCapability(memory, S, tools=(), context=False)])

    @agent.tool_plain
    def weather(city: str) -> str:
        return "sunny"

    await agent.run("Weather?")
    full = await memory.reasoning.get_trace_with_steps(S, (await memory.reasoning.list_traces(S))[0].id)
    assert [c.tool_name for s in full.steps for c in s.tool_calls] == ["weather"]

    failing = Agent(TestModel(), capabilities=[MemoryCapability(memory, Scope("u1", conversation_id="c2"), tools=(), context=False)])

    @failing.tool_plain
    def broken() -> str:
        raise RuntimeError("no service")

    with pytest.raises(RuntimeError, match="no service"):
        await failing.run("Try it")
    c2 = Scope("u1", conversation_id="c2")
    trace = await memory.reasoning.get_trace_with_steps(c2, (await memory.reasoning.list_traces(c2))[0].id)
    assert trace.success is False and trace.outcome.startswith("RuntimeError") and trace.steps[0].tool_calls[0].status == "error"


# --- 6. Lenient by default, strict on request ---------------------------------------------


async def test_lenient_by_default_and_strict_on_request(memory, caplog):
    read_only = Memory(memory.store, config=memory.config, read_only=True)
    agent, _ = weather_agent(MemoryCapability(read_only, S, tools=(), context=False), TOOL_TURNS)
    with caplog.at_level(logging.WARNING, logger="neo4j_agent_memory_pydantic_ai"):
        result = await agent.run("What is the weather?")
    assert result.output == "It is sunny in Lisbon."
    assert len([r for r in caplog.records if r.name == "neo4j_agent_memory_pydantic_ai"]) == 1
    assert await count(memory) == 0
    strict, _ = weather_agent(MemoryCapability(read_only, S, tools=(), context=False, strict=True), TOOL_TURNS)
    with pytest.raises(Exception, match="read"):
        await strict.run("What is the weather?")
    with pytest.raises(ValueError):
        await weather_agent(MemoryCapability(memory, Scope("u1"), tools=(), context=False), TOOL_TURNS)[0].run("x")
    with pytest.raises(TypeError):
        MemoryCapability(SimpleNamespace(remember=lambda *a: None), S)


# --- 7. Against the protocol only ---------------------------------------------------------


def test_imports_only_the_protocol_layer():
    tree = ast.parse(SOURCE.read_text())
    core = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module
            and node.module.startswith("neo4j_agent_memory")}
    core |= {a.name for node in ast.walk(tree) if isinstance(node, ast.Import) for a in node.names
             if a.name.startswith("neo4j_agent_memory")}
    assert core == {"neo4j_agent_memory.api", "neo4j_agent_memory.scope", "neo4j_agent_memory.tools"}
    assert len(SOURCE.read_text().splitlines()) < 300


class StandIn(AsyncStandIn):
    """The shared protocol double, with a fixed context text this suite looks for in a prompt."""

    async def context(self, query, scope, token_budget=None):
        result = await super().context(query, scope, token_budget)
        return SimpleNamespace(**{**vars(result), "text": f"memory for {query}"})


async def test_the_default_tools_follow_what_the_memory_says_of_its_embedder(memory):
    model, sent = calls([ModelResponse([TextPart("done")])])
    await Agent(model, capabilities=[MemoryCapability(memory, S, context=False, store=False, trace=False)]).run("Hi")
    assert sent[0][2] == ["memory_remember", "memory_search", "memory_context"]  # no embedder: the default capability offers three

    embedded = Memory(memory.store, UnitEmbedder(), memory.config)
    assert list(memory_toolset(embedded, S).tools) == list(MEMORY_TOOLS)
    model, sent = calls([ModelResponse([TextPart("done")])])
    await Agent(model, capabilities=[MemoryCapability(embedded, S, context=False, store=False, trace=False)]).run("Hi")
    assert sent[0][2] == list(MEMORY_TOOLS)
    assert list(memory_toolset(StandIn(), S).tools) == list(MEMORY_TOOLS)  # it cannot say: the tool is kept


async def test_a_tool_the_memory_cannot_serve_is_refused_when_the_tools_are_built():
    """An implementation of the nine-call protocol cannot say whether it has an embedder, so the
    default list keeps memory_recall_traces: the toolset and the capability's toolset are refused
    when they are built, by the core's default_tools, before any model is called."""
    class Old(StandIn):
        recall_traces = None

    missing = r"default_tools: the memory has no recall_traces\(\), which memory_recall_traces calls"
    with pytest.raises(TypeError, match=missing):
        memory_toolset(Old(), S)
    with pytest.raises(TypeError, match=missing):
        MemoryCapability(Old(), S).get_toolset()
    model, sent = calls([ModelResponse([TextPart("done")])])
    with pytest.raises(TypeError, match=missing):
        await Agent(model, capabilities=[MemoryCapability(Old(), S, context=False, store=False, trace=False)]).run("Hi")
    assert sent == []  # refused before the model was called
    assert list(memory_toolset(Old(), S, include=["memory_search"]).tools) == ["memory_search"]


async def test_over_a_stand_in():
    stand_in = StandIn()
    agent, sent = weather_agent(MemoryCapability(stand_in, S), TOOL_TURNS)
    await agent.run("What is the weather?")
    assert sent[0][1] is None
    assert [kind for kind, text in received(sent[0][0]) if "memory for What is the weather?" in text] == ["user-prompt"]
    # The framework's with_authority only lowers: raising is the field's job (README, "Authority").
    agent, sent = weather_agent(MemoryCapability(StandIn(), S, tools=()).with_authority("operator"), TOOL_TURNS)
    await agent.run("What is the weather?")
    assert sent[0][1] is None
    assert [c[0] for c in stand_in.state.calls] == [
        "start_trace", "add_step", "record_tool_call", "add_step", "record_tool_call", "complete_trace"]
    # What the capability passes arrives whole (the double keeps every keyword); it gives no caller ids.
    recorded = [given for name, _, given in stand_in.state.calls if name == "record_tool_call"]
    assert len(recorded) == 2 and all(g["status"] and "duration_ms" in g and "error" in g for g in recorded)
    assert all(g.get(key) is None for _, _, g in stand_in.state.calls
               for key in ("trace_id", "step_id", "tool_call_id", "started_at", "created_at", "completed_at"))
    assert len(await load_history(stand_in, S)) == 4


async def test_a_history_without_metadata_is_text_only():
    stand_in = StandIn(metadata=False)  # messages with only ADR 0109's attributes (ADR 0129, point 2)
    agent, _ = weather_agent(MemoryCapability(stand_in, S, tools=(), context=False, trace=False), TOOL_TURNS)
    await agent.run("What is the weather?")
    history = await load_history(stand_in, S)
    assert [[(type(p).__name__, getattr(p, "content", None)) for p in m.parts] for m in history] == [
        [("SystemPromptPart", "Be brief."), ("UserPromptPart", "What is the weather?")],
        [("TextPart", "Checking.")], [("TextPart", "It is sunny in Lisbon.")]]


# --- 8. Import cost ------------------------------------------------------------------------


def test_a_run_on_relate_imports_nothing_heavy(tmp_path):
    script = f"""
import asyncio, sys
from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel
from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore
from neo4j_agent_memory_pydantic_ai import MemoryCapability, load_history
async def main():
    memory = Memory(RelateStore({str(tmp_path / 'm.rl')!r}))
    await memory.setup()
    scope = Scope("u1", conversation_id="c1")
    agent = Agent(TestModel(), capabilities=[MemoryCapability(memory, scope)])
    await agent.run("hello", message_history=await load_history(memory, scope))
    await agent.run("again", message_history=await load_history(memory, scope))
    await memory.close()
asyncio.run(main())
print(sorted(m for m in ("neo4j", "neo4j_graphrag.llm", "graphdatascience") if m in sys.modules))
"""
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True,
                         env={"PYDANTIC_AI_NO_BANNER": "1", "PATH": "/usr/bin:/bin"})
    assert out.stdout.strip().splitlines()[-1] == "[]"


async def test_session_save_and_load_use_the_same_message_ids_as_scope(memory):
    from neo4j_agent_memory import Principal, SessionContext
    from neo4j_agent_memory.spaces import grants_user

    ctx = SessionContext("c1", "u1", "", memory.origin, Principal("u1", "human"), grants_user("u1"))
    messages = [ModelRequest([UserPromptPart(BUDGET)], run_id="trip")]
    assert await save_messages(memory, ctx, messages) == 1
    [first] = (await memory.short_term.get_conversation(S)).messages
    assert await save_messages(memory, S, messages) == 1
    [again] = (await memory.short_term.get_conversation(S)).messages
    assert first.id == again.id
    assert (await load_history(memory, ctx, limit=1))[0].parts[0].content == BUDGET
    with pytest.raises(TypeError, match="session"):
        await save_messages(AsyncStandIn(), ctx, messages)
    with pytest.raises(TypeError, match="session"):
        MemoryCapability(AsyncStandIn(), ctx)


async def test_session_from_deps_reads_user_context_and_traces_the_run(memory):
    from neo4j_agent_memory import Principal, SessionContext
    from neo4j_agent_memory.spaces import grants_user

    ctx = SessionContext("c1", "u1", "", memory.origin, Principal("u1", "human"), grants_user("u1"))
    await memory.remember(Scope("u1", "other"), [{"role": "user", "content": BUDGET}])
    model, sent = calls([
        ModelResponse([ToolCallPart("memory_remember", {"note": "Travel by train."}, tool_call_id="r1")]),
        ModelResponse([TextPart("done")]),
    ])
    agent = Agent(model, capabilities=[MemoryCapability(memory, lambda deps: deps, strict=True)])
    await agent.run("What is my budget?", deps=ctx)
    assert any("6,200" in text for _, text in received(sent[0][0]))
    assert any(m.content == "Travel by train." for m in (await memory.short_term.get_conversation(S)).messages)
    [trace] = await memory.reasoning.list_traces(S)
    full = await memory.reasoning.get_trace_with_steps(S, trace.id)
    assert full.steps[0].tool_calls[0].tool_name == "memory_remember"


async def test_session_from_deps_is_bound_once_for_the_whole_run(memory):
    from neo4j_agent_memory import Principal, SessionContext

    from neo4j_agent_memory.spaces import grants_user

    first = SessionContext("c1", "u1", "", memory.origin, Principal("u1", "human"), grants_user("u1"))
    other = SessionContext("c2", "u2", "", memory.origin, Principal("u2", "human"), grants_user("u2"))
    await memory.remember(Scope("u2", "other"), [{"role": "user", "content": BUDGET}])
    bindings = iter([first, other])
    model, sent = calls([
        ModelResponse([ToolCallPart("memory_remember", {"note": "Travel by train."}, tool_call_id="r1")]),
        ModelResponse([TextPart("done")]),
    ])
    agent = Agent(model, capabilities=[MemoryCapability(memory, lambda deps: next(deps, other), strict=True)])
    await agent.run("What is my budget?", deps=bindings)
    assert not any("6,200" in text for _, text in received(sent[0][0]))
    assert await memory.short_term.get_conversation(Scope("u2", "c2")) is None
    assert any(m.content == "Travel by train." for m in (await memory.short_term.get_conversation(S)).messages)
    await agent.run("What is my budget?", deps=bindings)
    assert any("6,200" in text for _, text in received(sent[-1][0]))
    assert await memory.short_term.get_conversation(Scope("u2", "c2")) is not None
