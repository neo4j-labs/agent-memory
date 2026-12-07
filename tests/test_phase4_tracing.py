"""The trace decorator (docs/candidates/phase4-05-trace-decorator.md section 7), on both
backends: an async Memory for coroutine functions, a SyncMemory for plain ones."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any

import pytest

from neo4j_agent_memory import Memory, ReadOnlyError, Scope
from neo4j_agent_memory.tracing import ActiveTrace, current_trace, tool, traced
from phase4_support import BACKENDS, CONFIG, AsyncStandIn, SyncStandIn, sync_memory

S = Scope("u1", conversation_id="c1")


async def make(store: Any, config: Any = CONFIG, **options: Any) -> Memory:
    memory = Memory(store, config=config, **options)
    await memory.setup()
    return memory


async def only_trace(memory: Memory, scope: Scope = S) -> Any:
    traces = await memory.reasoning.list_traces(scope)
    assert len(traces) == 1, traces
    return await memory.reasoning.get_trace_with_steps(scope, traces[0].id)


async def count(memory: Memory, label: str) -> int:
    return (await memory.store.read(f"MATCH (n:{label}) RETURN count(n) AS n", {}))[0]["n"]


@tool
async def weather(city: str) -> dict:
    await asyncio.sleep(0)
    return {"summary": "sunny", "city": city}


@tool(name="flights")
async def find_flights(city: str, *, day: str = "fri") -> list:
    return [f"{city}-{day}"]


async def test_a_run_with_two_tool_calls(store):
    memory = await make(store)
    seen: list[Any] = []

    @traced(memory, S)
    async def answer(question: str) -> str:
        seen.append(current_trace())
        w = await weather("Lisbon")
        await find_flights("Lisbon")
        return f"It is {w['summary']} in Lisbon."

    assert answer.__name__ == "answer" and asyncio.iscoroutinefunction(answer)
    assert await answer("What is the weather?") == "It is sunny in Lisbon."
    trace = await only_trace(memory)
    assert isinstance(seen[0], ActiveTrace) and seen[0].trace_id == trace.id and current_trace() is None
    assert trace.task == "What is the weather?" and trace.completed_at is not None
    assert trace.outcome == "It is sunny in Lisbon." and trace.success is None
    assert [s.step_number for s in trace.steps] == [1, 2]
    calls = [s.tool_calls[0] for s in trace.steps]
    assert [(c.tool_name, c.arguments, c.status) for c in calls] == [
        ("weather", {"city": "Lisbon"}, "success"), ("flights", {"city": "Lisbon"}, "success")]
    assert calls[0].result == {"summary": "sunny", "city": "Lisbon"} and calls[1].result == ["Lisbon-fri"]
    assert all(isinstance(c.duration_ms, int) for c in calls)
    assert all(s.thought is None and s.action is None for s in trace.steps)


@pytest.mark.parametrize("kind", BACKENDS)
def test_the_same_sync(kind, tmp_path):
    with sync_memory(kind, tmp_path) as sync:
        @tool
        def add(a: int, b: int) -> int:
            return a + b

        @traced(sync, S)
        def solve(question: str) -> str:
            return f"{add(2, 3)} and {add(1, b=1)}"

        assert solve("Sum things") == "5 and 2"
        traces = sync.reasoning.list_traces(S)
        full = sync.reasoning.get_trace_with_steps(S, traces[0].id)
        assert [(s.tool_calls[0].arguments, s.tool_calls[0].result) for s in full.steps] == [
            ({"a": 2, "b": 3}, 5), ({"a": 1, "b": 1}, 2)]
        assert full.outcome == "5 and 2"


async def test_the_function_raises(store):
    memory = await make(store)
    raised = ValueError("no flights")

    @traced(memory, S)
    async def book(question: str) -> str:
        await weather("Lisbon")
        raise raised

    with pytest.raises(ValueError) as caught:
        await book("Book a flight")
    assert caught.value is raised
    trace = await only_trace(memory)
    assert trace.success is False and trace.outcome == "ValueError: no flights" and trace.completed_at is not None
    assert [s.tool_calls[0].tool_name for s in trace.steps] == ["weather"]


async def test_a_tool_raises_and_the_agent_goes_on(store):
    memory = await make(store)

    @tool
    async def broken(x: int) -> int:
        raise RuntimeError("tool broke")

    @tool
    async def slow() -> None:
        raise TimeoutError("too slow")

    @traced(memory, S)
    async def agent(question: str) -> str:
        for fn in (lambda: broken(1), slow):
            try:
                await fn()
            except Exception:  # noqa: BLE001 - the agent goes on
                pass
        return "done anyway"

    assert await agent("Try things") == "done anyway"
    trace = await only_trace(memory)
    calls = [s.tool_calls[0] for s in trace.steps]
    assert [(c.status, c.error, c.result) for c in calls] == [
        ("error", "RuntimeError: tool broke", None), ("timeout", "TimeoutError: too slow", None)]
    assert trace.outcome == "done anyway"


async def test_order_is_call_start_order(store):
    memory = await make(store)

    @tool
    async def slow_first() -> str:
        await asyncio.sleep(0.2)
        return "first"

    @tool
    async def fast_second() -> str:
        return "second"

    @traced(memory, S)
    async def agent(question: str) -> list:
        return await asyncio.gather(slow_first(), fast_second())

    await agent("Run both")
    trace = await only_trace(memory)
    assert [s.tool_calls[0].tool_name for s in trace.steps] == ["slow_first", "fast_second"]


async def test_concurrent_runs_are_isolated(store):
    memory = await make(store)

    @tool
    async def mine(tag: str) -> str:
        await asyncio.sleep(0.05)
        return tag

    @traced(memory, lambda tag: Scope("u1", conversation_id=f"c-{tag}"))
    async def agent(tag: str) -> str:
        return await mine(tag)

    await asyncio.gather(agent("a"), agent("b"))
    for tag in ("a", "b"):
        trace = await only_trace(memory, Scope("u1", conversation_id=f"c-{tag}"))
        assert [(s.tool_calls[0].arguments, s.tool_calls[0].result) for s in trace.steps] == [({"tag": tag}, tag)]


async def test_outside_a_run_nothing_is_recorded(store):
    memory = await make(store)
    assert (await weather("Rome"))["city"] == "Rome"
    assert await count(memory, "ToolCall") == 0 and await count(memory, "ReasoningTrace") == 0


async def test_a_sync_tool_in_an_async_run(store):
    memory = await make(store)

    @tool
    def lookup(key: str) -> str:
        return key.upper()

    @traced(memory, S)
    async def agent(question: str) -> str:
        return lookup("abc")

    assert await agent("Look it up") == "ABC"
    assert (await only_trace(memory)).steps[0].tool_calls[0].result == "ABC"


async def test_callables_for_scope_task_outcome_and_success(store):
    memory = await make(store)

    @traced(memory, lambda q, *, user, conversation: Scope(user, conversation_id=conversation),
            task=lambda q, **_: f"Answer: {q}", outcome=lambda r: f"{len(r)} chars", success=lambda r: r != "")
    async def agent(q: str, *, user: str, conversation: str) -> str:
        return "an answer"

    await agent("Why?", user="u7", conversation="c7")
    trace = await only_trace(memory, Scope("u7", conversation_id="c7"))
    assert (trace.task, trace.outcome, trace.success) == ("Answer: Why?", "9 chars", True)


class Custom:
    def __repr__(self) -> str:
        return "<Custom>"


async def test_payloads(store):
    memory = await make(store)
    when = datetime(2026, 11, 27, tzinfo=timezone.utc)

    @tool
    async def odd() -> dict:
        return {"when": when, "thing": Custom(), "tags": {"a"}}

    @tool
    async def huge() -> str:
        return "x " * 10000

    @tool(record_arguments=False, record_result=False)
    async def secret(password: str) -> str:
        return "token-123"

    @traced(memory, S)
    async def agent(question: str) -> str:
        await odd()
        await huge()
        await secret("hunter2")
        return "ok"

    await agent("Payloads")
    calls = [s.tool_calls[0] for s in (await only_trace(memory)).steps]
    assert calls[0].result == {"when": repr(when), "thing": "<Custom>", "tags": ["a"]}
    assert isinstance(calls[1].result, str) and len(calls[1].result) <= 8000 and calls[1].result.endswith("…")
    assert (calls[2].arguments, calls[2].result, calls[2].status) == ({}, None, "success")
    stored = await memory.store.read("MATCH (t:ToolCall {toolName: 'secret'}) RETURN t.input AS i, t.output AS o", {})
    assert "hunter2" not in str(stored) and "token-123" not in str(stored)


async def test_mistakes_are_raised(store, tmp_path):
    memory = await make(store)
    ran: list[str] = []

    @traced(memory, Scope("u1"))
    async def no_conversation(question: str) -> str:
        ran.append("ran")
        return "x"

    with pytest.raises(ValueError, match="conversation_id"):
        await no_conversation("q")
    assert ran == []
    # A store of its own: the `store` fixture holds tmp_path / "store.rl".
    with sync_memory("relate", tmp_path, setup=False, name="sync-side") as sync:
        with pytest.raises(TypeError, match="asynchronous memory"):
            traced(sync, S)(no_conversation.__wrapped__)
    with pytest.raises(TypeError, match="asynchronous memory"):
        traced(SyncStandIn(), S)(no_conversation.__wrapped__)
    with pytest.raises(TypeError, match="synchronous memory"):
        traced(memory, S)(lambda q: q)
    with pytest.raises(TypeError, match="generator"):
        traced(memory, S)(lambda_gen)
    with pytest.raises(TypeError):
        traced(memory, "not a scope")  # type: ignore[arg-type]


def lambda_gen(q: str):
    yield q


async def test_strictness(store, caplog):
    await make(store)
    read_only = Memory(store, config=CONFIG, read_only=True)
    ran: list[str] = []

    async def agent(question: str) -> str:
        ran.append(question)
        return "answered"

    with pytest.raises(ReadOnlyError):
        await traced(read_only, S, strict=True)(agent)("strict")
    assert ran == []
    with caplog.at_level(logging.WARNING, logger="neo4j_agent_memory.tracing"):
        assert await traced(read_only, S, strict=False)(agent)("lenient") == "answered"
    assert ran == ["lenient"]
    assert [r.levelno for r in caplog.records if r.name == "neo4j_agent_memory.tracing"] == [logging.WARNING]
    assert await count(read_only, "ReasoningTrace") == 0


async def test_a_failure_while_closing_is_noted_on_the_functions_own_error(store):
    memory = await make(store)

    @traced(memory, S, strict=True)
    async def agent(question: str) -> str:
        memory.read_only = True  # the trace is open; closing it now fails
        raise KeyError("own")

    try:
        with pytest.raises(KeyError) as caught:
            await agent("Close fails")
    finally:
        memory.read_only = False
    assert any("recording the trace failed: ReadOnlyError" in note for note in caught.value.__notes__)

    @traced(memory, S, strict=True)
    async def returns(question: str) -> str:
        memory.read_only = True
        return "lost"

    try:
        with pytest.raises(ReadOnlyError):
            await returns("Close fails on return")
    finally:
        memory.read_only = False


# --- The owner's decision of 2026-11-28 (ADR 0111): lenient by default, and tool.all -------


def tracing_warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == "neo4j_agent_memory.tracing" and r.levelno == logging.WARNING]


async def test_lenient_by_default_when_the_trace_cannot_be_opened(store, caplog):
    await make(store)
    read_only = Memory(store, config=CONFIG, read_only=True)

    @traced(read_only, S)  # no strict: the default
    async def agent(question: str) -> str:
        await weather("Lisbon")
        return "answered"

    with caplog.at_level(logging.WARNING, logger="neo4j_agent_memory.tracing"):
        assert await agent("Opening fails") == "answered"
    (message,) = tracing_warnings(caplog)
    assert "opening it" in message and "Opening fails" in message and "agent" in message
    assert await count(read_only, "ReasoningTrace") == 0


async def test_lenient_by_default_when_the_trace_cannot_be_closed(store, caplog):
    memory = await make(store)

    @traced(memory, S)
    async def returns(question: str) -> str:
        await weather("Lisbon")
        memory.read_only = True  # the trace is open; closing it now fails
        return "kept"

    @traced(memory, S)
    async def raises(question: str) -> str:
        memory.read_only = True
        raise KeyError("own")

    try:
        with caplog.at_level(logging.WARNING, logger="neo4j_agent_memory.tracing"):
            assert await returns("Close fails on return") == "kept"
            first = tracing_warnings(caplog)
            with pytest.raises(KeyError) as caught:
                await raises("Close fails on raise")
    finally:
        memory.read_only = False
    assert len(first) == 1 and "closing it" in first[0]
    assert any(trace.id in first[0] for trace in await memory.reasoning.list_traces(S))  # it names the trace
    assert len(tracing_warnings(caplog)) == 2  # once per run
    assert not getattr(caught.value, "__notes__", None)  # the function's own exception, unchanged


@pytest.mark.parametrize("kind", BACKENDS)
def test_lenient_by_default_sync(kind, tmp_path, caplog):
    sync = sync_memory(kind, tmp_path)
    try:
        sync.memory.read_only = True  # opening the trace now fails

        @traced(sync, S)
        def agent(question: str) -> str:
            return "answered"

        with caplog.at_level(logging.WARNING, logger="neo4j_agent_memory.tracing"):
            assert agent("Sync opening fails") == "answered"
        assert len(tracing_warnings(caplog)) == 1

        @traced(sync, S, strict=True)
        def strict_agent(question: str) -> str:
            return "never"

        with pytest.raises(ReadOnlyError):
            strict_agent("Sync strict")
    finally:
        sync.close()


async def test_tool_all_wraps_a_list_of_tools(store):
    memory = await make(store)

    def lookup(key: str) -> str:
        return key.upper()

    async def secret(token: str) -> str:
        return "ok"

    wrapped = tool.all([lookup, secret], record_arguments=False)
    assert [f.__name__ for f in wrapped] == ["lookup", "secret"]
    assert wrapped[0]("a") == "A"  # outside a run, the plain function

    @traced(memory, S)
    async def agent(question: str) -> str:
        wrapped[0]("x")
        return await wrapped[1]("t")

    await agent("Use both")
    trace = await only_trace(memory)
    assert [(c.tool_name, c.arguments, c.result) for s in trace.steps for c in s.tool_calls] == [
        ("lookup", {}, "X"), ("secret", {}, "ok")]
    with pytest.raises(TypeError):
        tool.all(lookup)  # type: ignore[arg-type]


async def test_nested_runs(store):
    memory = await make(store)

    @traced(memory, Scope("u1", conversation_id="inner"))
    async def inner(question: str) -> str:
        await weather("Oslo")
        return "inner done"

    @traced(memory, Scope("u1", conversation_id="outer"))
    async def outer(question: str) -> str:
        await weather("Lisbon")
        return await inner("Inner task")

    await outer("Outer task")
    outer_trace = await only_trace(memory, Scope("u1", conversation_id="outer"))
    inner_trace = await only_trace(memory, Scope("u1", conversation_id="inner"))
    assert [s.tool_calls[0].arguments for s in outer_trace.steps] == [{"city": "Lisbon"}]
    assert [s.tool_calls[0].arguments for s in inner_trace.steps] == [{"city": "Oslo"}]


async def test_the_recorded_run_reaches_the_traces_section(store):
    from test_context_traces import QUERY, Embedder

    memory = Memory(store, Embedder(), CONFIG.with_values({"context.traces": True}))
    await memory.setup()

    @tool
    async def calendar(day: str) -> str:
        return "10:00"

    @traced(memory, S, task="the booking task", success=lambda r: True)
    async def agent(question: str) -> str:
        await calendar("fri")
        return "Booked."

    await agent("Book it")
    ctx = await memory.context(QUERY, Scope("u1"))
    section = ctx.section("traces")
    assert section is not None and "Past run (succeeded)" in section.text and "calendar" in section.text


async def test_against_the_protocol_only():
    standin = AsyncStandIn()

    @traced(standin, S)
    async def agent(question: str) -> str:
        await weather("Lisbon")
        return "ok"

    await agent("Stand-in run")
    assert [c[0] for c in standin.state.calls] == ["start_trace", "add_step", "record_tool_call", "complete_trace"]
    assert standin.state.calls[2][1] == ("weather", {"city": "Lisbon"})
