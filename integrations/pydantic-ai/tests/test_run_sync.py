"""`agent.run_sync()` with the adapter. It runs on the thread's current event loop, and a Neo4j
driver belongs to the loop that first used it, so a script keeps one loop for the memory and
the agent. Embedded Relate also works across the separate loops of `asyncio.run()`."""

from __future__ import annotations

import asyncio

import pytest
from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel
from support.neo4j_target import fresh_neo4j_store

from neo4j_agent_memory import EmbeddingConfig, Memory, MemoryConfig, Scope
from neo4j_agent_memory.stores import RelateStore
from neo4j_agent_memory_pydantic_ai import MemoryCapability, load_history

CONFIG = MemoryConfig(embedding=EmbeddingConfig(model="test-embedder", dimensions=8))
SCOPE = Scope("alice", conversation_id="c1")
ANSWER = "Two hotels fit."


def agent_with(memory: Memory) -> Agent:
    model = TestModel(call_tools=["memory_search"], custom_output_text=ANSWER)
    return Agent(model, capabilities=[MemoryCapability(memory, SCOPE, strict=True)])


def ask_twice(memory: Memory, run) -> None:
    agent = agent_with(memory)
    assert agent.run_sync("Which hotels fit?").output == ANSWER
    history = run(load_history(memory, SCOPE))
    assert agent.run_sync("And in June?", message_history=history).output == ANSWER
    said = [(m.role, m.content) for m in run(memory.short_term.get_conversation(SCOPE)).messages]
    assert [text for role, text in said if role == "user"] == ["Which hotels fit?", "And in June?"]
    assert said.count(("assistant", ANSWER)) == 2


@pytest.fixture
def loop():
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    yield loop
    asyncio.set_event_loop(None)
    loop.close()


@pytest.mark.parametrize("backend", ["neo4j", "relate"])
def test_two_runs_on_one_loop(backend, loop, tmp_path):
    store = fresh_neo4j_store() if backend == "neo4j" else RelateStore(tmp_path / "memory.rl")
    memory = Memory(store, config=CONFIG)
    try:
        loop.run_until_complete(memory.setup())
        ask_twice(memory, loop.run_until_complete)
    finally:
        loop.run_until_complete(memory.close())


@pytest.mark.parametrize("backend", ["relate"])
def test_two_runs_between_asyncio_run_calls(backend, tmp_path):
    memory = Memory(RelateStore(tmp_path / "memory.rl"), config=CONFIG)
    asyncio.run(memory.setup())
    try:
        ask_twice(memory, asyncio.run)
    finally:
        asyncio.run(memory.close())


@pytest.mark.parametrize("backend", ["relate"])
def test_refused_inside_a_running_loop(backend, tmp_path):
    async def main():
        memory = Memory(RelateStore(tmp_path / "memory.rl"), config=CONFIG)
        try:
            await memory.setup()
            with pytest.raises(RuntimeError, match="event loop is already running"):
                agent_with(memory).run_sync("Which hotels fit?")
        finally:
            await memory.close()

    asyncio.run(main())
