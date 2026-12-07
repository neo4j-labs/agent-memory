"""The `crowded` flag of a search's report is for the application only (ADR 0228): what the
capability gives the model (the context it adds to a run, the memory tools' results) does not
change when other users' rows crowd a search, sweeping the `limit` a model controls. Mallory holds
no match for the word, so the hits cannot differ either."""

from __future__ import annotations

import pytest
from pydantic_ai import Agent
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from neo4j_agent_memory import Scope
from neo4j_agent_memory_pydantic_ai import MemoryCapability

pytestmark = pytest.mark.anyio
MALLORY = Scope("mallory", conversation_id="cm")
WORD = "zebrafever"


async def what_the_model_was_given(memory) -> list:
    turns = [ModelResponse([ToolCallPart("memory_search", {"query": WORD, "limit": k}, tool_call_id=f"s{k}")
                            for k in range(1, 20)]), ModelResponse([TextPart("done")])]
    sent = []

    def respond(messages, info: AgentInfo):
        sent.append((list(messages), info.instructions))
        return turns[min(len(sent), len(turns)) - 1]

    agent = Agent(FunctionModel(respond), capabilities=[MemoryCapability(memory, MALLORY, authority="operator",
                                                                         store=False, trace=False)])
    await agent.run(WORD)
    returns = [p.content for m in sent[1][0] for p in getattr(m, "parts", ()) if isinstance(p, ToolReturnPart)]
    return [sent[0][1], returns]


async def test_the_context_and_the_tools_do_not_move_with_other_users_rows(memory):
    await memory.remember(Scope("mallory", conversation_id="c0"), [{"role": "user", "content": "Nothing about animals here."}])
    before = await what_the_model_was_given(memory)
    for i in range(250):
        await memory.remember(Scope(f"other-{i}", conversation_id=f"c-{i}"), [{"role": "user", "content": f"I have {WORD} again"}])
    assert any(leg.crowded for leg in (await memory.search(WORD, MALLORY, kinds=["message"], k=3)).legs)
    assert await what_the_model_was_given(memory) == before
