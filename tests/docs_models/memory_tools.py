"""Stand-ins for the memory-tools guide (docs/modules/ROOT/examples/memory-tools/).

The example hands the memory tools to its LLM with neo4j-graphrag's `invoke_with_tools`,
runs the tool calls the model returns, and sends the results back for an answer. The
default `ScriptedLLM` implements only neo4j-graphrag's second interface (`LLMInterfaceV2`),
which has no tool calling, so this module defines `ScriptedChatLLM`, which implements both
interfaces as the provider classes do (`LLMBase`), with:

- `invoke_with_tools`: one call of `memory_search`, its query the question's words less a
  few common ones, when the tools offered include it; no tool call otherwise. A real model
  chooses its tools and writes its own arguments.
- `invoke` with no output model: the same short line for every call.
- `invoke` with an output model: the reply the `replies` table gives for that model's name,
  as `ScriptedLLM` does (the neo4j-graphrag guide's stand-in uses it for the KG builder).
"""

from __future__ import annotations

import re
from typing import Any, Callable, Mapping, Optional, Sequence

from neo4j_graphrag.llm.base import LLMBase
from neo4j_graphrag.llm.types import LLMResponse, LLMUsage, ToolCall, ToolCallResponse

from docs_models import ScriptedEmbedder, scripted_embedding

_COMMON = frozenset(
    "a an and are did do does for from has have how i is it me my now of on our the to us was we what when "
    "where which who why with you your".split()
)


def search_query(question: str) -> str:
    """The question's words, less the common ones: the query the scripted model searches for."""
    words = re.findall(r"[A-Za-z0-9$,]+", question)
    return " ".join(word for word in words if word.lower() not in _COMMON) or question


class ScriptedChatLLM(LLMBase):
    """A deterministic LLM with tool calling. See the module docstring for its replies."""

    supports_structured_output = True

    def __init__(
        self,
        replies: Mapping[str, Callable[[Any], str]] | None = None,
        *,
        text: str = "(scripted answer)",
        model_name: str = "scripted-llm",
    ) -> None:
        super().__init__(model_name=model_name)
        self.replies = dict(replies or {})
        self.text = text

    def invoke(
        self,
        input: Any,
        message_history: Any = None,
        system_instruction: Optional[str] = None,
        response_format: Any = None,
        **kwargs: Any,
    ) -> LLMResponse:
        name = getattr(response_format, "__name__", None)
        if name is None:
            content = self.text
        elif name in self.replies:
            content = self.replies[name](input)
        else:
            raise LookupError(f"the scripted LLM has no reply for {name!r}: add one to its module in tests/docs_models/")
        return LLMResponse(content=content, usage=LLMUsage(request_tokens=100, response_tokens=20, total_tokens=120))

    async def ainvoke(
        self,
        input: Any,
        message_history: Any = None,
        system_instruction: Optional[str] = None,
        response_format: Any = None,
        **kwargs: Any,
    ) -> LLMResponse:
        return self.invoke(input, message_history, system_instruction, response_format, **kwargs)

    def invoke_with_tools(
        self,
        input: str,
        tools: Sequence[Any],
        message_history: Any = None,
        system_instruction: Optional[str] = None,
    ) -> ToolCallResponse:
        names = [tool.get_name() for tool in tools]
        if "memory_search" not in names:
            return ToolCallResponse(tool_calls=[], content=self.text)
        call = ToolCall(name="memory_search", arguments={"query": search_query(input), "limit": 3})
        return ToolCallResponse(tool_calls=[call], content=None)

    async def ainvoke_with_tools(
        self,
        input: str,
        tools: Sequence[Any],
        message_history: Any = None,
        system_instruction: Optional[str] = None,
    ) -> ToolCallResponse:
        return self.invoke_with_tools(input, tools, message_history, system_instruction)


EMBEDDING = scripted_embedding()
embedder = ScriptedEmbedder()
llm = ScriptedChatLLM()
