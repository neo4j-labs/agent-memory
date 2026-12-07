"""Stand-in for the LangChain examples (docs/modules/ROOT/examples/langchain/).

The examples import `model` from the reader's `models.py`, a LangChain chat model such as
`ChatOpenAI`. Here `model` is LangChain's own fake chat model, `GenericFakeChatModel`,
with its reply chosen by fixed rules on the words of the last message, never by meaning,
and with `bind_tools`, which the fake lacks, binding the tools' schemas as a provider's
chat model does:

- a last human message that starts with "Remember" asks for the `memory_remember` tool
  with the rest of the message as the note, when that tool is bound;
- one that starts with "Look up" asks for `memory_search` with the rest as the query,
  when that tool is bound;
- anything else, and every call after a tool message, gets the reply "(scripted reply)".

A real model chooses for itself whether to call a tool and answers in its own words; the
pages say that the output shown comes from this stand-in. Importable only where
langchain-core is installed (the adapter's environment).
"""

from __future__ import annotations

from typing import Any, Sequence

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool

REPLY = "(scripted reply)"
_RULES = (("remember", "memory_remember", "note"), ("look up", "memory_search", "query"))


class ScriptedChatModel(GenericFakeChatModel):
    messages: Any = iter(())  # the fake's own script, unused: replies come from the rules above

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> Any:
        return self.bind(tools=[convert_to_openai_tool(tool) for tool in tools], **kwargs)

    def _generate(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self._reply(messages, kwargs.get("tools") or []))])

    @staticmethod
    def _reply(messages: list[BaseMessage], tools: list[dict[str, Any]]) -> AIMessage:
        last = messages[-1] if messages else None
        if isinstance(last, HumanMessage) and isinstance(last.content, str):
            names, text = {tool["function"]["name"] for tool in tools}, last.content.strip()
            for words, tool, argument in _RULES:
                if text.lower().startswith(words) and tool in names:
                    rest = text[len(words):].strip().removeprefix("that ").rstrip(".")
                    call = {"name": tool, "args": {argument: rest[:1].upper() + rest[1:] + "."}, "id": "call-1", "type": "tool_call"}
                    return AIMessage("", tool_calls=[call])
        return AIMessage(REPLY)  # also after a ToolMessage: the tool has answered


model = ScriptedChatModel()
