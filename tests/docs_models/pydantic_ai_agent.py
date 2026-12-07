"""Stand-in for the Pydantic AI examples (docs/modules/ROOT/examples/pydantic-ai/).

The examples import `model` from the reader's `models.py`, a model name such as
"openai:gpt-4.1-mini". Here `model` is Pydantic AI's own `FunctionModel`, the framework's
test double, answering by fixed rules on the words of the run's prompt, never by meaning:

- a prompt that starts with "Remember" calls the `memory_remember` tool with the rest of
  the prompt as the note, when the agent offers that tool;
- a prompt that starts with "Look up" calls `memory_search` with the rest of the prompt
  as the query, when the agent offers that tool;
- anything else, and every request after a tool has returned, gets the reply
  "(scripted reply)".

A real model chooses for itself whether to call a tool and answers in its own words, using
the memory it is given; the pages say that the output shown comes from this stand-in.
Importable only where Pydantic AI is installed (the adapter's environment).
"""

from __future__ import annotations

from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart, ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

REPLY = "(scripted reply)"
_RULES = (("remember", "memory_remember", "note"), ("look up", "memory_search", "query"))


def _prompt(request: ModelRequest) -> str:
    """The text the user typed: the request's first user prompt given as a string."""
    return next((p.content for p in request.parts if isinstance(p, UserPromptPart) and isinstance(p.content, str)), "")


def reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    last = messages[-1]
    if not isinstance(last, ModelRequest) or any(isinstance(p, ToolReturnPart) for p in last.parts):
        return ModelResponse([TextPart(REPLY)])
    prompt, tools = _prompt(last).strip(), {tool.name for tool in info.function_tools}
    for words, tool, argument in _RULES:
        if prompt.lower().startswith(words) and tool in tools:
            rest = prompt[len(words):].strip().removeprefix("that ").rstrip(".")
            return ModelResponse([ToolCallPart(tool, {argument: rest[:1].upper() + rest[1:] + "."}, tool_call_id="call-1")])
    return ModelResponse([TextPart(REPLY)])


model = FunctionModel(reply)
