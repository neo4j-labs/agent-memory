"""LangChain over any neo4j-agent-memory `SyncMemoryAPI`: a chat history, a retriever and tools.

Uses only the protocol (`neo4j_agent_memory.api`), `Scope` and the tool specifications
(`neo4j_agent_memory.tools`), so it runs over the core's `SyncMemory` on embedded Relate
or Neo4j, and over any other implementation of the protocol. The scope is bound by the
caller; a model chooses only a tool's arguments. See README.md.
"""

from __future__ import annotations

import inspect
import json
from typing import Any, Literal, Sequence

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.retrievers import BaseRetriever
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import ConfigDict, model_validator

from neo4j_agent_memory.api import SyncMemoryAPI, _bind
from neo4j_agent_memory.scope import Scope, SessionContext
from neo4j_agent_memory.tools import TOOL_SPECS, call_tool_sync, default_tools, render_hit

__all__ = ["MemoryChatMessageHistory", "MemoryRetriever", "memory_tools"]

_TO_ROLE = {"human": "user", "ai": "assistant", "system": "system"}
_FROM_ROLE = {"user": HumanMessage, "assistant": AIMessage, "system": SystemMessage}


def _check(memory: Any, who: str) -> None:
    search = getattr(memory, "search", None)
    if search is None or inspect.iscoroutinefunction(search) or inspect.iscoroutinefunction(getattr(search, "__func__", None)):
        raise TypeError(f"{who} needs a synchronous memory: wrap the async Memory in neo4j_agent_memory.sync.SyncMemory")


def _text(content: Any) -> str:
    """A message's text: a string as it is, else its text blocks joined by newlines."""
    if isinstance(content, str):
        return content
    parts = [b if isinstance(b, str) else b.get("text", "") for b in content or ()
             if isinstance(b, str) or (isinstance(b, dict) and b.get("type") == "text")]
    return "\n".join(p for p in parts if p)


class MemoryChatMessageHistory(BaseChatMessageHistory):
    """One conversation of memory as a LangChain chat history. Tool messages are not
    stored (they could not be read back as tool messages); `clear()` forgets the
    conversation and everything recorded in it, not only its messages."""

    def __init__(self, memory: SyncMemoryAPI, scope: Scope | SessionContext, *, window: int | None = None) -> None:
        _check(memory, "MemoryChatMessageHistory")
        if isinstance(scope, Scope) and scope.conversation_id is None:
            raise ValueError("MemoryChatMessageHistory needs a Scope with a conversation_id")
        if window is not None and (not isinstance(window, int) or isinstance(window, bool) or window < 1):
            raise ValueError(f"window must be a positive integer or None, got {window!r}")
        self.memory, self.scope, self.window = memory, scope, window
        self._target, self._scope_args = _bind(memory, scope)

    @property
    def messages(self) -> list[BaseMessage]:  # type: ignore[override]
        conversation = self._target.short_term.get_conversation(*self._scope_args, limit=self.window)
        if conversation is None:
            return []
        return [_FROM_ROLE[m.role](content=m.content, id=m.id) for m in conversation.messages if m.role in _FROM_ROLE]

    def add_messages(self, messages: Sequence[BaseMessage]) -> None:
        rows = []
        for message in messages:
            if message.type == "tool":
                continue
            if message.type not in _TO_ROLE:
                raise ValueError(f"cannot store a message of type {message.type!r}")
            text = _text(message.content)
            if text:
                rows.append({"role": _TO_ROLE[message.type], "content": text})
        if rows:
            self._target.remember(*self._scope_args, rows)

    def clear(self) -> None:
        self._target.forget(*self._scope_args)


class MemoryRetriever(BaseRetriever):
    """Memory as a LangChain retriever: the assembled context, one document per line
    (`mode="context"`), or search hits, one document per hit (`mode="search"`)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    memory: Any
    scope: Scope | SessionContext
    mode: Literal["context", "search"] = "context"
    k: int = 5
    token_budget: int | None = None

    @model_validator(mode="after")
    def _synchronous(self) -> MemoryRetriever:
        _check(self.memory, "MemoryRetriever")
        _bind(self.memory, self.scope)
        return self

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        target, args = _bind(self.memory, self.scope)
        if self.mode == "search":
            result = target.search(query, *args, k=self.k)
            return [Document(id=hit.id, page_content=render_hit(hit), metadata={"kind": hit.kind, "legs": list(hit.legs)})
                    for hit in result.hits]
        ctx = target.context(query, *args, self.token_budget)
        return [Document(page_content=line.text,
                         metadata={"section": section.name, "kind": line.kind, "sources": list(line.sources)})
                for section in ctx.sections for line in section.lines]


def _runner(memory: Any, scope: Scope | SessionContext, name: str, read: str, token_budget: int | None) -> Any:
    def run(**arguments: Any) -> str:
        result = call_tool_sync(memory, scope, name, arguments, read=read, token_budget=token_budget)
        return json.dumps(result, ensure_ascii=False)

    return run


def memory_tools(memory: SyncMemoryAPI, scope: Scope | SessionContext, *, include: Sequence[str] | None = None,
                 read: str = "user", token_budget: int | None = None) -> list[BaseTool]:
    """The memory tools (`neo4j_agent_memory.tools`) as LangChain tools over a bound scope.
    Each returns its result as JSON text; a model's mistake comes back as `{"error": ...}`.
    `include=None` is the core's default list for this memory; the names are checked by the
    core's `default_tools`, which refuses a tool the memory cannot serve."""
    _check(memory, "memory_tools")
    _bind(memory, scope)
    return [
        StructuredTool(
            name=name,
            description=TOOL_SPECS[name]["description"],
            args_schema=json.loads(json.dumps(TOOL_SPECS[name]["parameters"])),
            func=_runner(memory, scope, name, read, token_budget),
        )
        for name in default_tools(memory, include)
    ]
