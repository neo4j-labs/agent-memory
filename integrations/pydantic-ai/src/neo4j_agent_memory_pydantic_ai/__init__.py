"""Pydantic AI over any neo4j-agent-memory `MemoryAPI`: history, memory tools, the memory
context (at the framework's user authority by default), and a run's tool calls as a
reasoning trace (ADR 0128).

The caller binds a scope or session directly or through the run's dependencies.
A model chooses only a tool's arguments. See README.md.
"""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
import itertools
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from pydantic_ai import RunContext, Tool
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import ApprovalRequired, CallDeferred, ToolFailedError, ToolRetryError
from pydantic_ai.messages import (Authority, ModelMessage, ModelRequest, ModelResponse, SystemPromptPart, TextPart,
                                  ToolCallPart, ToolReturnPart, UserPromptPart)
from pydantic_ai.toolsets import FunctionToolset

from neo4j_agent_memory.api import MemoryAPI, _bind
from neo4j_agent_memory.scope import Scope, SessionContext
from neo4j_agent_memory.tools import TOOL_SPECS, call_tool, default_tools

__all__ = ["MemoryCapability", "load_history", "memory_toolset", "save_messages"]

_Binding = Scope | SessionContext
logger = logging.getLogger("neo4j_agent_memory_pydantic_ai")
_MARK = "neo4j_agent_memory"  # key in a loaded message's metadata, which the framework never sends to a model
_IDS = uuid.UUID("6f1d2c8e-3b0a-5e4f-9a7d-2c1b0e8f4a6d")  # namespace of the stored messages' derived ids
_OUTCOME_CHARS = 500


def _check(memory: Any, who: str) -> None:
    if not inspect.iscoroutinefunction(getattr(memory, "remember", None)):
        raise TypeError(f"{who} needs an asynchronous memory (MemoryAPI), such as neo4j_agent_memory.Memory")


def _text(content: Any) -> str:
    """A prompt's text: a string as it is, else its string items joined by newlines."""
    return content if isinstance(content, str) else "\n".join(c for c in content or () if isinstance(c, str))


def _clip(text: str, limit: int = _OUTCOME_CHARS) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _rows(message: ModelMessage) -> list[dict[str, Any]]:
    """The stored messages one framework message becomes, each
    with its part's position as `place`."""
    if isinstance(message, ModelResponse):
        text = "\n".join(p.content for p in message.parts if isinstance(p, TextPart) and p.content)
        calls = [{"tool_name": p.tool_name, "args": p.args_as_dict(), "tool_call_id": p.tool_call_id}
                 for p in message.parts if type(p) is ToolCallPart]
        meta = {"tool_calls": calls} if calls else {}
        return [{"place": 0, "role": "assistant", "content": text, "metadata": meta}] if text or calls else []
    rows = []
    for place, part in enumerate(message.parts):
        if isinstance(part, SystemPromptPart):
            row = {"role": "system", "content": part.content}
        elif isinstance(part, UserPromptPart) and _text(part.content):
            row = {"role": "user", "content": _text(part.content)}
        elif type(part) is ToolReturnPart:
            row = {"role": "tool", "content": part.model_response_str(wrap_if_error=False), "metadata": {
                "tool_name": part.tool_name, "tool_call_id": part.tool_call_id, "outcome": part.outcome}}
        else:
            continue
        rows.append({"place": place, **row})
    return rows


async def save_messages(memory: MemoryAPI, scope: _Binding, messages: Sequence[ModelMessage]) -> int:
    """Store a run's messages in the scope's conversation, in one `remember` call; returns
    how many stored messages were written. Messages `load_history` returned are skipped,
    and a run's messages saved again land on the same ids, so nothing is stored twice."""
    _check(memory, "save_messages")
    target, args = _bind(memory, scope)
    ids = Scope(scope.user_id, scope.session_id) if isinstance(scope, SessionContext) else scope
    if ids.conversation_id is None:
        raise ValueError("save_messages needs a Scope with a conversation_id")
    rows: list[dict[str, Any]] = []
    places: dict[str, itertools.count[int]] = {}
    for message in messages:
        if _MARK in (message.metadata or {}):
            continue
        run = message.run_id
        place = next(places.setdefault(run, itertools.count())) if run else None
        for row in _rows(message):
            key = f"{ids.user_id}\x1f{ids.workspace_id}\x1f{ids.conversation_id}\x1f{run}\x1f{place}\x1f{row.pop('place')}"
            rows.append({"id": str(uuid.uuid5(_IDS, key)) if run else str(uuid.uuid4()), **row})
    if rows:
        await target.remember(*args, rows)
    return len(rows)


async def load_history(memory: MemoryAPI, scope: _Binding, *, limit: int | None = None) -> list[ModelMessage]:
    """The scope's conversation as Pydantic AI messages, for `agent.run(message_history=...)`."""
    _check(memory, "load_history")
    target, args = _bind(memory, scope)
    conversation = await target.short_term.get_conversation(*args, limit=limit)
    history: list[ModelMessage] = []
    for m in conversation.messages if conversation is not None else ():
        meta = getattr(m, "metadata", None) or {}  # ADR 0129: read as optional
        if meta.get("source") == "memory_remember":
            continue
        if m.role == "assistant":
            parts: list[Any] = [TextPart(m.content)] if m.content else []
            parts += [ToolCallPart(c["tool_name"], c.get("args") or {}, tool_call_id=c["tool_call_id"])
                      for c in meta.get("tool_calls") or ()]
            history.append(ModelResponse(parts, timestamp=m.created_at, metadata={_MARK: {"message_ids": [m.id]}}))
            continue
        if m.role == "tool" and meta.get("tool_call_id"):
            part: Any = ToolReturnPart(meta.get("tool_name") or "", m.content, meta["tool_call_id"],
                                       outcome=meta.get("outcome") or "success", timestamp=m.created_at)
        elif m.role in ("user", "system"):
            part = (UserPromptPart if m.role == "user" else SystemPromptPart)(m.content, timestamp=m.created_at)
        else:
            continue
        last = history[-1] if history else None
        if isinstance(last, ModelRequest):
            last.parts = [*last.parts, part]
            last.metadata[_MARK]["message_ids"].append(m.id)  # type: ignore[index]
        else:
            history.append(ModelRequest([part], timestamp=m.created_at, metadata={_MARK: {"message_ids": [m.id]}}))
    return history


def _scope_of(scope: _Binding | Callable[[Any], _Binding], deps: Any) -> _Binding:
    chosen = scope if isinstance(scope, _Binding) else scope(deps)
    if not isinstance(chosen, _Binding):
        raise TypeError(f"the scope function must return a Scope or SessionContext, got {type(chosen).__name__}")
    return chosen


def memory_toolset(memory: MemoryAPI, scope: _Binding | Callable[[Any], _Binding], *, include: Sequence[str] | None = None,
                   read: str = "user", token_budget: int | None = None) -> FunctionToolset[Any]:
    """The memory tools (`neo4j_agent_memory.tools`) as a Pydantic AI toolset over a bound
    scope, or a function of the run's dependencies returning one. Each returns the core's
    result dict; a model's mistake comes back as `{"error": ...}`. `include=None` is the core's
    default list for this memory; a tool the memory cannot serve is refused here."""
    _check(memory, "memory_toolset")
    if isinstance(scope, SessionContext):
        _bind(memory, scope)
    names = default_tools(memory, include)

    def runner(name: str) -> Callable[..., Any]:
        async def run(ctx: RunContext[Any], **arguments: Any) -> dict[str, Any]:
            return await call_tool(memory, _scope_of(scope, ctx.deps), name, arguments, read=read, token_budget=token_budget)
        return run

    return FunctionToolset([
        Tool.from_schema(runner(name), name=name, description=TOOL_SPECS[name]["description"],
                         json_schema=json.loads(json.dumps(TOOL_SPECS[name]["parameters"])), takes_ctx=True)
        for name in names
    ])


def _jsonable(value: Any) -> Any:
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        dump = getattr(value, "model_dump", None)
        return dump(mode="json") if callable(dump) else repr(value)


def _describe(error: BaseException) -> str:
    return _clip(f"{type(error).__name__}: {error}")


def _status(error: BaseException) -> str:
    if isinstance(error, (CallDeferred, ApprovalRequired)):
        return "pending"
    if isinstance(error, (ToolRetryError, ToolFailedError)):
        return "failure"
    if isinstance(error, asyncio.CancelledError):
        return "cancelled"
    return "timeout" if isinstance(error, TimeoutError) else "error"


@dataclass
class MemoryCapability(AbstractCapability[Any]):
    """Memory for a Pydantic AI agent: `memory.context()` given to each run, the
    memory tools, the run's new messages stored, and its tool calls recorded as a trace.
    Load the history with `load_history` and pass it as `message_history=`. After a run, a
    failure to store or trace is logged (`strict=False`, the default) or raised.

    The default authority gives memory to the model as user data (ADR 0128).
    `"operator"` gives it as instructions in the application's voice."""

    memory: Any
    scope: _Binding | Callable[[Any], _Binding]
    tools: Sequence[str] | None = None  # None: the default list for this memory
    read: str = "user"
    token_budget: int | None = None
    context: bool = True
    store: bool = True
    trace: bool = True
    strict: bool = False
    authority: Authority = "user"  # the framework's own field (AbstractCapability.authority), set per instance
    _calls: list[tuple[int, dict[str, Any]]] = field(default_factory=list, init=False, repr=False)
    _seq: Any = field(default_factory=itertools.count, init=False, repr=False)
    _instructions: str | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        _check(self.memory, "MemoryCapability")
        if isinstance(self.scope, SessionContext):
            _bind(self.memory, self.scope)
        if self.read not in ("user", "conversation"):
            raise ValueError(f"read must be 'user' or 'conversation', got {self.read!r}")
        if self.authority not in ("operator", "user", "none"):
            raise ValueError(f"authority must be 'operator', 'user' or 'none', got {self.authority!r}")

    async def for_run(self, ctx: RunContext[Any]) -> MemoryCapability:
        # Use one binding for context, tools, stored messages and traces, even if deps change.
        return dataclasses.replace(self, scope=_scope_of(self.scope, ctx.deps))

    def get_toolset(self) -> Any:
        if self.tools is not None and not self.tools:  # () offers no tools; None is the default list
            return None
        return memory_toolset(self.memory, self.scope, include=self.tools, read=self.read, token_budget=self.token_budget)

    def get_instructions(self) -> Any:
        if not self.context:
            return None

        async def instructions(ctx: RunContext[Any]) -> str:
            if self._instructions is None:  # asked for before every request; read once per run
                prompt, scope = _text(ctx.prompt), _scope_of(self.scope, ctx.deps)
                target, args = _bind(self.memory, scope, user_read=self.read == "user")
                self._instructions = (await target.context(prompt, *args, self.token_budget)).text if prompt else ""
            return self._instructions
        return instructions

    async def wrap_tool_execute(self, ctx: RunContext[Any], *, call: Any, tool_def: Any, args: Any, handler: Any) -> Any:
        if not self.trace:
            return await handler(args)
        seq, started = next(self._seq), time.perf_counter()
        record: dict[str, Any] = {"name": call.tool_name, "arguments": _jsonable(dict(args)), "result": None,
                                  "status": "success", "error": None}
        try:
            result = await handler(args)
            record["result"] = _jsonable(result)
            return result
        except BaseException as error:
            record.update(status=_status(error), error=_describe(error))
            raise
        finally:
            record["duration_ms"] = round((time.perf_counter() - started) * 1000)
            self._calls.append((seq, record))

    async def wrap_run(self, ctx: RunContext[Any], *, handler: Any) -> Any:
        scope = _scope_of(self.scope, ctx.deps)
        _bind(self.memory, scope)
        if (self.store or self.trace) and isinstance(scope, Scope) and scope.conversation_id is None:
            raise ValueError("MemoryCapability stores and traces into a conversation: give a Scope with a conversation_id")
        try:
            result = await handler()
        except BaseException as error:
            await self._after(ctx, scope, None, error)
            raise
        await self._after(ctx, scope, result, None)
        return result

    async def _after(self, ctx: RunContext[Any], scope: _Binding, result: Any, error: BaseException | None) -> None:
        try:
            if self.store and result is not None:
                await save_messages(self.memory, scope, result.new_messages())
            if self.trace:
                target, args = _bind(self.memory, scope)
                reasoning = target.reasoning
                trace = await reasoning.start_trace(*args, _text(ctx.prompt) or "agent run")
                for _, call in sorted(self._calls, key=lambda item: item[0]):
                    step = await reasoning.add_step(*args, trace.id)
                    await reasoning.record_tool_call(*args, step.id, call["name"], call["arguments"], result=call["result"],
                                                     status=call["status"], duration_ms=call["duration_ms"], error=call["error"])
                output = getattr(result, "output", None)
                if error is not None:
                    outcome: str | None = _describe(error)
                else:
                    outcome = _clip(output) if isinstance(output, str) else None
                await reasoning.complete_trace(*args, trace.id, outcome=outcome, success=False if error is not None else None)
        except Exception as failure:
            if not self.strict:
                logger.warning("storing the run in conversation %s failed: %s: %s",
                               scope.session_id if isinstance(scope, SessionContext) else scope.conversation_id,
                               type(failure).__name__, failure)
            elif error is not None:
                error.add_note(f"storing the run failed: {type(failure).__name__}: {failure}")
            else:
                raise
