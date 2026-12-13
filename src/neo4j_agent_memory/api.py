"""The `MemoryAPI` protocol a framework adapter programs against (ADR 0109).

Ten calls: `remember`, `search`, `context`, `recall_traces`, `forget`,
`short_term.get_conversation`, and the four trace calls of `reasoning`. Each has exactly the core's name,
parameters and return type, so the core's `Memory` satisfies `MemoryAPI` and a
`neo4j_agent_memory.sync.SyncMemory` over it satisfies `SyncMemoryAPI`, with no
adapter code. A hosted SDK's client satisfies them too when it implements every one of
these calls with the same name, parameters and return type.

A protocol caller reads only these attributes of what comes back, so an
implementation may return its own objects that have them:

    Message        id, role, content, created_at; metadata, read as optional:
                   getattr(message, "metadata", None) or {} (ADR 0129)
    Conversation   id, messages
    SearchResult   hits, legs            (not skipped(): filter legs on status)
    Hit            kind, id, item, scores, legs
    LegReport      kind, leg, status, reason, hits
    Context        text, sections, legs, tokens, token_budget
    ContextSection name, lines
    ContextLine    text, sources, kind, whole
    Trace          id
    Step           id, step_number
    ToolCall       id

and of the memory object itself, one optional read: `embedder`, read as
getattr(memory, "embedder", <absent>); `None` says the memory has no embedder, and
absent means it cannot tell. `neo4j_agent_memory.tools.default_tools` reads it to leave
out the tools that need an embedder; no other protocol caller reads it.

The four trace calls take the caller's own ids and times as keyword arguments, `None` by
default: a call that gives an id the scope already holds with the same values returns the
stored record and writes nothing, and one with other values raises `IdConflictError`.

This module imports nothing beyond the standard library and the core's `scope`
and `models`, and `neo4j_agent_memory/__init__.py` does not import it.
"""

from __future__ import annotations

import inspect
from datetime import datetime
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

from neo4j_agent_memory.models import Context, Conversation, Message, SearchResult, Step, ToolCall, ToolCallStatus, Trace
from neo4j_agent_memory.scope import Scope, SessionContext

__all__ = [
    "MemoryAPI",
    "ReasoningAPI",
    "ShortTermAPI",
    "SyncMemoryAPI",
    "SyncReasoningAPI",
    "SyncShortTermAPI",
]


# --- Async ---------------------------------------------------------------------------


@runtime_checkable
class ShortTermAPI(Protocol):
    async def get_conversation(self, scope: Scope, *, limit: int | None = None) -> Conversation | None: ...


@runtime_checkable
class ReasoningAPI(Protocol):
    async def start_trace(
        self,
        scope: Scope,
        task: str,
        *,
        session_id: str | None = None,
        trace_id: str | None = None,
        started_at: datetime | None = None,
    ) -> Trace: ...

    async def add_step(
        self,
        scope: Scope,
        trace_id: str,
        *,
        thought: str | None = None,
        action: str | None = None,
        observation: str | None = None,
        step_id: str | None = None,
        created_at: datetime | None = None,
        influenced: Sequence[str] = (),
    ) -> Step: ...

    async def record_tool_call(
        self,
        scope: Scope,
        step_id: str,
        tool_name: str,
        arguments: Any,
        *,
        result: Any = None,
        status: ToolCallStatus | str = "success",
        duration_ms: int | None = None,
        error: str | None = None,
        tool_call_id: str | None = None,
        created_at: datetime | None = None,
    ) -> ToolCall: ...

    async def complete_trace(
        self,
        scope: Scope,
        trace_id: str,
        *,
        outcome: str | None = None,
        success: bool | None = None,
        completed_at: datetime | None = None,
    ) -> Trace: ...


@runtime_checkable
class MemoryAPI(Protocol):
    short_term: ShortTermAPI
    reasoning: ReasoningAPI

    async def remember(self, scope: Scope, messages: Sequence[Mapping[str, Any]]) -> list[Message]: ...

    # `kinds` has an ellipsis default on purpose: the protocol does not fix the default kinds.
    async def search(
        self,
        query: str,
        scope: Scope,
        *,
        kinds: Sequence[str] = ...,  # type: ignore[assignment]
        k: int = 10,
        threshold: float | None = None,
    ) -> SearchResult: ...

    async def context(self, query: str, scope: Scope, token_budget: int | None = None) -> Context: ...

    async def recall_traces(self, task: str, scope: Scope, k: int = 3, char_budget: int | None = None) -> Context: ...

    async def forget(self, scope: Scope, *, reason: str = "user_request", by: str | None = None) -> None: ...


# --- Sync: the same calls, what neo4j_agent_memory.sync.SyncMemory satisfies -------------


@runtime_checkable
class SyncShortTermAPI(Protocol):
    def get_conversation(self, scope: Scope, *, limit: int | None = None) -> Conversation | None: ...


@runtime_checkable
class SyncReasoningAPI(Protocol):
    def start_trace(
        self,
        scope: Scope,
        task: str,
        *,
        session_id: str | None = None,
        trace_id: str | None = None,
        started_at: datetime | None = None,
    ) -> Trace: ...

    def add_step(
        self,
        scope: Scope,
        trace_id: str,
        *,
        thought: str | None = None,
        action: str | None = None,
        observation: str | None = None,
        step_id: str | None = None,
        created_at: datetime | None = None,
        influenced: Sequence[str] = (),
    ) -> Step: ...

    def record_tool_call(
        self,
        scope: Scope,
        step_id: str,
        tool_name: str,
        arguments: Any,
        *,
        result: Any = None,
        status: ToolCallStatus | str = "success",
        duration_ms: int | None = None,
        error: str | None = None,
        tool_call_id: str | None = None,
        created_at: datetime | None = None,
    ) -> ToolCall: ...

    def complete_trace(
        self,
        scope: Scope,
        trace_id: str,
        *,
        outcome: str | None = None,
        success: bool | None = None,
        completed_at: datetime | None = None,
    ) -> Trace: ...


@runtime_checkable
class SyncMemoryAPI(Protocol):
    short_term: SyncShortTermAPI
    reasoning: SyncReasoningAPI

    def remember(self, scope: Scope, messages: Sequence[Mapping[str, Any]]) -> list[Message]: ...

    def search(
        self,
        query: str,
        scope: Scope,
        *,
        kinds: Sequence[str] = ...,  # type: ignore[assignment]
        k: int = 10,
        threshold: float | None = None,
    ) -> SearchResult: ...

    def context(self, query: str, scope: Scope, token_budget: int | None = None) -> Context: ...

    def recall_traces(self, task: str, scope: Scope, k: int = 3, char_budget: int | None = None) -> Context: ...

    def forget(self, scope: Scope, *, reason: str = "user_request", by: str | None = None) -> None: ...


# --- Telling the two apart ------------------------------------------------------------
#
# A structural isinstance() cannot tell the async Memory from SyncMemory: their methods
# have the same names. These look at whether `search` is a coroutine function.


def _is_async(fn: Any) -> bool:
    return inspect.iscoroutinefunction(fn) or inspect.iscoroutinefunction(getattr(fn, "__func__", None))


def _require_sync(obj: Any, who: str) -> None:
    search = getattr(obj, "search", None)
    if search is None or not callable(search) or _is_async(search):
        raise TypeError(f"{who} needs a synchronous memory: wrap the async Memory in neo4j_agent_memory.sync.SyncMemory")


def _require_async(obj: Any, who: str) -> None:
    search = getattr(obj, "search", None)
    if search is None or not _is_async(search):
        raise TypeError(
            f"{who} needs an asynchronous memory, such as neo4j_agent_memory.Memory; "
            "for a SyncMemory, use the synchronous form"
        )


def _session(memory: Any, context: SessionContext) -> Any:
    """Keep sessions optional on protocol implementations. Never fall back to a raw scope."""
    bind = getattr(memory, "session", None)
    if not callable(bind):
        raise TypeError("a SessionContext requires a memory with a session() method")
    return bind(context)


def _bind(memory: Any, scope: Scope | SessionContext, *, user_read: bool = False) -> tuple[Any, tuple[Scope, ...]]:
    """The target and positional scope arguments for tools and both adapters.

    Protocol calls keep their Scope. On the delegated path, reads across conversations
    still go through the session and the target accepts no scope argument.
    """
    if isinstance(scope, SessionContext):
        session = _session(memory, scope)
        return (session._user_reads if user_read else session), ()
    if user_read and not scope._wide:
        scope = Scope(scope.user_id, workspace_id=scope.workspace_id, agent_id=scope.agent_id, team_id=scope.team_id)
    return memory, (scope,)
