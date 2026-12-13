"""Doubles for the core's tests and both framework adapters' suites: stand-ins for any
implementation of the `neo4j_agent_memory.api` protocols, and a constant embedder.

The stand-ins implement only the ten calls of the protocols and return `SimpleNamespace`
objects with only the attributes the protocol promises (and a message's optional
`metadata`, ADR 0129), so a caller that reads anything else fails. They import only the
standard library and `neo4j_agent_memory`, so the adapters' test environments, which install
the core but not this repository's test suite, can import this file: their conftest adds
this directory to `sys.path`.
"""

from __future__ import annotations

import functools
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any

from neo4j_agent_memory.errors import NotFoundError


class UnitEmbedder:
    """Every text on the first axis of `dimensions`: a memory with an embedder, for tests that
    need one and no similarity."""

    def __init__(self, dimensions: int = 8) -> None:
        self.dimensions = dimensions

    def embed_query(self, text: str) -> list[float]:
        return [1.0] + [0.0] * (self.dimensions - 1)


# --- Stand-ins for any implementation of the protocol ---------------------------------------


def _ns(**fields: Any) -> SimpleNamespace:
    return SimpleNamespace(**fields)


def _words(text: str) -> set[str]:
    """The double's one rule for matching: the lower-case words of `text`, edge punctuation off."""
    return {word.lower().strip("?.,$") for word in text.split()}


class _StandInState:
    def __init__(self, metadata: bool = True) -> None:
        self.metadata = metadata  # False: messages with only ADR 0109's attributes (ADR 0129: optional)
        self.messages: dict[tuple[str, str], list[SimpleNamespace]] = {}
        self.traces: dict[str, tuple[str, str]] = {}  # trace id -> (user, conversation)
        self.tasks: dict[str, str] = {}  # trace id -> task
        self.steps: dict[str, str] = {}  # step id -> trace id
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []
        self.counter = 0

    def next_id(self, prefix: str) -> str:
        self.counter += 1
        return f"{prefix}-{self.counter}"

    def remember(self, scope: Any, messages: Any) -> list[SimpleNamespace]:
        """Each message with the caller's `id` when it gives one (a message whose id is already
        stored is not stored again), and its `metadata` unless the double was made without it."""
        held = self.messages.setdefault((scope.user_id, scope.conversation_id), [])
        stored = []
        for message in messages:
            if "id" in message and any(m.id == message["id"] for m in held):
                continue
            item = _ns(id=message.get("id") or self.next_id("m"), role=message["role"], content=message["content"],
                       created_at=datetime(2026, 11, 27, tzinfo=timezone.utc))
            if self.metadata:
                item.metadata = dict(message.get("metadata") or {})
            stored.append(item)
        held.extend(stored)
        return stored

    def search(self, query: str, scope: Any, k: int) -> SimpleNamespace:
        words = _words(query)
        found = [m for (user, conversation), ms in self.messages.items() if user == scope.user_id
                 and (scope.conversation_id is None or conversation == scope.conversation_id) for m in ms
                 if words & _words(m.content)]
        hits = tuple(_ns(kind="message", id=m.id, item=m, scores={"fulltext": 1.0}, legs=("fulltext",)) for m in found[:k])
        legs = (_ns(kind="message", leg="fulltext", status="ran", reason=None, hits=len(hits)),
                _ns(kind="fact", leg="fulltext", status="skipped", reason="no statement layer", hits=0))
        return _ns(hits=hits, legs=legs)

    def context(self, query: str, scope: Any) -> SimpleNamespace:
        result = self.search(query, scope, 10)
        lines = tuple(_ns(text=f"{h.item.role}: {h.item.content}", sources=(h.id,), kind="message", whole=True)
                      for h in result.hits)
        sections = (_ns(name="messages", lines=lines),) if lines else ()
        text = "\n\n".join(line.text for line in lines)
        return _ns(text=text, sections=sections, legs=result.legs, tokens=len(text) // 4, token_budget=None)

    def recall_traces(self, task: str, scope: Any, k: int) -> SimpleNamespace:
        """Started traces of the scope's user sharing a word with `task`, as an SDK with no
        vector search might answer: its vector leg skipped, with the reason it gives."""
        words = _words(task)
        found = [(trace_id, self.tasks[trace_id]) for trace_id, (user, _) in self.traces.items()
                 if user == scope.user_id and words & _words(self.tasks[trace_id])][:k]
        lines = tuple(_ns(text=f"Past run: {text}", sources=(trace_id,), kind="trace", whole=True) for trace_id, text in found)
        sections = (_ns(name="traces", lines=lines),) if lines else ()
        legs = (_ns(kind="trace", leg="vector", status="skipped", reason="no trace search", hits=0),)
        text = "\n\n".join(line.text for line in lines)
        return _ns(text=text, sections=sections, legs=legs, tokens=len(text) // 4, token_budget=None)

    def forget(self, scope: Any) -> None:
        for key in [key for key in self.messages if key[0] == scope.user_id
                    and (scope.conversation_id is None or key[1] == scope.conversation_id)]:
            del self.messages[key]

    def conversation(self, scope: Any, limit: Any) -> Any:
        messages = self.messages.get((scope.user_id, scope.conversation_id))
        if messages is None:
            return None
        return _ns(id=scope.conversation_id, messages=tuple(messages[-limit:] if limit else messages))

    def start_trace(self, scope: Any, task: str, given: dict[str, Any]) -> SimpleNamespace:
        """A trace with the caller's id when it gives one (the double keeps no replay rule).
        `given` is every keyword argument the call carried, recorded as passed."""
        trace_id = given["trace_id"] or self.next_id("t")
        self.traces[trace_id] = (scope.user_id, scope.conversation_id)
        self.tasks[trace_id] = task
        self.calls.append(("start_trace", (task,), given))
        return _ns(id=trace_id)

    def owned_trace(self, scope: Any, trace_id: str) -> None:
        if self.traces.get(trace_id, (None,))[0] != scope.user_id:
            raise NotFoundError(f"no trace {trace_id} in this scope")

    def add_step(self, scope: Any, trace_id: str, given: dict[str, Any]) -> SimpleNamespace:
        self.owned_trace(scope, trace_id)
        step_id = given["step_id"] or self.next_id("s")
        self.steps[step_id] = trace_id
        self.calls.append(("add_step", (trace_id,), given))
        return _ns(id=step_id, step_number=sum(1 for t in self.steps.values() if t == trace_id))

    def record_tool_call(self, scope: Any, step_id: str, tool_name: str, arguments: Any,
                         given: dict[str, Any]) -> SimpleNamespace:
        if step_id not in self.steps:
            raise NotFoundError(f"no step {step_id} in this scope")
        self.owned_trace(scope, self.steps[step_id])  # another user's step is refused, as by add_step
        self.calls.append(("record_tool_call", (tool_name, arguments), given))
        return _ns(id=given["tool_call_id"] or self.next_id("tc"))

    def complete_trace(self, scope: Any, trace_id: str, given: dict[str, Any]) -> SimpleNamespace:
        self.owned_trace(scope, trace_id)
        self.calls.append(("complete_trace", (trace_id,), given))
        return _ns(id=trace_id)


class SyncStandIn:
    """A synchronous implementation of the ten calls, and nothing else."""

    def __init__(self, *, metadata: bool = True) -> None:
        state = self.state = _StandInState(metadata)
        self.short_term = _SyncShortTerm(state)
        self.reasoning = _SyncReasoning(state)

    def remember(self, scope, messages):
        return self.state.remember(scope, messages)

    def search(self, query, scope, *, kinds=("message",), k=10, threshold=None):
        return self.state.search(query, scope, k)

    def context(self, query, scope, token_budget=None):
        return self.state.context(query, scope)

    def recall_traces(self, task, scope, k=3, char_budget=None):
        return self.state.recall_traces(task, scope, k)

    def forget(self, scope, *, reason="user_request", by=None):
        self.state.forget(scope)


class _SyncShortTerm:
    def __init__(self, state):
        self.state = state

    def get_conversation(self, scope, *, limit=None):
        return self.state.conversation(scope, limit)


class _SyncReasoning:
    """The four trace calls, with the protocol's signatures; every keyword argument a call carries
    reaches the state, which records it (`_StandInState.calls`), so a test can see what a caller
    passed through."""

    def __init__(self, state):
        self.state = state

    def start_trace(self, scope, task, *, session_id=None, trace_id=None, started_at=None):
        return self.state.start_trace(scope, task, {"session_id": session_id, "trace_id": trace_id,
                                                    "started_at": started_at})

    def add_step(self, scope, trace_id, *, thought=None, action=None, observation=None, step_id=None,
                 created_at=None, influenced=()):
        return self.state.add_step(scope, trace_id, {"thought": thought, "action": action, "observation": observation,
                                                     "step_id": step_id, "created_at": created_at,
                                                     **({"influenced": influenced} if influenced else {})})

    def record_tool_call(self, scope, step_id, tool_name, arguments, *, result=None, status="success",
                         duration_ms=None, error=None, tool_call_id=None, created_at=None):
        return self.state.record_tool_call(scope, step_id, tool_name, arguments, {
            "result": result, "status": status, "duration_ms": duration_ms, "error": error,
            "tool_call_id": tool_call_id, "created_at": created_at})

    def complete_trace(self, scope, trace_id, *, outcome=None, success=None, completed_at=None):
        return self.state.complete_trace(scope, trace_id, {"outcome": outcome, "success": success,
                                                           "completed_at": completed_at})


class AsyncStandIn:
    """The same ten calls, asynchronous."""

    def __init__(self, *, metadata: bool = True) -> None:
        state = self.state = _StandInState(metadata)
        self.short_term = _AsyncShortTerm(state)
        self.reasoning = _AsyncReasoning(state)

    async def remember(self, scope, messages):
        return self.state.remember(scope, messages)

    async def search(self, query, scope, *, kinds=("message",), k=10, threshold=None):
        return self.state.search(query, scope, k)

    async def context(self, query, scope, token_budget=None):
        return self.state.context(query, scope)

    async def recall_traces(self, task, scope, k=3, char_budget=None):
        return self.state.recall_traces(task, scope, k)

    async def forget(self, scope, *, reason="user_request", by=None):
        self.state.forget(scope)


class _AsyncShortTerm:
    def __init__(self, state):
        self.state = state

    async def get_conversation(self, scope, *, limit=None):
        return self.state.conversation(scope, limit)


def _awaitable(method):
    """`method` of `_SyncReasoning` as a coroutine method with the same signature."""

    @functools.wraps(method)
    async def call(self, *args, **kwargs):
        return method(self._sync, *args, **kwargs)

    return call


class _AsyncReasoning:
    """`_SyncReasoning`'s calls, asynchronous."""

    def __init__(self, state):
        self._sync = _SyncReasoning(state)

    start_trace = _awaitable(_SyncReasoning.start_trace)
    add_step = _awaitable(_SyncReasoning.add_step)
    record_tool_call = _awaitable(_SyncReasoning.record_tool_call)
    complete_trace = _awaitable(_SyncReasoning.complete_trace)
