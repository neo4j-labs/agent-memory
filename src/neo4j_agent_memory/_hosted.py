"""Hosted /v1 conversation routes and the adapter view over those routes.

The service owns conversation IDs, message IDs and timestamps. It has one
reasoning trace per conversation, and no operation to begin or complete it.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import json
import math
from typing import TYPE_CHECKING, Any, Mapping, Sequence
from urllib.parse import quote

from neo4j_agent_memory._quote import quote_block, quote_line
from neo4j_agent_memory.checks import check_count
from neo4j_agent_memory.context import _Budget
from neo4j_agent_memory.errors import RemoteError, ScopeError
from neo4j_agent_memory.model_calls import estimate_tokens
from neo4j_agent_memory.models import (
    Context, ContextLine, ContextSection, Conversation, Hit, LegReport, Message,
    SearchResult, Step, ToolCall, ToolCallStatus, Trace, decode_metadata,
)
from neo4j_agent_memory.scope import Scope, _literal_id

if TYPE_CHECKING:
    from neo4j_agent_memory.nams import MemoryClient

_PAGE = 200


def _segment(value: str) -> str:
    if not isinstance(value, str) or not value.strip() or value in (".", "..") or "/" in value or "\\" in value:
        raise ValueError("conversation_id must identify one conversation")
    return quote(value, safe="")


def _path(conversation_id: str) -> str:
    return "conversations/" + _segment(conversation_id)


def _present(**fields: Any) -> dict:
    return {k: v for k, v in fields.items() if v is not None}


def _rows(payload: Any, key: str) -> list[dict]:
    rows = payload.get(key) if isinstance(payload, dict) else payload
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise RemoteError(f"Invalid hosted {key} response")
    return rows


def _text(row: Any, field: str) -> str:
    if not isinstance(row, dict) or not isinstance(row.get(field), str) or (field == "id" and not row[field]):
        raise RemoteError(f"Invalid hosted {field} field")
    return row[field]


def _step_id(row: Any, conversation_id: str) -> str:
    identifier = _text(row, "id")
    if row.get("conversationId", conversation_id) != conversation_id:
        raise RemoteError("Step outside the requested conversation")
    return identifier


def _time(row: dict, field: str = "createdAt") -> datetime:
    # The hosted service omits timestamps from some create responses.
    if row.get(field) is None:
        return datetime.now(timezone.utc)
    try:
        return datetime.fromisoformat(_text(row, field))
    except ValueError:
        raise RemoteError(f"Invalid hosted {field} timestamp") from None


def _conversation(row: dict) -> Conversation:
    cid = _text(row, "id")
    return Conversation(cid, _time(row), session_id=cid, user_id=row.get("userId"), title=row.get("title"),
                        updated_at=_time(row, "updatedAt") if row.get("updatedAt") else None,
                        message_count=row.get("messageCount", 0))


def _message(row: dict, cid: str) -> Message:
    mid = _text(row, "id")
    if row.get("conversationId", cid) != cid:
        raise RemoteError("Message outside the requested conversation")
    try:
        metadata = decode_metadata(row.get("metadata"))
    except ValueError:
        raise RemoteError("Invalid hosted message metadata") from None
    return Message(mid, cid, _text(row, "role"), _text(row, "content"), _time(row),
                   metadata=metadata, user_id=row.get("userId"))


def _context(data: Any, cid: str, token_budget: int | None) -> Context:
    if not isinstance(data, dict):
        raise RemoteError("Invalid hosted context response")
    sections = []
    budget = _Budget(token_budget)
    for field, kind, title in (("reflections", "reflection", "Reflections"),
                               ("observations", "observation", "Observations"),
                               ("recentMessages", "message", "Recent messages")):
        lines = []
        for row in _rows(data.get(field, []), field):
            if row.get("conversationId", cid) != cid:
                raise RemoteError("Context outside the requested conversation")
            label = quote_line(_text(row, "role")) if kind == "message" else kind
            text = f"{label}: {quote_block(_text(row, 'content'))}"
            if not budget.fits(text):
                continue
            sources = (_text(row, "id"),) if row.get("id") else ()
            lines.append(ContextLine(text, sources, kind))
            budget.take(text)
        if lines:
            sections.append(ContextSection(title, tuple(lines)))
    rendered = "\n\n".join(section.text for section in sections)
    return Context(rendered, tuple(sections), (), estimate_tokens(rendered), token_budget)


class HostedShortTerm:
    def __init__(self, client: MemoryClient) -> None:
        self._request = client._request

    async def create_conversation(self, *, user_id: str | None = None, metadata: Mapping[str, Any] | None = None) -> Conversation:
        _literal_id(user_id)
        body = _present(userId=user_id, metadata=metadata)
        return _conversation(await self._request("POST", "conversations", json=body))

    async def list_conversations(self, *, user_id: str | None = None, limit: int = 100) -> list[Conversation]:
        _literal_id(user_id)
        check_count(limit, "limit", minimum=0)
        result = []
        cursor = None
        while len(result) < limit:
            params = _present(userId=user_id, limit=min(limit - len(result), _PAGE), cursor=cursor)
            data = await self._request("GET", "conversations", params=params)
            rows = _rows(data, "conversations")
            result.extend(_conversation(row) for row in rows)
            cursor = data.get("next_cursor") if isinstance(data, dict) else None
            if not rows or not cursor:
                break
        return result[:limit]

    async def get_conversation_metadata(self, conversation_id: str) -> dict[str, Any]:
        data = await self._request("GET", _path(conversation_id))
        if _text(data, "id") != conversation_id:
            raise RemoteError("Unexpected hosted conversation ID")
        return data

    async def delete_conversation(self, conversation_id: str) -> None:
        await self._request("DELETE", _path(conversation_id))

    async def get_conversation(self, conversation_id: str, *, limit: int | None = None) -> Conversation:
        check_count(limit, "limit", minimum=0, optional=True)
        header = await self.get_conversation_metadata(conversation_id)
        return await self._with_messages(header, limit)

    async def _with_messages(self, header: dict, limit: int | None) -> Conversation:
        conversation = _conversation(header)
        if limit == 0:
            return conversation
        count = min(limit, _PAGE) if limit is not None else _PAGE
        data = await self._request("GET", _path(conversation.id) + "/messages", params={"limit": count})
        messages = tuple(_message(row, conversation.id) for row in reversed(_rows(data, "messages")[:count]))
        return replace(conversation, messages=messages, message_count=header.get("messageCount", len(messages)))

    async def add_message(self, conversation_id: str, role: str, content: str) -> Message:
        data = await self._request("POST", _path(conversation_id) + "/messages", json={"role": role, "content": content})
        return _message(data, conversation_id)

    async def bulk_add_messages(self, conversation_id: str, messages: Sequence[Mapping[str, Any]]) -> list[Message]:
        check_count(len(messages), "messages", minimum=0, maximum=100)
        if not messages:
            return []
        body = [{"role": m["role"], "content": m["content"]} for m in messages]
        data = await self._request("POST", _path(conversation_id) + "/messages/bulk", json={"messages": body})
        rows = _rows(data, "messages")
        if len(rows) != len(body):
            raise RemoteError("Hosted message count does not match the submitted batch")
        return [_message(row, conversation_id) for row in rows]

    async def search_messages(self, query: str, *, conversation_id: str, limit: int = 10,
                              threshold: float | None = None) -> list[Message]:
        check_count(limit, "limit")
        return (await self._search(query, conversation_id, limit, threshold)).items()

    async def _search(self, query: str, cid: str, k: int, threshold: float | None) -> SearchResult:
        data = await self._request("POST", _path(cid) + "/search", json={"query": query, "limit": k})
        leg = "vector" if isinstance(data, dict) and data.get("searchType") == "vector" else "fulltext"
        hits = []
        removed = 0
        for rank, row in enumerate(_rows(data, "messages")[:k], 1):
            message = _message(row, cid)
            score = row.get("score") if leg == "vector" else 1 / rank
            if score is not None and (type(score) not in (float, int) or not math.isfinite(score)):
                raise RemoteError("Invalid hosted message score")
            if leg == "vector" and threshold is not None and score is not None and score < threshold:
                removed += 1
                continue
            hits.append(Hit("message", message.id, message, {leg: score} if score is not None else {}))
        report = LegReport("message", leg, "ran", len(hits), thresholded=removed)
        return SearchResult(tuple(hits), (report,))

    async def get_context(self, conversation_id: str, *, token_budget: int | None = None) -> Context:
        check_count(token_budget, "token_budget", minimum=0, optional=True)
        data = await self._request("GET", _path(conversation_id) + "/context")
        return _context(data, conversation_id, token_budget)


def _payload(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, allow_nan=False)


class HostedReasoning:
    def __init__(self, client: MemoryClient) -> None:
        self._request = client._request

    async def _step_ids(self, conversation_id: str) -> set[str]:
        trace = await self._request("GET", "reasoning/trace/" + _segment(conversation_id))
        return {_step_id(row, conversation_id) for row in _rows(trace, "steps")}

    async def record_step(self, conversation_id: str, *, reasoning: str, action_taken: str,
                          result: str | None = None) -> Step:
        body = _present(conversationId=conversation_id, reasoning=reasoning, actionTaken=action_taken, result=result)
        row = await self._request("POST", "reasoning/steps", json=body)
        sid = _step_id(row, conversation_id)
        return Step(sid, conversation_id, row.get("stepNumber", 0), _time(row), reasoning, action_taken, result)

    async def record_tool_call(self, step_id: str, tool_name: str, arguments: Any, *, result: Any = None,
                               status: ToolCallStatus | str = "success", duration_ms: int | None = None) -> ToolCall:
        body = _present(stepId=step_id, toolName=tool_name, input=_payload(arguments),
                        output=_payload(result) if result is not None else None, status=ToolCallStatus(status).value,
                        durationMs=duration_ms)
        row = await self._request("POST", "reasoning/tool-calls", json=body)
        tid = _text(row, "id")
        if row.get("stepId", step_id) != step_id:
            raise RemoteError("Tool call outside the requested step")
        return ToolCall(tid, step_id, tool_name, body["status"], _time(row), arguments, result, duration_ms)


async def _header(client: MemoryClient, scope: Scope) -> dict:
    """Do not silently discard a caller's narrower scope on a conversation-only route."""
    if not scope.conversation_id or scope.team_id is not None or scope.agent_id is not None or scope._wide:
        raise NotImplementedError("Hosted REST requires a conversation scope without agent or team filters")
    header = await client.short_term.get_conversation_metadata(scope.conversation_id)
    if (header.get("userId") or "") != scope.user_id:
        raise ScopeError("Hosted conversation belongs to another user")
    if scope.workspace_id is not None and header.get("workspaceId") != scope.workspace_id:
        raise ScopeError("Hosted conversation belongs to another workspace")
    return header


class _ScopedShortTerm:
    def __init__(self, client: MemoryClient) -> None:
        self._client = client

    async def get_conversation(self, scope: Scope, *, limit: int | None = None) -> Conversation:
        check_count(limit, "limit", minimum=0, optional=True)
        return await self._client.short_term._with_messages(await _header(self._client, scope), limit)


class _ScopedReasoning:
    def __init__(self, client: MemoryClient) -> None:
        self._client = client

    async def start_trace(self, scope: Scope, task: str, *, session_id: str | None = None,
                          trace_id: str | None = None, started_at: datetime | None = None) -> Trace:
        raise NotImplementedError("Hosted REST has no start_trace route")

    async def complete_trace(self, scope: Scope, trace_id: str, *, outcome: str | None = None,
                             success: bool | None = None, completed_at: datetime | None = None) -> Trace:
        raise NotImplementedError("Hosted REST has no complete_trace route")

    async def add_step(self, scope: Scope, trace_id: str, *, thought: str | None = None, action: str | None = None,
                       observation: str | None = None, step_id: str | None = None, created_at: datetime | None = None,
                       influenced: Sequence[str] = ()) -> Step:
        if trace_id != scope.conversation_id or step_id is not None or created_at is not None or influenced:
            raise NotImplementedError("Hosted REST records steps under the conversation ID with service-assigned fields")
        await _header(self._client, scope)
        return await self._client.reasoning.record_step(trace_id, reasoning=thought or " ", action_taken=action or " ",
                                                        result=observation)

    async def record_tool_call(self, scope: Scope, step_id: str, tool_name: str, arguments: Any, *,
                               result: Any = None, status: ToolCallStatus | str = "success", duration_ms: int | None = None,
                               error: str | None = None, tool_call_id: str | None = None,
                               created_at: datetime | None = None) -> ToolCall:
        if error is not None or tool_call_id is not None or created_at is not None:
            raise NotImplementedError("Hosted REST cannot set error, tool_call_id or created_at")
        header = await _header(self._client, scope)
        cid = header["id"]
        if step_id not in await self._client.reasoning._step_ids(cid):
            raise ScopeError("No such step in the hosted conversation")
        return await self._client.reasoning.record_tool_call(step_id, tool_name, arguments, result=result,
                                                            status=status, duration_ms=duration_ms)


class HostedAPI:
    """Async MemoryAPI view. Only the service's conversation-scoped operations are available."""

    def __init__(self, client: MemoryClient) -> None:
        self._client = client
        self.short_term = _ScopedShortTerm(client)
        self.reasoning = _ScopedReasoning(client)

    async def close(self) -> None:
        await self._client.close()

    async def remember(self, scope: Scope, messages: Sequence[Mapping[str, Any]]) -> list[Message]:
        header = await _header(self._client, scope)
        return await self._client.short_term.bulk_add_messages(header["id"], messages)

    async def search(self, query: str, scope: Scope, *, kinds: Sequence[str] = ("message",), k: int = 10,
                     threshold: float | None = None) -> SearchResult:
        check_count(k, "k")
        if tuple(kinds) != ("message",):
            raise NotImplementedError("Hosted conversation search supports only the message kind")
        header = await _header(self._client, scope)
        return await self._client.short_term._search(query, header["id"], k, threshold)

    async def context(self, query: str, scope: Scope, token_budget: int | None = None) -> Context:
        # GET /context supplies the same three sections for every query.
        header = await _header(self._client, scope)
        return await self._client.short_term.get_context(header["id"], token_budget=token_budget)

    async def recall_traces(self, task: str, scope: Scope, k: int = 3, char_budget: int | None = None) -> Context:
        raise NotImplementedError("Hosted REST has no recall_traces route")

    async def forget(self, scope: Scope, *, reason: str = "user_request", by: str | None = None) -> None:
        if reason != "user_request" or by is not None:
            raise NotImplementedError("Hosted conversation deletion has no reason or by fields")
        header = await _header(self._client, scope)
        await self._client.short_term.delete_conversation(header["id"])
