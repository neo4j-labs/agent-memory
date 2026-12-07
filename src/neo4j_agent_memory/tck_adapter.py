"""The compliance kit's BaseAdapter over Memory.

Needs the `tck` extra (the kit, github.com/neo4j-labs/agent-memory-tck); the
core never imports this module. The kit has no notion of a user, so every
call runs in one user's scope (`user_id`, "tck" by default). A kit session is
a conversation: its id is derived from the user and the session id, and the
session id is stored on the conversation as `sessionId`.

`conformance/README.md` has the commands that run the kit's tiers with this
adapter on Neo4j and on embedded Relate.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from tck.adapters.base_adapter import (
    BaseAdapter,
    TCKConversation,
    TCKEntity,
    TCKFact,
    TCKMessage,
    TCKPreference,
    TCKReasoningStep,
    TCKReasoningTrace,
    TCKRelationship,
    TCKSessionInfo,
    TCKToolCall,
    TCKToolStats,
    ToolCallStatus,
)
from tck.fixtures.mocks import MockEmbedder

from neo4j_agent_memory.keys import derived_id
from neo4j_agent_memory.memory import Memory
from neo4j_agent_memory.models import Entity, Message, Step, ToolCall, Trace
from neo4j_agent_memory.scope import Scope


class KitMockEmbedder:
    """The kit's deterministic MockEmbedder (1536 dimensions by default) in
    the neo4j-graphrag Embedder shape."""

    def __init__(self, dimensions: int = 1536) -> None:
        self._mock = MockEmbedder(dimensions)

    def embed_query(self, text: str) -> list[float]:
        return asyncio.run(self._mock.embed(text))

    async def async_embed_query(self, text: str) -> list[float]:
        return await self._mock.embed(text)


class MemoryAdapter(BaseAdapter):
    """Bronze, Silver and Gold over one Memory. Platinum is not implemented."""

    def __init__(self, memory: Memory, *, user_id: str = "tck") -> None:
        self.memory = memory
        self.scope = Scope(user_id)

    def session_scope(self, session_id: str) -> Scope:
        return Scope(self.scope.user_id, conversation_id=self.conversation_id(session_id))

    def conversation_id(self, session_id: str) -> str:
        return derived_id("tck-session", self.scope.user_id, session_id)

    # --- Lifecycle ---

    async def setup(self) -> None:
        await self.memory.setup()

    async def teardown(self) -> None:
        await self.memory.close()

    async def clear_all_data(self) -> None:
        await self.memory.forget(self.scope)

    # --- Short-term memory ---

    async def add_message(
        self, session_id: str, role: str, content: str, *, metadata: dict[str, Any] | None = None
    ) -> TCKMessage:
        message = await self.memory.short_term.add_message(
            self.session_scope(session_id), role, content, metadata=metadata, session_id=session_id
        )
        return _message(message)

    async def get_conversation(self, session_id: str, *, limit: int | None = None) -> TCKConversation:
        conversation = await self.memory.short_term.get_conversation(self.session_scope(session_id), limit=limit)
        if conversation is None:
            # The kit wants an empty conversation, not None, for an unknown session.
            return TCKConversation(
                id=UUID(self.conversation_id(session_id)), session_id=session_id, created_at=datetime.now(timezone.utc)
            )
        return TCKConversation(
            id=UUID(conversation.id),
            session_id=conversation.session_id or session_id,
            messages=[_message(m) for m in conversation.messages],
            title=conversation.title,
            created_at=conversation.created_at,
            updated_at=conversation.updated_at,
        )

    async def search_messages(
        self, query: str, *, session_id: str | None = None, limit: int = 10, threshold: float = 0.7
    ) -> list[TCKMessage]:
        scope = self.session_scope(session_id) if session_id is not None else self.scope
        result = await self.memory.short_term.search_messages(scope, query, limit=limit, threshold=threshold)
        return [_message(m) for m in result.items()]

    async def list_sessions(self, *, limit: int = 100) -> list[TCKSessionInfo]:
        return [
            TCKSessionInfo(
                session_id=c.session_id or c.id,
                message_count=c.message_count,
                created_at=c.created_at,
                updated_at=c.updated_at,
            )
            for c in await self.memory.short_term.list_sessions(self.scope, limit=limit)
        ]

    async def delete_message(self, message_id: UUID) -> bool:
        return await self.memory.short_term.delete_message(self.scope, str(message_id))

    async def clear_session(self, session_id: str) -> None:
        await self.memory.short_term.clear_session(self.session_scope(session_id))

    # --- Long-term memory ---

    async def add_entity(self, name: str, entity_type: str, *, description: str | None = None) -> TCKEntity:
        return _entity(await self.memory.long_term.add_entity(self.scope, name, entity_type, description=description))

    async def add_preference(self, category: str, preference: str, *, context: str | None = None) -> TCKPreference:
        p = await self.memory.long_term.add_preference(self.scope, category, preference, context=context)
        return TCKPreference(id=UUID(p.id), category=p.category, preference=p.preference, context=p.context)

    async def add_fact(self, subject: str, predicate: str, obj: str) -> TCKFact:
        f = await self.memory.long_term.add_fact(self.scope, subject, predicate, obj)
        return TCKFact(id=UUID(f.id), subject=f.subject, predicate=f.predicate, object=f.object)

    async def search_entities(self, query: str, *, limit: int = 10) -> list[TCKEntity]:
        result = await self.memory.long_term.search_entities(self.scope, query, limit=limit)
        return [_entity(e) for e in result.items()]

    async def search_preferences(
        self, query: str, *, category: str | None = None, limit: int = 10
    ) -> list[TCKPreference]:
        result = await self.memory.long_term.search_preferences(self.scope, query, category=category, limit=limit)
        return [
            TCKPreference(id=UUID(p.id), category=p.category, preference=p.preference, context=p.context)
            for p in result.items()
        ]

    async def get_entity_by_name(self, name: str) -> TCKEntity | None:
        entity = await self.memory.long_term.get_entity_by_name(self.scope, name)
        return _entity(entity) if entity else None

    async def get_related_entities(
        self, entity_id: UUID, *, relationship_type: str | None = None, depth: int = 1
    ) -> list[TCKEntity]:
        related = await self.memory.long_term.get_related_entities(
            self.scope, str(entity_id), relationship_type=relationship_type, depth=depth
        )
        return [_entity(e) for e in related]

    # --- Reasoning memory ---

    async def start_trace(self, session_id: str, task: str) -> TCKReasoningTrace:
        trace = await self.memory.reasoning.start_trace(self.session_scope(session_id), task, session_id=session_id)
        return _trace(trace)

    async def add_step(
        self,
        trace_id: UUID,
        *,
        thought: str | None = None,
        action: str | None = None,
        observation: str | None = None,
    ) -> TCKReasoningStep:
        step = await self.memory.reasoning.add_step(
            self.scope, str(trace_id), thought=thought, action=action, observation=observation
        )
        return _step(step)

    async def record_tool_call(
        self,
        step_id: UUID,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        result: Any = None,
        status: ToolCallStatus = ToolCallStatus.SUCCESS,
        duration_ms: int | None = None,
        error: str | None = None,
    ) -> TCKToolCall:
        call = await self.memory.reasoning.record_tool_call(
            self.scope,
            str(step_id),
            tool_name,
            arguments,
            result=result,
            status=ToolCallStatus(status).value,
            duration_ms=duration_ms,
            error=error,
        )
        return _tool_call(call)

    async def complete_trace(
        self, trace_id: UUID, *, outcome: str | None = None, success: bool | None = None
    ) -> TCKReasoningTrace:
        trace = await self.memory.reasoning.complete_trace(self.scope, str(trace_id), outcome=outcome, success=success)
        return _trace(trace)

    async def get_trace_with_steps(self, trace_id: UUID) -> TCKReasoningTrace | None:
        trace = await self.memory.reasoning.get_trace_with_steps(self.scope, str(trace_id))
        return _trace(trace) if trace else None

    async def list_traces(self, *, session_id: str | None = None, limit: int = 100) -> list[TCKReasoningTrace]:
        scope = self.session_scope(session_id) if session_id is not None else self.scope
        return [_trace(t) for t in await self.memory.reasoning.list_traces(scope, limit=limit)]

    async def get_tool_stats(self, tool_name: str | None = None) -> list[TCKToolStats]:
        return [
            TCKToolStats(
                name=s.name,
                total_calls=s.total_calls,
                successful_calls=s.successful_calls,
                failed_calls=s.failed_calls,
                success_rate=s.success_rate,
                avg_duration_ms=s.avg_duration_ms,
            )
            for s in await self.memory.reasoning.get_tool_stats(self.scope, tool_name)
        ]

    # --- Gold ---

    async def add_relationship(
        self,
        source_id: UUID,
        target_id: UUID,
        relationship_type: str,
        *,
        properties: dict[str, Any] | None = None,
    ) -> TCKRelationship:
        rel = await self.memory.long_term.add_relationship(
            self.scope, str(source_id), str(target_id), relationship_type, properties=properties
        )
        return TCKRelationship(
            id=UUID(rel.id),
            source_id=UUID(rel.source_id),
            target_id=UUID(rel.target_id),
            relationship_type=rel.name,
            properties=rel.properties,
        )

    async def merge_duplicate_entities(
        self, source_id: UUID, target_id: UUID, *, canonical_name: str | None = None
    ) -> TCKEntity:
        entity = await self.memory.long_term.merge_duplicate_entities(
            self.scope, str(source_id), str(target_id), canonical_name=canonical_name
        )
        return _entity(entity)

    async def get_similar_traces(
        self, task: str, *, limit: int = 5, success_only: bool = True
    ) -> list[TCKReasoningTrace]:
        result = await self.memory.reasoning.get_similar_traces(
            self.scope, task, limit=limit, success_only=success_only
        )
        return [_trace(t) for t in result.items()]


def _message(m: Message) -> TCKMessage:
    return TCKMessage(id=UUID(m.id), role=m.role, content=m.content, timestamp=m.created_at, metadata=m.metadata)


def _entity(e: Entity) -> TCKEntity:
    return TCKEntity(
        id=UUID(e.id),
        name=e.name,
        type=e.type,
        description=e.description,
        canonical_name=e.canonical_name,
        created_at=e.created_at,
    )


def _tool_call(c: ToolCall) -> TCKToolCall:
    arguments = c.arguments if isinstance(c.arguments, dict) else {"value": c.arguments}
    return TCKToolCall(
        id=UUID(c.id),
        tool_name=c.tool_name,
        arguments=arguments if c.arguments is not None else {},
        result=c.result,
        status=ToolCallStatus(c.status),
        duration_ms=c.duration_ms,
        error=c.error,
    )


def _step(s: Step) -> TCKReasoningStep:
    return TCKReasoningStep(
        id=UUID(s.id),
        trace_id=UUID(s.trace_id),
        step_number=s.step_number,
        thought=s.thought,
        action=s.action,
        observation=s.observation,
        tool_calls=[_tool_call(c) for c in s.tool_calls],
    )


def _trace(t: Trace) -> TCKReasoningTrace:
    return TCKReasoningTrace(
        id=UUID(t.id),
        session_id=t.session_id or t.conversation_id,
        task=t.task,
        steps=[_step(s) for s in t.steps],
        outcome=t.outcome,
        success=t.success,
        started_at=t.started_at,
        completed_at=t.completed_at,
    )
