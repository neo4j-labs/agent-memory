"""Conversation ownership for the writes that name a conversation (ADR 0248): whether the scope's
conversation is another scope's, and the statement that creates it on first use."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Mapping

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.errors import ScopeError
from neo4j_agent_memory.namespaces._ids import Read
from neo4j_agent_memory.scope import Scope, _SessionScope

Op = tuple[str, Mapping[str, Any]]


@dataclass(frozen=True)
class ConversationOwner:
    """What `queries.CONVERSATION_OWNER` (and MESSAGE_IDS_ELSEWHERE) found for the scope's
    conversation: whether it exists, and its user (None for a shared conversation)."""

    found: bool
    owner: str | None

    @classmethod
    def of(cls, row: Mapping[str, Any]) -> ConversationOwner:
        return cls(bool(row["found"]), row["owner"])

    def foreign_to(self, scope: Scope) -> bool:
        """Whether the conversation exists and is not the scope's user's."""
        return self.found and self.owner != scope.params()["userId"]


def refuse_foreign(owner: ConversationOwner, scope: Scope) -> None:
    if owner.foreign_to(scope):
        raise ScopeError(f"conversation {scope.conversation_id} belongs to another scope")


async def refuse_foreign_conversation(read: Read, scope: Scope) -> None:
    """ScopeError, before anything is embedded or written, when the scope's conversation (which
    it must have) is another scope's."""
    found = await read(Q.CONVERSATION_OWNER, {"conversationId": scope.conversation_id})
    refuse_foreign(ConversationOwner.of(found[0]), scope)


async def check_agent(read: Read, scope: Scope, statement: str, params: Mapping[str, Any]) -> None:
    """An agentless call joins a run. A named agent must already own that run."""
    if scope.agent_id:
        rows = await read(statement, params)
        if rows and rows[0]["agentId"] != scope.agent_id:
            raise ScopeError("the conversation belongs to another agent")


async def ensure_conversation(read: Read, scope: Scope, now: datetime, *, agents: bool = False) -> list[Op]:
    """The statement that creates the scope's conversation on first use, to send in the write's
    transaction; none for a scope without a conversation. Raises ScopeError, before anything is
    written, when the conversation is another scope's."""
    if scope.conversation_id is None:
        return []
    await refuse_foreign_conversation(read, scope)
    statement = Q.SESSION_CONVERSATION_ENSURE if isinstance(scope, _SessionScope) else Q.CONVERSATION_ENSURE
    params = {**scope.params(), "now": now}
    if agents:
        statement = Q.SESSION_CONVERSATION_ENSURE_AGENT if isinstance(scope, _SessionScope) else Q.CONVERSATION_ENSURE_AGENT
        params["agentId"] = scope.agent_id or ""
    return [(statement, params)]
