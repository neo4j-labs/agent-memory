"""`memory.short_term`: conversations and their messages (moved from `neo4j_agent_memory.memory`)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Sequence

from neo4j_agent_memory._local_policy import (
    ArgumentTarget, GeneratedFields, check_message, local_messages, local_read, local_unsupported, local_write,
)
from neo4j_agent_memory import config, keys
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.checks import check_count
from neo4j_agent_memory.errors import ScopeError
from neo4j_agent_memory.models import Conversation, Message, SearchResult, encode_json
from neo4j_agent_memory.namespaces._args import _aware, _conversation
from neo4j_agent_memory.namespaces._conversations import ConversationOwner, check_agent
from neo4j_agent_memory.namespaces._ids import id_text
from neo4j_agent_memory.scope import Scope, _SessionScope

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory


# The roles a message may have, as `config.MESSAGE_ROLES` names them (for the roles settings).
MESSAGE_ROLES = frozenset(config.MESSAGE_ROLES)


@dataclass(frozen=True)
class _NewMessage:
    """One message to add, checked: what add_message() takes, and what add_messages() reads from
    each mapping."""

    role: str
    content: str
    metadata: Mapping[str, Any] | None
    created_at: datetime | None
    after_step_id: str | None
    token_count: int | None
    id: Any  # the caller's id: a string, or what the caller gave (a falsy one: make one)



def _new_message(
    role: str, content: str, metadata: Mapping[str, Any] | None, created_at: datetime | None, id: Any, id_name: str,
    after_step_id: str | None = None, token_count: int | None = None,
) -> _NewMessage:
    """One message checked, in the order the checks have always run."""
    if role not in MESSAGE_ROLES:
        raise ValueError(f"role must be one of {sorted(MESSAGE_ROLES)}, got {role!r}")
    if not isinstance(content, str):
        raise TypeError(f"content must be a string, got {type(content).__name__}")
    _aware(created_at, "created_at")
    if isinstance(id, str) and id:
        id_text(id, id_name)
    elif id and isinstance(id, Iterable):  # bytes, a list, a tuple, a set or a mapping: no store keeps it as given
        raise TypeError(f"{id_name} must be a string, got {type(id).__name__}")
    return _NewMessage(role, content, metadata, created_at, after_step_id, token_count, id)


def _message_of(message: Mapping[str, Any]) -> _NewMessage:
    """One of add_messages()'s mappings: `role` and `content` are required (a KeyError without
    them); the rest optional."""
    return _new_message(message["role"], message["content"], message.get("metadata"), message.get("created_at"),
                        message.get("id"), "id", message.get("after_step_id"), message.get("token_count"))


def _not_written(ids: Sequence[str], conversation_id: str) -> ScopeError:
    return ScopeError(
        f"messages {list(ids)} were not written to conversation {conversation_id}: the conversation or "
        "a message id belongs to another scope"
    )


class ShortTermMemory:
    """Conversations and their messages."""

    def __init__(self, memory: Memory) -> None:
        self._m = memory

    @local_write(defaults=GeneratedFields(id="message_id", time="created_at"), target=ArgumentTarget("Message", "message_id"), check=check_message)
    async def add_message(
        self,
        scope: Scope,
        role: str,
        content: str,
        *,
        metadata: Mapping[str, Any] | None = None,
        created_at: datetime | None = None,
        message_id: str | None = None,
        session_id: str | None = None,
        after_step_id: str | None = None,
        token_count: int | None = None,
    ) -> Message:
        """Add one message, creating the conversation on first use.

        `created_at` is when it was said (now by default). `session_id` is
        recorded on a new conversation as its lookup key. As `add_messages`, a message id
        another conversation holds is refused before anything is written, and the message
        re-sent with its id has its content and metadata replaced.
        """
        conversation_id = self._target(scope)
        message = _new_message(role, content, metadata, created_at, message_id, "message_id", after_step_id, token_count)
        return (await self._add(scope, conversation_id, [message], session_id))[0]

    @local_messages
    async def add_messages(
        self, scope: Scope, messages: Sequence[Mapping[str, Any]], *, session_id: str | None = None
    ) -> list[Message]:
        """Add messages in order, in one write. Each is a mapping with `role`
        and `content`, and optionally `metadata`, `created_at` and `id`.

        All or nothing: when the conversation, or a message id of the batch, belongs to another
        conversation or scope, ScopeError is raised before anything is written (and before the
        messages are embedded), naming the clashing ids. A message re-sent with the same id in the
        same conversation keeps its place and processing status and has its content and metadata
        replaced; within one batch, the last message with an id is the one stored."""
        return await self._add_messages(scope, messages, session_id)

    async def _add_messages(self, scope: Scope, messages: Sequence[Mapping[str, Any]],
                            session_id: str | None = None) -> list[Message]:
        conversation_id = self._target(scope)
        return await self._add(scope, conversation_id, [_message_of(m) for m in messages], session_id)

    def _target(self, scope: Scope) -> str:
        """The conversation messages are added to; refused on a read-only Memory."""
        self._m._writable()
        scope._check_write(self._m.config)
        return _conversation(scope)

    async def _add(
        self, scope: Scope, conversation_id: str, messages: Sequence[_NewMessage], session_id: str | None
    ) -> list[Message]:
        """Write checked messages in one batch: refused before the embedding and the write when the
        conversation or an id is another's (`_refuse_held`)."""
        if any(m.after_step_id is not None or m.token_count is not None for m in messages):
            if not self._m.config.agents.enabled:
                from neo4j_agent_memory.errors import ConfigError
                raise ConfigError("after_step_id and token_count require agents.enabled")
            from neo4j_agent_memory.namespaces.runs import validate_messages
            await validate_messages(self._m, scope, messages)
        earliest = min((m.created_at for m in messages if m.created_at is not None), default=None)
        async with self._m._scoped_write(scope, earliest) as commit:
            if not messages:
                return []
            now = self._m._now()
            rows = []
            for offset, message in enumerate(messages):
                props = {"role": message.role, "content": message.content,
                         "metadata": encode_json(dict(message.metadata or {}))}
                if message.after_step_id is not None:
                    props["afterStepId"] = message.after_step_id
                if message.token_count is not None:
                    props["tokenCount"] = message.token_count
                # Set only on first write, so a redelivered message keeps its place and status.
                create = {"ingestedAt": now, "extractionStatus": "pending"}
                if message.created_at is not None:
                    props["createdAt"] = message.created_at
                else:
                    create["createdAt"] = now
                rows.append({"id": message.id or keys.new_id(), "offset": offset, "props": props, "createProps": create})
            ids = [row["id"] for row in rows]
            if isinstance(scope, _SessionScope):
                session_id = scope._session.session_id
            params = {**scope.params(), "sessionId": session_id, "now": now, "messages": rows, "ids": ids}
            lock = f"conversation:{conversation_id}"  # one writer of its indexes at a time
            async with self._m._serial(lock):  # the refusal, before the embedding and the write
                await self._refuse_held(scope, conversation_id, ids)
            # Embedded outside the lock, so writers to one conversation do not wait on each other's embedder.
            for row, vector in zip(rows, await self._m._embed([row["props"]["content"] for row in rows])):
                if vector is not None:
                    row["props"]["embedding"] = vector
            async with self._m._serial(lock):
                # The check again, in the write's own statement: MESSAGES_WRITE writes nothing when, while
                # the batch was embedded, another writer took one of its ids or the conversation, and the
                # read back then raises. That refusal comes after the embedding, which is then spent.
                statement = Q.MESSAGES_WRITE
                if self._m.config.agents.enabled:
                    statement = Q.MESSAGES_WRITE_AGENT
                    params["agentId"] = scope.agent_id or ""
                await commit([(statement, params)])
                stored = {row["id"]: row for row in await self._m._read(Q.MESSAGES_BY_ID, {**scope.params(), "ids": ids})}
            missing = [i for i in ids if i not in stored or stored[i]["conversationId"] != conversation_id]
            if missing:  # another writer took the conversation or an id since the read; MESSAGES_WRITE wrote nothing
                raise _not_written(missing, conversation_id)
            return [Message.from_row(stored[i]) for i in ids]

    async def _refuse_held(self, scope: Scope, conversation_id: str, ids: Sequence[str]) -> None:
        """Before the write: ScopeError when the conversation is another scope's, or when another
        conversation's message holds an id of the batch (naming those ids)."""
        held = (await self._m._read(Q.MESSAGE_IDS_ELSEWHERE, {"conversationId": conversation_id, "ids": list(ids)}))[0]
        if ConversationOwner.of(held).foreign_to(scope):
            raise _not_written(ids, conversation_id)
        if held["ids"]:
            elsewhere = set(held["ids"])
            clashing = [i for i in dict.fromkeys(ids) if i in elsewhere]
            raise ScopeError(f"messages {clashing} belong to another conversation or scope; nothing was written")

    @local_read
    async def get_conversation(self, scope: Scope, *, limit: int | None = None) -> Conversation | None:
        """The scope's conversation with its messages in order, or None.
        With `limit`, the most recent `limit` messages."""
        params = scope.params()
        _conversation(scope)
        if limit is None:
            query, messages_params = Q.CONVERSATION_MESSAGES, params
        else:
            check_count(limit, "limit", minimum=0)
            query, messages_params = Q.CONVERSATION_RECENT_MESSAGES, {**params, "limit": limit}
        reader = self._m._reader(scope, ("message",))
        rows = await self._m._read_scope(scope, lambda: reader._read(Q.CONVERSATION_GET, params), hidden=[])
        if not rows:
            return None
        messages = await reader._read(query, messages_params)
        judged = await self._judgements([rows[0]["id"]])
        return Conversation.from_row(rows[0], tuple(Message.from_row(row) for row in messages), judged.get(rows[0]["id"]))

    @local_read
    async def list_sessions(self, scope: Scope, *, limit: int = 100) -> list[Conversation]:
        """The user's conversations, newest first, with message counts and no messages. The
        scope's conversation is ignored: every conversation of the scope's user is listed."""
        check_count(limit, "limit", minimum=0)
        rows = await self._m._read_scoped(scope, Q.CONVERSATIONS_LIST, {**scope.params(), "limit": limit})
        judged = await self._judgements([row["id"] for row in rows])
        return [Conversation.from_row(row, (), judged.get(row["id"])) for row in rows]

    async def _judgements(self, ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        """ADR 0147: the current judged outcomes of these conversations (already read in scope), read
        only while `outcome.conversations` is on, so that with it off nothing more is sent."""
        config = self._m.config.outcome
        result = {}
        if config.conversations and ids:
            rows = await self._m._read(Q.CONVERSATION_JUDGEMENTS, {"ids": list(ids), "roles": list(config.roles)})
            result = {row["id"]: row for row in rows if row["current"]}
        if self._m.config.agents.enabled and ids:
            from neo4j_agent_memory.namespaces.verdicts import choose, history

            for cid, verdicts in (await history(self._m, ids)).items():
                if verdict := choose(verdicts):
                    result.setdefault(cid, {})["effectiveVerdict"] = verdict.value
        return result

    @local_read
    async def search_messages(
        self, scope: Scope, query: str, *, limit: int = 10, threshold: float | None = None
    ) -> SearchResult:
        return await self._m._search("message", query, scope, limit=limit, threshold=threshold)

    @local_write(deletes=True)
    async def delete_message(self, scope: Scope, message_id: str, *, reason: str = "user_request", by: str | None = None) -> bool:
        """Delete one of the scope's messages and what was derived only from it; True if the
        message existed in the scope and is now deleted, False (and nothing sent) otherwise.

        Whatever the configuration says (ADR 0123): the statements and property facts a stage
        drew from it and from no other message, the rules grounded only in it, the observations
        listing only it and the reflections drawn only from those go too; an item that also rests
        on another message stays and loses its link to this one. The entities it mentions stay
        (ADR 0078 rejected) with their `mentionCount` recounted, its id leaves the relations'
        `sourceMessages`, `validUntil` and retention's superseded states are repaired, the stage
        cursors' counts are corrected, and the user's analysis records go so that the next flush
        computes the graph analytics again. The deletion and any reflection input version
        update share a transaction under the flush lock.

        It is not an erasure of what the message said: an entity's description and aliases, a
        relation (kept with an empty `sourceMessages` when this was its only source), and an item
        that also rests on another message can still carry it."""
        self._m._writable()
        from neo4j_agent_memory import forgetting
        from neo4j_agent_memory._erase_levels import across_levels
        from neo4j_agent_memory._write_batch import CommitCondition, WriteOutcome
        forgetting.actor(scope, by, reason)
        find_params: dict[str, Any] = {**scope.params(), "messageId": message_id}
        # Check the run's agent only after finding the message in this user's conversation.
        check_run = scope.agent_id and scope.conversation_id
        admission = replace(scope, conversation_id=None) if check_run else scope
        async with self._m._flush_lock(), self._m._scoped_write(admission) as commit:
            while True:
                found = await self._m._read(Q.DELETE_MESSAGE_FIND, find_params)
                if not found:
                    return False
                if check_run:
                    await check_agent(self._m._read, scope, Q.CONVERSATION_AGENT, scope.params())
                context = await forgetting.deletion_context(self._m, scope, reason, by)
                row = found[0]
                params = {**find_params, "conversationId": row["conversationId"], "messageIndex": row["index"],
                          "conversationFound": True, **await self._drawn_summaries(scope, row)}
                batches = await across_levels(
                    self._m, scope, context, message_id, summaries=tuple(params["drawnSummaries"]),
                )
                ops = await forgetting.message_deletion(
                    self._m, scope, params, context, [op for batch in batches for op in batch],
                    touch_inputs=bool(row["summarySources"]),
                )
                condition = (CommitCondition((Q.REFLECTION_INPUT_GUARD, {
                    "conversationId": row["conversationId"], "inputVersion": row["inputVersion"], "sliceId": row["slice"],
                }), WriteOutcome.PRECONDITION_FAILED) if row["inputVersion"] is not None else None)
                if await commit(ops, condition=condition):
                    break
            buffer = self._m._retrievals
            if buffer is not None and scope.user_id in buffer:  # a deleted id is never written by a later flush
                buffer[scope.user_id]["ids"].pop(message_id, None)
        return True

    async def _drawn_summaries(self, scope: Scope, row: Mapping[str, Any]) -> dict[str, list[str]]:
        """The summaries `delete_message` deletes (ADR 0123): the
        observations listing only the message, the conversation reflections whose every source
        observation is one of those, and the user-level reflections whose every target goes."""
        observations = sorted({i for i in row["drawn"] or () if i})
        reflections: list[str] = []
        user_reflections: list[str] = []
        if observations:
            params = {**scope.params(), "conversationId": row["conversationId"]}
            rows = await self._m._read(Q.DELETE_MESSAGE_REFLECTIONS, {**params, "drawnObservations": observations})
            reflections = [row["id"] for row in rows]
            gone = set(observations) | set(reflections)
            rows = await self._m._read(Q.DELETE_MESSAGE_USER_REFLECTIONS, {**params, "ids": sorted(gone)})
            targets = {r["id"]: {t for t in r["targets"] or () if t} for r in rows}
            changed = True
            while changed:  # a recurring reflection drawn only from periods that go
                changed = False
                for rid, ts in targets.items():
                    if rid not in gone and ts and ts <= gone:
                        gone.add(rid)
                        user_reflections.append(rid)
                        changed = True
        summaries = sorted({*observations, *reflections, *user_reflections})
        return {"drawnObservations": observations, "drawnReflections": sorted(reflections),
                "drawnUserReflections": sorted(user_reflections), "drawnSummaries": summaries}

    @local_unsupported
    async def clear_session(self, scope: Scope) -> None:
        """Delete the scope's conversation and everything recorded in it."""
        _conversation(scope)
        await self._m.forget(scope)
