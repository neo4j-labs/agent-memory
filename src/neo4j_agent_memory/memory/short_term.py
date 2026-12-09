"""Short-term memory for conversations and messages."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from enum import Enum
from typing import TYPE_CHECKING, Any, Literal, cast
from uuid import UUID, uuid4

from pydantic import BaseModel, Field

from neo4j_agent_memory.core.exceptions import NotSupportedError
from neo4j_agent_memory.core.memory import BaseMemory, MemoryEntry
from neo4j_agent_memory.core.protocols import ShortTermProtocol
from neo4j_agent_memory.extraction.base import ExtractedEntity, ExtractionResult
from neo4j_agent_memory.graph import queries
from neo4j_agent_memory.graph.query_builder import (
    build_add_ontology_label_query,
    build_create_entity_query,
)

logger = logging.getLogger(__name__)


def _llm_summarizer(
    provider: LLMProvider,
    *,
    max_tokens: int = 500,
    temperature: float = 0.0,
) -> Callable[[str], Awaitable[str]]:
    """Build an async summarizer callable backed by an :class:`LLMProvider`.

    The returned callable matches the ``summarizer`` parameter shape of
    :meth:`ShortTermMemory.get_conversation_summary` — it accepts the
    transcript string and returns a summary string.

    Used internally by :meth:`get_conversation_summary` when no explicit
    ``summarizer`` is passed and ``default_llm_provider`` is configured.
    Exposed at module scope so user code can build the same summarizer
    around any Provider instance.

    Args:
        provider: An :class:`LLMProvider` to make the completion call.
        max_tokens: Soft upper bound on completion length.
        temperature: Sampling temperature (0.0 = deterministic).

    Returns:
        An async callable ``(transcript: str) -> str``.
    """
    from neo4j_agent_memory.llm.types import ChatMessage

    async def summarize(transcript: str) -> str:
        completion = await provider.complete(
            [
                ChatMessage(
                    role="system",
                    content=(
                        "You are a conversation summarizer. Produce a concise "
                        "summary capturing the key points, decisions, and "
                        "unresolved questions. No bullet lists, no headers."
                    ),
                ),
                ChatMessage(role="user", content=transcript),
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return completion.content.strip()

    return summarize


def _serialize_metadata(metadata: dict[str, Any] | None) -> str | None:
    """Serialize metadata dict to JSON string for Neo4j storage."""
    if metadata is None or metadata == {}:
        return None
    return json.dumps(metadata)


def _deserialize_metadata(metadata_str: str | None) -> dict[str, Any]:
    """Deserialize metadata from JSON string."""
    if metadata_str is None:
        return {}
    try:
        result: dict[str, Any] = json.loads(metadata_str)
        return result
    except (json.JSONDecodeError, TypeError):
        return {}


def _stored_entity_id(rows: Any, generated_id: str) -> str:
    """Return the id of the entity an extracted-entity MERGE wrote to.

    ``build_create_entity_query`` MERGEs on ``(name, type)`` and sets ``id``
    only ON CREATE, so when the entity already exists the freshly generated id
    names no node. Links and relations must use the id the query returned.
    Falls back to ``generated_id`` when the write returned no row.
    """
    if isinstance(rows, list) and rows:
        node = rows[0].get("e") if isinstance(rows[0], dict) else None
        stored = node.get("id") if isinstance(node, dict) else None
        if stored is not None:
            return str(stored)
    return generated_id


def _to_python_datetime(neo4j_datetime: Any) -> datetime:
    """Convert Neo4j DateTime to Python datetime."""
    if neo4j_datetime is None:
        return datetime.now(UTC)
    if isinstance(neo4j_datetime, datetime):
        return neo4j_datetime
    # Neo4j DateTime has to_native() method — cast because neo4j ships no stubs
    try:
        return cast(datetime, neo4j_datetime.to_native())
    except AttributeError:
        return datetime.now(UTC)


_SENTENCE_BOUNDARY_CHARS = ".!?\n"
_EVIDENCE_FALLBACK_CHARS = 200


def _sentence_window(content: str, start: int, end: int) -> str:
    """Expand ``content[start:end]`` outward to sentence boundaries.

    Walks backward from ``start`` to the nearest sentence-ending
    punctuation (or a newline) and forward from ``end`` to the next one,
    so the returned snippet reads as a full sentence (or run of
    sentences) around the given span rather than an arbitrary character
    slice. Pure and deterministic — no NLP or sentence tokenizer involved.

    Args:
        content: The text to slice.
        start: Start offset of the span to expand around.
        end: End offset (exclusive) of the span to expand around.

    Returns:
        The expanded, whitespace-trimmed snippet.
    """
    length = len(content)
    start = max(0, min(start, length))
    end = max(start, min(end, length))

    left = 0
    for i in range(start - 1, -1, -1):
        if content[i] in _SENTENCE_BOUNDARY_CHARS:
            left = i + 1
            break

    right = length
    for i in range(end, length):
        if content[i] in _SENTENCE_BOUNDARY_CHARS:
            right = i + 1
            break

    return content[left:right].strip()


def _relation_evidence(content: str | None, source_name: str, target_name: str) -> str | None:
    """Derive a deterministic evidence snippet for an extracted relation.

    When both ``source_name`` and ``target_name`` can be located in
    ``content`` (case-insensitive substring search), the evidence is the
    sentence window spanning both mentions (see :func:`_sentence_window`).
    Otherwise, falls back to the first 200 characters of ``content``, kept
    simple and deterministic rather than attempting sentence segmentation
    without a located span.

    Args:
        content: Source text the relation was extracted from (typically
            the triggering message content). ``None`` when no evidence
            source is available.
        source_name: Name of the relation's source entity.
        target_name: Name of the relation's target entity.

    Returns:
        The evidence snippet, or ``None`` when ``content`` is empty/absent.
    """
    if not content:
        return None

    lowered = content.lower()
    source_pos = lowered.find(source_name.lower())
    target_pos = lowered.find(target_name.lower())

    if source_pos != -1 and target_pos != -1:
        span_start = min(source_pos, target_pos)
        span_end = max(source_pos + len(source_name), target_pos + len(target_name))
        window = _sentence_window(content, span_start, span_end)
        if window:
            return window

    return content[:_EVIDENCE_FALLBACK_CHARS].strip() or None


def _extraction_stats(
    *,
    messages_processed: int = 0,
    entities_extracted: int = 0,
    entities_created: int = 0,
    entities_merged: int = 0,
    relations_extracted: int = 0,
) -> dict[str, int]:
    """Stats dict returned by :meth:`ShortTermMemory.extract_entities_from_session`.

    ``entities_extracted`` counts *mentions*, which is what the key has always
    meant and what callers still read. With ingest-time resolution on, several
    mentions routinely resolve onto one node, so the node counts are reported
    separately rather than folded into it.
    """
    return {
        "messages_processed": messages_processed,
        "entities_extracted": entities_extracted,
        "entities_created": entities_created,
        "entities_merged": entities_merged,
        "relations_extracted": relations_extracted,
    }


def _build_metadata_filter_clause_json(
    filters: dict[str, Any], param_prefix: str = "mf", metadata_prop: str = "m.metadata"
) -> tuple[str, dict[str, Any]]:
    """
    Build Cypher WHERE clause from metadata filters using JSON string matching.

    This version works without APOC by using string CONTAINS on the JSON metadata.
    Only supports simple equality filters for string values.

    Args:
        filters: Dictionary of filter conditions (only simple equality supported)
        param_prefix: Prefix for parameter names
        metadata_prop: Property path for the metadata JSON string

    Returns:
        Tuple of (WHERE clause string, parameters dict)
    """
    if not filters:
        return "", {}

    clauses = []
    params = {}

    for i, (key, value) in enumerate(filters.items()):
        param_name = f"{param_prefix}_{i}"

        if isinstance(value, dict):
            # Operator-based filters not supported without APOC
            # Fall back to simple equality if $eq operator
            if "$eq" in value:
                value = value["$eq"]
            else:
                # Skip unsupported operators
                continue

        if isinstance(value, str):
            # For string values, use CONTAINS on the JSON string
            # Match pattern like: "key": "value" or "key":"value"
            # Use a pattern that matches the JSON encoding
            json_pattern = f'"{key}": "{value}"'
            json_pattern_no_space = f'"{key}":"{value}"'
            params[param_name] = json_pattern
            params[f"{param_name}_alt"] = json_pattern_no_space
            clauses.append(
                f"({metadata_prop} CONTAINS ${param_name} OR {metadata_prop} CONTAINS ${param_name}_alt)"
            )
        elif isinstance(value, bool):
            # For boolean values
            json_pattern = f'"{key}": {str(value).lower()}'
            json_pattern_no_space = f'"{key}":{str(value).lower()}'
            params[param_name] = json_pattern
            params[f"{param_name}_alt"] = json_pattern_no_space
            clauses.append(
                f"({metadata_prop} CONTAINS ${param_name} OR {metadata_prop} CONTAINS ${param_name}_alt)"
            )
        elif isinstance(value, (int, float)):
            # For numeric values
            json_pattern = f'"{key}": {value}'
            json_pattern_no_space = f'"{key}":{value}'
            params[param_name] = json_pattern
            params[f"{param_name}_alt"] = json_pattern_no_space
            clauses.append(
                f"({metadata_prop} CONTAINS ${param_name} OR {metadata_prop} CONTAINS ${param_name}_alt)"
            )

    return " AND ".join(clauses) if clauses else "", params


def _build_metadata_filter_clause(
    filters: dict[str, Any], param_prefix: str = "mf", metadata_var: str = "md"
) -> tuple[str, dict[str, Any]]:
    """
    Build Cypher WHERE clause from metadata filters.

    Since metadata is stored as a JSON string, this function generates clauses
    that work with a pre-parsed metadata map variable (e.g., from apoc.convert.fromJsonMap).

    Supports:
    - Simple equality: {"key": "value"}
    - Comparison operators: {"key": {"$gt": 5}}
    - List membership: {"key": {"$in": [1, 2, 3]}}

    Args:
        filters: Dictionary of filter conditions
        param_prefix: Prefix for parameter names
        metadata_var: Variable name for the parsed metadata map

    Returns:
        Tuple of (WHERE clause string, parameters dict)
    """
    if not filters:
        return "", {}

    clauses = []
    params = {}

    for i, (key, value) in enumerate(filters.items()):
        param_name = f"{param_prefix}_{i}"

        if isinstance(value, dict):
            # Operator-based filter
            for op, op_value in value.items():
                op_param = f"{param_name}_{op.lstrip('$')}"
                params[op_param] = op_value

                if op == "$eq":
                    clauses.append(f"{metadata_var}.`{key}` = ${op_param}")
                elif op == "$ne":
                    clauses.append(f"{metadata_var}.`{key}` <> ${op_param}")
                elif op == "$gt":
                    clauses.append(f"{metadata_var}.`{key}` > ${op_param}")
                elif op == "$gte":
                    clauses.append(f"{metadata_var}.`{key}` >= ${op_param}")
                elif op == "$lt":
                    clauses.append(f"{metadata_var}.`{key}` < ${op_param}")
                elif op == "$lte":
                    clauses.append(f"{metadata_var}.`{key}` <= ${op_param}")
                elif op == "$in":
                    clauses.append(f"{metadata_var}.`{key}` IN ${op_param}")
                elif op == "$nin":
                    clauses.append(f"NOT {metadata_var}.`{key}` IN ${op_param}")
                elif op == "$exists":
                    if op_value:
                        clauses.append(f"{metadata_var}.`{key}` IS NOT NULL")
                    else:
                        clauses.append(f"{metadata_var}.`{key}` IS NULL")
                elif op == "$contains":
                    clauses.append(f"{metadata_var}.`{key}` CONTAINS ${op_param}")
                elif op == "$startswith":
                    clauses.append(f"{metadata_var}.`{key}` STARTS WITH ${op_param}")
                elif op == "$endswith":
                    clauses.append(f"{metadata_var}.`{key}` ENDS WITH ${op_param}")
        else:
            # Simple equality
            params[param_name] = value
            clauses.append(f"{metadata_var}.`{key}` = ${param_name}")

    return " AND ".join(clauses), params


if TYPE_CHECKING:
    from neo4j_agent_memory.config.settings import ResolutionConfig
    from neo4j_agent_memory.embeddings.base import Embedder
    from neo4j_agent_memory.extraction.base import EntityExtractor
    from neo4j_agent_memory.graph.client import Neo4jClient
    from neo4j_agent_memory.llm.protocol import LLMProvider
    from neo4j_agent_memory.ontology.models import OntologyDocument
    from neo4j_agent_memory.resolution.base import EntityResolver
    from neo4j_agent_memory.resolution.ontology import EntityResolution, OntologyResolver


class MessageRole(str, Enum):
    """Message role in a conversation."""

    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    TOOL = "tool"


class Message(MemoryEntry):
    """A single message in a conversation."""

    role: MessageRole = Field(description="Message role")
    content: str = Field(description="Message content")
    conversation_id: UUID | None = Field(default=None, description="Parent conversation ID")
    tool_calls: list[dict[str, Any]] | None = Field(default=None, description="Tool calls if any")


class Conversation(BaseModel):
    """A conversation thread containing messages."""

    id: UUID = Field(default_factory=uuid4)
    session_id: str = Field(description="User/agent session identifier")
    title: str | None = Field(default=None, description="Conversation title")
    messages: list[Message] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class SessionInfo(BaseModel):
    """Summary information about a session."""

    session_id: str = Field(description="Session identifier")
    title: str | None = Field(default=None, description="Session title")
    created_at: datetime = Field(description="When the session was created")
    updated_at: datetime | None = Field(
        default=None, description="When the session was last updated"
    )
    message_count: int = Field(default=0, description="Number of messages in the session")
    first_message_preview: str | None = Field(
        default=None, description="Preview of the first message (truncated)"
    )
    last_message_preview: str | None = Field(
        default=None, description="Preview of the last message (truncated)"
    )


class ConversationSummary(BaseModel):
    """Summary of a conversation generated by LLM or custom summarizer."""

    session_id: str = Field(description="Session identifier")
    summary: str = Field(description="Generated summary text")
    message_count: int = Field(description="Number of messages summarized")
    time_range: tuple[datetime, datetime] | None = Field(
        default=None, description="Time range of messages (first, last)"
    )
    key_entities: list[str] = Field(
        default_factory=list, description="Key entities mentioned in the conversation"
    )
    key_topics: list[str] = Field(default_factory=list, description="Key topics discussed")
    generated_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC), description="When summary was generated"
    )


class ShortTermMemory(BaseMemory[Message], ShortTermProtocol):
    """
    Short-term memory stores conversation history and experiences.

    Provides:
    - Thread-based organization of messages
    - Message embeddings for semantic retrieval
    - Entity linking from conversations
    - Session-based conversation management
    """

    def __init__(
        self,
        client: Neo4jClient,
        embedder: Embedder | None = None,
        extractor: EntityExtractor | None = None,
        *,
        multi_tenant: bool = False,
        default_llm_provider: LLMProvider | None = None,
        ontology: OntologyDocument | None = None,
        validation_mode: Literal["permissive", "strict"] = "permissive",
        resolver: EntityResolver | None = None,
        resolution_config: ResolutionConfig | None = None,
    ):
        """Initialize short-term memory.

        Args:
            client: Connected Neo4j client.
            embedder: Optional embedder for message embeddings.
            extractor: Optional entity extractor.
            multi_tenant: When True, writes require ``user_identifier=``.
            default_llm_provider: Optional :class:`LLMProvider` used by
                :meth:`get_conversation_summary` when no explicit
                ``summarizer`` is passed. Wired automatically by
                :class:`MemoryClient` from ``settings.llm`` when it is a
                Provider instance.
            ontology: The effective ontology, when one is configured. Wired by
                :class:`~neo4j_agent_memory.MemoryClient`. Extracted relations
                that the ontology does not permit are dropped before storage.
            validation_mode: ``"strict"`` additionally drops extracted
                entities whose ``(type, subtype)`` the ontology does not
                declare; ``"permissive"`` (the default, and the pre-v0.7
                behaviour) stores them.
            resolver: Entity resolver used on the ingestion path. Only an
                :class:`~neo4j_agent_memory.resolution.ontology.OntologyResolver`
                resolves mentions during ingestion — every other strategy
                (and ``None``) leaves the path exactly as it was before v0.7,
                one node per distinct surface form.
            resolution_config: Resolution settings. ``resolve_on_ingest=False``
                is the single switch that turns ingest-time resolution off.
        """
        super().__init__(client, embedder, extractor)
        self._multi_tenant = multi_tenant
        self._default_llm_provider = default_llm_provider
        self._ontology = ontology
        self._validation_mode = validation_mode
        self._resolver = resolver
        self._resolution_config = resolution_config
        # What ontology enforcement has dropped since this client connected.
        self._dropped = {"entities": 0, "relations": 0}
        self._dropped_relation_patterns: dict[str, int] = {}

    @property
    def extraction_drops(self) -> dict[str, Any]:
        """What ontology enforcement has dropped since this client connected.

        ``entities`` (strict mode only) and ``relations`` are counts;
        ``relation_patterns`` maps ``Source -[TYPE]-> Target`` (by entity type)
        to how often it was dropped, most frequent first. A pattern the
        ontology was meant to allow shows up here, where a debug log line per
        message goes unread.
        """
        patterns = sorted(self._dropped_relation_patterns.items(), key=lambda kv: -kv[1])
        return {**self._dropped, "relation_patterns": dict(patterns)}

    def _node_label(self, entity_type: str | None, subtype: str | None) -> str | None:
        """The ontology label an entity node gets, for an exact declaration only.

        See :meth:`~neo4j_agent_memory.ontology.models.OntologyDocument.node_label`.
        """
        if self._ontology is None or not entity_type:
            return None
        return self._ontology.node_label(entity_type, subtype)

    def _apply_ontology(self, result: ExtractionResult) -> ExtractionResult:
        """Enforce the ontology on a freshly extracted result before storage.

        Relations that the ontology does not permit are always dropped —
        storing an edge the schema forbids is never what the caller wanted.
        A violation coming out of the GLiNER2.5 stage is logged at warning
        level rather than debug, because JointIE constrains endpoint types
        *during* decoding: a violation there means the compiled schema and the
        ontology have drifted apart.

        In ``"strict"`` mode, entities whose ``(type, subtype)`` the ontology
        does not declare are dropped as well (with a warning), along with any
        relation that referenced them.

        Args:
            result: The extraction result, already passed through
                :meth:`ExtractionResult.filter_invalid_entities`.

        Returns:
            The result to persist. Returned unchanged when no ontology is
            configured or nothing violated it.
        """
        ontology = self._ontology
        if ontology is None:
            return result

        if self._validation_mode == "strict" and result.entities:
            kept: list[ExtractedEntity] = []
            undeclared_types: set[str] = set()
            for entity in result.entities:
                if ontology.declares(entity.type, entity.subtype):
                    kept.append(entity)
                else:
                    undeclared_types.add(entity.full_type)
            dropped = len(result.entities) - len(kept)
            if dropped:
                self._dropped["entities"] += dropped
                undeclared = sorted(undeclared_types)
                logger.warning(
                    "Dropping %d extracted entity/entities with types not declared by "
                    "ontology %r (validation_mode='strict'): %s",
                    dropped,
                    ontology.domain.name,
                    ", ".join(undeclared),
                )
                result = ExtractionResult(
                    entities=kept,
                    relations=result.relations,
                    preferences=result.preferences,
                    source_text=result.source_text,
                )

        result, violations = result.validate_relations(ontology, mode="drop")
        if violations:
            self._dropped["relations"] += len(violations)
            types = {e.name.lower(): e for e in result.entities}
            for relation in violations:
                source = types.get(relation.source.lower())
                target = types.get(relation.target.lower())
                pattern = (
                    f"{self._label_of(source)} -[{relation.relation_type}]-> "
                    f"{self._label_of(target)}"
                )
                self._dropped_relation_patterns[pattern] = (
                    self._dropped_relation_patterns.get(pattern, 0) + 1
                )
            from_gliner2 = any(e.extractor == "gliner2" for e in result.entities)
            message = "Dropped %d extracted relation(s) not permitted by ontology %r: %s"
            summary = ", ".join(
                f"{r.source} -[{r.relation_type}]-> {r.target}" for r in violations[:10]
            )
            if from_gliner2:
                logger.warning(
                    message + " — JointIE enforces endpoint types during decoding, so this "
                    "points at a mis-compiled schema",
                    len(violations),
                    ontology.domain.name,
                    summary,
                )
            else:
                logger.debug(message, len(violations), ontology.domain.name, summary)
        return result

    def _label_of(self, entity: ExtractedEntity | None) -> str:
        """The ontology label of an extracted entity, for reporting."""
        if entity is None:
            return "?"
        label = self._ontology.label_for(entity.type, entity.subtype) if self._ontology else None
        return label or entity.full_type

    def _enforce_multi_tenant(self, user_identifier: str | None) -> None:
        """Raise if multi-tenant is on and ``user_identifier`` is missing."""
        if self._multi_tenant and user_identifier is None:
            raise ValueError(
                "MemorySettings.memory.multi_tenant=True but no "
                "user_identifier was supplied. Pass user_identifier= to "
                "scope this write."
            )

    async def add(self, content: str, **kwargs: Any) -> Message:
        """Add content as a message."""
        session_id = kwargs.get("session_id", "default")
        role = kwargs.get("role", MessageRole.USER)
        return await self.add_message(session_id, role, content, **kwargs)

    async def add_messages_batch(
        self,
        session_id: str,
        messages: list[dict[str, Any]],
        *,
        batch_size: int = 100,
        generate_embeddings: bool = True,
        extract_entities: bool = False,
        extract_relations: bool = True,
        on_progress: Callable[[int, int], None] | None = None,
        on_batch_complete: Callable[[int, list[Message]], None] | None = None,
        user_identifier: str | None = None,
        max_concurrency: int = 1,
    ) -> list[Message]:
        """
        Bulk load messages with transaction batching for better performance.

        This is significantly faster than calling add_message() repeatedly,
        especially for large datasets like podcast transcripts.

        Messages are automatically linked with NEXT_MESSAGE relationships to
        maintain sequential order, and the first message gets a FIRST_MESSAGE
        relationship from the conversation.

        Args:
            session_id: Session identifier
            messages: List of message dicts with 'role' and 'content' keys.
                     Optional keys: 'metadata', 'timestamp' (ISO format string).
                     Messages without a timestamp are stamped in list order,
                     after the conversation's last message.
            batch_size: Number of messages per transaction batch
            generate_embeddings: Whether to generate embeddings for messages and,
                                with ``extract_entities=True``, for the names of the
                                entities extracted from them. Can be set to False
                                and called separately with generate_embeddings_batch()
                                for deferred processing; the embedder is then never
                                called. Extracted entities are stored without an
                                embedding until a later extraction (for example
                                extract_entities_from_session()) embeds them.
            extract_entities: Whether to extract entities (disabled by default for
                            performance - can use extract_entities_from_session() later)
            extract_relations: Whether to extract and store relations between entities
                              (only applies when extract_entities=True)
            on_progress: Callback for progress updates (completed_count, total_count)
            on_batch_complete: Callback after each batch completes (batch_num, batch_messages)
            user_identifier: When provided, scopes the conversation to a
                :User node via ``(:User)-[:HAS_CONVERSATION]->(:Conversation)``.
                Required when ``MemorySettings.memory.multi_tenant=True``.
            max_concurrency: With ``extract_entities=True``, how many messages
                the extractor works on at once. Extraction is the slow step and
                is independent per message; the results are still written one
                message at a time, in conversation order, so entity resolution
                sees them in the order a sequential ingest would.

        Returns:
            List of created Message objects
        """
        if not messages:
            return []

        # Multi-tenant guardrail (same as add_message).
        self._enforce_multi_tenant(user_identifier)

        # Ensure conversation exists, tenant-linked when user_identifier is given.
        conv_id = await self._ensure_conversation(session_id, None, user_identifier=user_identifier)

        total = len(messages)
        all_created: list[Message] = []

        # Process in batches
        for batch_num, i in enumerate(range(0, total, batch_size)):
            batch = messages[i : i + batch_size]
            batch_messages: list[Message] = []

            # Prepare batch data
            batch_data = []
            contents_for_embedding = []

            for msg_dict in batch:
                role = msg_dict.get("role", "user")
                if isinstance(role, str):
                    role = MessageRole(role.lower())

                msg_id = str(uuid4())
                content = msg_dict["content"]
                metadata = msg_dict.get("metadata", {})
                timestamp = msg_dict.get("timestamp")

                batch_data.append(
                    {
                        "id": msg_id,
                        "role": role.value if isinstance(role, MessageRole) else role,
                        "content": content,
                        "embedding": None,  # Will be set after batch embedding
                        "timestamp": timestamp,
                        "metadata": _serialize_metadata(metadata),
                    }
                )
                contents_for_embedding.append(content)

                batch_messages.append(
                    Message(
                        id=UUID(msg_id),
                        role=role if isinstance(role, MessageRole) else MessageRole(role),
                        content=content,
                        conversation_id=conv_id,
                        metadata=metadata,
                    )
                )

            # Generate embeddings in batch if enabled. A batch embed failure must never abort the
            # whole batch insert: I fall back to null vectors for every message in this batch and
            # continue, matching the single-message add_message() resilience behavior above.
            if generate_embeddings and self._embedder is not None:
                try:
                    embeddings = await self._embedder.embed_batch(contents_for_embedding)
                except Exception as e:  # noqa: BLE001
                    logger.warning(
                        "batch embedding failed for %d message(s); storing this batch without "
                        "vectors and continuing: %s",
                        len(contents_for_embedding),
                        str(e)[:200],
                    )
                else:
                    for j, emb in enumerate(embeddings):
                        batch_data[j]["embedding"] = emb
                        batch_messages[j].embedding = emb

            # Insert and link the batch in one transaction: the query locks the
            # conversation, reads its tail, creates the messages in input order
            # with increasing timestamps, and chains them after the tail.
            await self._client.execute_write(
                queries.CREATE_MESSAGES_BATCH,
                {
                    "conversation_id": str(conv_id),
                    "messages": batch_data,
                },
            )

            all_created.extend(batch_messages)

            # Report progress
            completed = min(i + batch_size, total)
            if on_progress:
                on_progress(completed, total)
            if on_batch_complete:
                on_batch_complete(batch_num + 1, batch_messages)

        # Extract entities if enabled (done separately for performance)
        if extract_entities and self._extractor is not None:
            window = max(1, max_concurrency) * 4
            for start in range(0, len(all_created), window):
                chunk = all_created[start : start + window]
                extractions = await self._extract_concurrently(
                    [msg.content for msg in chunk], max_concurrency
                )
                for msg, extraction in zip(chunk, extractions, strict=True):
                    await self._extract_and_link_entities(
                        msg,
                        extract_relations=extract_relations,
                        user_identifier=user_identifier,
                        embed_entities=generate_embeddings,
                        extraction=extraction,
                    )

        return all_created

    async def _extract_concurrently(
        self, contents: list[str], max_concurrency: int
    ) -> list[ExtractionResult]:
        """Run the extractor over several texts, at most ``max_concurrency`` at once."""
        assert self._extractor is not None
        extractor = self._extractor
        semaphore = asyncio.Semaphore(max(1, max_concurrency))

        async def one(content: str) -> ExtractionResult:
            async with semaphore:
                return await extractor.extract(content)

        return list(await asyncio.gather(*(one(content) for content in contents)))

    # ── Gold tier: explicit conversation lifecycle ──────────────────────
    #
    # These complete ShortTermProtocol so MemoryClient.short_term (which
    # advertises the concrete bolt type) type-checks without per-call-site
    # attr-defined suppressions.

    async def create_conversation(
        self,
        session_id: str,
        **kwargs: Any,
    ) -> Conversation:
        """Explicitly create (or return the existing) conversation node.

        Idempotent on bolt: if a conversation already exists for
        ``session_id`` it is returned unchanged. Pass ``user_identifier``
        to link the conversation to a :User node (multi-tenant).
        """
        await self._ensure_conversation(
            session_id,
            user_identifier=kwargs.get("user_identifier"),
        )
        return await self.get_conversation(session_id)

    async def list_conversations(self, **kwargs: Any) -> list[Conversation]:
        """List conversations (most-recently-updated first).

        Pass ``user_identifier`` to scope to a single tenant's
        conversations; ``limit`` (default 100) bounds the result. Returned
        ``Conversation`` objects carry metadata only (no messages) — use
        :meth:`get_conversation` to load a conversation's messages.
        """
        user_identifier: str | None = kwargs.get("user_identifier")
        # Coerce an explicit ``limit=None`` to the default: Neo4j rejects a
        # null LIMIT, and NAMS likewise drops a None limit.
        limit = kwargs.get("limit")
        limit = 100 if limit is None else limit
        results = await self._client.execute_read(
            queries.LIST_ALL_CONVERSATIONS,
            {"user_identifier": user_identifier, "limit": limit},
        )
        conversations = []
        for row in results:
            conv_data = dict(row["c"])
            conversations.append(
                Conversation(
                    id=UUID(conv_data["id"]),
                    session_id=conv_data["session_id"],
                    title=conv_data.get("title"),
                    created_at=_to_python_datetime(conv_data.get("created_at")),
                    updated_at=_to_python_datetime(conv_data.get("updated_at"))
                    if conv_data.get("updated_at")
                    else None,
                )
            )
        return conversations

    async def bulk_add_messages(
        self,
        session_id: str,
        messages: list[dict[str, Any]],
        **kwargs: Any,
    ) -> list[Message]:
        """Bulk-insert messages in one call (bolt: batched transactions).

        Thin ``ShortTermProtocol`` alias over :meth:`add_messages_batch`;
        extra keyword arguments (``batch_size``, ``generate_embeddings``,
        ``extract_entities``, ``user_identifier``, …) are forwarded.
        """
        return await self.add_messages_batch(session_id, messages, **kwargs)

    # ── Platinum tier (NAMS-hosted only) ────────────────────────────────

    async def get_observations(
        self,
        session_id: str,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """Not supported on the self-hosted (bolt) backend — NAMS only."""
        raise NotSupportedError(
            backend="bolt",
            method="ShortTermMemory.get_observations",
            message="Inline observations are a NAMS-hosted (Platinum-tier) feature.",
            workaround="Use the MemoryObserver / observational-memory layer for bolt.",
        )

    async def get_reflections(
        self,
        session_id: str,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """Not supported on the self-hosted (bolt) backend — NAMS only."""
        raise NotSupportedError(
            backend="bolt",
            method="ShortTermMemory.get_reflections",
            message="LLM-generated reflections are a NAMS-hosted (Platinum-tier) feature.",
            workaround="Use the MemoryObserver reflection generator for bolt.",
        )

    async def generate_embeddings_batch(
        self,
        session_id: str,
        *,
        batch_size: int = 100,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> int:
        """
        Generate embeddings for messages that don't have them.

        Useful after bulk loading with generate_embeddings=False.

        Args:
            session_id: Session to process
            batch_size: Messages to process per batch
            on_progress: Progress callback (processed_count, total_count)

        Returns:
            Number of messages that had embeddings generated
        """
        if self._embedder is None:
            return 0

        # Get messages without embeddings
        results = await self._client.execute_read(
            queries.GET_MESSAGES_WITHOUT_EMBEDDINGS,
            {"session_id": session_id},
        )

        if not results:
            return 0

        total = len(results)
        processed = 0

        # Process in batches
        for i in range(0, total, batch_size):
            batch = results[i : i + batch_size]

            # Extract contents and IDs
            contents = [row["content"] for row in batch]
            msg_ids = [row["id"] for row in batch]

            # Batch generate embeddings
            embeddings = await self._embedder.embed_batch(contents)

            # Update messages with embeddings
            for msg_id, embedding in zip(msg_ids, embeddings):
                await self._client.execute_write(
                    queries.UPDATE_MESSAGE_EMBEDDING,
                    {"id": msg_id, "embedding": embedding},
                )

            processed += len(batch)
            if on_progress:
                on_progress(processed, total)

        return processed

    async def add_message(
        self,
        session_id: str,
        role: MessageRole | str,
        content: str,
        *,
        conversation_id: UUID | str | None = None,
        extract_entities: bool = True,
        extract_relations: bool = True,
        generate_embedding: bool = True,
        metadata: dict[str, Any] | None = None,
        extraction_mode: Literal["auto", "skip", "explicit"] = "auto",
        explicit_mentions: list[Any] | None = None,
        user_identifier: str | None = None,
        timestamp: datetime | str | None = None,
    ) -> Message:
        """
        Add a message to a conversation.

        Args:
            session_id: Session identifier
            role: Message role (user, assistant, system, tool)
            content: Message content
            conversation_id: Optional specific conversation ID
            extract_entities: Whether to extract entities from content. Has
                no effect when ``extraction_mode != 'auto'``.
            extract_relations: Whether to extract and store relations between entities
            generate_embedding: Whether to embed the message and, when entities
                are extracted, their names. With False the embedder is never
                called and extracted entities are stored without an embedding.
            metadata: Optional metadata
            extraction_mode: How to populate MENTIONS edges for this message.
                ``'auto'`` (default): run the configured extractor pipeline.
                ``'skip'``: do not run extraction, do not write MENTIONS edges.
                ``'explicit'``: do not run extraction, write MENTIONS edges
                only for the entities supplied via ``explicit_mentions``.
            explicit_mentions: When ``extraction_mode='explicit'``, a list
                of :class:`~neo4j_agent_memory.schema.models.EntityRef`
                describing the entities to link. An ``id`` links that entity;
                a typed reference is stored the way an extracted mention is
                (strict-mode check, ingest-time resolution, MERGE on name and
                type); a name alone links the one existing entity with that
                surface form and never creates one.
            user_identifier: When provided, scopes the conversation to a
                :User node via ``(:User)-[:HAS_CONVERSATION]->(:Conversation)``.
                Required when ``MemorySettings.memory.multi_tenant=True``.
            timestamp: When the message was said, as a datetime or an ISO 8601
                string. Defaults to the time it is stored. Supply it when
                importing a conversation that happened earlier: dates in the
                message ("next Friday") are resolved against it. The message's
                position in the conversation (``index``) is the order of the
                calls, whatever timestamps are supplied.

        Returns:
            The created message
        """
        # Multi-tenant guardrail.
        self._enforce_multi_tenant(user_identifier)

        # Normalize role
        if isinstance(role, str):
            role = MessageRole(role.lower())

        # Get or create conversation
        conv_id = await self._ensure_conversation(
            session_id, conversation_id, user_identifier=user_identifier
        )

        # Generate embedding if enabled. An embedding failure must never drop the message or its
        # extracted entities: I degrade to a null message-vector and continue. Entities extracted
        # from this message carry their own embeddings, so the memory remains fully recallable even
        # without the message-level vector.
        embedding: list[float] | None = None
        if generate_embedding and self._embedder is not None:
            try:
                embedding = await self._embedder.embed(content)
            except Exception as e:  # noqa: BLE001
                logger.warning(
                    "message embedding failed; storing message without a vector and continuing "
                    "with extraction: %s",
                    str(e)[:200],
                )
                embedding = None

        # Create message
        message = Message(
            id=uuid4(),
            role=role,
            content=content,
            conversation_id=conv_id,
            embedding=embedding,
            metadata=metadata or {},
        )

        # Store message
        await self._client.execute_write(
            queries.CREATE_MESSAGE,
            {
                "conversation_id": str(conv_id),
                "id": str(message.id),
                "role": message.role.value,
                "content": message.content,
                "embedding": message.embedding,
                "metadata": _serialize_metadata(message.metadata),
                "timestamp": (
                    timestamp.isoformat() if isinstance(timestamp, datetime) else timestamp
                ),
            },
        )

        # Extract and link entities according to the requested mode.
        if extraction_mode == "skip":
            pass
        elif extraction_mode == "explicit":
            await self._link_explicit_mentions(
                message,
                explicit_mentions or [],
                user_identifier=user_identifier,
                embed_entities=generate_embedding,
            )
        else:
            # 'auto' — preserve historical behavior.
            if extract_entities and self._extractor is not None:
                await self._extract_and_link_entities(
                    message,
                    extract_relations=extract_relations,
                    user_identifier=user_identifier,
                    embed_entities=generate_embedding,
                )

        return message

    async def _link_explicit_mentions(
        self,
        message: Message,
        mentions: list[Any],
        *,
        user_identifier: str | None = None,
        embed_entities: bool = True,
    ) -> None:
        """Write a ``MENTIONS`` edge from ``message`` to each supplied EntityRef.

        Skips extraction entirely. Used by callers who already know which
        entities a message touches (e.g. a tool's output is a list of
        Client objects).

        Identity precedence is ``id`` > ``name + type`` > ``name``:

        * An ``id`` links that entity, or nothing when it does not exist.
        * A typed reference goes through :meth:`_persist_entities`, the path
          extracted mentions take: strict mode drops an undeclared type,
          ingest-time resolution can land ``Acme`` on a stored ``Acme Corp``,
          and the node otherwise MERGEs on ``(name, type)`` as before.
        * A name alone links the one non-merged entity carrying that surface
          form (any type). It never creates one: an entity without a type has
          no labels, no ontology check and no resolution, so an unknown or
          ambiguous name is skipped with a warning.

        Args:
            message: The stored message.
            mentions: The caller's ``EntityRef`` objects.
            user_identifier: Tenant, for ``resolution.scope="user"``.
            embed_entities: Whether typed references' names may be embedded.
        """
        if not mentions:
            return

        typed: list[ExtractedEntity] = []
        for ref in mentions:
            entity_id: str | None = None
            if getattr(ref, "id", None):
                rows = await self._client.execute_read(queries.GET_ENTITY_ID, {"id": ref.id})
                entity_id = rows[0]["id"] if rows else None
            elif getattr(ref, "type", None):
                # The type as given, like every other EntityRef path
                # (``TOUCHED`` edges, preference ``APPLIES_TO``), so all of
                # them MERGE onto one ``(name, type)`` node.
                typed.append(ExtractedEntity(name=ref.name, type=ref.type, confidence=1.0))
                continue
            else:
                rows = await self._client.execute_read(
                    queries.FIND_ENTITY_IDS_BY_SURFACE_FORM,
                    {"key": str(ref.name).strip().lower().replace("|", " ")},
                )
                if len(rows) == 1:
                    entity_id = rows[0]["id"]
                else:
                    logger.warning(
                        "Skipping explicit mention %r: %s. Give the EntityRef a type to "
                        "create it, or an id to pick one.",
                        ref.name,
                        "no entity carries that name"
                        if not rows
                        else "more than one entity carries that name",
                    )
            if entity_id is not None:
                await self._link_message_to_entity(str(message.id), entity_id)

        if typed:
            result = self._apply_ontology(ExtractionResult(entities=typed))
            await self._persist_entities(
                result,
                str(message.id),
                user_identifier=user_identifier,
                embed_entities=embed_entities,
            )

    async def _link_message_to_entity(
        self,
        message_id: str,
        entity_id: str,
        *,
        confidence: float = 1.0,
        start_pos: int | None = None,
        end_pos: int | None = None,
    ) -> None:
        """Write the ``(:Message)-[:MENTIONS]->(:Entity)`` edge."""
        await self._client.execute_write(
            queries.LINK_MESSAGE_TO_ENTITY,
            {
                "message_id": message_id,
                "entity_id": entity_id,
                "confidence": confidence,
                "start_pos": start_pos,
                "end_pos": end_pos,
            },
        )

    async def get_conversation(
        self,
        session_id: str,
        *,
        conversation_id: UUID | str | None = None,
        limit: int | None = None,
        since: datetime | None = None,
    ) -> Conversation:
        """
        Get conversation history for a session.

        Args:
            session_id: Session identifier
            conversation_id: Optional specific conversation ID
            limit: Maximum number of messages; the most recent ones are kept
            since: Only get messages after this time

        Returns:
            Conversation with messages, oldest first
        """
        # Get conversation
        if conversation_id:
            conv_id = str(conversation_id) if isinstance(conversation_id, UUID) else conversation_id
            results = await self._client.execute_read(queries.GET_CONVERSATION, {"id": conv_id})
        else:
            results = await self._client.execute_read(
                queries.GET_CONVERSATION_BY_SESSION, {"session_id": session_id}
            )

        if not results:
            # Return empty conversation
            return Conversation(session_id=session_id)

        conv_data = dict(results[0]["c"])

        # Get messages
        msg_results = await self._client.execute_read(
            queries.GET_CONVERSATION_MESSAGES,
            {"conversation_id": conv_data["id"], "limit": limit or 1000},
        )

        messages = []
        for row in msg_results:
            msg_data = dict(row["m"])
            msg = Message(
                id=UUID(msg_data["id"]),
                role=MessageRole(msg_data["role"]),
                content=msg_data["content"],
                embedding=msg_data.get("embedding"),
                conversation_id=UUID(conv_data["id"]),
                created_at=_to_python_datetime(msg_data.get("timestamp")),
                metadata=_deserialize_metadata(msg_data.get("metadata")),
            )
            if since is None or msg.created_at >= since:
                messages.append(msg)

        return Conversation(
            id=UUID(conv_data["id"]),
            session_id=conv_data["session_id"],
            title=conv_data.get("title"),
            messages=messages,
            created_at=_to_python_datetime(conv_data.get("created_at")),
            updated_at=_to_python_datetime(conv_data.get("updated_at"))
            if conv_data.get("updated_at")
            else None,
        )

    async def search(self, query: str, **kwargs: Any) -> list[Message]:
        """Search for messages."""
        return await self.search_messages(query, **kwargs)

    async def search_messages(
        self,
        query: str,
        *,
        session_id: str | None = None,
        limit: int = 10,
        threshold: float = 0.7,
        metadata_filters: dict[str, Any] | None = None,
    ) -> list[Message]:
        """
        Semantic search across messages.

        Args:
            query: Search query
            session_id: Optional filter by session
            limit: Maximum results
            threshold: Minimum similarity threshold
            metadata_filters: Optional metadata-based filters. Supports:
                - Simple equality: {"speaker": "Brian Chesky"}
                - Comparison operators: {"turn_index": {"$gt": 5}}
                - List membership: {"source": {"$in": ["podcast", "interview"]}}
                - Existence check: {"timestamp": {"$exists": True}}
                - String operations: {"speaker": {"$contains": "Brian"}}

        Returns:
            List of matching messages
        """
        if self._embedder is None:
            return []

        query_embedding = await self._embedder.embed(query)

        # Build metadata filter clause if provided
        # Use JSON string matching which doesn't require APOC
        metadata_clause, metadata_params = _build_metadata_filter_clause_json(
            metadata_filters or {}, metadata_prop="m.metadata"
        )

        # The vector index spans every session. A session-scoped search reads
        # more candidates from it and keeps those that belong to the session.
        scope: dict[str, Any] = (
            {"session_id": session_id, "fetch": max(limit * 5, 50)}
            if session_id is not None
            else {}
        )

        # Build the query with optional metadata filtering
        if metadata_clause:
            # Use a modified query that includes metadata filtering
            # Metadata is stored as JSON string - we use CONTAINS for filtering
            cypher_query = queries.build_metadata_search_query(
                metadata_clause, session_scoped=session_id is not None
            )
            params = {
                "embedding": query_embedding,
                "limit": limit,
                "threshold": threshold,
                **metadata_params,
                **scope,
            }
        else:
            cypher_query = (
                queries.SEARCH_SESSION_MESSAGES_BY_EMBEDDING
                if session_id is not None
                else queries.SEARCH_MESSAGES_BY_EMBEDDING
            )
            params = {
                "embedding": query_embedding,
                "limit": limit,
                "threshold": threshold,
                **scope,
            }

        results = await self._client.execute_read(cypher_query, params)

        messages = []
        for row in results:
            msg_data = dict(row["m"])
            msg = Message(
                id=UUID(msg_data["id"]),
                role=MessageRole(msg_data["role"]),
                content=msg_data["content"],
                embedding=msg_data.get("embedding"),
                created_at=_to_python_datetime(msg_data.get("timestamp")),
                metadata={
                    **_deserialize_metadata(msg_data.get("metadata")),
                    "similarity": row["score"],
                },
            )
            messages.append(msg)

        return messages

    async def get_context(self, query: str, **kwargs: Any) -> str:
        """
        Get conversation context for LLM prompts.

        Args:
            query: Query to find relevant context
            session_id: Optional session filter
            max_messages: Maximum messages to include
            include_related: Whether to include related entities

        Returns:
            Formatted context string
        """
        session_id = kwargs.get("session_id")
        max_messages = kwargs.get("max_messages", 10)

        parts = []

        # Get recent conversation if session_id provided
        if session_id:
            conv = await self.get_conversation(session_id, limit=max_messages)
            if conv.messages:
                parts.append("### Recent Conversation")
                for msg in conv.messages[-max_messages:]:
                    parts.append(f"**{msg.role.value}**: {msg.content}")

        # Search for relevant messages
        if self._embedder is not None:
            relevant = await self.search_messages(query, session_id=session_id, limit=5)
            if relevant:
                parts.append("\n### Relevant Past Messages")
                for msg in relevant:
                    score = msg.metadata.get("similarity", 0)
                    parts.append(f"- [{msg.role.value}] {msg.content} (relevance: {score:.2f})")

        return "\n".join(parts)

    async def clear_session(self, session_id: str) -> None:
        """Clear all data for a session."""
        await self._client.execute_write(queries.DELETE_SESSION_DATA, {"session_id": session_id})

    async def migrate_message_links(self) -> dict[str, int]:
        """
        Migrate existing messages to use NEXT_MESSAGE and FIRST_MESSAGE relationships.

        This is a one-time migration for existing data created before sequential
        message linking was implemented. New messages automatically have these
        relationships created.

        The migration links each conversation's messages into one chain:
        - FIRST_MESSAGE from the Conversation to its earliest message
        - NEXT_MESSAGE between consecutive messages in timestamp order. Messages
          that share a timestamp, as every batch written by
          ``add_messages_batch`` in 0.6.0 does, keep the order of the single
          chain that already links them; tied messages that no chain start
          reaches, or that are not linked at all, fall back to message id
          order. On a batch where the 0.6.0 migration overlaid its id-ordered
          links, the tied messages still end up in one chain, but their order
          can mix input and id order.
        - Every other FIRST_MESSAGE or NEXT_MESSAGE link in the conversation is
          removed, which repairs a chain forked by concurrent appends.

        Links that are already correct are left alone, so running it again is
        safe.

        Returns:
            Dictionary mapping conversation_id to number of messages linked

        Example:
            # Run migration for existing data
            migrated = await memory.short_term.migrate_message_links()
            print(f"Migrated {len(migrated)} conversations")
            for conv_id, count in migrated.items():
                print(f"  {conv_id}: {count} messages linked")
        """
        results = await self._client.execute_write(queries.MIGRATE_MESSAGE_LINKS)
        return {row["conversation_id"]: row["messages_linked"] for row in results}

    async def list_sessions(
        self,
        *,
        prefix: str | None = None,
        limit: int = 100,
        offset: int = 0,
        order_by: Literal["created_at", "updated_at", "message_count"] = "updated_at",
        order_dir: Literal["asc", "desc"] = "desc",
    ) -> list[SessionInfo]:
        """
        List sessions with metadata.

        Args:
            prefix: Filter sessions by ID prefix (e.g., "lenny-podcast-" to match
                   all podcast sessions)
            limit: Maximum sessions to return
            offset: Number of sessions to skip (for pagination)
            order_by: Field to order by ('created_at', 'updated_at', or 'message_count')
            order_dir: Sort direction ('asc' or 'desc')

        Returns:
            List of SessionInfo objects with session details
        """
        results = await self._client.execute_read(
            queries.LIST_SESSIONS,
            {
                "prefix": prefix,
                "limit": limit,
                "offset": offset,
                "order_by": order_by,
                "order_dir": order_dir,
            },
        )

        sessions = []
        for row in results:
            session = SessionInfo(
                session_id=row["session_id"],
                title=row.get("title"),
                created_at=_to_python_datetime(row.get("created_at")),
                updated_at=_to_python_datetime(row.get("updated_at"))
                if row.get("updated_at")
                else None,
                message_count=row.get("message_count", 0),
                first_message_preview=row.get("first_message_preview"),
                last_message_preview=row.get("last_message_preview"),
            )
            sessions.append(session)

        return sessions

    async def delete_message(
        self,
        message_id: UUID | str,
        *,
        cascade: bool = True,
    ) -> bool:
        """
        Delete a message by ID.

        Args:
            message_id: The message UUID to delete
            cascade: If True, also delete MENTIONS relationships to entities.
                    The entities themselves are not deleted as they may be
                    referenced by other messages.

        Returns:
            True if message was deleted, False if not found
        """
        if isinstance(message_id, str):
            try:
                message_id = UUID(message_id)
            except ValueError:
                return False

        query = queries.DELETE_MESSAGE if cascade else queries.DELETE_MESSAGE_NO_CASCADE
        results = await self._client.execute_write(query, {"id": str(message_id)})

        if results and results[0].get("deleted"):
            return True
        return False

    async def extract_entities_from_session(
        self,
        session_id: str,
        *,
        batch_size: int = 50,
        skip_existing: bool = True,
        extract_relations: bool = True,
        generate_embeddings: bool = True,
        on_progress: Callable[[int, int], None] | None = None,
        user_identifier: str | None = None,
        max_concurrency: int = 1,
    ) -> dict[str, int]:
        """
        Extract entities and relations from all messages in a session.

        This is useful for batch processing messages that were loaded without
        entity extraction (e.g., using extract_entities=False for performance).

        Args:
            session_id: Session to process
            batch_size: Messages to process per batch
            skip_existing: Skip messages that already have entity links (MENTIONS relationships)
            extract_relations: Whether to also extract and store relations between entities
            generate_embeddings: Whether to embed entity names (default True for
                searchable recall; pass False for fast structural-only import).
            on_progress: Progress callback (processed_count, total_count)
            user_identifier: Tenant these messages belong to, used to scope
                resolution candidates when ``resolution.scope="user"``.
            max_concurrency: How many messages the extractor works on at once.
                Results are written one message at a time, in order.

        Returns:
            Stats dict with ``messages_processed``, ``entities_extracted``
            (mentions seen — kept for backward compatibility),
            ``entities_created`` and ``entities_merged`` (the node counts:
            with ingest-time resolution on, several mentions routinely land on
            one node, so the mention count overstates what was written) and
            ``relations_extracted``.
        """
        if self._extractor is None:
            return _extraction_stats()

        # Get messages to process
        if skip_existing:
            query = queries.GET_MESSAGES_FOR_ENTITY_EXTRACTION
        else:
            query = queries.GET_ALL_MESSAGES_FOR_SESSION

        results = await self._client.execute_read(query, {"session_id": session_id})

        if not results:
            return _extraction_stats()

        total = len(results)
        processed = 0
        entities_extracted = 0
        relations_extracted = 0
        node_stats: dict[str, int] = {"entities_created": 0, "entities_merged": 0}

        # Process in batches
        for i in range(0, total, batch_size):
            batch = results[i : i + batch_size]
            extractions = await self._extract_concurrently(
                [row["content"] for row in batch], max_concurrency
            )

            for row, extraction_result in zip(batch, extractions, strict=True):
                message_id = row["id"]
                content = row["content"]

                # Filter out invalid entities (stopwords, numbers, etc.)
                extraction_result = extraction_result.filter_invalid_entities(self._ontology)

                # Enforce the ontology, exactly as the add_message path does.
                extraction_result = self._apply_ontology(extraction_result)

                # Same storage path as add_message: resolve (when enabled),
                # MERGE, link MENTIONS.
                (
                    entity_name_to_id,
                    mention_id_to_node_id,
                    typed_nodes,
                ) = await self._persist_entities(
                    extraction_result,
                    message_id,
                    user_identifier=user_identifier,
                    embed_entities=generate_embeddings,
                    stats=node_stats,
                )
                entities_extracted += len(extraction_result.entities)

                # Store extracted relations
                if extract_relations and extraction_result.relations:
                    stored = await self._store_relations(
                        extraction_result.relations,
                        entity_name_to_id,
                        message_id=message_id,
                        evidence=content,
                        extractor=getattr(self._extractor, "name", None),
                        mention_id_to_node_id=mention_id_to_node_id,
                        typed_nodes=typed_nodes,
                    )
                    relations_extracted += stored

                processed += 1

            # Report progress after each batch
            if on_progress:
                on_progress(processed, total)

        return _extraction_stats(
            messages_processed=processed,
            entities_extracted=entities_extracted,
            entities_created=node_stats["entities_created"],
            entities_merged=node_stats["entities_merged"],
            relations_extracted=relations_extracted,
        )

    async def _ensure_conversation(
        self,
        session_id: str,
        conversation_id: UUID | str | None = None,
        user_identifier: str | None = None,
    ) -> UUID:
        """Ensure a conversation exists and return its ID.

        When ``user_identifier`` is provided and the conversation is being
        created (not just retrieved), the conversation is linked to the
        :User node via ``(:User)-[:HAS_CONVERSATION]->(:Conversation)``,
        and ``user_identifier`` is denormalized onto the Conversation
        node for fast filtering.
        """
        if conversation_id:
            return UUID(str(conversation_id))

        # Check for existing conversation
        results = await self._client.execute_read(
            queries.GET_CONVERSATION_BY_SESSION, {"session_id": session_id}
        )

        if results:
            existing_id = UUID(results[0]["c"]["id"])
            # If the caller now supplies a user_identifier and it wasn't
            # already attached, idempotently wire it up. Cheap and avoids
            # surprise when an existing conversation gets its first
            # user-scoped write.
            if user_identifier is not None:
                await self._link_user_to_conversation(user_identifier, existing_id)
            return existing_id

        # Create new conversation
        new_id = uuid4()
        await self._client.execute_write(
            queries.CREATE_CONVERSATION,
            {
                "id": str(new_id),
                "session_id": session_id,
                "title": None,
            },
        )
        if user_identifier is not None:
            await self._link_user_to_conversation(user_identifier, new_id)
        return new_id

    async def _link_user_to_conversation(self, user_identifier: str, conversation_id: UUID) -> None:
        """Idempotently write ``(:User)-[:HAS_CONVERSATION]->(:Conversation)``.

        Also denormalizes ``user_identifier`` onto the Conversation node
        so per-user queries are indexable via the (existing)
        ``conversation_session_idx`` plus a property-equality filter,
        without an extra MATCH on :User.
        """
        await self._client.execute_write(
            """
            MERGE (u:User {identifier: $user_identifier})
            ON CREATE SET u.id = $user_identifier, u.created_at = datetime()
            WITH u
            MATCH (c:Conversation {id: $conversation_id})
            MERGE (u)-[:HAS_CONVERSATION]->(c)
            SET c.user_identifier = $user_identifier
            """,
            {
                "user_identifier": user_identifier,
                "conversation_id": str(conversation_id),
            },
        )

    async def _embed_entity_names(self, names: list[str]) -> list[list[float] | None]:
        """Embed extracted entity names in one call, as ``add_entity`` embeds a name.

        Without an embedder every entity is stored with no embedding, which
        leaves it out of ``long_term.search_entities``.
        """
        if not names or self._embedder is None:
            return [None] * len(names)
        embeddings = await self._embedder.embed_batch(names)
        return list(embeddings)

    def _ingest_resolver(self) -> OntologyResolver | None:
        """The resolver to use on the ingestion path, or ``None``.

        Ingest-time resolution needs the episode-level, type-constrained
        blocking that only
        :class:`~neo4j_agent_memory.resolution.ontology.OntologyResolver`
        provides. Any other strategy — and ``resolve_on_ingest=False`` —
        leaves the path exactly as it behaved before v0.7.
        """
        if self._resolver is None:
            return None
        if self._resolution_config is not None and not self._resolution_config.resolve_on_ingest:
            return None
        from neo4j_agent_memory.resolution.ontology import OntologyResolver

        return self._resolver if isinstance(self._resolver, OntologyResolver) else None

    def _entity_metadata(
        self,
        entity: ExtractedEntity,
        resolution: EntityResolution | None,
    ) -> str | None:
        """Build the JSON metadata blob stored on a freshly created entity.

        Carries stage attribution (``extracted_by``), the resolution decision,
        the extractor's own label and character offsets, and the context
        window — the last of which is what lets a *later* resolution compare
        contexts instead of names alone.

        Args:
            entity: The extracted mention.
            resolution: The resolution decision, when resolution ran.

        Returns:
            A JSON string, or ``None`` when there is nothing worth storing.
        """
        from neo4j_agent_memory.resolution.ontology import MAX_STORED_CONTEXT_CHARS

        payload: dict[str, Any] = {}
        extracted_by = getattr(entity, "extractor", None)
        if extracted_by is not None:
            payload["extracted_by"] = extracted_by
        if resolution is not None:
            payload["resolution"] = {
                "action": resolution.action,
                "score": round(resolution.score, 4),
                "match_type": resolution.match_type,
            }
        attributes = getattr(entity, "attributes", None) or {}
        gliner2_label = attributes.get("gliner2_label")
        if gliner2_label:
            payload["gliner2_label"] = gliner2_label
        if entity.start_pos is not None and entity.end_pos is not None:
            payload["start_pos"] = entity.start_pos
            payload["end_pos"] = entity.end_pos
        if entity.context:
            payload["context"] = entity.context[:MAX_STORED_CONTEXT_CHARS]
        return json.dumps(payload) if payload else None

    async def _persist_entities(
        self,
        result: ExtractionResult,
        message_id: str,
        *,
        user_identifier: str | None = None,
        stats: dict[str, int] | None = None,
        embed_entities: bool = True,
    ) -> tuple[dict[str, str], dict[str, str], dict[str, list[tuple[str, str | None, str]]]]:
        """Resolve, store and link every entity extracted from one message.

        The single entity-writing path: ``add_message``, the batch loader and
        :meth:`extract_entities_from_session` all come through here.

        When ingest-time resolution is on, each mention lands in one of three
        bands:

        * ``merged`` — no new node. The message is linked to the matched
          entity and the mention's surface form is appended to its aliases.
        * ``review`` — the node is created as usual, plus a pending
          ``SAME_AS`` edge to the matched entity, so
          ``find_potential_duplicates()`` surfaces the pair.
        * ``created`` — the pre-v0.7 behaviour.

        Args:
            result: Extraction result, already filtered and ontology-checked.
            message_id: Id of the message these entities were extracted from;
                every stored entity is linked back to it with ``MENTIONS``.
            user_identifier: Tenant to scope candidate blocking to when
                ``resolution.scope="user"``.
            stats: Optional counter dict. ``"entities_created"`` and
                ``"entities_merged"`` are incremented per mention, so callers
                can report how many *nodes* an ingest produced rather than how
                many mentions it saw.
            embed_entities: Whether to embed the mention names. They are
                embedded in one ``embed_batch`` call, which resolution reuses.
                False (the caller turned embeddings off) never calls the
                embedder: new entities are stored without an embedding and
                resolution runs without its embedding component.

        Returns:
            ``(entity_name_to_id, mention_id_to_node_id, typed_nodes)`` — the
            lowercased surface form of each mention mapped onto the node it
            resolved to; the per-result mention id (``ExtractedEntity.id``)
            mapped onto the same, so :meth:`_store_relations` can wire typed
            relations precisely even when one name is mentioned twice; and
            every ``(type, subtype, node id)`` written under each lowercased
            surface form, so a name shared by two types ("Jordan" the person
            and the country) can be told apart.
        """
        entity_name_to_id: dict[str, str] = {}
        mention_id_to_node_id: dict[str, str] = {}
        typed_nodes: dict[str, list[tuple[str, str | None, str]]] = {}
        if not result.entities:
            return entity_name_to_id, mention_id_to_node_id, typed_nodes

        names = [entity.name for entity in result.entities]
        entity_embeddings: list[list[float] | None] = (
            await self._embed_entity_names(names) if embed_entities else [None] * len(names)
        )

        resolutions: list[EntityResolution | None] = [None] * len(result.entities)
        resolver = self._ingest_resolver()
        if resolver is not None:
            try:
                resolutions = list(
                    await resolver.resolve_episode(
                        result.entities,
                        user_identifier=user_identifier,
                        embeddings=entity_embeddings,
                    )
                )
            except Exception:
                # Resolution is an enhancement, never a gate on storing the
                # message's entities: fall back to the unresolved path.
                logger.warning(
                    "Entity resolution failed for message %s; storing mentions unresolved",
                    message_id,
                    exc_info=True,
                )
                resolutions = [None] * len(result.entities)

        for entity, resolution, entity_embedding in zip(
            result.entities, resolutions, entity_embeddings, strict=True
        ):
            node_id = await self._persist_entity(
                entity,
                resolution,
                typed_nodes=typed_nodes,
                stats=stats,
                embedding=entity_embedding,
            )
            if node_id is None:
                continue
            name_key = entity.name.lower().strip()
            entity_name_to_id[name_key] = node_id
            typed = (entity.type.upper(), getattr(entity, "subtype", None), node_id)
            if typed not in typed_nodes.setdefault(name_key, []):
                typed_nodes[name_key].append(typed)
            mention_id = getattr(entity, "id", None)
            if mention_id is not None:
                mention_id_to_node_id[mention_id] = node_id

            await self._link_message_to_entity(
                message_id,
                node_id,
                confidence=entity.confidence,
                start_pos=entity.start_pos,
                end_pos=entity.end_pos,
            )

        return entity_name_to_id, mention_id_to_node_id, typed_nodes

    async def _persist_entity(
        self,
        entity: ExtractedEntity,
        resolution: EntityResolution | None,
        *,
        typed_nodes: dict[str, list[tuple[str, str | None, str]]],
        stats: dict[str, int] | None = None,
        embedding: list[float] | None = None,
    ) -> str | None:
        """Write (or reuse) the node for one mention and return its id.

        Args:
            entity: The extracted mention.
            resolution: Its resolution decision, or ``None`` when resolution
                did not run.
            typed_nodes: Nodes already written for this message, by
                lowercased name, which is how an intra-episode merge finds the
                anchor mention's node. Resolution never crosses a type, so the
                anchor is looked up under this mention's type: a same-named
                mention of another type written in between must not catch it.
            stats: Optional counter dict, incremented under
                ``"entities_merged"`` or ``"entities_created"`` according to
                what this mention actually did.
            embedding: Embedding of the mention name, written with the node.
                ``None`` stores a new node without one and leaves an existing
                node's embedding unchanged.

        Returns:
            The node id the message should be linked to, or ``None`` when
            nothing could be written.
        """
        action = resolution.action if resolution is not None else "created"

        def episode_anchor(name: str | None) -> str | None:
            """The node this message already wrote for ``name`` with this type."""
            if not name:
                return None
            wanted = entity.type.upper()
            for node_type, _, node_id in typed_nodes.get(name.lower().strip(), []):
                if node_type == wanted:
                    return node_id
            return None

        if action == "merged" and resolution is not None:
            target_id = resolution.matched_entity_id or episode_anchor(
                resolution.matched_entity_name
            )
            if target_id is not None:
                surface = entity.name.strip()
                if surface and surface.lower() != (resolution.canonical_name or "").strip().lower():
                    await self._client.execute_write(
                        queries.ADD_ENTITY_ALIAS,
                        {"id": target_id, "alias": surface},
                    )
                # No MERGE runs on this path, so add the label the current
                # ontology declares for the mention, as the create path's
                # ON MATCH would.
                subtype = getattr(entity, "subtype", None)
                label_query = build_add_ontology_label_query(
                    entity.type, subtype, self._node_label(entity.type, subtype)
                )
                if label_query is not None:
                    await self._client.execute_write(label_query, {"id": target_id})
                if stats is not None:
                    stats["entities_merged"] = stats.get("entities_merged", 0) + 1
                return target_id
            # The anchor was never written (an extractor produced a mention
            # the create path rejected) — fall through and create the node.
            logger.debug(
                "Resolution merged %r onto an entity that was not written; creating it instead",
                entity.name,
            )

        entity_id = str(uuid4())
        subtype = getattr(entity, "subtype", None)
        create_query = build_create_entity_query(
            entity.type, subtype, ontology_label=self._node_label(entity.type, subtype)
        )
        rows = await self._client.execute_write(
            create_query,
            {
                "id": entity_id,
                "name": entity.name,
                "type": entity.type,
                "subtype": subtype,
                "canonical_name": (
                    resolution.canonical_name if resolution is not None else entity.name
                )
                or entity.name,
                "description": None,
                "embedding": embedding,
                "confidence": entity.confidence,
                "metadata": self._entity_metadata(entity, resolution),
                "location": None,  # Required for LOCATION entities
            },
        )
        # The query MERGEs on (name, type): when the node already existed,
        # ON MATCH keeps its original id and the freshly minted one is
        # discarded. Adopt what the database actually holds, otherwise every
        # later write keyed on the generated id silently does nothing.
        entity_id = _stored_entity_id(rows, entity_id)

        if stats is not None:
            stats["entities_created"] = stats.get("entities_created", 0) + 1

        if action == "review" and resolution is not None:
            # A stored candidate carries its id; an intra-episode one is the
            # node this message wrote for the anchor mention.
            review_target = resolution.matched_entity_id or episode_anchor(
                resolution.matched_entity_name
            )
            if review_target is not None and review_target != entity_id:
                await self._client.execute_write(
                    queries.CREATE_SAME_AS_RELATIONSHIP,
                    {
                        "source_id": entity_id,
                        "target_id": review_target,
                        "confidence": resolution.score,
                        "match_type": resolution.match_type or "hybrid",
                        "status": "pending",
                    },
                )

        return entity_id

    async def _extract_and_link_entities(
        self,
        message: Message,
        *,
        extract_relations: bool = True,
        user_identifier: str | None = None,
        embed_entities: bool = True,
        extraction: ExtractionResult | None = None,
    ) -> None:
        """Extract entities from message and link them.

        Runs after the message is stored, so an extractor or embedder error
        raises with the message already written.

        Args:
            message: The message to extract entities from
            extract_relations: Whether to also extract and store relations between entities
            user_identifier: Tenant this message belongs to, used to scope
                resolution candidates when ``resolution.scope="user"``.
            embed_entities: Whether to embed the extracted entity names. False
                (the caller turned embeddings off) never calls the embedder and
                stores new entities without an embedding; an existing entity
                keeps the embedding it has.
            extraction: What the extractor returned for this message, when the
                caller has already run it (batch ingest extracts concurrently).
        """
        if self._extractor is None:
            return

        result = (
            extraction if extraction is not None else await self._extractor.extract(message.content)
        )

        # Filter out invalid entities (stopwords, numbers, etc.)
        result = result.filter_invalid_entities(self._ontology)

        # Enforce the ontology (drops forbidden relations; in strict mode also
        # entities whose type the ontology does not declare).
        result = self._apply_ontology(result)

        entity_name_to_id, mention_id_to_node_id, typed_nodes = await self._persist_entities(
            result,
            str(message.id),
            user_identifier=user_identifier,
            embed_entities=embed_entities,
        )

        # Store extracted relations
        if extract_relations and result.relations:
            await self._store_relations(
                result.relations,
                entity_name_to_id,
                message_id=str(message.id),
                evidence=message.content,
                extractor=getattr(self._extractor, "name", None),
                mention_id_to_node_id=mention_id_to_node_id,
                typed_nodes=typed_nodes,
            )

    def _local_endpoints(
        self,
        source_name: str,
        relation_type: str,
        target_name: str,
        entity_name_to_id: dict[str, str],
        typed_nodes: dict[str, list[tuple[str, str | None, str]]],
    ) -> tuple[str | None, str | None]:
        """Pick the nodes this message wrote for a relation's two names.

        A name normally maps onto one node. When it was written under several
        types, the first typed pair the ontology permits for ``relation_type``
        wins; with no ontology, or no permitted pair, the plain name map does.
        """
        sources = typed_nodes.get(source_name, [])
        targets = typed_nodes.get(target_name, [])
        if self._ontology is not None and (len(sources) > 1 or len(targets) > 1):
            for source_type, source_subtype, source_id in sources:
                source_label = self._ontology.label_for(source_type, source_subtype)
                if source_label is None:
                    continue
                for target_type, target_subtype, target_id in targets:
                    target_label = self._ontology.label_for(target_type, target_subtype)
                    if target_label is not None and self._ontology.permits(
                        source_label, relation_type, target_label
                    ):
                        return source_id, target_id
        return entity_name_to_id.get(source_name), entity_name_to_id.get(target_name)

    async def _store_relations(
        self,
        relations: list[Any],
        entity_name_to_id: dict[str, str],
        *,
        message_id: str | None = None,
        evidence: str | None = None,
        extractor: str | None = None,
        mention_id_to_node_id: dict[str, str] | None = None,
        typed_nodes: dict[str, list[tuple[str, str | None, str]]] | None = None,
    ) -> int:
        """Store extracted relations as typed RELATED_TO relationships.

        Resolution order per relation:

        1. If the relation carries ``source_id``/``target_id`` mention ids
           (see ``ExtractedRelation.source_id``/``target_id``) that both
           appear in ``mention_id_to_node_id``, use those resolved node
           ids directly. This is the precise path for extractors that
           decode entities and relations jointly, where two different
           mentions of the same name must not collide.
        2. Otherwise, fall back to the local ``entity_name_to_id`` mapping
           (entities extracted from the same message). When a name was
           written under more than one type, ``typed_nodes`` and the ontology
           pick the pair the relation type permits.
        3. Otherwise, fall back to a name-based lookup in the database,
           which supports relations between entities mentioned in
           different messages.

        Each write carries lightweight provenance — see
        ``queries.CREATE_ENTITY_RELATION_BY_ID`` / ``_BY_NAME`` for how
        ``support``, ``derived``, ``source_message_ids`` and ``evidence``
        accumulate across repeated observations of the same
        (source, type, target) triple.

        Args:
            relations: List of ExtractedRelation objects from the extractor.
            entity_name_to_id: Mapping of lowercase entity names to their
                node ids (entities extracted from the same message).
            message_id: Id of the message these relations were extracted
                from, recorded on ``r.source_message_ids``.
            evidence: Source text (typically the triggering message
                content) used to derive a per-relation evidence snippet —
                see :func:`_relation_evidence`.
            extractor: Name of the extractor that produced ``relations``,
                recorded on ``r.extractor``.
            mention_id_to_node_id: Mapping of per-result mention ids (as
                set on ``ExtractedEntity.id`` and referenced by
                ``ExtractedRelation.source_id``/``target_id``) to the
                Neo4j node id created for that mention.
            typed_nodes: Every ``(type, subtype, node id)`` written under each
                lowercased name in this message (see :meth:`_persist_entities`).

        Returns:
            Number of relations successfully stored.
        """
        if not relations:
            return 0

        mention_id_to_node_id = mention_id_to_node_id or {}
        stored_count = 0

        for relation in relations:
            source_name = relation.source.lower().strip()
            target_name = relation.target.lower().strip()

            # Prefer mention ids, when the relation carries them and both
            # resolve to a node created in this extraction call — precise
            # even when the same name is mentioned more than once.
            source_id = None
            target_id = None
            source_mention_id = getattr(relation, "source_id", None)
            target_mention_id = getattr(relation, "target_id", None)
            if source_mention_id is not None and target_mention_id is not None:
                source_id = mention_id_to_node_id.get(source_mention_id)
                target_id = mention_id_to_node_id.get(target_mention_id)

            # Fall back to the local per-message name mapping.
            if not (source_id and target_id):
                source_id, target_id = self._local_endpoints(
                    source_name,
                    relation.relation_type,
                    target_name,
                    entity_name_to_id,
                    typed_nodes or {},
                )

            params = {
                "id": str(uuid4()),
                "relation_type": relation.relation_type,
                "confidence": relation.confidence,
                "derived": getattr(relation, "derived", False),
                "extractor": extractor,
                "message_id": message_id,
                "evidence": _relation_evidence(evidence, relation.source, relation.target),
            }

            if source_id and target_id:
                # Both endpoints landed on the same node -- two surface forms
                # that resolution merged together. "X has no relationship with
                # Y" sentences are the common source. A self-loop RELATED_TO is
                # never what the extractor meant, so drop the relation.
                if source_id == target_id:
                    logger.debug(
                        "Skipping self-referential relation %r -[%s]-> %r: both "
                        "endpoints resolved to entity %s",
                        relation.source,
                        relation.relation_type,
                        relation.target,
                        source_id,
                    )
                    continue
                # Both entities resolved, use the ID-based query.
                await self._client.execute_write(
                    queries.CREATE_ENTITY_RELATION_BY_ID,
                    {"source_id": source_id, "target_id": target_id, **params},
                )
                stored_count += 1
            else:
                # Try name-based lookup for cross-message relations. The query
                # yields no rows when either endpoint cannot be found *or*
                # when both names resolve to one node (its own self-loop
                # guard) -- either way nothing was stored.
                result = await self._client.execute_write(
                    queries.CREATE_ENTITY_RELATION_BY_NAME,
                    {"source_name": relation.source, "target_name": relation.target, **params},
                )
                if result:
                    stored_count += 1
                else:
                    logger.debug(
                        "Stored no edge for relation %r -[%s]-> %r: an endpoint "
                        "is unknown, or both resolve to the same entity",
                        relation.source,
                        relation.relation_type,
                        relation.target,
                    )

        return stored_count

    async def get_conversation_summary(
        self,
        session_id: str,
        *,
        max_tokens: int = 500,
        include_entities: bool = True,
        summarizer: Callable[[str], str | Awaitable[str]] | None = None,
    ) -> ConversationSummary:
        """
        Generate a summary of a conversation.

        This method creates a comprehensive summary of the conversation including
        key points discussed, entities mentioned, and topics covered.

        Args:
            session_id: Session to summarize
            max_tokens: Approximate max length of summary (used as hint for summarizer)
            include_entities: Whether to include key entities in the result
            summarizer: Custom summarizer function. If not provided, returns a
                basic summary built from message content. The function should
                accept a conversation transcript string and return a summary string.

                Example with OpenAI:
                    async def openai_summarize(text: str) -> str:
                        response = await client.chat.completions.create(
                            model="gpt-4o-mini",
                            messages=[
                                {"role": "system", "content": "Summarize this conversation concisely."},
                                {"role": "user", "content": text}
                            ]
                        )
                        return response.choices[0].message.content

        Returns:
            ConversationSummary with summary text and metadata

        Example:
            # Basic summary (no LLM)
            summary = await memory.short_term.get_conversation_summary("session-123")

            # With custom OpenAI summarizer
            async def my_summarizer(text):
                # Your LLM call here
                return await openai_client.summarize(text)

            summary = await memory.short_term.get_conversation_summary(
                "session-123",
                summarizer=my_summarizer
            )
        """
        # Get conversation
        conv = await self.get_conversation(session_id)

        if not conv.messages:
            return ConversationSummary(
                session_id=session_id,
                summary="No messages in this conversation.",
                message_count=0,
            )

        # Build transcript for summarization
        transcript_lines = []
        for msg in conv.messages:
            transcript_lines.append(f"{msg.role.value.upper()}: {msg.content}")
        transcript = "\n".join(transcript_lines)

        # Get time range
        first_time = conv.messages[0].created_at
        last_time = conv.messages[-1].created_at
        time_range = (first_time, last_time)

        # Get key entities if requested
        key_entities: list[str] = []
        if include_entities:
            entity_results = await self._client.execute_read(
                queries.GET_SUMMARY_ENTITIES, {"session_id": session_id}
            )
            key_entities = [row["name"] for row in entity_results]

        # Generate summary
        if summarizer is None and self._default_llm_provider is not None:
            # Auto-summarize via the configured LLMProvider when no explicit
            # callable is supplied. Wraps the provider in a ``summarizer``-
            # shaped callable so the rest of this path stays uniform.
            summarizer = _llm_summarizer(self._default_llm_provider, max_tokens=max_tokens)

        if summarizer is not None:
            # Use custom summarizer (may be sync or async)
            import asyncio
            import inspect

            if inspect.iscoroutinefunction(summarizer):
                summary_text: str = await summarizer(transcript)
            else:
                # Run sync function in executor to avoid blocking
                loop = asyncio.get_event_loop()
                # run_in_executor returns Awaitable[Any]; cast to str at this boundary
                summary_text = cast(str, await loop.run_in_executor(None, summarizer, transcript))
        else:
            # Build basic summary without LLM
            summary_text = self._build_basic_summary(conv.messages, max_tokens)

        # Extract key topics (simple keyword extraction from summary)
        key_topics = self._extract_key_topics(summary_text)

        return ConversationSummary(
            session_id=session_id,
            summary=summary_text,
            message_count=len(conv.messages),
            time_range=time_range,
            key_entities=key_entities,
            key_topics=key_topics,
        )

    def _build_basic_summary(self, messages: list[Message], max_tokens: int) -> str:
        """Build a basic summary without using an LLM."""
        if not messages:
            return "Empty conversation."

        # Count messages by role
        role_counts: dict[str, int] = {}
        for msg in messages:
            role = msg.role.value
            role_counts[role] = role_counts.get(role, 0) + 1

        # Get first user message as topic indicator
        first_user_msg = None
        for msg in messages:
            if msg.role == MessageRole.USER:
                first_user_msg = msg.content[:200]
                break

        # Build summary
        parts = []
        parts.append(f"Conversation with {len(messages)} messages")

        role_str = ", ".join(f"{count} {role}" for role, count in role_counts.items())
        parts.append(f"({role_str}).")

        if first_user_msg:
            parts.append(
                f'Started with: "{first_user_msg}..."'
                if len(first_user_msg) == 200
                else f'Started with: "{first_user_msg}"'
            )

        # Add time info
        if messages[0].created_at and messages[-1].created_at:
            duration = messages[-1].created_at - messages[0].created_at
            if duration.total_seconds() > 0:
                if duration.days > 0:
                    parts.append(f"Duration: {duration.days} days.")
                elif duration.seconds > 3600:
                    parts.append(f"Duration: {duration.seconds // 3600} hours.")
                elif duration.seconds > 60:
                    parts.append(f"Duration: {duration.seconds // 60} minutes.")

        return " ".join(parts)

    def _extract_key_topics(self, text: str) -> list[str]:
        """Extract key topics from summary text (simple keyword extraction)."""
        # Simple extraction - could be enhanced with NLP
        import re

        # Common stop words to filter out
        stop_words = {
            "the",
            "a",
            "an",
            "is",
            "are",
            "was",
            "were",
            "be",
            "been",
            "being",
            "have",
            "has",
            "had",
            "do",
            "does",
            "did",
            "will",
            "would",
            "could",
            "should",
            "may",
            "might",
            "must",
            "shall",
            "can",
            "need",
            "dare",
            "ought",
            "used",
            "to",
            "of",
            "in",
            "for",
            "on",
            "with",
            "at",
            "by",
            "from",
            "as",
            "into",
            "through",
            "during",
            "before",
            "after",
            "above",
            "below",
            "between",
            "under",
            "again",
            "further",
            "then",
            "once",
            "here",
            "there",
            "when",
            "where",
            "why",
            "how",
            "all",
            "each",
            "few",
            "more",
            "most",
            "other",
            "some",
            "such",
            "no",
            "nor",
            "not",
            "only",
            "own",
            "same",
            "so",
            "than",
            "too",
            "very",
            "just",
            "and",
            "but",
            "if",
            "or",
            "because",
            "until",
            "while",
            "although",
            "this",
            "that",
            "these",
            "those",
            "conversation",
            "messages",
            "user",
            "assistant",
            "started",
            "duration",
        }

        # Extract words
        words = re.findall(r"\b[a-zA-Z]{4,}\b", text.lower())

        # Count frequency
        word_freq: dict[str, int] = {}
        for word in words:
            if word not in stop_words:
                word_freq[word] = word_freq.get(word, 0) + 1

        # Get top topics
        sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
        return [word for word, _ in sorted_words[:5]]
