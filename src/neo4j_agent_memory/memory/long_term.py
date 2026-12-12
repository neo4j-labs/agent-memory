"""Long-term memory for entities, preferences, and facts."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum
from typing import TYPE_CHECKING, Any, Literal, cast
from uuid import UUID, uuid4

from pydantic import Field

from neo4j_agent_memory.core.exceptions import (
    NotFoundError,
    NotSupportedError,
    ValidationError,
)
from neo4j_agent_memory.core.memory import BaseMemory, MemoryEntry
from neo4j_agent_memory.core.protocols import LongTermProtocol
from neo4j_agent_memory.graph import queries
from neo4j_agent_memory.graph.query_builder import (
    build_add_ontology_label_query,
    build_create_entity_query,
)

logger = logging.getLogger(__name__)

# =============================================================================
# DEDUPLICATION CONFIGURATION
# =============================================================================


@dataclass
class DeduplicationConfig:
    """Configuration for entity deduplication on ingest.

    The deduplication process uses embedding similarity to identify potential
    duplicate entities. Depending on the similarity score, entities are either:
    - Auto-merged (score >= auto_merge_threshold)
    - Flagged for review (score >= flag_threshold but < auto_merge_threshold)
    - Treated as distinct (score < flag_threshold)

    The band defaults mirror
    :class:`~neo4j_agent_memory.config.settings.ResolutionConfig` — there is
    one set of thresholds in v0.7 and the message-ingestion path uses those.
    Before they were aligned, ``add_entity`` without an ontology resolver
    banded at 0.95/0.85 while ingestion banded at 0.90/0.85, so the same pair
    of names merged on one path and only got flagged on the other.

    Attributes:
        enabled: Whether deduplication is enabled (default True)
        auto_merge_threshold: Similarity threshold for automatic merging
            (default 0.90, matching ``ResolutionConfig.auto_merge_threshold``)
        flag_threshold: Similarity threshold for flagging potential duplicates
            (default 0.85, matching ``ResolutionConfig.review_threshold``)
        use_fuzzy_matching: Also check fuzzy string matching (default True)
        fuzzy_threshold: Threshold for fuzzy matching ratio (default 0.85,
            matching ``ResolutionConfig.fuzzy_threshold``)
        max_candidates: Maximum number of candidates to check (default 12,
            matching ``ResolutionConfig.candidate_limit``)
        match_same_type_only: Only match entities of the same type (default True)
    """

    enabled: bool = True
    auto_merge_threshold: float = 0.90
    flag_threshold: float = 0.85
    use_fuzzy_matching: bool = True
    fuzzy_threshold: float = 0.85
    max_candidates: int = 12
    match_same_type_only: bool = True

    def __post_init__(self) -> None:
        """Validate configuration."""
        # Check ranges first
        if not (0 <= self.flag_threshold <= 1):
            raise ValueError("flag_threshold must be between 0 and 1")
        if not (0 <= self.auto_merge_threshold <= 1):
            raise ValueError("auto_merge_threshold must be between 0 and 1")
        if not (0 <= self.fuzzy_threshold <= 1):
            raise ValueError("fuzzy_threshold must be between 0 and 1")
        # Then check threshold order
        if self.auto_merge_threshold < self.flag_threshold:
            raise ValueError("auto_merge_threshold must be >= flag_threshold")

    @classmethod
    def from_resolution_config(cls, config: ResolutionConfig) -> DeduplicationConfig:
        """Derive dedup settings from the resolution settings.

        There is one set of thresholds in v0.7, living on
        :class:`~neo4j_agent_memory.config.settings.ResolutionConfig`. This
        projects them onto the older deduplication shape so both the ingestion
        path and :meth:`LongTermMemory.add_entity` band identically.

        Args:
            config: The resolution settings to mirror.

        Returns:
            A :class:`DeduplicationConfig` with the same bands and candidate
            budget.
        """
        return cls(
            enabled=True,
            auto_merge_threshold=config.auto_merge_threshold,
            flag_threshold=config.review_threshold,
            fuzzy_threshold=config.fuzzy_threshold,
            max_candidates=config.candidate_limit,
        )


@dataclass
class DeduplicationResult:
    """Result of a deduplication check.

    Attributes:
        is_duplicate: Whether the entity was identified as a duplicate
        action: Action taken ('none', 'merged', 'flagged')
        matched_entity_id: ID of the matched entity (if any)
        matched_entity_name: Name of the matched entity (if any)
        similarity_score: Similarity score with matched entity
        match_type: Type of match ('embedding', 'fuzzy', 'both')
    """

    is_duplicate: bool = False
    action: str = "none"  # 'none', 'merged', 'flagged'
    matched_entity_id: UUID | None = None
    matched_entity_name: str | None = None
    similarity_score: float = 0.0
    match_type: str | None = None


@dataclass
class DuplicateCandidate:
    """A potential duplicate entity.

    Attributes:
        entity_id: ID of the potential duplicate entity
        entity_name: Name of the entity
        canonical_name: Canonical name (if set)
        entity_type: Type of the entity
        similarity_score: Embedding similarity score
        fuzzy_score: Fuzzy string match score (if computed)
        relationship_status: Status of SAME_AS relationship ('pending', 'confirmed', 'rejected')
    """

    entity_id: UUID
    entity_name: str
    canonical_name: str | None
    entity_type: str
    similarity_score: float
    fuzzy_score: float | None = None
    relationship_status: str = "pending"


@dataclass
class DeduplicationStats:
    """Statistics about entity deduplication.

    Attributes:
        total_entities: Total number of entities
        merged_entities: Number of merged entities
        same_as_relationships: Number of SAME_AS relationships
        pending_reviews: Number of pending duplicate reviews
    """

    total_entities: int = 0
    merged_entities: int = 0
    same_as_relationships: int = 0
    pending_reviews: int = 0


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


# Node properties written by ``BackgroundEnrichmentService._update_entity``.
# They live on the node (not inside the metadata JSON) so Cypher can filter on
# them; ``_enrichment_metadata`` folds them back into ``Entity.metadata`` so the
# Python API surfaces them too.
_ENRICHMENT_NODE_PROPERTIES = (
    "enriched_description",
    "enriched_summary",
    "wikipedia_url",
    "wikidata_id",
    "image_url",
    "enrichment_provider",
)

# Keys inside the ``enrichment_data`` JSON blob that are renamed on the way out,
# so ``Entity.metadata`` uses the same names as
# ``EnrichmentResult.to_entity_attributes()``.
_ENRICHMENT_DATA_RENAMES = {
    "description": "enriched_description",
    "summary": "enriched_summary",
    "metadata": "enrichment_metadata",
    "confidence": "enrichment_confidence",
    "retrieved_at": "enriched_at",
}


def _enrichment_metadata(data: dict[str, Any]) -> dict[str, Any]:
    """Extract enrichment fields from an entity node into a metadata dict.

    Background enrichment writes its results as node properties plus an
    ``enrichment_data`` JSON blob (see
    :meth:`neo4j_agent_memory.enrichment.background.BackgroundEnrichmentService._update_entity`).
    Without this, every enrichment field was dropped when the node was parsed
    into an :class:`Entity`, so ``entity.metadata["wikipedia_url"]`` was always
    missing even after a successful enrichment.
    """
    extracted: dict[str, Any] = {}

    raw = data.get("enrichment_data")
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            parsed = None
        if isinstance(parsed, dict):
            for raw_key, value in parsed.items():
                if value is None:
                    continue
                key = str(raw_key)
                extracted[_ENRICHMENT_DATA_RENAMES.get(key, key)] = value

    # Node properties win over the JSON blob: they are what Cypher reads.
    for prop in _ENRICHMENT_NODE_PROPERTIES:
        value = data.get(prop)
        if value is not None:
            extracted[prop] = value

    enriched_at = data.get("enriched_at")
    if enriched_at is not None:
        extracted["enriched_at"] = _to_python_datetime(enriched_at).isoformat()

    return extracted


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


if TYPE_CHECKING:
    from neo4j_agent_memory.config.settings import ResolutionConfig
    from neo4j_agent_memory.embeddings.base import Embedder
    from neo4j_agent_memory.enrichment.background import BackgroundEnrichmentService
    from neo4j_agent_memory.extraction.base import EntityExtractor
    from neo4j_agent_memory.graph.client import Neo4jClient
    from neo4j_agent_memory.ontology.models import OntologyDocument
    from neo4j_agent_memory.resolution.base import EntityResolver
    from neo4j_agent_memory.services.geocoder import Geocoder


class EntityType(str, Enum):
    """Standard entity types (legacy enum for backward compatibility).

    For new code, prefer using string types directly with the POLE+O model:
    - PERSON: Individuals, aliases, personas
    - OBJECT: Physical/digital items (vehicles, phones, documents)
    - LOCATION: Geographic areas, addresses, places
    - EVENT: Incidents connecting entities across time/place
    - ORGANIZATION: Companies, non-profits, groups
    """

    # POLE+O types
    PERSON = "PERSON"
    OBJECT = "OBJECT"
    LOCATION = "LOCATION"
    EVENT = "EVENT"
    ORGANIZATION = "ORGANIZATION"

    # Legacy types (mapped to POLE+O)
    CONCEPT = "CONCEPT"  # -> typically OBJECT or custom
    EMOTION = "EMOTION"  # -> typically OBJECT:EMOTION
    PREFERENCE = "PREFERENCE"  # -> stored separately
    FACT = "FACT"  # -> stored separately


# POLE+O type constants for convenience
POLEO_TYPES = ["PERSON", "OBJECT", "LOCATION", "EVENT", "ORGANIZATION"]


def normalize_entity_type(entity_type: str | EntityType) -> str:
    """Normalize entity type to uppercase string."""
    if isinstance(entity_type, EntityType):
        return entity_type.value
    return entity_type.upper()


def parse_entity_type(type_str: str) -> tuple[str, str | None]:
    """Parse entity type string into (type, subtype).

    Supports format "TYPE" or "TYPE:SUBTYPE".

    Examples:
        parse_entity_type("PERSON") -> ("PERSON", None)
        parse_entity_type("OBJECT:VEHICLE") -> ("OBJECT", "VEHICLE")
        parse_entity_type("location:address") -> ("LOCATION", "ADDRESS")
    """
    if ":" in type_str:
        parts = type_str.upper().split(":", 1)
        return parts[0], parts[1] if len(parts) > 1 else None
    return type_str.upper(), None


class Entity(MemoryEntry):
    """An entity extracted from conversations or documents.

    Supports the POLE+O data model (Person, Object, Location, Event, Organization)
    with optional subtypes for finer classification.

    Attributes:
        name: Entity name
        canonical_name: Resolved canonical name (after entity resolution)
        type: Entity type (PERSON, OBJECT, LOCATION, EVENT, ORGANIZATION)
        subtype: Optional subtype (e.g., VEHICLE for OBJECT, ADDRESS for LOCATION)
        description: Optional entity description
        confidence: Confidence score from extraction/resolution
        aliases: Alternative names for this entity
        attributes: Additional flexible attributes
        source_id: ID of source message/document
    """

    name: str = Field(description="Entity name")
    canonical_name: str | None = Field(default=None, description="Resolved canonical name")
    type: str = Field(description="Entity type (PERSON, OBJECT, LOCATION, EVENT, ORGANIZATION)")
    subtype: str | None = Field(
        default=None, description="Entity subtype (e.g., VEHICLE for OBJECT)"
    )
    description: str | None = Field(default=None, description="Entity description")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Confidence score")
    aliases: list[str] = Field(default_factory=list, description="Alternative names")
    attributes: dict[str, Any] = Field(
        default_factory=dict, description="Additional entity attributes"
    )
    source_id: UUID | None = Field(default=None, description="Source message/document ID")

    @property
    def display_name(self) -> str:
        """Get the display name (canonical if available)."""
        return self.canonical_name or self.name

    @property
    def full_type(self) -> str:
        """Get full type including subtype if present."""
        if self.subtype:
            return f"{self.type}:{self.subtype}"
        return self.type

    @property
    def entity_type(self) -> EntityType | None:
        """Get EntityType enum if type matches, for backward compatibility."""
        try:
            return EntityType(self.type)
        except ValueError:
            return None


class Relationship(MemoryEntry):
    """A relationship between entities with temporal bounds."""

    source_id: UUID = Field(description="Source entity ID")
    target_id: UUID = Field(description="Target entity ID")
    type: str = Field(description="Relationship type")
    description: str | None = Field(default=None, description="Relationship description")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Confidence score")
    valid_from: datetime | None = Field(default=None, description="Start of validity")
    valid_until: datetime | None = Field(default=None, description="End of validity")
    attributes: dict[str, Any] = Field(
        default_factory=dict, description="Additional relationship attributes"
    )


@dataclass(frozen=True)
class EntityLinkResult:
    """Transient outcome of linking a statement reference to an entity."""

    name: str | None
    entity_id: UUID | None = None
    linked: bool = False
    reason: Literal["not_requested", "linking_failed"] | None = None

    def as_response(self) -> dict[str, Any]:
        """Return the stable integration/MCP response representation."""
        return {
            "name": self.name,
            "id": str(self.entity_id) if self.entity_id is not None else None,
            "linked": self.linked,
            "reason": self.reason,
        }


class Preference(MemoryEntry):
    """A user preference."""

    category: str = Field(description="Preference category")
    preference: str = Field(description="The preference statement")
    context: str | None = Field(default=None, description="When/where preference applies")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Confidence score")
    linked_entities: list[UUID] = Field(default_factory=list, description="Linked entity IDs")
    linking_results: dict[str, EntityLinkResult] = Field(
        default_factory=dict,
        exclude=True,
        description="Transient subject/object linking outcomes; never persisted as metadata",
    )


class Fact(MemoryEntry):
    """A declarative fact about the user or domain."""

    subject: str = Field(description="Fact subject")
    predicate: str = Field(description="Fact predicate/relationship")
    object: str = Field(description="Fact object")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Confidence score")
    source_id: UUID | None = Field(default=None, description="Source message/document ID")
    valid_from: datetime | None = Field(default=None, description="Start of validity")
    valid_until: datetime | None = Field(default=None, description="End of validity")
    linking_results: dict[str, EntityLinkResult] = Field(
        default_factory=dict,
        exclude=True,
        description="Transient subject/object linking outcomes; never persisted as metadata",
    )

    @property
    def as_triple(self) -> tuple[str, str, str]:
        """Return fact as (subject, predicate, object) triple."""
        return (self.subject, self.predicate, self.object)


class LongTermMemory(BaseMemory[Entity], LongTermProtocol):
    """
    Long-term/Declarative memory stores facts, preferences, and entities.

    Provides:
    - Entity storage with resolution/deduplication
    - User preferences with categories
    - Facts with temporal validity
    - Relationships between entities

    Supports the POLE+O data model (Person, Object, Location, Event, Organization)
    as the default entity schema, but allows custom entity types via configuration.
    """

    def __init__(
        self,
        client: Neo4jClient,
        embedder: Embedder | None = None,
        extractor: EntityExtractor | None = None,
        resolver: EntityResolver | None = None,
        geocoder: Geocoder | None = None,
        enrichment_service: BackgroundEnrichmentService | None = None,
        entity_types: list[str] | None = None,
        strict_types: bool = False,
        deduplication: DeduplicationConfig | None = None,
        *,
        multi_tenant: bool = False,
        ontology: OntologyDocument | None = None,
        validation_mode: Literal["permissive", "strict"] = "permissive",
    ):
        """Initialize long-term memory.

        Args:
            client: Neo4j client for database operations
            embedder: Optional embedder for semantic search
            extractor: Optional entity extractor
            resolver: Optional entity resolver for deduplication
            geocoder: Optional geocoder for Location entities
            enrichment_service: Optional background enrichment service
            entity_types: Allowed entity types (defaults to POLE+O)
            strict_types: If True, reject entities with unknown types
            deduplication: Optional deduplication configuration (defaults to enabled)
            multi_tenant: If True, ``add_preference`` raises when
                ``user_identifier`` is omitted.
            ontology: The effective ontology, when one is configured. Wired by
                :class:`~neo4j_agent_memory.MemoryClient` from its resolved
                ontology.
            validation_mode: ``"strict"`` makes :meth:`add_entity` and
                :meth:`add_relationship` raise
                :class:`~neo4j_agent_memory.core.exceptions.ValidationError`
                for anything the ontology does not declare; ``"permissive"``
                (the default, and the pre-v0.7 behaviour) writes it anyway.
                Ignored when ``ontology`` is ``None``.
        """
        super().__init__(client, embedder, extractor)
        self._multi_tenant = multi_tenant
        self._resolver = resolver
        self._geocoder = geocoder
        self._enrichment_service = enrichment_service
        self._entity_types = entity_types or POLEO_TYPES
        self._strict_types = strict_types
        self._deduplication = deduplication or DeduplicationConfig()
        self._ontology = ontology
        self._validation_mode = validation_mode

    def _enforce_multi_tenant(self, user_identifier: str | None) -> None:
        """Raise if multi-tenant is on and ``user_identifier`` is missing."""
        if self._multi_tenant and user_identifier is None:
            raise ValueError(
                "MemorySettings.memory.multi_tenant=True but no "
                "user_identifier was supplied. Pass user_identifier= to "
                "scope this preference."
            )

    def _validate_entity_type(self, entity_type: str) -> str:
        """Validate and normalize entity type."""
        normalized = normalize_entity_type(entity_type)
        base_type, _ = parse_entity_type(normalized)

        if self._strict_types and base_type not in self._entity_types:
            raise ValueError(
                f"Unknown entity type: {base_type}. Allowed types: {self._entity_types}"
            )

        return normalized

    @property
    def _strict_ontology(self) -> OntologyDocument | None:
        """The ontology to enforce, or ``None`` when enforcement is off."""
        if self._validation_mode != "strict" or self._ontology is None:
            return None
        return self._ontology

    def _enforce_declared_entity(self, entity_type: str, subtype: str | None) -> None:
        """Reject an entity type the ontology does not declare (strict mode).

        Args:
            entity_type: POLE+O type of the entity being written.
            subtype: Optional subtype.

        Raises:
            ValidationError: In strict mode, when the ontology declares no
                entity type for this pair.
        """
        ontology = self._strict_ontology
        if ontology is None or ontology.declares(entity_type, subtype):
            return
        full_type = f"{entity_type}:{subtype}" if subtype else entity_type
        raise ValidationError(
            f"Entity type {full_type!r} is not declared by ontology "
            f"{ontology.domain.name!r} (validation_mode='strict'). Declared "
            f"labels: {', '.join(ontology.labels()) or 'none'}.",
            details={
                "entity_type": entity_type,
                "subtype": subtype,
                "ontology": ontology.domain.name,
                "declared_labels": ontology.labels(),
            },
        )

    def _canonical_relationship_type(self, relationship_type: str) -> str:
        """The ontology's spelling of ``relationship_type``, matched case-insensitively.

        Returns ``relationship_type`` unchanged when there is no ontology or it
        declares no such type.
        """
        if self._ontology is None:
            return relationship_type
        wanted = relationship_type.lower()
        for declared in self._ontology.relationship_types():
            if declared.lower() == wanted:
                return declared
        return relationship_type

    async def _enforce_declared_relationship(
        self,
        source_id: UUID | str,
        target_id: UUID | str,
        relationship_type: str,
    ) -> None:
        """Reject a relationship the ontology does not permit (strict mode).

        Looks both endpoints' POLE+O typing up in one read, maps each onto its
        ontology label, and checks the ``(source, type, target)`` pattern.

        An ontology that declares **no** relationships is not a statement that
        the graph may hold none — it is a schema that says nothing about
        edges, and it cannot express a violation. This mirrors
        :meth:`ExtractionResult.validate_relations
        <neo4j_agent_memory.extraction.base.ExtractionResult.validate_relations>`,
        which passes a result through untouched for the same reason. It also
        keeps ``SchemaModel.CUSTOM`` usable: the ad-hoc document
        :meth:`MemoryClient._resolve_ontology` builds from
        ``schema_config.entity_types`` has no way to declare a relationship, so
        enforcing here would make every ``add_relationship`` on a custom schema
        in strict mode unreachable.

        Args:
            source_id: Id of the source ``:Entity`` node.
            target_id: Id of the target ``:Entity`` node.
            relationship_type: The relationship type being written.

        Raises:
            ValidationError: In strict mode, when the relationship type is not
                declared, an endpoint's type is not declared, or the ontology
                does not permit that endpoint pair.
        """
        ontology = self._strict_ontology
        if ontology is None or not ontology.relationships:
            return

        declared = {rel_type.lower() for rel_type in ontology.relationship_types()}
        if relationship_type.lower() not in declared:
            raise ValidationError(
                f"Relationship type {relationship_type!r} is not declared by ontology "
                f"{ontology.domain.name!r} (validation_mode='strict'). Declared types: "
                f"{', '.join(ontology.relationship_types()) or 'none'}.",
                details={
                    "relationship_type": relationship_type,
                    "ontology": ontology.domain.name,
                    "declared_types": ontology.relationship_types(),
                },
            )

        rows = await self._client.execute_read(
            queries.GET_ENTITY_TYPES_FOR_PAIR,
            {"source_id": str(source_id), "target_id": str(target_id)},
        )
        by_id = {str(row["id"]): row for row in rows}

        def label_of(entity_id: UUID | str) -> str | None:
            row = by_id.get(str(entity_id))
            if row is None:
                # The endpoint does not exist; add_relationship's own
                # NotFoundError is the better error for that, so do not
                # pre-empt it here.
                return None
            return ontology.label_for(row.get("type") or "", row.get("subtype"))

        source_label = label_of(source_id)
        target_label = label_of(target_id)
        if source_label is None or target_label is None:
            missing = [
                str(entity_id)
                for entity_id, label in ((source_id, source_label), (target_id, target_label))
                if label is None and str(entity_id) in by_id
            ]
            if not missing:
                return
            raise ValidationError(
                f"Cannot create {relationship_type!r}: entity {', '.join(missing)} has a type "
                f"ontology {ontology.domain.name!r} does not declare "
                "(validation_mode='strict').",
                details={"relationship_type": relationship_type, "entities": missing},
            )

        if not ontology.permits(source_label, relationship_type, target_label):
            raise ValidationError(
                f"Ontology {ontology.domain.name!r} does not permit "
                f"{source_label} -[{relationship_type}]-> {target_label} "
                "(validation_mode='strict').",
                details={
                    "source_label": source_label,
                    "relationship_type": relationship_type,
                    "target_label": target_label,
                    "ontology": ontology.domain.name,
                },
            )

    async def add(self, content: str, **kwargs: Any) -> Entity:
        """Add content as an entity.

        Note: ``add_entity`` returns a ``(Entity, DeduplicationResult)`` tuple;
        this adapter unpacks it so the ``BaseMemory[Entity]`` protocol is satisfied.
        """
        name = kwargs.get("name", content)
        entity_type = kwargs.get("type", "OBJECT")
        entity, _ = await self.add_entity(name, entity_type, **kwargs)
        return entity

    async def add_entity(
        self,
        name: str,
        entity_type: EntityType | str,
        *,
        subtype: str | None = None,
        description: str | None = None,
        aliases: list[str] | None = None,
        attributes: dict[str, Any] | None = None,
        resolve: bool = True,
        generate_embedding: bool = True,
        deduplicate: bool = True,
        geocode: bool = True,
        enrich: bool = True,
        coordinates: tuple[float, float] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[Entity, DeduplicationResult]:
        """
        Add an entity with optional resolution and deduplication.

        Args:
            name: Entity name
            entity_type: Entity type (PERSON, OBJECT, LOCATION, EVENT, ORGANIZATION)
            subtype: Optional subtype (e.g., VEHICLE for OBJECT)
            description: Optional description
            aliases: Optional list of alternative names
            attributes: Optional additional attributes
            resolve: Whether to resolve against existing entities
            generate_embedding: Whether to generate embedding
            deduplicate: Whether to check for duplicate entities
            geocode: Whether to geocode LOCATION entities (requires geocoder)
            enrich: Whether to queue for background enrichment
            coordinates: Optional (latitude, longitude) tuple to set directly
            metadata: Optional metadata

        Returns:
            Tuple of (entity, deduplication_result). If entity was auto-merged,
            returns the existing entity. The deduplication_result indicates
            what action was taken.

        Raises:
            ValidationError: When ``validation_mode="strict"`` and the
                configured ontology declares no entity type for this
                ``(type, subtype)`` pair.
        """
        # Normalize and validate type
        type_str = self._validate_entity_type(
            entity_type.value if isinstance(entity_type, EntityType) else entity_type
        )

        # Parse type and subtype if provided in type string
        parsed_type, parsed_subtype = parse_entity_type(type_str)
        final_subtype = subtype or parsed_subtype

        # Strict mode: the ontology is the contract for what may be written.
        self._enforce_declared_entity(parsed_type, final_subtype)

        canonical_name = name
        confidence = 1.0

        # Resolve against existing entities
        if resolve and self._resolver is not None:
            existing = await self._get_existing_entity_names(parsed_type)
            resolved = await self._resolver.resolve(name, parsed_type, existing_entities=existing)
            canonical_name = resolved.canonical_name
            confidence = resolved.confidence

        # Generate embedding
        embedding = None
        if generate_embedding and self._embedder is not None:
            embedding = await self._embedder.embed(name)

        # Check for duplicates. The ontology resolver needs no embedding (exact,
        # alias and prefix matches carry most merges), so it runs either way;
        # the legacy similarity path skips itself without one.
        dedup_result = DeduplicationResult()
        if deduplicate and self._deduplication.enabled:
            dedup_result = await self._check_for_duplicates(
                name=name,
                entity_type=parsed_type,
                embedding=embedding,
                subtype=final_subtype,
            )

            # If auto-merged onto another surface form, return the existing
            # entity. Re-adding the stored name itself falls through to the
            # MERGE below instead: it lands on the same node, and its ON MATCH
            # applies the description, aliases and location passed here.
            if dedup_result.action == "merged" and dedup_result.matched_entity_id:
                existing_entity = await self._get_entity_by_id(dedup_result.matched_entity_id)
                if existing_entity and existing_entity.name != name:
                    # Add the new name as an alias if not already present
                    if name not in existing_entity.aliases and name != existing_entity.name:
                        await self._add_alias_to_entity(dedup_result.matched_entity_id, name)
                        existing_entity.aliases.append(name)
                    await self._backfill_embedding(existing_entity, embedding)
                    # No MERGE runs on this path; add the current ontology's
                    # label for the requested type, as ON MATCH would.
                    label_query = build_add_ontology_label_query(
                        parsed_type,
                        final_subtype,
                        (
                            self._ontology.node_label(parsed_type, final_subtype)
                            if self._ontology is not None
                            else None
                        ),
                    )
                    if label_query is not None:
                        await self._client.execute_write(
                            label_query, {"id": str(dedup_result.matched_entity_id)}
                        )
                    return existing_entity, dedup_result

        # Geocode if this is a LOCATION entity
        location_point: dict[str, float] | None = None
        if parsed_type == "LOCATION":
            if coordinates is not None:
                # Use provided coordinates
                location_point = {"latitude": coordinates[0], "longitude": coordinates[1]}
            elif geocode and self._geocoder is not None:
                # Geocode the location name
                geocode_result = await self._geocoder.geocode(name)
                if geocode_result is not None:
                    location_point = geocode_result.as_neo4j_point()

        # Create entity
        entity = Entity(
            id=uuid4(),
            name=name,
            canonical_name=canonical_name,
            type=parsed_type,
            subtype=final_subtype,
            description=description,
            embedding=embedding,
            confidence=confidence,
            aliases=aliases or [],
            attributes=attributes or {},
            metadata=metadata or {},
        )

        # Store coordinates in attributes for later access
        if location_point is not None:
            entity.attributes["coordinates"] = location_point

        # Merge attributes into metadata for storage. ``aliases`` is written as
        # a top-level list property instead, so that ``GET_ENTITY_BY_NAME``
        # (``$name IN e.aliases``) can actually find the entity by alias.
        storage_metadata = {**entity.metadata}
        if entity.attributes:
            storage_metadata["attributes"] = entity.attributes

        # Store entity with dynamic labels for type/subtype
        create_query = build_create_entity_query(
            entity.type,
            entity.subtype,
            include_aliases=True,
            ontology_label=(
                self._ontology.node_label(entity.type, entity.subtype)
                if self._ontology is not None
                else None
            ),
        )
        results = await self._client.execute_write(
            create_query,
            {
                "id": str(entity.id),
                "name": entity.name,
                "type": entity.type,
                "subtype": entity.subtype,
                "canonical_name": entity.canonical_name,
                "description": entity.description,
                "embedding": entity.embedding,
                "confidence": entity.confidence,
                "aliases": entity.aliases or [],
                "metadata": _serialize_metadata(storage_metadata) if storage_metadata else None,
                "location": location_point,  # Neo4j Point for LOCATION entities
            },
        )

        # The query MERGEs on (name, type): when a node with that name+type
        # already exists, ``ON MATCH`` keeps its original ``id`` (and any
        # property it already had) and discards the freshly minted one. Adopt
        # what the database actually holds, otherwise callers get an entity
        # whose id matches no node, and every later write keyed on that id —
        # ``add_relationship``, ``link_entity_to_message`` — silently does
        # nothing.
        #
        # The ``id`` check keeps a node written by something other than this
        # library (no ``id`` property) from turning into a KeyError inside
        # ``_parse_entity`` on the write path. Such a node is left as-is.
        if results and results[0].get("e") and results[0]["e"].get("id"):
            entity = self._parse_entity(dict(results[0]["e"]))

        # If flagged for review, create SAME_AS relationship
        if dedup_result.action == "flagged" and dedup_result.matched_entity_id:
            await self._client.execute_write(
                queries.CREATE_SAME_AS_RELATIONSHIP,
                {
                    "source_id": str(entity.id),
                    "target_id": str(dedup_result.matched_entity_id),
                    "confidence": dedup_result.similarity_score,
                    "match_type": dedup_result.match_type or "embedding",
                    "status": "pending",
                },
            )

        # Queue for background enrichment (non-blocking)
        if enrich and self._enrichment_service is not None and self._enrichment_service.is_running:
            await self._enrichment_service.enqueue(
                entity_id=entity.id,
                entity_name=entity.name,
                entity_type=entity.type,
                context=entity.description,
                confidence=entity.confidence,
            )

        return entity, dedup_result

    async def generate_entity_embeddings_batch(
        self,
        *,
        batch_size: int = 128,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> dict[str, int]:
        """Generate embeddings for entities that don't have them.

        Entity analogue of ShortTermMemory.generate_embeddings_batch(). Useful after bulk
        extraction with generate_embeddings=False, or to repair graphs created before entity
        embedding was wired into the extraction path. Idempotent: only touches entities whose
        embedding IS NULL. Embeds the entity name (matching add_entity).

        Returns:
            {"embedded": int, "failed": int, "remaining": int}
        """
        if self._embedder is None:
            return {"embedded": 0, "failed": 0, "remaining": 0}

        total_rows = await self._client.execute_read(queries.COUNT_ENTITIES_WITHOUT_EMBEDDINGS, {})
        total = total_rows[0]["count"] if total_rows else 0
        embedded = 0
        failed = 0

        while True:
            rows = await self._client.execute_read(
                queries.GET_ENTITIES_WITHOUT_EMBEDDINGS, {"skip": 0, "limit": batch_size}
            )
            if not rows:
                break
            progressed = False
            # Batch-embed the names in this page.
            names = [r["name"] for r in rows if r.get("name")]
            try:
                vectors = await self._embedder.embed_batch(names)
                name_to_vec = dict(zip(names, vectors))
            except Exception:  # noqa: BLE001 — degrade to per-name below
                name_to_vec = {}
            for r in rows:
                name = r.get("name")
                vec = name_to_vec.get(name)
                if vec is None and name:
                    try:
                        vec = await self._embedder.embed(name)
                    except Exception:  # noqa: BLE001
                        failed += 1
                        logger.warning("entity embedding failed for id=%s", r.get("id"))
                        continue
                if vec is None:
                    failed += 1
                    continue
                await self._client.execute_write(
                    queries.UPDATE_ENTITY_EMBEDDING, {"id": r["id"], "embedding": vec}
                )
                embedded += 1
                progressed = True
                if on_progress:
                    on_progress(embedded, total)
            if not progressed:
                # Every row in this page failed — avoid an infinite loop.
                break

        remaining_rows = await self._client.execute_read(
            queries.COUNT_ENTITIES_WITHOUT_EMBEDDINGS, {}
        )
        remaining = remaining_rows[0]["count"] if remaining_rows else 0
        return {"embedded": embedded, "failed": failed, "remaining": remaining}

    async def _create_statement_entity(
        self,
        name: str,
        entity_type: str,
        *,
        generate_embedding: bool,
    ) -> Entity:
        """Use the public entity write path for a fact/preference reference."""
        entity, _ = await self.add_entity(
            name,
            entity_type,
            generate_embedding=generate_embedding,
            # Statement linking must not trigger background enrichment as a
            # side effect of recording a fact or preference.
            enrich=False,
        )
        return entity

    async def _link_fact_entities(
        self,
        fact_id: UUID,
        *,
        subject: str,
        object_value: str,
        subject_type: str,
        object_type: str,
        generate_embedding: bool,
    ) -> dict[str, EntityLinkResult]:
        """Link a fact's subject/object and return observable per-role outcomes."""
        results: dict[str, EntityLinkResult] = {}
        references = (
            (subject, subject_type, "subject"),
            (object_value, object_type, "object"),
        )
        for name, entity_type, role in references:
            if not name.strip():
                results[role] = EntityLinkResult(name=name, reason="not_requested")
                continue
            entity: Entity | None = None
            try:
                entity = await self._create_statement_entity(
                    name,
                    entity_type,
                    generate_embedding=generate_embedding,
                )
                rows = await self._client.execute_write(
                    queries.LINK_FACT_TO_ENTITY,
                    {"fact_id": str(fact_id), "entity_id": str(entity.id), "role": role},
                )
                if not rows:
                    raise NotFoundError(
                        f"Could not link fact {fact_id} to entity {entity.id}: no relationship returned"
                    )
            except Exception:
                logger.warning(
                    "Failed to link fact %s to %s entity %r",
                    fact_id,
                    role,
                    name,
                    exc_info=True,
                )
                results[role] = EntityLinkResult(
                    name=entity.display_name if entity is not None else name,
                    entity_id=entity.id if entity is not None else None,
                    reason="linking_failed",
                )
            else:
                results[role] = EntityLinkResult(
                    name=entity.display_name,
                    entity_id=entity.id,
                    linked=True,
                )
        return results

    async def _link_preference_entities(
        self,
        preference_id: UUID,
        *,
        subject: str | None,
        object_value: str | None,
        subject_type: str,
        object_type: str,
        generate_embedding: bool,
    ) -> dict[str, EntityLinkResult]:
        """Link explicit preference references and return per-role outcomes."""
        results: dict[str, EntityLinkResult] = {}
        references = (
            (subject, subject_type, "subject"),
            (object_value, object_type, "object"),
        )
        for name, entity_type, role in references:
            if name is None or not name.strip():
                results[role] = EntityLinkResult(name=name, reason="not_requested")
                continue
            entity: Entity | None = None
            try:
                entity = await self._create_statement_entity(
                    name,
                    entity_type,
                    generate_embedding=generate_embedding,
                )
                rows = await self._client.execute_write(
                    queries.LINK_PREFERENCE_TO_ENTITY,
                    {"preference_id": str(preference_id), "entity_id": str(entity.id)},
                )
                if not rows:
                    raise NotFoundError(
                        f"Could not link preference {preference_id} to entity {entity.id}: "
                        "no relationship returned"
                    )
            except Exception:
                logger.warning(
                    "Failed to link preference %s to %s entity %r",
                    preference_id,
                    role,
                    name,
                    exc_info=True,
                )
                results[role] = EntityLinkResult(
                    name=entity.display_name if entity is not None else name,
                    entity_id=entity.id if entity is not None else None,
                    reason="linking_failed",
                )
            else:
                results[role] = EntityLinkResult(
                    name=entity.display_name,
                    entity_id=entity.id,
                    linked=True,
                )
        return results

    async def add_preference(
        self,
        category: str,
        preference: str,
        *,
        context: str | None = None,
        confidence: float = 1.0,
        generate_embedding: bool = True,
        metadata: dict[str, Any] | None = None,
        user_identifier: str | None = None,
        applies_to: list[Any] | None = None,
        subject: str | None = None,
        object_value: str | None = None,
        subject_type: str = "PERSON",
        object_type: str = "OBJECT",
    ) -> Preference:
        """
        Add a user preference with deduplication.

        If a preference in the same category already exists with high
        semantic similarity, returns the existing one instead of creating
        a duplicate.

        Args:
            category: Preference category (food, music, communication, etc.)
            preference: The preference statement
            context: When/where preference applies
            confidence: Confidence score
            generate_embedding: Whether to generate embedding
            metadata: Optional metadata
            user_identifier: When provided, writes a
                ``(:User)-[:HAS_PREFERENCE]->(:Preference)`` edge linking
                the preference to the user's :User node. Multi-tenant
                deployments should pass this on every call.
            applies_to: Optional list of :class:`EntityRef` describing the
                entities this preference scopes to. Each ref is materialized
                as a ``(:Preference)-[:APPLIES_TO]->(:Entity)`` edge so
                ``get_preferences_for(user, applies_to=...)`` queries can
                find scoped preferences efficiently.
            subject: Optional entity name the preference is about. Linked with
                ``ABOUT`` through the normal entity-resolution path.
            object_value: Optional second entity name referenced by the preference.
            subject_type: Type for ``subject`` when supplied (default: ``PERSON``).
            object_type: Type for ``object_value`` when supplied (default: ``OBJECT``).

        Returns:
            The created or existing preference. Its transient ``linking_results``
            mapping reports the subject/object outcomes without modifying metadata.
        """
        self._enforce_multi_tenant(user_identifier)

        # Generate embedding
        embedding = None
        if generate_embedding and self._embedder is not None:
            text = f"{category}: {preference}"
            if context:
                text += f" ({context})"
            embedding = await self._embedder.embed(text)

        # Check for duplicate preferences (same category, high similarity)
        if self._deduplication.enabled and embedding is not None:
            try:
                dupes = await self._client.execute_read(
                    queries.FIND_DUPLICATE_PREFERENCES,
                    {
                        "embedding": embedding,
                        "limit": 3,
                        "threshold": 0.95,
                        "category": category,
                    },
                )
                if dupes:
                    existing_data = dict(dupes[0]["p"])
                    existing = self._parse_preference(existing_data)
                    existing.metadata["deduplicated"] = True
                    # Even on a dedupe hit we still want to attach the user
                    # and applies-to edges, since this caller may be a
                    # different user pinning the same general preference.
                    if user_identifier is not None:
                        await self._link_user_to_preference(user_identifier, str(existing.id))
                    if applies_to:
                        for ref in applies_to:
                            await self._link_preference_to_entity(str(existing.id), ref)
                    existing.linking_results = await self._link_preference_entities(
                        existing.id,
                        subject=subject,
                        object_value=object_value,
                        subject_type=subject_type,
                        object_type=object_type,
                        generate_embedding=generate_embedding,
                    )
                    return existing
            except Exception:
                pass  # Vector index may not exist yet

        # Create preference
        pref = Preference(
            id=uuid4(),
            category=category,
            preference=preference,
            context=context,
            confidence=confidence,
            embedding=embedding,
            metadata=metadata or {},
        )

        # Store preference
        await self._client.execute_write(
            queries.CREATE_PREFERENCE,
            {
                "id": str(pref.id),
                "category": pref.category,
                "preference": pref.preference,
                "context": pref.context,
                "confidence": pref.confidence,
                "embedding": pref.embedding,
                "metadata": _serialize_metadata(pref.metadata),
            },
        )

        # Set bi-temporal validity bounds on the new preference. ``valid_from``
        # is now; ``valid_until`` stays null until ``supersede_preference``
        # closes the interval.
        await self._client.execute_write(
            "MATCH (p:Preference {id: $id}) SET p.valid_from = datetime()",
            {"id": str(pref.id)},
        )

        # Wire up :HAS_PREFERENCE / :APPLIES_TO when the caller supplied them.
        if user_identifier is not None:
            await self._link_user_to_preference(user_identifier, str(pref.id))
        if applies_to:
            for ref in applies_to:
                await self._link_preference_to_entity(str(pref.id), ref)
        pref.linking_results = await self._link_preference_entities(
            pref.id,
            subject=subject,
            object_value=object_value,
            subject_type=subject_type,
            object_type=object_type,
            generate_embedding=generate_embedding,
        )

        return pref

    async def _link_user_to_preference(self, user_identifier: str, preference_id: str) -> None:
        """Idempotently write ``(:User)-[:HAS_PREFERENCE]->(:Preference)``."""
        await self._client.execute_write(
            """
            MERGE (u:User {identifier: $user_identifier})
            ON CREATE SET u.id = $user_identifier, u.created_at = datetime()
            WITH u
            MATCH (p:Preference {id: $preference_id})
            MERGE (u)-[:HAS_PREFERENCE]->(p)
            """,
            {
                "user_identifier": user_identifier,
                "preference_id": preference_id,
            },
        )

    async def _link_preference_to_entity(
        self,
        preference_id: str,
        ref: Any,
    ) -> None:
        """Write ``(:Preference)-[:APPLIES_TO]->(:Entity)`` for an EntityRef."""
        if getattr(ref, "id", None):
            await self._client.execute_write(
                """
                MATCH (p:Preference {id: $preference_id})
                MATCH (e:Entity {id: $entity_id})
                MERGE (p)-[:APPLIES_TO]->(e)
                """,
                {"preference_id": preference_id, "entity_id": ref.id},
            )
        elif getattr(ref, "type", None):
            await self._client.execute_write(
                f"""
                MATCH (p:Preference {{id: $preference_id}})
                MERGE (e:Entity {{name: $name, type: $type}})
                ON CREATE SET e.id = coalesce(e.id, $name + ':' + $type),
                              e.created_at = datetime(),
                              {queries.entity_keys_set_clause()}
                MERGE (p)-[:APPLIES_TO]->(e)
                """,
                {
                    "preference_id": preference_id,
                    "name": ref.name,
                    "type": ref.type,
                },
            )
        else:
            await self._client.execute_write(
                f"""
                MATCH (p:Preference {{id: $preference_id}})
                MERGE (e:Entity {{name: $name}})
                ON CREATE SET e.id = coalesce(e.id, $name),
                              e.created_at = datetime(),
                              {queries.entity_keys_set_clause()}
                MERGE (p)-[:APPLIES_TO]->(e)
                """,
                {"preference_id": preference_id, "name": ref.name},
            )

    async def supersede_preference(
        self,
        old_preference_id: UUID | str,
        new_preference_id: UUID | str,
    ) -> None:
        """Mark ``old`` as superseded by ``new``.

        Writes ``(:Preference)-[:SUPERSEDED_BY]->(:Preference)`` and sets
        ``old.valid_until = datetime()`` so time-travel queries
        (``get_preferences_for(..., as_of=...)``) return the right snapshot.

        Idempotent: re-running on an already-superseded preference is a
        no-op (the edge MERGEs and ``valid_until`` is only set if null).
        """
        old_id = str(old_preference_id)
        new_id = str(new_preference_id)
        await self._client.execute_write(
            """
            MATCH (old:Preference {id: $old_id})
            MATCH (new:Preference {id: $new_id})
            MERGE (old)-[:SUPERSEDED_BY]->(new)
            SET old.valid_until = coalesce(old.valid_until, datetime())
            """,
            {"old_id": old_id, "new_id": new_id},
        )

    async def get_preferences_for(
        self,
        user_identifier: str,
        *,
        applies_to: Any | None = None,
        active_only: bool = True,
        as_of: datetime | None = None,
    ) -> list[Preference]:
        """Return preferences scoped to a user.

        Args:
            user_identifier: The user whose preferences to return.
            applies_to: Optional :class:`EntityRef` to scope further
                (e.g. preferences scoped to a particular Industry).
            active_only: When ``True`` (default), exclude preferences
                that have been superseded.
            as_of: When provided, only preferences whose validity interval
                contains this timestamp are returned. Implements the
                v0.5 bi-temporal time-travel API on top of valid_from /
                valid_until set by :meth:`add_preference` and
                :meth:`supersede_preference`.
        """
        params: dict[str, Any] = {"user_identifier": user_identifier}
        clauses: list[str] = [
            "MATCH (u:User {identifier: $user_identifier})-[:HAS_PREFERENCE]->(p:Preference)"
        ]
        where: list[str] = []

        if active_only:
            where.append("NOT (p)-[:SUPERSEDED_BY]->(:Preference)")

        if as_of is not None:
            where.append(
                "(p.valid_from IS NULL OR p.valid_from <= datetime($as_of)) "
                "AND (p.valid_until IS NULL OR p.valid_until > datetime($as_of))"
            )
            params["as_of"] = as_of.isoformat()

        if applies_to is not None:
            clauses.append("MATCH (p)-[:APPLIES_TO]->(e:Entity)")
            if getattr(applies_to, "id", None):
                where.append("e.id = $applies_to_id")
                params["applies_to_id"] = applies_to.id
            elif getattr(applies_to, "type", None):
                where.append("e.name = $applies_to_name AND e.type = $applies_to_type")
                params["applies_to_name"] = applies_to.name
                params["applies_to_type"] = applies_to.type
            else:
                where.append("e.name = $applies_to_name")
                params["applies_to_name"] = applies_to.name

        query = "\n".join(clauses)
        if where:
            query += "\nWHERE " + " AND ".join(where)
        query += "\nRETURN DISTINCT p"

        rows = await self._client.execute_read(query, params)
        return [self._parse_preference(dict(r["p"])) for r in rows]

    async def add_fact(
        self,
        subject: str,
        predicate: str,
        obj: str,
        *,
        confidence: float = 1.0,
        valid_from: datetime | None = None,
        valid_until: datetime | None = None,
        generate_embedding: bool = True,
        metadata: dict[str, Any] | None = None,
        subject_type: str = "PERSON",
        object_type: str = "OBJECT",
    ) -> Fact:
        """
        Add a declarative fact with deduplication.

        If a fact with the same subject and predicate already exists
        with high semantic similarity, updates the existing fact's
        confidence instead of creating a duplicate.

        Args:
            subject: Fact subject
            predicate: Fact predicate/relationship
            obj: Fact object
            confidence: Confidence score
            valid_from: Start of validity
            valid_until: End of validity
            generate_embedding: Whether to generate embedding
            metadata: Optional metadata
            subject_type: Type for the subject entity (default: ``PERSON``).
            object_type: Type for the object entity (default: ``OBJECT``).
                Override these defaults for other kinds of triples.

        Returns:
            The created or existing fact. Its transient ``linking_results``
            mapping reports the subject/object outcomes without modifying metadata.
        """
        # Generate embedding
        embedding = None
        if generate_embedding and self._embedder is not None:
            text = f"{subject} {predicate} {obj}"
            embedding = await self._embedder.embed(text)

        # Check for duplicate facts (same subject+predicate, high similarity)
        if self._deduplication.enabled and embedding is not None:
            try:
                dupes = await self._client.execute_read(
                    queries.FIND_DUPLICATE_FACTS,
                    {
                        "embedding": embedding,
                        "limit": 3,
                        "threshold": 0.95,
                        "subject": subject,
                        "predicate": predicate,
                    },
                )
                if dupes:
                    existing_data = dict(dupes[0]["f"])
                    await self._client.execute_write(
                        queries.UPDATE_FACT_CONFIDENCE,
                        {
                            "id": existing_data["id"],
                            "confidence": confidence,
                            "object": obj,
                        },
                    )
                    existing = self._parse_fact(existing_data)
                    existing.metadata["deduplicated"] = True
                    existing.linking_results = await self._link_fact_entities(
                        existing.id,
                        subject=subject,
                        object_value=obj,
                        subject_type=subject_type,
                        object_type=object_type,
                        generate_embedding=generate_embedding,
                    )
                    return existing
            except Exception:
                pass  # Vector index may not exist yet; proceed with creation

        # Create fact
        fact = Fact(
            id=uuid4(),
            subject=subject,
            predicate=predicate,
            object=obj,
            confidence=confidence,
            embedding=embedding,
            valid_from=valid_from,
            valid_until=valid_until,
            metadata=metadata or {},
        )

        # Store fact
        await self._client.execute_write(
            queries.CREATE_FACT,
            {
                "id": str(fact.id),
                "subject": fact.subject,
                "predicate": fact.predicate,
                "object": fact.object,
                "confidence": fact.confidence,
                "embedding": fact.embedding,
                "valid_from": fact.valid_from.isoformat() if fact.valid_from else None,
                "valid_until": fact.valid_until.isoformat() if fact.valid_until else None,
                "metadata": _serialize_metadata(fact.metadata),
            },
        )

        fact.linking_results = await self._link_fact_entities(
            fact.id,
            subject=subject,
            object_value=obj,
            subject_type=subject_type,
            object_type=object_type,
            generate_embedding=generate_embedding,
        )
        return fact

    async def add_relationship(
        self,
        source: Entity | UUID,
        target: Entity | UUID,
        relationship_type: str,
        *,
        description: str | None = None,
        confidence: float = 1.0,
        valid_from: datetime | None = None,
        valid_until: datetime | None = None,
        attributes: dict[str, Any] | None = None,
        message_id: str | None = None,
        evidence: str | None = None,
        extractor: str | None = None,
        derived: bool = False,
    ) -> Relationship:
        """
        Add a relationship between entities.

        Args:
            source: Source entity or ID
            target: Target entity or ID
            relationship_type: Type of relationship
            description: Optional description
            confidence: Confidence score
            valid_from: Start of validity
            valid_until: End of validity
            attributes: Optional additional attributes
            message_id: Optional id of the message this relationship was
                asserted from. Appended to ``r.source_message_ids`` for
                provenance (v0.7+); repeated calls accumulate up to 25 ids.
            evidence: Optional evidence snippet (e.g. the sentence the
                relationship was read from). Appended to ``r.evidence``
                (v0.7+); repeated calls accumulate up to 3 snippets.
            extractor: Optional name of the extractor or caller asserting
                this relationship, recorded on ``r.extractor`` (v0.7+).
            derived: Whether this relationship is derived (e.g. an inverse
                mirror of an asserted relationship) rather than directly
                observed. Storage folds this with AND across repeated
                calls, so once any call asserts a given (source, type,
                target) edge with ``derived=False``, it stays ``False``.

        Returns:
            The created relationship

        Raises:
            ValidationError: When ``validation_mode="strict"`` and the
                configured ontology does not declare ``relationship_type``, or
                does not permit it between these two endpoints' labels.
            NotFoundError: If either endpoint id matches no ``:Entity`` node.
        """
        source_id = source.id if isinstance(source, Entity) else source
        target_id = target.id if isinstance(target, Entity) else target

        # The type is part of the edge's MERGE key, so ``employed_by`` and
        # ``EMPLOYED_BY`` would be two edges. Store the ontology's spelling.
        relationship_type = self._canonical_relationship_type(relationship_type)

        # Strict mode: reject undeclared types and forbidden endpoint pairs
        # before writing anything.
        await self._enforce_declared_relationship(source_id, target_id, relationship_type)

        relationship = Relationship(
            id=uuid4(),
            source_id=source_id,
            target_id=target_id,
            type=relationship_type,
            description=description,
            confidence=confidence,
            valid_from=valid_from,
            valid_until=valid_until,
            attributes=attributes or {},
        )

        results = await self._client.execute_write(
            queries.CREATE_ENTITY_RELATIONSHIP,
            {
                "id": str(relationship.id),
                "source_id": str(source_id),
                "target_id": str(target_id),
                "relation_type": relationship_type,
                "description": description,
                "confidence": confidence,
                "valid_from": valid_from.isoformat() if valid_from else None,
                "valid_until": valid_until.isoformat() if valid_until else None,
                "derived": derived,
                "extractor": extractor,
                "message_id": message_id,
                "evidence": evidence,
            },
        )

        # ``CREATE_ENTITY_RELATIONSHIP`` MATCHes both endpoints *before* it
        # MERGEs the edge, so ids that match no node — a stale id, or the
        # client-minted id ``add_entity`` used to hand back for an existing
        # node (see #79) — write zero rows without raising. Report that rather
        # than returning a relationship the graph does not contain.
        if not results:
            raise NotFoundError(
                f"Cannot create {relationship_type!r} relationship: no :Entity node "
                f"found for source {source_id} or target {target_id}. Use the ids "
                "stored on the nodes (e.g. the result of add_entity / "
                "get_entity_by_name), not ids minted client-side."
            )

        # The MERGE key is (endpoints, relation type), so re-adding an existing
        # relationship keeps its original id: ``ON CREATE`` did not run, and the
        # fresh uuid above addresses no edge. Report what the graph holds
        # instead of echoing the arguments, which would hand back a ghost id.
        # The query projects these as aliases because ``Result.data()``
        # flattens a bare ``RETURN r`` to a ``(start, type, end)`` tuple.
        stored = results[0]
        stored_id = stored.get("id")
        if stored_id is not None:
            stored_confidence = stored.get("confidence")
            relationship = Relationship(
                id=UUID(str(stored_id)),
                source_id=source_id,
                target_id=target_id,
                type=relationship_type,
                # ``description`` falls back to the argument because writing
                # ``null`` on create is indistinguishable from never having set
                # it. ``valid_from`` / ``valid_until`` are stored as ISO strings
                # but read back as ``datetime`` fields, so they stay as passed.
                description=stored.get("description") or description,
                confidence=(stored_confidence if stored_confidence is not None else confidence),
                valid_from=valid_from,
                valid_until=valid_until,
                attributes=relationship.attributes,
            )

        return relationship

    async def get_entity_by_name(self, name: str) -> Entity | None:
        """
        Get an entity by name.

        Args:
            name: Entity name to search for (checks name, canonical_name, aliases)

        Returns:
            The entity if found, None otherwise
        """
        results = await self._client.execute_read(
            queries.GET_ENTITY_BY_NAME,
            {"name": name},
        )

        if not results:
            return None

        row = results[0]
        entity_data = dict(row["e"])

        return self._parse_entity(entity_data)

    async def search(self, query: str, **kwargs: Any) -> list[Entity]:
        """Search for entities."""
        return await self.search_entities(query, **kwargs)

    async def search_entities(
        self,
        query: str,
        *,
        entity_types: list[EntityType | str] | None = None,
        limit: int = 10,
        threshold: float = 0.7,
    ) -> list[Entity]:
        """
        Search for entities by semantic similarity.

        Args:
            query: Search query
            entity_types: Optional filter by entity types
            limit: Maximum results
            threshold: Minimum similarity threshold

        Returns:
            List of matching entities
        """
        if self._embedder is None:
            return []

        query_embedding = await self._embedder.embed(query)

        results = await self._client.execute_read(
            queries.SEARCH_ENTITIES_BY_EMBEDDING,
            {
                "embedding": query_embedding,
                "limit": limit,
                "threshold": threshold,
            },
        )

        # Normalize filter types
        filter_types: set[str] | None = None
        if entity_types:
            filter_types = {normalize_entity_type(t) for t in entity_types}

        entities = []
        for row in results:
            entity_data = dict(row["e"])
            entity_type = entity_data["type"]

            # Filter by type if specified
            if filter_types and entity_type not in filter_types:
                continue

            entity = self._parse_entity(entity_data)
            entity.metadata["similarity"] = row["score"]
            entities.append(entity)

        return entities

    async def wait_for_extraction(self, **kwargs: Any) -> bool:
        """No-op readiness check — bolt extraction is synchronous.

        On the bolt backend, entity extraction completes inline with the
        write, so entities are searchable immediately. This method exists
        for parity with the NAMS backend (where extraction is async); it
        always returns ``True`` without polling. See
        ``NamsLongTermMemory.wait_for_extraction`` for the parameters it
        accepts on NAMS.
        """
        return True

    async def search_preferences(
        self,
        query: str,
        *,
        category: str | None = None,
        limit: int = 10,
        threshold: float = 0.7,
    ) -> list[Preference]:
        """
        Search for preferences.

        Args:
            query: Search query
            category: Optional filter by category
            limit: Maximum results
            threshold: Minimum similarity threshold

        Returns:
            List of matching preferences
        """
        if self._embedder is None:
            # Fall back to category-based search
            if category:
                results = await self._client.execute_read(
                    queries.SEARCH_PREFERENCES_BY_CATEGORY,
                    {"category": category, "limit": limit},
                )
                return [self._parse_preference(dict(r["p"])) for r in results]
            return []

        query_embedding = await self._embedder.embed(query)

        results = await self._client.execute_read(
            queries.SEARCH_PREFERENCES_BY_EMBEDDING,
            {
                "embedding": query_embedding,
                "limit": limit,
                "threshold": threshold,
            },
        )

        preferences = []
        for row in results:
            pref_data = dict(row["p"])

            # Filter by category if specified
            if category and pref_data.get("category") != category:
                continue

            pref = self._parse_preference(pref_data)
            pref.metadata["similarity"] = row["score"]
            preferences.append(pref)

        return preferences

    async def get_related_entities(
        self,
        entity: Entity | UUID,
        *,
        relationship_types: list[str] | None = None,
        depth: int = 1,
    ) -> list[tuple[Entity, Relationship]]:
        """
        Get entities related to a given entity.

        Args:
            entity: Entity or ID to find relations for
            relationship_types: Optional filter by relationship types
            depth: Traversal depth

        Returns:
            List of (entity, relationship) tuples
        """
        entity_id = entity.id if isinstance(entity, Entity) else entity

        results = await self._client.execute_read(
            queries.GET_ENTITY_RELATIONSHIPS,
            {"entity_id": str(entity_id)},
        )

        related = []
        for row in results:
            # GET_ENTITY_RELATIONSHIPS projects the RELATED_TO edge's
            # properties as scalar columns rather than returning the
            # relationship object itself: ``execute_read`` renders results
            # via ``Result.data()``, which flattens a relationship to a
            # ``(start_props, type, end_props)`` tuple and drops its
            # properties, so they could never be read back from a bare ``r``.
            # ``rel_type`` is the canonical, semantic relation name (e.g.
            # "FOUNDED"); ``neo4j_type`` -- the Neo4j relationship label,
            # always "RELATED_TO" -- is only a fallback for edges written
            # before that property existed.
            rel_type = row.get("rel_type") or row.get("neo4j_type") or "RELATED_TO"

            # Filter by relationship type
            if relationship_types and rel_type not in relationship_types:
                continue

            other_entity = self._parse_entity(dict(row["other"]))

            rel_id = row.get("rel_id")
            confidence = row.get("confidence")
            relationship = Relationship(
                id=UUID(str(rel_id)) if rel_id else uuid4(),
                source_id=entity_id,
                target_id=other_entity.id,
                type=rel_type,
                description=row.get("description"),
                confidence=confidence if confidence is not None else 1.0,
                # valid_from/valid_until are written as ISO strings (see
                # add_relationship), not via Cypher's datetime() -- unlike
                # created_at/updated_at below, so they're parsed with
                # fromisoformat rather than _to_python_datetime.
                valid_from=(
                    datetime.fromisoformat(row["valid_from"]) if row.get("valid_from") else None
                ),
                valid_until=(
                    datetime.fromisoformat(row["valid_until"]) if row.get("valid_until") else None
                ),
                created_at=_to_python_datetime(row.get("created_at")),
                updated_at=(
                    _to_python_datetime(row["updated_at"]) if row.get("updated_at") else None
                ),
                attributes={
                    "support": row.get("support"),
                    "derived": row.get("derived"),
                },
            )

            related.append((other_entity, relationship))

        return related

    async def _get_entity_statements(
        self,
        entity_ids: list[UUID],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Return facts and preferences linked to the supplied entities by ABOUT."""
        if not entity_ids:
            return [], []
        rows = await self._client.execute_read(
            queries.GET_ENTITY_STATEMENTS,
            {"entity_ids": [str(entity_id) for entity_id in entity_ids]},
        )
        facts: list[dict[str, Any]] = []
        preferences: list[dict[str, Any]] = []
        for row in rows:
            facts.extend(dict(node) for node in row.get("facts", []) if node)
            preferences.extend(dict(node) for node in row.get("preferences", []) if node)
        return facts, preferences

    async def get_context(self, query: str, **kwargs: Any) -> str:
        """
        Get long-term context for LLM prompts.

        Args:
            query: Query to find relevant context
            include_entities: Whether to include entities
            include_preferences: Whether to include preferences
            max_items: Maximum items per category

        Returns:
            Formatted context string
        """
        include_entities = kwargs.get("include_entities", True)
        include_preferences = kwargs.get("include_preferences", True)
        max_items = kwargs.get("max_items", 10)

        parts = []

        # Get relevant preferences
        if include_preferences:
            preferences = await self.search_preferences(query, limit=max_items)
            if preferences:
                parts.append("### User Preferences")
                for pref in preferences:
                    line = f"- [{pref.category}] {pref.preference}"
                    if pref.context:
                        line += f" (context: {pref.context})"
                    parts.append(line)

        # Get relevant entities and the statements linked to them.
        linked_facts: list[dict[str, Any]] = []
        linked_preferences: list[dict[str, Any]] = []
        if include_entities:
            entities = await self.search_entities(query, limit=max_items)
            if not entities:
                # Semantic search cannot see an entity with no embedding. An
                # exact name lookup keeps direct fact/preference writes useful.
                candidate = await self.get_entity_by_name(query)
                if candidate is not None:
                    entities = [candidate]
            if entities:
                parts.append("\n### Relevant Entities")
                for entity in entities:
                    type_str = entity.full_type
                    line = f"- {entity.display_name} ({type_str})"
                    if entity.description:
                        line += f": {entity.description}"
                    parts.append(line)
                linked_facts, linked_preferences = await self._get_entity_statements(
                    [entity.id for entity in entities]
                )

        if linked_facts:
            parts.append("\n### Facts About Relevant Entities")
            for fact in linked_facts:
                parts.append(
                    f"- {fact.get('subject')} {fact.get('predicate')} {fact.get('object')}"
                )

        if linked_preferences:
            parts.append("\n### Preferences About Relevant Entities")
            for preference in linked_preferences:
                parts.append(f"- [{preference.get('category')}] {preference.get('preference')}")

        return "\n".join(parts)

    async def _get_existing_entity_names(self, entity_type: str) -> list[str]:
        """Get names of existing entities of a given type."""
        results = await self._client.execute_read(
            queries.SEARCH_ENTITIES_BY_TYPE,
            {"type": entity_type, "limit": 1000},
        )
        names = []
        for row in results:
            entity_data = dict(row["e"])
            names.append(entity_data["name"])
            if entity_data.get("canonical_name"):
                names.append(entity_data["canonical_name"])
        return list(set(names))

    # =========================================================================
    # Entity Deduplication Methods
    # =========================================================================

    async def _backfill_embedding(
        self,
        entity: Entity,
        embedding: list[float] | None,
    ) -> None:
        """Give a merged-into node a usable embedding when it has none.

        ``add_entity`` returns early on an auto-merge, so the node the caller's
        name folded into never goes through the ``MERGE`` write (whose
        ``ON MATCH SET e.embedding = COALESCE($embedding, e.embedding)`` would
        have supplied one). Nothing else backfills it, and merges are reached
        by exact name, alias and gazetteer hits — not only by vector
        similarity — so the node can easily have no embedding at all: entities
        written by the message-ingestion path do not carry one. The result is a
        node that exists, holds the merged aliases, and is invisible to
        ``search_entities()`` because the vector index has nothing to match.
        Seeding an entity that a previous run already created therefore
        silently lost it from semantic search.

        An embedding of the *wrong* width is replaced for the same reason: the
        index is sized from ``embedder.dimensions``, so a vector of another
        length is equally unsearchable. A usable embedding is left alone —
        re-embedding on every merge would be a write per mention, and the
        canonical node's own vector is the better one to keep.

        Args:
            entity: The node the new name merged into (updated in place).
            embedding: Embedding computed for the incoming name, if any.
        """
        if embedding is None:
            return
        current = entity.embedding
        if current is not None and len(current) == len(embedding):
            return
        await self._client.execute_write(
            queries.UPDATE_ENTITY_EMBEDDING,
            {"id": str(entity.id), "embedding": embedding},
        )
        entity.embedding = embedding

    async def _check_for_duplicates(
        self,
        name: str,
        entity_type: str,
        embedding: list[float] | None,
        *,
        subtype: str | None = None,
    ) -> DeduplicationResult:
        """Check if an entity is a potential duplicate of existing entities.

        When the configured resolver is an
        :class:`~neo4j_agent_memory.resolution.ontology.OntologyResolver`, the
        decision is delegated to it, so ``add_entity`` and the message
        ingestion path agree on one set of thresholds, one normalization and
        one blocking strategy, with or without an embedding. Any other
        resolver (or none) keeps the original embedding-similarity path
        unchanged, which finds nothing without an embedding.

        Args:
            name: Entity name
            entity_type: Entity type
            embedding: Entity embedding vector, or ``None`` when there is none
            subtype: Optional subtype, used for the ontology's per-type
                threshold overrides.

        Returns:
            DeduplicationResult indicating what action to take
        """
        delegated = await self._resolve_duplicate_via_resolver(
            name, entity_type, embedding, subtype=subtype
        )
        if delegated is not None:
            return delegated
        if embedding is None:
            return DeduplicationResult()

        config = self._deduplication

        # Search for similar entities by embedding
        results = await self._client.execute_read(
            queries.FIND_SIMILAR_ENTITIES_BY_EMBEDDING,
            {
                "embedding": embedding,
                "limit": config.max_candidates,
                "threshold": config.flag_threshold,
                "type": entity_type if config.match_same_type_only else None,
            },
        )

        if not results:
            return DeduplicationResult()

        # Find the best match
        best_match = None
        best_score = 0.0
        match_type = "embedding"

        for row in results:
            entity_data = dict(row["e"])
            score = row["score"]

            # Skip if this is a merged entity
            if entity_data.get("merged_into"):
                continue

            # Check fuzzy matching if enabled
            fuzzy_score = None
            if config.use_fuzzy_matching:
                try:
                    from rapidfuzz import fuzz

                    # Check against name and canonical name
                    name_score = fuzz.ratio(name.lower(), entity_data["name"].lower()) / 100
                    canonical_name = entity_data.get("canonical_name") or entity_data["name"]
                    canonical_score = fuzz.ratio(name.lower(), canonical_name.lower()) / 100
                    fuzzy_score = max(name_score, canonical_score)

                    # Combine embedding and fuzzy scores
                    if fuzzy_score >= config.fuzzy_threshold:
                        # Boost score if both match
                        combined_score = (score + fuzzy_score) / 2
                        if combined_score > best_score:
                            best_score = combined_score
                            best_match = entity_data
                            match_type = "both"
                        continue
                except ImportError:
                    pass

            if score > best_score:
                best_score = score
                best_match = entity_data
                match_type = "embedding"

        if best_match is None:
            return DeduplicationResult()

        # Determine action based on score
        if best_score >= config.auto_merge_threshold:
            return DeduplicationResult(
                is_duplicate=True,
                action="merged",
                matched_entity_id=UUID(best_match["id"]),
                matched_entity_name=best_match["name"],
                similarity_score=best_score,
                match_type=match_type,
            )
        elif best_score >= config.flag_threshold:
            return DeduplicationResult(
                is_duplicate=True,
                action="flagged",
                matched_entity_id=UUID(best_match["id"]),
                matched_entity_name=best_match["name"],
                similarity_score=best_score,
                match_type=match_type,
            )

        return DeduplicationResult()

    async def _resolve_duplicate_via_resolver(
        self,
        name: str,
        entity_type: str,
        embedding: list[float] | None,
        *,
        subtype: str | None = None,
    ) -> DeduplicationResult | None:
        """Delegate the duplicate check to the ontology resolver, if there is one.

        Args:
            name: Entity name.
            entity_type: POLE+O type.
            embedding: Embedding of ``name``, reused rather than recomputed.
                ``None`` (no embedder, or ``generate_embedding=False``)
                resolves without the embedding component and never calls
                the embedder.
            subtype: Optional subtype.

        Returns:
            The resolver's decision mapped onto a :class:`DeduplicationResult`,
            or ``None`` when no ontology resolver is configured (the caller
            then runs the original embedding path).
        """
        from neo4j_agent_memory.resolution.ontology import OntologyResolver

        resolver = self._resolver
        if not isinstance(resolver, OntologyResolver):
            return None

        resolution = await resolver.resolve_one(
            name,
            entity_type,
            subtype=subtype,
            embedding=embedding,
            embed=False,
        )
        if resolution.action == "created" or resolution.matched_entity_id is None:
            return DeduplicationResult()

        try:
            matched_id = UUID(str(resolution.matched_entity_id))
        except (ValueError, AttributeError, TypeError):
            return DeduplicationResult()

        return DeduplicationResult(
            is_duplicate=True,
            action="merged" if resolution.action == "merged" else "flagged",
            matched_entity_id=matched_id,
            matched_entity_name=resolution.matched_entity_name,
            similarity_score=resolution.score,
            match_type=resolution.match_type,
        )

    async def _get_entity_by_id(self, entity_id: UUID) -> Entity | None:
        """Get an entity by its ID.

        Args:
            entity_id: Entity UUID

        Returns:
            Entity if found, None otherwise
        """
        results = await self._client.execute_read(
            queries.GET_ENTITY,
            {"id": str(entity_id)},
        )

        if not results:
            return None

        return self._parse_entity(dict(results[0]["e"]))

    async def _add_alias_to_entity(self, entity_id: UUID, alias: str) -> None:
        """Add an alias to an existing entity.

        Appends to the entity's top-level ``aliases`` list property in a
        single write (no read-modify-write of the whole ``metadata`` blob), so
        two concurrent callers cannot drop each other's alias.

        Args:
            entity_id: Entity UUID
            alias: Alias to add
        """
        await self._client.execute_write(
            queries.ADD_ENTITY_ALIAS,
            {
                "id": str(entity_id),
                "alias": alias,
            },
        )

    async def find_potential_duplicates(
        self,
        *,
        limit: int = 100,
    ) -> list[tuple[Entity, Entity, float]]:
        """Find entities that are flagged as potential duplicates.

        Returns pairs of entities with SAME_AS relationships in 'pending' status,
        one tuple per pair: the flagged (newly added) entity, then its existing match.

        Args:
            limit: Maximum number of duplicate pairs to return

        Returns:
            List of (entity1, entity2, confidence) tuples
        """
        results = await self._client.execute_read(
            queries.GET_POTENTIAL_DUPLICATES,
            {"limit": limit},
        )

        duplicates = []
        for row in results:
            entity1 = self._parse_entity(dict(row["e1"]))
            entity2 = self._parse_entity(dict(row["e2"]))

            # GET_POTENTIAL_DUPLICATES projects the SAME_AS edge's properties
            # as scalar columns rather than returning the relationship object
            # itself: ``execute_read`` renders results through
            # ``Result.data()``, which flattens a relationship to a
            # ``(start_props, type, end_props)`` tuple and drops its
            # properties, so they could never be read back from a bare ``r``.
            confidence = row.get("confidence")
            duplicates.append((entity1, entity2, float(confidence or 0.0)))

        return duplicates

    async def merge_duplicate_entities(
        self,
        source_id: UUID,
        target_id: UUID,
    ) -> tuple[Entity, Entity] | None:
        """Merge two entities, keeping the target and marking source as merged.

        The source entity's name is added to the target's ``aliases``, and every
        edge the source carries is copied onto the target so the surviving
        entity does not lose graph context:

        * ``MENTIONS`` (inbound, from ``Message``)
        * ``RELATED_TO`` (both directions)
        * ``SAME_AS``
        * ``EXTRACTED_FROM`` (outbound provenance to ``Message``)
        * ``EXTRACTED_BY`` (outbound provenance to ``Extractor``)
        * ``APPLIES_TO`` (inbound, from ``Preference``)
        * ``TOUCHED`` (inbound, from ``ReasoningStep``)

        Edges are *copied*, not moved: the merged-away source keeps its own
        edges so the merge stays reversible and auditable, and the source is
        marked with ``merged_into`` / ``merged_at`` to exclude it from
        deduplication candidate scans. How a copy is marked depends on its type:

        * ``RELATED_TO`` copies keep the source edge's ``id`` and gain
          ``migrated_from`` (the source entity id), so the pair is
          identifiable; nothing looks a ``RELATED_TO`` edge up by its id.
        * ``EXTRACTED_FROM``, ``EXTRACTED_BY``, ``APPLIES_TO`` and ``TOUCHED``
          copies gain ``migrated_from`` only.
        * ``SAME_AS`` copies carry ``match_type: 'merged'`` and the source
          edge's ``confidence``, with no ``migrated_from``.
        * ``MENTIONS`` copies carry no marker.

        Args:
            source_id: ID of entity to merge from (will be marked as merged)
            target_id: ID of entity to merge into (will be kept)

        Returns:
            Tuple of (source, target) entities after merge, or None if not found
        """
        results = await self._client.execute_write(
            queries.MERGE_ENTITIES,
            {
                "source_id": str(source_id),
                "target_id": str(target_id),
            },
        )

        if not results:
            return None

        source = self._parse_entity(dict(results[0]["source"]))
        target = self._parse_entity(dict(results[0]["target"]))

        return source, target

    async def review_duplicate(
        self,
        source_id: UUID,
        target_id: UUID,
        *,
        confirm: bool,
    ) -> bool:
        """Review a potential duplicate pair.

        Args:
            source_id: ID of first entity
            target_id: ID of second entity
            confirm: True to confirm as duplicate (merge), False to reject

        Returns:
            True if review was processed successfully
        """
        if confirm:
            # Merge the entities
            result = await self.merge_duplicate_entities(source_id, target_id)
            if result:
                # Update SAME_AS relationship status
                await self._client.execute_write(
                    queries.UPDATE_SAME_AS_STATUS,
                    {
                        "source_id": str(source_id),
                        "target_id": str(target_id),
                        "status": "confirmed",
                    },
                )
                return True
        else:
            # Mark as rejected (not a duplicate)
            await self._client.execute_write(
                queries.UPDATE_SAME_AS_STATUS,
                {
                    "source_id": str(source_id),
                    "target_id": str(target_id),
                    "status": "rejected",
                },
            )
            return True

        return False

    async def get_same_as_cluster(
        self,
        entity_id: UUID,
    ) -> list[Entity]:
        """Get all entities in the same SAME_AS cluster as the given entity.

        Args:
            entity_id: Entity ID to find cluster for

        Returns:
            List of entities in the same cluster (including the input entity)
        """
        results = await self._client.execute_read(
            queries.GET_SAME_AS_CLUSTER,
            {"entity_id": str(entity_id)},
        )

        # Start with the original entity
        original = await self._get_entity_by_id(entity_id)
        entities = [original] if original else []

        for row in results:
            entity = self._parse_entity(dict(row["entity"]))
            entities.append(entity)

        return entities

    async def get_deduplication_stats(self) -> DeduplicationStats:
        """Get statistics about entity deduplication.

        Returns:
            DeduplicationStats with counts
        """
        results = await self._client.execute_read(
            queries.GET_DEDUPLICATION_STATS,
            {},
        )

        if not results:
            return DeduplicationStats()

        row = results[0]
        return DeduplicationStats(
            total_entities=row["total_entities"],
            merged_entities=row["merged_entities"],
            same_as_relationships=row["same_as_relationships"],
            pending_reviews=row["pending_reviews"],
        )

    # =========================================================================
    # Provenance Tracking Methods
    # =========================================================================

    async def register_extractor(
        self,
        name: str,
        *,
        version: str | None = None,
        config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Register an extractor for provenance tracking.

        Creates or updates an Extractor node in the database.

        Args:
            name: Unique extractor name (e.g., "gliner2", "SpacyNER")
            version: Optional version string
            config: Optional configuration dict (will be JSON serialized)

        Returns:
            Dict with extractor details
        """
        results = await self._client.execute_write(
            queries.CREATE_EXTRACTOR,
            {
                "id": str(uuid4()),
                "name": name,
                "version": version,
                "config": _serialize_metadata(config) if config else None,
            },
        )

        if results and "ex" in results[0]:
            node = results[0]["ex"]
            return {
                "id": node.get("id"),
                "name": node.get("name"),
                "version": node.get("version"),
            }

        return {"name": name, "version": version}

    async def link_entity_to_message(
        self,
        entity: Entity | UUID,
        message_id: UUID | str,
        *,
        confidence: float = 1.0,
        start_pos: int | None = None,
        end_pos: int | None = None,
        context: str | None = None,
    ) -> bool:
        """Link an entity to its source message (EXTRACTED_FROM relationship).

        Creates a provenance link showing which message the entity was extracted from.

        Args:
            entity: Entity or entity ID
            message_id: ID of the source message
            confidence: Extraction confidence score
            start_pos: Start character position in the message
            end_pos: End character position in the message
            context: Surrounding text context

        Returns:
            True if link was created successfully
        """
        entity_id = entity.id if isinstance(entity, Entity) else entity

        results = await self._client.execute_write(
            queries.CREATE_EXTRACTED_FROM_RELATIONSHIP,
            {
                "entity_id": str(entity_id),
                "message_id": str(message_id),
                "confidence": confidence,
                "start_pos": start_pos,
                "end_pos": end_pos,
                "context": context,
            },
        )

        return bool(results)

    async def link_entity_to_extractor(
        self,
        entity: Entity | UUID,
        extractor_name: str,
        *,
        confidence: float = 1.0,
        extraction_time_ms: float | None = None,
    ) -> bool:
        """Link an entity to its extractor (EXTRACTED_BY relationship).

        Creates a provenance link showing which extractor created the entity.

        Args:
            entity: Entity or entity ID
            extractor_name: Name of the extractor
            confidence: Extraction confidence score
            extraction_time_ms: Time taken for extraction in milliseconds

        Returns:
            True if link was created successfully
        """
        entity_id = entity.id if isinstance(entity, Entity) else entity

        # Ensure extractor exists
        await self.register_extractor(extractor_name)

        results = await self._client.execute_write(
            queries.CREATE_EXTRACTED_BY_RELATIONSHIP,
            {
                "entity_id": str(entity_id),
                "extractor_name": extractor_name,
                "confidence": confidence,
                "extraction_time_ms": extraction_time_ms,
            },
        )

        return bool(results)

    async def get_entity_provenance(
        self,
        entity_id: Entity | UUID | str,
    ) -> dict[str, Any]:
        """Get provenance information for an entity.

        Returns information about where the entity was extracted from
        and which extractor(s) produced it.

        Args:
            entity_id: Entity, entity UUID, or entity id string. (``str`` is
                accepted to match ``LongTermProtocol.get_entity_provenance``;
                an :class:`Entity` is also accepted for convenience.)

        Returns:
            Dict with 'sources' (messages) and 'extractors' lists
        """
        resolved_id = entity_id.id if isinstance(entity_id, Entity) else entity_id

        results = await self._client.execute_read(
            queries.GET_ENTITY_PROVENANCE,
            {"entity_id": str(resolved_id)},
        )

        if not results:
            return {"sources": [], "extractors": []}

        row = results[0]

        # GET_ENTITY_PROVENANCE projects each relationship's properties as
        # map entries (``message_id``, ``confidence``, ``start_pos``, ...)
        # rather than nesting the relationship object itself inside the
        # collected map: ``execute_read`` renders results via
        # ``Result.data()``, which flattens a relationship -- bare or nested
        # inside a map/list -- to a ``(start_props, type, end_props)`` tuple
        # and drops its properties, so they could never be read back from a
        # nested ``relationship`` entry. ``collect()`` drops the ``NULL``
        # placeholder the query emits when a side has no match, so empty
        # sources/extractors surface as ``[]``.
        sources = [
            {
                "message_id": item.get("message_id"),
                "content": item.get("content"),
                "confidence": item.get("confidence"),
                "start_pos": item.get("start_pos"),
                "end_pos": item.get("end_pos"),
                "context": item.get("context"),
            }
            for item in row.get("sources", []) or []
            if item
        ]

        extractors = [
            {
                "name": item.get("name"),
                "version": item.get("version"),
                "confidence": item.get("confidence"),
                "extraction_time_ms": item.get("extraction_time_ms"),
            }
            for item in row.get("extractors", []) or []
            if item
        ]

        return {
            "sources": sources,
            "extractors": extractors,
        }

    # ── Platinum tier (NAMS-hosted only) ────────────────────────────────
    #
    # These complete LongTermProtocol so MemoryClient.long_term (which
    # advertises the concrete bolt type) type-checks without per-call-site
    # attr-defined suppressions. They have no self-hosted (bolt) semantics —
    # entity feedback and edit history are NAMS server-side features — so
    # they raise NotSupportedError, consistent with the NAMS impls raising
    # for bolt-only methods.

    async def set_entity_feedback(
        self,
        entity_id: UUID | str,
        feedback: str,
        **kwargs: Any,
    ) -> None:
        """Not supported on the self-hosted (bolt) backend — NAMS only."""
        raise NotSupportedError(
            backend="bolt",
            method="LongTermMemory.set_entity_feedback",
            message="Entity feedback is a NAMS-hosted (Platinum-tier) feature.",
            workaround="Use the hosted NAMS backend to record entity feedback.",
        )

    async def get_entity_history(
        self,
        entity_id: UUID | str,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """Not supported on the self-hosted (bolt) backend — NAMS only."""
        raise NotSupportedError(
            backend="bolt",
            method="LongTermMemory.get_entity_history",
            message="Entity edit/mention history is a NAMS-hosted (Platinum-tier) feature.",
            workaround="Use get_entity_provenance() for source/extractor provenance on bolt.",
        )

    async def get_entities_from_message(
        self,
        message_id: UUID | str,
    ) -> list[tuple[Entity, dict[str, Any]]]:
        """Get all entities extracted from a message.

        Args:
            message_id: ID of the source message

        Returns:
            List of (entity, extraction_info) tuples, ordered by position
        """
        results = await self._client.execute_read(
            queries.GET_ENTITIES_FROM_MESSAGE,
            {"message_id": str(message_id)},
        )

        # GET_ENTITIES_FROM_MESSAGE projects the EXTRACTED_FROM edge's
        # properties as scalar columns rather than returning the
        # relationship object itself: ``execute_read`` renders results via
        # ``Result.data()``, which flattens a relationship to a
        # ``(start_props, type, end_props)`` tuple and drops its properties,
        # so they could never be read back from a bare ``r``.
        entities = []
        for row in results:
            entity = self._parse_entity(dict(row["e"]))
            extraction_info = {
                "confidence": row.get("confidence"),
                "start_pos": row.get("start_pos"),
                "end_pos": row.get("end_pos"),
                "context": row.get("context"),
            }
            entities.append((entity, extraction_info))

        return entities

    async def get_entities_by_extractor(
        self,
        extractor_name: str,
        *,
        limit: int = 100,
    ) -> list[tuple[Entity, dict[str, Any]]]:
        """Get all entities extracted by a specific extractor.

        Args:
            extractor_name: Name of the extractor
            limit: Maximum number of entities to return

        Returns:
            List of (entity, extraction_info) tuples
        """
        results = await self._client.execute_read(
            queries.GET_ENTITIES_BY_EXTRACTOR,
            {"extractor_name": extractor_name, "limit": limit},
        )

        # GET_ENTITIES_BY_EXTRACTOR projects the EXTRACTED_BY edge's
        # properties as scalar columns rather than returning the
        # relationship object itself -- see get_entities_from_message above
        # for why a bare ``r`` never survives ``Result.data()``.
        entities = []
        for row in results:
            entity = self._parse_entity(dict(row["e"]))
            extraction_info = {
                "confidence": row.get("confidence"),
                "extraction_time_ms": row.get("extraction_time_ms"),
            }
            entities.append((entity, extraction_info))

        return entities

    async def list_extractors(self) -> list[dict[str, Any]]:
        """List all registered extractors with entity counts.

        Returns:
            List of extractor info dicts with name, version, entity_count
        """
        results = await self._client.execute_read(
            queries.LIST_EXTRACTORS,
            {},
        )

        extractors = []
        for row in results:
            ex = row.get("ex")
            if ex:
                extractors.append(
                    {
                        "name": ex.get("name"),
                        "version": ex.get("version"),
                        "entity_count": row.get("entity_count", 0),
                    }
                )

        return extractors

    async def get_extraction_stats(self) -> dict[str, Any]:
        """Get overall extraction statistics.

        Returns:
            Dict with total_entities, source_messages, extractors
        """
        results = await self._client.execute_read(
            queries.GET_EXTRACTION_STATS,
            {},
        )

        if not results:
            return {
                "total_entities": 0,
                "source_messages": 0,
                "extractors": [],
            }

        row = results[0]
        return {
            "total_entities": row.get("total_entities", 0),
            "source_messages": row.get("source_messages", 0),
            "extractors": row.get("extractors", []),
        }

    async def get_extractor_stats(self) -> list[dict[str, Any]]:
        """Get per-extractor statistics.

        Returns:
            List of dicts with name, version, entity_count, avg_confidence
        """
        results = await self._client.execute_read(
            queries.GET_EXTRACTOR_STATS,
            {},
        )

        return [
            {
                "name": row.get("name"),
                "version": row.get("version"),
                "entity_count": row.get("entity_count", 0),
                "avg_confidence": row.get("avg_confidence"),
            }
            for row in results
        ]

    async def delete_entity_provenance(
        self,
        entity: Entity | UUID,
    ) -> int:
        """Delete all provenance links for an entity.

        Args:
            entity: Entity or entity ID

        Returns:
            Number of relationships deleted
        """
        entity_id = entity.id if isinstance(entity, Entity) else entity

        results = await self._client.execute_write(
            queries.DELETE_ENTITY_PROVENANCE,
            {"entity_id": str(entity_id)},
        )

        return results[0].get("deleted", 0) if results else 0

    async def get_preferences_by_category(
        self,
        category: str,
        *,
        limit: int = 100,
    ) -> list[Preference]:
        """
        Get all preferences in a category.

        Args:
            category: The preference category
            limit: Maximum results

        Returns:
            List of preferences in the category
        """
        results = await self._client.execute_read(
            queries.SEARCH_PREFERENCES_BY_CATEGORY,
            {"category": category, "limit": limit},
        )
        return [self._parse_preference(dict(r["p"])) for r in results]

    async def get_facts_about(
        self,
        subject: str,
        *,
        limit: int = 100,
    ) -> list[Fact]:
        """
        Get all facts about a subject.

        Args:
            subject: The fact subject
            limit: Maximum results

        Returns:
            List of facts about the subject
        """
        results = await self._client.execute_read(
            queries.GET_FACTS_BY_SUBJECT,
            {"subject": subject, "limit": limit},
        )
        return [self._parse_fact(dict(r["f"])) for r in results]

    async def search_facts(
        self,
        query: str,
        *,
        limit: int = 10,
        threshold: float = 0.7,
    ) -> list[Fact]:
        """
        Search for facts by semantic similarity.

        Args:
            query: Search query
            limit: Maximum results
            threshold: Minimum similarity threshold

        Returns:
            List of matching facts
        """
        if self._embedder is None:
            return []

        query_embedding = await self._embedder.embed(query)

        results = await self._client.execute_read(
            queries.SEARCH_FACTS_BY_EMBEDDING,
            {
                "embedding": query_embedding,
                "limit": limit,
                "threshold": threshold,
            },
        )

        facts = []
        for row in results:
            fact = self._parse_fact(dict(row["f"]))
            fact.metadata["similarity"] = row["score"]
            facts.append(fact)

        return facts

    async def get_entity_relationships(
        self,
        entity_name: str,
    ) -> list[tuple[Entity, Relationship]]:
        """
        Get relationships for an entity by name.

        Args:
            entity_name: Name of the entity

        Returns:
            List of (related_entity, relationship) tuples
        """
        # First get the entity
        entity = await self.get_entity_by_name(entity_name)
        if entity is None:
            return []

        return await self.get_related_entities(entity)

    def _parse_entity(self, data: dict[str, Any]) -> Entity:
        """Parse entity from database result."""
        metadata = _deserialize_metadata(data.get("metadata"))
        attributes = metadata.pop("attributes", {})
        # ``aliases`` lives as a top-level list property. Nodes written before
        # that became the case kept them inside the ``metadata`` JSON blob, so
        # fall back to that location for rows that have no top-level list.
        aliases = data.get("aliases")
        if isinstance(aliases, list) and aliases:
            metadata.pop("aliases", None)
        else:
            aliases = metadata.pop("aliases", [])
        # Surface background-enrichment results (stored as node properties)
        # through ``entity.metadata`` — see CLAUDE.md implementation note 22.
        metadata.update(_enrichment_metadata(data))

        return Entity(
            id=UUID(data["id"]),
            name=data["name"],
            canonical_name=data.get("canonical_name"),
            type=data["type"],
            subtype=data.get("subtype"),
            description=data.get("description"),
            embedding=data.get("embedding"),
            confidence=data.get("confidence", 1.0),
            aliases=aliases,
            attributes=attributes,
            created_at=_to_python_datetime(data.get("created_at")),
            metadata=metadata,
        )

    def _parse_preference(self, data: dict[str, Any]) -> Preference:
        """Parse preference from database result."""
        return Preference(
            id=UUID(data["id"]),
            category=data["category"],
            preference=data["preference"],
            context=data.get("context"),
            confidence=data.get("confidence", 1.0),
            embedding=data.get("embedding"),
            created_at=_to_python_datetime(data.get("created_at")),
            metadata=_deserialize_metadata(data.get("metadata")),
        )

    def _parse_fact(self, data: dict[str, Any]) -> Fact:
        """Parse fact from database result."""
        return Fact(
            id=UUID(data["id"]),
            subject=data["subject"],
            predicate=data["predicate"],
            object=data["object"],
            confidence=data.get("confidence", 1.0),
            embedding=data.get("embedding"),
            valid_from=_to_python_datetime(data.get("valid_from"))
            if data.get("valid_from")
            else None,
            valid_until=_to_python_datetime(data.get("valid_until"))
            if data.get("valid_until")
            else None,
            created_at=_to_python_datetime(data.get("created_at")),
            metadata=_deserialize_metadata(data.get("metadata")),
        )

    # =========================================================================
    # Geospatial Methods
    # =========================================================================

    async def geocode_locations(
        self,
        *,
        batch_size: int = 50,
        skip_existing: bool = True,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> dict[str, int]:
        """
        Geocode all Location entities that don't have coordinates.

        This is useful for batch processing existing Location entities
        that were created without geocoding enabled.

        Args:
            batch_size: Number of locations to process per batch
            skip_existing: Skip locations that already have coordinates
            on_progress: Progress callback (processed_count, total_count)

        Returns:
            Dict with 'processed' and 'geocoded' counts
        """
        if self._geocoder is None:
            return {"processed": 0, "geocoded": 0}

        # Get locations without coordinates
        results = await self._client.execute_read(
            queries.GET_LOCATIONS_WITHOUT_COORDINATES,
            {},
        )

        if not results:
            return {"processed": 0, "geocoded": 0}

        total = len(results)
        processed = 0
        geocoded = 0

        # Process in batches
        for i in range(0, total, batch_size):
            batch = results[i : i + batch_size]

            for row in batch:
                entity_id = row["id"]
                name = row["name"]

                # Geocode the location
                geocode_result = await self._geocoder.geocode(name)

                if geocode_result is not None:
                    # Update the entity with coordinates
                    await self._client.execute_write(
                        queries.UPDATE_ENTITY_LOCATION,
                        {
                            "id": entity_id,
                            "latitude": geocode_result.latitude,
                            "longitude": geocode_result.longitude,
                        },
                    )
                    geocoded += 1

                processed += 1

            # Report progress after each batch
            if on_progress:
                on_progress(processed, total)

        return {"processed": processed, "geocoded": geocoded}

    async def search_locations_near(
        self,
        latitude: float,
        longitude: float,
        *,
        radius_km: float = 10.0,
        session_id: str | None = None,
        limit: int = 10,
    ) -> list[Entity]:
        """
        Find Location entities within a radius of a point.

        Args:
            latitude: Latitude of the center point
            longitude: Longitude of the center point
            radius_km: Search radius in kilometers (default 10km)
            session_id: Optional session ID to filter locations by conversation
            limit: Maximum number of results

        Returns:
            List of Location entities sorted by distance, with distance_meters in metadata
        """
        # Convert km to meters for Neo4j query
        radius_meters = radius_km * 1000

        if session_id:
            # Filter to locations mentioned in the specific conversation
            query = """
                MATCH (e:Entity {type: 'LOCATION'})-[:EXTRACTED_FROM]->(m:Message)<-[:HAS_MESSAGE]-(c:Conversation {session_id: $session_id})
                WITH DISTINCT e
                WHERE e.location IS NOT NULL
                WITH e, point.distance(
                    point({latitude: $latitude, longitude: $longitude}),
                    point({latitude: e.location.latitude, longitude: e.location.longitude})
                ) AS distance_meters
                WHERE distance_meters <= $radius_meters
                RETURN e, distance_meters
                ORDER BY distance_meters ASC
                LIMIT $limit
            """
        else:
            query = queries.SEARCH_LOCATIONS_NEAR

        results = await self._client.execute_read(
            query,
            {
                "latitude": latitude,
                "longitude": longitude,
                "radius_meters": radius_meters,
                "session_id": session_id,
                "limit": limit,
            },
        )

        entities = []
        for row in results:
            entity = self._parse_entity(dict(row["e"]))
            entity.metadata["distance_meters"] = row["distance_meters"]
            entity.metadata["distance_km"] = row["distance_meters"] / 1000
            entities.append(entity)

        return entities

    async def search_locations_in_bounding_box(
        self,
        min_lat: float,
        min_lon: float,
        max_lat: float,
        max_lon: float,
        *,
        session_id: str | None = None,
        limit: int = 100,
    ) -> list[Entity]:
        """
        Find Location entities within a bounding box.

        Args:
            min_lat: Minimum latitude (south)
            min_lon: Minimum longitude (west)
            max_lat: Maximum latitude (north)
            max_lon: Maximum longitude (east)
            session_id: Optional session ID to filter locations by conversation
            limit: Maximum number of results

        Returns:
            List of Location entities within the bounding box
        """
        if session_id:
            # Filter to locations mentioned in the specific conversation
            query = """
                MATCH (e:Entity {type: 'LOCATION'})-[:EXTRACTED_FROM]->(m:Message)<-[:HAS_MESSAGE]-(c:Conversation {session_id: $session_id})
                WITH DISTINCT e
                WHERE e.location IS NOT NULL
                  AND e.location.latitude >= $min_lat
                  AND e.location.latitude <= $max_lat
                  AND e.location.longitude >= $min_lon
                  AND e.location.longitude <= $max_lon
                RETURN e
                LIMIT $limit
            """
        else:
            query = queries.SEARCH_LOCATIONS_IN_BOUNDING_BOX

        results = await self._client.execute_read(
            query,
            {
                "min_lat": min_lat,
                "min_lon": min_lon,
                "max_lat": max_lat,
                "max_lon": max_lon,
                "session_id": session_id,
                "limit": limit,
            },
        )

        return [self._parse_entity(dict(row["e"])) for row in results]

    async def get_location_coordinates(
        self,
        entity_id: UUID | str,
    ) -> tuple[float, float] | None:
        """
        Get coordinates for a Location entity.

        Args:
            entity_id: Entity ID

        Returns:
            (latitude, longitude) tuple or None if not geocoded
        """
        if isinstance(entity_id, UUID):
            entity_id = str(entity_id)

        results = await self._client.execute_read(
            queries.GET_LOCATION_COORDINATES,
            {"id": entity_id},
        )

        if not results:
            return None

        row = results[0]
        return (row["latitude"], row["longitude"])
