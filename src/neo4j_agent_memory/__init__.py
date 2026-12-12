"""
Neo4j Agent Memory - A comprehensive memory system for AI agents.

This package provides a unified memory system for AI agents using Neo4j as the
persistence layer. It includes three types of memory:

- **Short-Term Memory**: Conversation history and experiences
- **Long-Term Memory**: Facts, preferences, and entities
- **Reasoning Memory**: Reasoning traces and tool usage patterns

Example usage:
    from neo4j_agent_memory import MemoryClient, MemorySettings
    from pydantic import SecretStr

    settings = MemorySettings(
        neo4j={"uri": "bolt://localhost:7687", "password": SecretStr("password")}
    )

    async with MemoryClient(settings) as client:
        # Add a message
        await client.short_term.add_message(
            session_id="user-123",
            role="user",
            content="Hi, I'm looking for Italian restaurants"
        )

        # Add a preference
        await client.long_term.add_preference(
            category="food",
            preference="I love Italian cuisine"
        )

        # Search memories
        results = await client.long_term.search_preferences("food preferences")

        # Get combined context for LLM
        context = await client.get_context("restaurant recommendation")
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generic, Literal, Self, cast, overload

from pydantic import BaseModel, Field
from typing_extensions import TypeVar

if TYPE_CHECKING:
    from neo4j_agent_memory.core.protocols import (
        CypherQueryProtocol,
        LongTermProtocol,
        ReasoningProtocol,
        ShortTermProtocol,
    )
    from neo4j_agent_memory.embeddings.base import Embedder
    from neo4j_agent_memory.enrichment.background import BackgroundEnrichmentService
    from neo4j_agent_memory.enrichment.base import EnrichmentProvider as _EnrichmentProviderProtocol
    from neo4j_agent_memory.extraction.base import EntityExtractor
    from neo4j_agent_memory.memory.buffered import BufferedWriteError, BufferedWriter
    from neo4j_agent_memory.memory.consolidation import ConsolidationMemory
    from neo4j_agent_memory.memory.context import AssembledContext, ContextAssembler
    from neo4j_agent_memory.memory.distillation import DistillationMemory
    from neo4j_agent_memory.memory.eval import EvalMemory
    from neo4j_agent_memory.memory.users import UserMemory
    from neo4j_agent_memory.nams.client import NamsBackend

    # NAMS concrete classes are needed only as static type arguments for
    # NamsMemoryClient below — importing them unconditionally would make
    # httpx (the `nams` extra) a hard runtime dependency of this module.
    from neo4j_agent_memory.nams.long_term import NamsLongTermMemory
    from neo4j_agent_memory.nams.reasoning import NamsReasoningMemory
    from neo4j_agent_memory.nams.short_term import NamsShortTermMemory
    from neo4j_agent_memory.ontology.protocol import OntologyAPI
    from neo4j_agent_memory.resolution.base import EntityResolver
    from neo4j_agent_memory.services.geocoder import Geocoder

from neo4j_agent_memory.config.settings import (
    BoltSettings,
    EmbeddingConfig,
    EmbeddingProvider,
    EnrichmentConfig,
    EnrichmentProvider,
    ExtractionConfig,
    ExtractorType,
    GeocodingConfig,
    GeocodingProvider,
    LLMConfig,
    LLMProvider,
    MemoryConfig,
    MemorySettings,
    NamsConfig,
    NamsSettings,
    Neo4jConfig,
    ResolutionConfig,
    ResolverStrategy,
    SearchConfig,
)
from neo4j_agent_memory.core.exceptions import (
    AuthenticationError,
    ConfigurationError,
    ConnectionError,
    EmbeddingError,
    ExtractionError,
    MemoryError,
    NotConnectedError,
    NotFoundError,
    NotSupportedError,
    RateLimitError,
    ResolutionError,
    SchemaError,
    TransportError,
    ValidationError,
)
from neo4j_agent_memory.core.memory import BaseMemory, MemoryEntry
from neo4j_agent_memory.core.protocols import (
    CypherQueryProtocol,
    LongTermProtocol,
    ReasoningProtocol,
    ShortTermProtocol,
)
from neo4j_agent_memory.ontology.builtin import POLEO_ONTOLOGY
from neo4j_agent_memory.ontology.convert import load_ontology
from neo4j_agent_memory.ontology.models import (
    EntityTypeDef,
    OntologyDocument,
    PropertyDef,
    RelationshipDef,
)

logger = logging.getLogger(__name__)

# Bound + defaulted (PEP 696) so bare `MemoryClient` still type-checks under
# `disallow_any_generics` — it defaults to the base Protocols.
_ST = TypeVar("_ST", bound=ShortTermProtocol, default=ShortTermProtocol)
_LT = TypeVar("_LT", bound=LongTermProtocol, default=LongTermProtocol)
_RT = TypeVar("_RT", bound=ReasoningProtocol, default=ReasoningProtocol)


class GraphNode(BaseModel):
    """A node in the memory graph for visualization."""

    id: str = Field(description="Node identifier")
    labels: list[str] = Field(description="Node labels (e.g., ['Message'], ['Entity'])")
    properties: dict[str, Any] = Field(default_factory=dict, description="Node properties")


class GraphRelationship(BaseModel):
    """A relationship in the memory graph for visualization."""

    id: str = Field(description="Relationship identifier")
    type: str = Field(description="Relationship type (e.g., 'HAS_MESSAGE', 'MENTIONS')")
    from_node: str = Field(description="Source node ID")
    to_node: str = Field(description="Target node ID")
    properties: dict[str, Any] = Field(default_factory=dict, description="Relationship properties")


class MemoryGraph(BaseModel):
    """Memory graph export for visualization."""

    nodes: list[GraphNode] = Field(default_factory=list, description="Graph nodes")
    relationships: list[GraphRelationship] = Field(
        default_factory=list, description="Graph relationships"
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Export metadata (filters applied, counts, etc.)",
    )


from neo4j_agent_memory.graph.client import Neo4jClient
from neo4j_agent_memory.graph.schema import SchemaManager
from neo4j_agent_memory.integration import MemoryIntegration, SessionStrategy

# Google Cloud integrations (v0.0.3+)
# These are imported conditionally to avoid requiring google dependencies.
# Stub classes provide actionable error messages when optional deps are missing.
try:
    from neo4j_agent_memory.embeddings.vertex_ai import VertexAIEmbedder
except ImportError:

    class VertexAIEmbedder:  # type: ignore[no-redef]  # ty: ignore[unused-ignore-comment]  # optional-dep fallback: mypy needs no-redef, ty disagrees
        """Stub for VertexAIEmbedder when google-cloud-aiplatform is not installed."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError(
                "VertexAIEmbedder requires google-cloud-aiplatform. "
                "Install with: pip install neo4j-agent-memory[vertex-ai]"
            )


try:
    from neo4j_agent_memory.integrations.google_adk import Neo4jMemoryService
except ImportError:

    class Neo4jMemoryService:  # type: ignore[no-redef]  # ty: ignore[unused-ignore-comment]  # optional-dep fallback: mypy needs no-redef, ty disagrees
        """Stub for Neo4jMemoryService when google-adk is not installed."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError(
                "Neo4jMemoryService requires google-adk. "
                "Install with: pip install neo4j-agent-memory[google-adk]"
            )


try:
    from neo4j_agent_memory.mcp.server import Neo4jMemoryMCPServer
except ImportError:

    class Neo4jMemoryMCPServer:  # type: ignore[no-redef]  # ty: ignore[unused-ignore-comment]  # optional-dep fallback: mypy needs no-redef, ty disagrees
        """Stub for Neo4jMemoryMCPServer when mcp is not installed."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError(
                "Neo4jMemoryMCPServer requires the mcp package. "
                "Install with: pip install neo4j-agent-memory[mcp]"
            )


from neo4j_agent_memory.memory.long_term import (
    Entity,
    EntityLinkResult,
    EntityType,
    Fact,
    LongTermMemory,
    Preference,
    Relationship,
)
from neo4j_agent_memory.memory.reasoning import (
    ProceduralMemory,  # backward compatibility alias
    ReasoningMemory,
    ReasoningStep,
    ReasoningTrace,
    StreamingTraceRecorder,
    Tool,
    ToolCall,
    ToolCallStatus,
    ToolStats,
)
from neo4j_agent_memory.memory.short_term import (
    Conversation,
    ConversationSummary,
    Message,
    MessageRole,
    SessionInfo,
    ShortTermMemory,
)

__version__ = "0.8.0"

__all__ = [
    # Main client
    "MemoryClient",
    "BoltMemoryClient",
    "NamsMemoryClient",
    # Integration layer
    "MemoryIntegration",
    "SessionStrategy",
    # Settings
    "MemorySettings",
    "BoltSettings",
    "NamsSettings",
    "connect",
    "Neo4jConfig",
    "NamsConfig",
    "EmbeddingConfig",
    "LLMConfig",
    "ExtractionConfig",
    "ResolutionConfig",
    "MemoryConfig",
    "SearchConfig",
    "GeocodingConfig",
    "EnrichmentConfig",
    # Protocols (backend-agnostic contracts)
    "ShortTermProtocol",
    "LongTermProtocol",
    "ReasoningProtocol",
    "CypherQueryProtocol",
    # Enums
    "EmbeddingProvider",
    "LLMProvider",
    "ExtractorType",
    "ResolverStrategy",
    "GeocodingProvider",
    "EnrichmentProvider",
    "MessageRole",
    "EntityType",
    "ToolCallStatus",
    # Memory types
    "ShortTermMemory",
    "LongTermMemory",
    "ReasoningMemory",
    "ProceduralMemory",  # backward compatibility alias
    # Models - Short-term
    "Message",
    "Conversation",
    "ConversationSummary",
    "SessionInfo",
    # Models - Long-term
    "Entity",
    "EntityLinkResult",
    "Preference",
    "Fact",
    "Relationship",
    # Models - Reasoning
    "ReasoningTrace",
    "ReasoningStep",
    "ToolCall",
    "ToolStats",
    "Tool",
    "StreamingTraceRecorder",
    # Base classes
    "BaseMemory",
    "MemoryEntry",
    # Graph
    "Neo4jClient",
    "SchemaManager",
    # Ontology (v0.7)
    "OntologyDocument",
    "EntityTypeDef",
    "RelationshipDef",
    "PropertyDef",
    "POLEO_ONTOLOGY",
    "load_ontology",
    # Graph Export
    "GraphNode",
    "GraphRelationship",
    "MemoryGraph",
    # Google Cloud integrations (v0.0.3+)
    "VertexAIEmbedder",
    "Neo4jMemoryService",
    "Neo4jMemoryMCPServer",
    # Exceptions
    "MemoryError",
    "ConnectionError",
    "SchemaError",
    "ExtractionError",
    "ResolutionError",
    "EmbeddingError",
    "ConfigurationError",
    "NotConnectedError",
    # NAMS exceptions (v0.4)
    "TransportError",
    "AuthenticationError",
    "NotFoundError",
    "NotSupportedError",
    "RateLimitError",
    "ValidationError",
]


class _DeprecatedGraphProxy:
    """Wrapper returned by ``MemoryClient.graph`` on the bolt backend.

    Forwards every attribute to the underlying :class:`Neo4jClient`, but
    intercepts ``execute_read`` to emit a one-time ``DeprecationWarning``
    pointing at the portable replacement ``client.query.cypher``. The
    warning fires once per process to avoid log spam.

    Scheduled for removal in v0.6.0 along with the underlying
    ``client.graph`` accessor itself.
    """

    _execute_read_warned: bool = False

    def __init__(self, client: Neo4jClient) -> None:
        # Use object.__setattr__ to avoid triggering __getattr__ on init.
        object.__setattr__(self, "_client", client)

    async def execute_read(self, *args: Any, **kwargs: Any) -> Any:
        if not type(self)._execute_read_warned:
            import warnings as _w

            _w.warn(
                "MemoryClient.graph.execute_read is deprecated and will be "
                "removed in v0.6.0. Use client.query.cypher(query, params) "
                "for portable read-only queries (works on both bolt and "
                "NAMS backends).",
                DeprecationWarning,
                stacklevel=2,
            )
            type(self)._execute_read_warned = True
        return await self._client.execute_read(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        # Delegate everything else (execute_write, vector_search, driver,
        # etc.) transparently. Not triggered for ``execute_read`` because
        # the explicit method above takes precedence.
        return getattr(self._client, name)

    def __repr__(self) -> str:
        return f"_DeprecatedGraphProxy({self._client!r})"


class MemoryClient(Generic[_ST, _LT, _RT]):
    """
    Main client for interacting with the Neo4j Agent Memory system.

    Provides unified access to all three memory types:
    - short_term: Conversation history and experiences
    - long_term: Facts, preferences, and entities
    - reasoning: Reasoning traces and tool usage

    Generic over its three backend memory types so a backend-typed alias
    (``BoltMemoryClient``, ``NamsMemoryClient``) exposes that backend's
    methods precisely; bare ``MemoryClient`` defaults to the shared
    Protocol surface.

    Example:
        async with MemoryClient(settings) as client:
            await client.short_term.add_message(...)
            await client.long_term.add_preference(...)
            context = await client.get_context(query)
    """

    def __init__(
        self,
        settings: MemorySettings | None = None,
        *,
        embedder: Embedder | None = None,
        extractor: EntityExtractor | None = None,
        resolver: EntityResolver | None = None,
        geocoder: Geocoder | None = None,
        enrichment_provider: _EnrichmentProviderProtocol | None = None,
        ontology: OntologyDocument | str | Path | None = None,
    ) -> None:
        """
        Initialize the memory client.

        Args:
            settings: Memory settings (uses defaults if not provided)
            embedder: Optional embedder override (for testing)
            extractor: Optional extractor override (for testing)
            resolver: Optional resolver override (for testing)
            geocoder: Optional geocoder override (for testing)
            enrichment_provider: Optional enrichment provider override (for testing)
            ontology: The ontology this client extracts and validates against —
                an :class:`~neo4j_agent_memory.ontology.models.OntologyDocument`
                or a path to a ``.json``/``.yaml`` file. Highest-priority
                source; see :meth:`_resolve_ontology` for the full precedence,
                and :class:`~neo4j_agent_memory.config.settings.SchemaConfig`
                for the settings-driven alternatives.
        """
        self._settings = settings or MemorySettings()
        self._ontology_override: OntologyDocument | str | Path | None = ontology
        self._ontology_document: OntologyDocument | None = None
        self._validation_mode: Literal["permissive", "strict"] = "permissive"
        # Bolt-only state. ``_client`` and ``_schema_manager`` stay None
        # when ``settings.backend == "nams"``.
        self._client: Neo4jClient | None = None
        self._schema_manager: SchemaManager | None = None
        self._embedder_override: Embedder | None = embedder
        self._extractor_override: EntityExtractor | None = extractor
        self._resolver_override: EntityResolver | None = resolver
        self._geocoder_override: Geocoder | None = geocoder
        self._enrichment_provider_override: _EnrichmentProviderProtocol | None = enrichment_provider
        self._embedder: Embedder | None = None
        self._extractor: EntityExtractor | None = None
        self._resolver: EntityResolver | None = None
        self._geocoder: Geocoder | None = None
        self._enrichment_provider: _EnrichmentProviderProtocol | None = None
        self._enrichment_service: BackgroundEnrichmentService | None = None

        # NAMS-only state. ``_nams_backend`` stays None on bolt.
        self._nams_backend: NamsBackend | None = None

        # Memory accessors (Protocol-typed so either backend's impl satisfies
        # the contract). Initialized in connect().
        self._short_term: _ST | None = None
        self._long_term: _LT | None = None
        self._reasoning: _RT | None = None
        self._query: CypherQueryProtocol | None = None

        # Ontology accessor — an ``OntologyAPI`` implementation on either
        # backend: ``NamsOntology`` on NAMS, ``BoltOntology`` on bolt.
        # Wired in connect().
        self._ontology: OntologyAPI | None = None

        # API-key management accessor. Real (``NamsAuth``) on NAMS; a
        # ``_NamsUnsupported`` sentinel on bolt. Wired in connect().
        self._auth: Any = None

        # Bolt-only accessors. On NAMS these are replaced by ``_NamsUnsupported``
        # sentinels — but the declared type stays as the bolt class so user
        # code that type-checks against e.g. ``UserMemory`` continues to work
        # in the common (bolt) case.
        self._users: UserMemory | Any = None
        self._buffered: BufferedWriter | Any = None
        self._consolidation: ConsolidationMemory | Any = None
        self._distillation: DistillationMemory | Any = None
        self._context_assembler: ContextAssembler | None = None
        self._eval: EvalMemory | None = None

    async def __aenter__(self) -> Self:
        """Async context manager entry."""
        await self.connect()
        return self

    async def __aexit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        """Async context manager exit."""
        await self.close()

    async def connect(self) -> None:
        """
        Connect to the configured backend and initialize memory stores.

        Dispatches on ``settings.backend``:

        * ``"bolt"`` (default) — opens the Neo4j driver, runs schema
          setup, wires the bolt memory implementations.
        * ``"nams"`` — opens the NAMS HTTP transport, runs a fail-fast
          auth probe (when ``nams.validate_on_connect=True``), wires
          the NAMS memory implementations. Client-side layers
          (extraction/embedding/etc.) are warn-and-ignored.
        """
        if self._settings.backend == "nams":
            await self._connect_nams()
        else:
            await self._connect_bolt()

    async def _connect_bolt(self) -> None:
        """Connect to Neo4j via the bolt driver (the historic path)."""
        # Create Neo4j client
        self._client = Neo4jClient(self._settings.neo4j)
        await self._client.connect()

        # Initialize embedder before schema setup so the vector index is
        # sized for the embedder's dimensions. Falls back to the legacy
        # EmbeddingConfig.dimensions when no Provider is configured.
        if self._embedder_override is not None:
            # Test/code overrides may pass either the legacy Embedder
            # shape or a new EmbeddingProvider. Adapt to the legacy shape
            # so downstream memory layers keep working unchanged.
            from neo4j_agent_memory.embeddings.base import adapt_to_legacy_embedder

            # adapt_to_legacy_embedder returns `object` because its input is
            # typed as `object`; it always produces a value satisfying `Embedder`
            # (either the original Embedder or a _ProviderToEmbedderAdapter).
            self._embedder = cast("Embedder", adapt_to_legacy_embedder(self._embedder_override))
        else:
            self._embedder = self._create_embedder()

        vector_dimensions = self._resolve_vector_dimensions()

        # Set up schema
        self._schema_manager = SchemaManager(
            self._client,
            vector_dimensions=vector_dimensions,
            backfill_relation_types=self._settings.schema_config.backfill_relation_types,
        )
        await self._schema_manager.setup_all()

        # Validate existing vector indexes match the configured embedder.
        # Raises EmbeddingDimensionMismatchError on mismatch with actionable
        # remediation guidance.
        if self._embedder is not None:
            await self._schema_manager.validate_vector_index_dimensions(vector_dimensions)

        # Ontologies are first-class on bolt too (v0.7): versioned
        # :Ontology/:OntologyVersion nodes behind the same OntologyAPI the
        # hosted backend exposes. Wired before the ontology is resolved, since
        # resolution may read the active version through it.
        from neo4j_agent_memory.ontology.store import BoltOntology

        self._ontology = BoltOntology(self._client)

        # Resolve the one ontology the whole runtime agrees on. Must run
        # *before* _create_extractor(), which compiles it into the GLiNER2.5
        # JointIE schema and the LLM prompt.
        self._ontology_document, self._validation_mode = await self._resolve_ontology()

        # Initialize extractor (use override if provided)
        self._extractor = self._extractor_override or self._create_extractor()

        # Initialize resolver (use override if provided)
        self._resolver = self._resolver_override or self._create_resolver()

        # Initialize geocoder (use override if provided)
        self._geocoder = self._geocoder_override or self._create_geocoder()

        # Initialize enrichment (use override if provided)
        self._enrichment_provider = (
            self._enrichment_provider_override or self._create_enrichment_provider()
        )
        self._enrichment_service = await self._create_enrichment_service()

        # Create memory instances
        multi_tenant = self._settings.memory.multi_tenant
        # Surface settings.llm as the default summarizer when it's a
        # Provider instance — lets get_conversation_summary() work
        # without the caller having to wire a summarizer callable.
        from neo4j_agent_memory.llm.protocol import (
            LLMProvider as _LLMProvider,
        )

        default_llm_provider = (
            self._settings.llm if isinstance(self._settings.llm, _LLMProvider) else None
        )
        # ShortTermMemory, LongTermMemory, and ReasoningMemory all
        # structurally satisfy their base Protocols (conformance asserted in
        # tests/typing/; Platinum-only methods raise NotSupportedError). The
        # cast is needed because the concrete type built here is chosen by
        # the runtime backend, not derived from the caller's static _ST/_LT/_RT
        # — mypy can't otherwise relate an invariant TypeVar to a subtype.
        short_term_impl = ShortTermMemory(
            self._client,
            self._embedder,
            self._extractor,
            multi_tenant=multi_tenant,
            default_llm_provider=default_llm_provider,
            ontology=self._ontology_document,
            validation_mode=self._validation_mode,
            resolver=self._resolver,
            resolution_config=self._settings.resolution,
        )
        self._short_term = cast(_ST, short_term_impl)
        from neo4j_agent_memory.memory.long_term import DeduplicationConfig

        long_term_impl = LongTermMemory(
            self._client,
            self._embedder,
            self._extractor,
            self._resolver,
            self._geocoder,
            self._enrichment_service,
            multi_tenant=multi_tenant,
            ontology=self._ontology_document,
            validation_mode=self._validation_mode,
            # One set of thresholds: ``add_entity``'s auto-merge / review
            # bands are projected from ResolutionConfig, so they cannot
            # drift from the ingestion path's resolver.
            deduplication=DeduplicationConfig.from_resolution_config(self._settings.resolution),
        )
        self._long_term = cast(_LT, long_term_impl)
        reasoning_impl = ReasoningMemory(
            self._client,
            self._embedder,
            multi_tenant=multi_tenant,
        )
        self._reasoning = cast(_RT, reasoning_impl)
        from neo4j_agent_memory.memory.users import UserMemory

        self._users = UserMemory(self._client)

        # Buffered writer (opt-in fire-and-forget API).
        from neo4j_agent_memory.memory.buffered import BufferedWriter

        self._buffered = BufferedWriter(
            self._client,
            write_mode=self._settings.memory.write_mode,
            max_pending=self._settings.memory.max_pending,
        )

        # Consolidation primitives (dry-runnable hygiene jobs).
        from neo4j_agent_memory.memory.consolidation import ConsolidationMemory

        self._consolidation = ConsolidationMemory(self._client)

        # Session distillation (facts, preferences, summaries) and the
        # context assembler that reads what it writes.
        from neo4j_agent_memory.memory.context import ContextAssembler
        from neo4j_agent_memory.memory.distillation import DistillationMemory

        llm_provider = self._resolve_llm_provider()
        self._judge = self._resolve_judge(llm_provider)
        self._distillation = DistillationMemory(
            self._client, self._embedder, llm_provider, self._judge
        )
        self._context_assembler = ContextAssembler(self._client, self._embedder, self._judge)

        # Evaluation harness.
        from neo4j_agent_memory.memory.eval import EvalMemory

        self._eval = EvalMemory(self)

        # Wire the unified Cypher accessor — bolt impl forwards to
        # ``Neo4jClient.execute_read`` after read-only validation.
        from neo4j_agent_memory.core.query import BoltCypherQuery

        self._query = BoltCypherQuery(self._client)

        from neo4j_agent_memory.core._unsupported import _NamsUnsupported

        self._auth = _NamsUnsupported(
            accessor="auth",
            message="API-key management is a NAMS capability — bolt authenticates "
            "to your own Neo4j with NEO4J_PASSWORD, not a NAMS API key.",
            workaround="Manage NAMS keys from the dashboard at memory.neo4jlabs.com.",
        )

    async def _resolve_ontology(self) -> tuple[OntologyDocument, Literal["permissive", "strict"]]:
        """Resolve the single ontology (and validation mode) for this session.

        Every consumer — the GLiNER2.5 JointIE schema, the LLM extractor
        prompt, relation validation on ingest, the strict write paths — is
        handed the *same* document, resolved once at connect time.

        Document precedence (first hit wins):

        1. the explicit ``ontology=`` keyword on the constructor (a document,
           or a path loaded via :func:`~neo4j_agent_memory.ontology.convert.load_ontology`),
        2. ``schema_config.ontology_path``,
        3. ``schema_config.custom_schema_path``,
        4. the active stored ``:OntologyVersion`` when
           ``schema_config.use_active_ontology`` is ``True`` and one is bound,
        5. ``schema_config.model == SchemaModel.CUSTOM`` with
           ``schema_config.entity_types`` — an ad-hoc document with one entity
           type per name, mapped onto POLE+O through
           :func:`~neo4j_agent_memory.extraction.label_mapping.map_label_to_poleo`,
        6. the built-in template named by ``schema_config.ontology_template``.

        ``extraction.gliner_schema`` overrides all six when this client builds
        a ``gliner`` or ``pipeline`` extractor itself (no ``extractor=``
        override) and the name is a known template. That is the rule
        :func:`~neo4j_agent_memory.extraction.factory.resolve_ontology` applies
        to every stage it builds, so ingest-time relation validation and the
        resolver see the document the extractor decodes against. Otherwise
        validation would drop every relation the template declares.

        Validation-mode precedence: ``schema_config.validation_mode``, then the
        stored active version's mode (only when that was the document source),
        then ``"strict"`` if ``schema_config.strict_types`` else
        ``"permissive"``.

        Returns:
            ``(document, validation_mode)``.
        """
        from neo4j_agent_memory.config.settings import SchemaModel
        from neo4j_agent_memory.ontology.builtin import get_template
        from neo4j_agent_memory.ontology.convert import load_ontology
        from neo4j_agent_memory.ontology.models import DomainInfo

        schema_config = self._settings.schema_config
        document: OntologyDocument | None = None
        stored_mode: str | None = None

        # 1. explicit keyword
        override = self._ontology_override
        if override is not None:
            if isinstance(override, (str, Path)):
                document = load_ontology(override)
            else:
                document = override

        # An ontology handed in directly has been through no store or compiler,
        # so nothing has looked at it yet. A label that collides with one of
        # the library's own node labels corrupts the graph silently; refuse it.
        if document is not None:
            reserved = document.reserved_labels()
            if reserved:
                raise ValueError(
                    f"Ontology {document.domain.name!r} declares entity label(s) "
                    f"{', '.join(repr(label) for label in reserved)} that the library "
                    "uses for its own nodes. Rename them."
                )
            for problem in document.validate_structure():
                logger.warning("Ontology %r: %s", document.domain.name, problem)

        # 2. + 3. file paths from settings
        if document is None:
            for path in (schema_config.ontology_path, schema_config.custom_schema_path):
                if path:
                    document = load_ontology(path)
                    break

        # 4. the ontology activated in this database
        if document is None and schema_config.use_active_ontology and self._ontology is not None:
            try:
                active = await self._ontology.get_active()
            except NotSupportedError:
                # Nothing bound in this database — fall through.
                document = None
            except SchemaError as exc:
                # The bound version's stored document does not parse. Falling
                # through to the next source keeps ``connect()`` working, which
                # is what makes the recovery call — ``client.ontology.delete()``
                # or ``activate()`` on a good revision — reachable at all.
                logger.warning(
                    "Ignoring the active ontology version: %s Falling back to the "
                    "next ontology source in precedence order.",
                    exc,
                )
                document = None
            else:
                document = active.document
                stored_mode = (active.validation_mode or "").strip().lower() or None
                if stored_mode not in (None, "permissive", "strict"):
                    logger.warning(
                        "The active ontology version has an unknown validation_mode %r; "
                        "deriving the mode from schema_config instead.",
                        active.validation_mode,
                    )

        # 5. ad-hoc document from SchemaModel.CUSTOM + entity_types
        if document is None and schema_config.model == SchemaModel.CUSTOM:
            names = schema_config.entity_types or []
            if names:
                from neo4j_agent_memory.extraction.label_mapping import map_label_to_poleo

                entity_types = []
                for name in names:
                    pole_type, subtype = map_label_to_poleo(name)
                    entity_types.append(
                        EntityTypeDef(label=name, pole_type=pole_type, subtype=subtype)
                    )
                document = OntologyDocument(
                    domain=DomainInfo(
                        id="custom",
                        name="custom",
                        description="Ad-hoc ontology built from schema_config.entity_types.",
                    ),
                    entity_types=entity_types,
                )

        # 6. built-in template
        if document is None:
            try:
                document = get_template(schema_config.ontology_template)
            except ValueError:
                logger.warning(
                    "Unknown ontology_template %r; falling back to the built-in POLE+O ontology.",
                    schema_config.ontology_template,
                )
                document = POLEO_ONTOLOGY

        # The extractor factory gives gliner_schema precedence over the
        # ontology it is handed; follow it so both sides hold one document.
        extraction = self._settings.extraction
        if (
            extraction.gliner_schema
            and self._extractor_override is None
            and extraction.extractor_type in (ExtractorType.GLINER, ExtractorType.PIPELINE)
        ):
            try:
                template = get_template(extraction.gliner_schema)
            except ValueError:
                # The factory warns about the unknown name and falls back to
                # the document resolved above, so keep it.
                pass
            else:
                if template is not document:
                    logger.info(
                        "extraction.gliner_schema=%r replaces the resolved ontology %r.",
                        extraction.gliner_schema,
                        document.domain.name,
                    )
                    document = template
                    stored_mode = None

        # Validation mode
        mode: Literal["permissive", "strict"]
        if schema_config.validation_mode is not None:
            mode = schema_config.validation_mode
        elif stored_mode == "permissive":
            mode = "permissive"
        elif stored_mode == "strict":
            mode = "strict"
        else:
            mode = "strict" if schema_config.strict_types else "permissive"

        return document, mode

    async def _connect_nams(self) -> None:
        """Connect to the hosted NAMS service via HTTP transport.

        Per plan decisions:

        * #10 — Client-side layers (``embedding``/``extraction``/
          ``resolution``/``enrichment``/``geocoding``) are warn-and-ignored
          at connect time. The ``llm`` provider stays active (decision
          #20) for any client-side LLM workflows.
        * #18 — Fail-fast auth probe (one lightweight authenticated
          request) when ``nams.validate_on_connect=True``.
        * #13 — Bolt-only accessors (``users``, ``buffered``,
          ``consolidation``, ``schema.adopt_existing_graph``) become
          ``_NamsUnsupported`` sentinels that raise ``NotSupportedError``
          on any method call.
        """
        self._warn_inactive_layers_on_nams()

        # Lazy import — httpx is only required on the NAMS path.
        from neo4j_agent_memory.core._unsupported import _NamsUnsupported
        from neo4j_agent_memory.nams.client import NamsBackend

        self._nams_backend = NamsBackend.from_config(self._settings.nams)
        # Enter the transport's HTTP session.
        await self._nams_backend.__aenter__()

        if self._settings.nams.validate_on_connect:
            await self._nams_backend.probe()

        # Bind the protocol-typed accessors to the NAMS implementations.
        # Cast rationale: see the bolt assignments in _connect_bolt above.
        self._short_term = cast(_ST, self._nams_backend.short_term)
        self._long_term = cast(_LT, self._nams_backend.long_term)
        self._reasoning = cast(_RT, self._nams_backend.reasoning)
        self._query = self._nams_backend.query
        self._ontology = self._nams_backend.ontology
        self._auth = self._nams_backend.auth

        # Bolt-only accessors → sentinels that raise on method call.
        self._users = _NamsUnsupported(
            accessor="users",
            message="User memory is bolt-only. NAMS scopes data per-conversation "
            "via userId on requests and per-workspace via the API key.",
        )
        self._buffered = _NamsUnsupported(
            accessor="buffered",
            message="Buffered writes are bolt-only. NAMS commits writes "
            "server-side and exposes them as soon as the request returns.",
        )
        self._consolidation = _NamsUnsupported(
            accessor="consolidation",
            message="Consolidation hygiene jobs are bolt-only. NAMS handles "
            "deduplication and archival server-side.",
        )
        self._distillation = _NamsUnsupported(
            accessor="distillation",
            message="Session distillation is bolt-only.",
        )

        # Evaluation harness works on both backends — it uses the public
        # protocol surface only.
        from neo4j_agent_memory.memory.eval import EvalMemory

        self._eval = EvalMemory(self)

    def _warn_inactive_layers_on_nams(self) -> None:
        """Emit a single warning listing client-side layers ignored by NAMS.

        Surfaces silent config drift — e.g. a user who copy-pastes a bolt
        ``MemorySettings(extraction=...)`` and switches to NAMS won't
        realize their extraction config is now a no-op.
        """
        import warnings as _warnings

        s = self._settings
        inactive: list[str] = []
        if "embedding" in s.model_fields_set:
            inactive.append("embedding (server-managed)")
        if "extraction" in s.model_fields_set:
            inactive.append("extraction (server-managed)")
        if "resolution" in s.model_fields_set:
            inactive.append("resolution (server-managed)")
        if s.geocoding.enabled:
            inactive.append("geocoding (not available on NAMS)")
        if s.enrichment.enabled:
            inactive.append("enrichment (not available on NAMS)")

        if inactive:
            _warnings.warn(
                "NAMS backend ignores client-side memory layers: "
                f"{', '.join(inactive)}. NAMS provides server-managed "
                "embedding/extraction/resolution. The LLM provider config "
                "remains active for client-side summarization. "
                "See docs/how-to/use-nams.adoc.",
                UserWarning,
                stacklevel=3,
            )

    async def close(self) -> None:
        """Close the backend connection and stop background services.

        On bolt: drain buffered writes, stop enrichment background
        service, close the Neo4j driver.

        On NAMS: close the HTTP transport. No bolt-only cleanup runs.
        """
        # NAMS path — close HTTP transport and bail.
        if self._nams_backend is not None:
            await self._nams_backend.close()
            self._nams_backend = None
            # Drop accessor references so post-close attribute access
            # raises NotConnectedError consistently with the bolt path.
            self._short_term = None
            self._long_term = None
            self._reasoning = None
            self._query = None
            self._users = None
            self._buffered = None
            self._consolidation = None
            self._distillation = None
            self._context_assembler = None
            return

        # Bolt path — preserved unchanged.
        # Drain buffered writes before closing the driver — otherwise
        # in-flight writes would be lost.
        if self._buffered is not None and hasattr(self._buffered, "stop"):
            await self._buffered.stop()
            self._buffered = None

        # Stop enrichment service gracefully
        if self._enrichment_service is not None:
            await self._enrichment_service.stop()
            self._enrichment_service = None

        if self._client is not None:
            await self._client.close()
            self._client = None

    async def flush(self) -> None:
        """Drain all queued buffered writes (no-op in ``write_mode='sync'``)."""
        if self._buffered is not None:
            await self._buffered.flush()

    async def wait_for_pending(self) -> None:
        """Alias of :meth:`flush`."""
        await self.flush()

    @property
    def write_errors(self) -> list[BufferedWriteError]:
        """Background buffered-write errors recorded since startup.

        Always empty on the NAMS backend — NAMS commits writes
        synchronously server-side; there is no client-side queue.
        """
        if self._buffered is None or self._settings.backend == "nams":
            return []
        return self._buffered.errors

    @property
    def is_connected(self) -> bool:
        """Check if client is connected (either backend)."""
        if self._nams_backend is not None:
            return self._nams_backend.transport.is_open
        return self._client is not None and self._client.is_connected

    @property
    def backend(self) -> str:
        """The resolved storage backend — ``"bolt"`` or ``"nams"``.

        Useful for backend-aware integration code (e.g. the Google ADK
        memory service, which scopes searches differently on NAMS).
        """
        return self._settings.backend or "bolt"

    @property
    def is_nams(self) -> bool:
        """``True`` when the hosted NAMS backend is active."""
        return self._settings.backend == "nams"

    @property
    def short_term(self) -> _ST:
        """
        Access short-term memory (conversations, messages).

        Returns:
            The backend's short-term memory instance.

        Raises:
            NotConnectedError: If client is not connected
        """
        if self._short_term is None:
            raise NotConnectedError("Client not connected. Use 'async with' or call connect().")
        return self._short_term

    @property
    def long_term(self) -> _LT:
        """
        Access long-term memory (entities, preferences, facts).

        Returns:
            The backend's long-term memory instance.

        Raises:
            NotConnectedError: If client is not connected
        """
        if self._long_term is None:
            raise NotConnectedError("Client not connected. Use 'async with' or call connect().")
        return self._long_term

    @property
    def reasoning(self) -> _RT:
        """
        Access reasoning memory (reasoning traces, tool usage).

        Returns:
            The backend's reasoning memory instance.

        Raises:
            NotConnectedError: If client is not connected
        """
        if self._reasoning is None:
            raise NotConnectedError("Client not connected. Use 'async with' or call connect().")
        return self._reasoning

    @property
    def eval(self) -> EvalMemory:
        """
        Access the evaluation harness — recall@k for retrieval, audit
        completeness, and preference fidelity.

        See ``how-to/evaluation.adoc`` for usage.
        """
        if self._eval is None:
            raise NotConnectedError("Client not connected. Use 'async with' or call connect().")
        return self._eval

    @property
    def consolidation(self) -> ConsolidationMemory:
        """
        Access consolidation primitives — dry-runnable hygiene jobs:

        * ``dedupe_entities()`` — entity SAME_AS merging.
        * ``summarize_long_traces()`` — flag traces with many steps.
        * ``detect_superseded_preferences()`` — auto-supersede near-duplicates.
        * ``archive_expired_conversations()`` — TTL-based archival.

        All default to ``dry_run=True``; pass ``dry_run=False`` to mutate.
        """
        if self._consolidation is None:
            raise NotConnectedError("Client not connected. Use 'async with' or call connect().")
        return self._consolidation

    @property
    def distillation(self) -> DistillationMemory:
        """
        Access session distillation: turn a stored conversation into
        long-term memory.

        * ``extract_statements()`` — the facts, preferences and standing
          instructions the user stated, linked to their source messages.
        * ``reconcile()`` — which facts replace or contradict earlier ones.
        * ``summarize_session()`` — the outline of the conversation.
        * ``distill_session()`` — all three.

        Needs an LLM (``MemorySettings.llm``). Bolt only.
        """
        if self._distillation is None:
            raise NotConnectedError("Client not connected. Use 'async with' or call connect().")
        return self._distillation

    @property
    def judge(self) -> Any:
        """The configured :class:`~neo4j_agent_memory.judge.Judge`, or None."""
        return getattr(self, "_judge", None)

    def _resolve_judge(self, llm_provider: Any) -> Any:
        """The judge behind ``settings.judge``, or None when there is none.

        ``settings.judge`` is a :class:`~neo4j_agent_memory.judge.Judge`
        instance, or a string: ``"typesafe"`` (optionally with a model,
        ``"typesafe/jev-1.14.0"``) for TypeSafe's Jev, or ``"llm"`` to have the
        configured LLM provider answer the same questions.
        """
        from neo4j_agent_memory.judge import Judge, LLMJudge, TypeSafeJudge

        judge = getattr(self._settings, "judge", None)
        if judge is None or judge == "":
            return None
        if isinstance(judge, str):
            kind, _, model = judge.partition("/")
            if kind == "typesafe":
                return TypeSafeJudge(model=model) if model else TypeSafeJudge()
            if kind == "llm":
                if llm_provider is None:
                    raise ValueError("MemorySettings.judge='llm' needs MemorySettings.llm.")
                return LLMJudge(llm_provider)
            raise ValueError(
                f"Unknown judge {judge!r}: use 'typesafe', 'typesafe/<model>', 'llm' "
                "or a Judge instance."
            )
        if isinstance(judge, Judge):
            return judge
        raise ValueError("MemorySettings.judge must be a Judge instance or a string.")

    def _resolve_llm_provider(self) -> Any:
        """The LLM provider behind ``settings.llm``, or None when there is none.

        ``settings.llm`` is either a provider instance or a legacy
        :class:`LLMConfig`; the latter is resolved the way the extraction
        factory resolves it.
        """
        from neo4j_agent_memory.config.settings import LLMConfig
        from neo4j_agent_memory.llm.protocol import LLMProvider as _LLMProvider

        llm = self._settings.llm
        if llm is None:
            return None
        if isinstance(llm, LLMConfig):
            from neo4j_agent_memory.llm import from_provider

            prefix = llm.provider.value
            model_id = (
                llm.model if prefix == "custom" or "/" in llm.model else f"{prefix}/{llm.model}"
            )
            kwargs: dict[str, Any] = {}
            if llm.api_key is not None:
                kwargs["api_key"] = llm.api_key.get_secret_value()
            try:
                return from_provider(model_id, kind="llm", **kwargs)
            except ImportError:
                return None
        return llm if isinstance(llm, _LLMProvider) else None

    @property
    def buffered(self) -> BufferedWriter:
        """
        Access the buffered (fire-and-forget) writer.

        In ``write_mode='sync'`` this just delegates to the underlying
        ``execute_write``. In ``write_mode='buffered'`` writes return as
        soon as they're queued; call :meth:`flush` at shutdown.

        Pair with ``MemorySettings.memory.write_mode = "buffered"``.
        """
        if self._buffered is None:
            raise NotConnectedError("Client not connected. Use 'async with' or call connect().")
        return self._buffered

    @property
    def users(self) -> UserMemory:
        """
        Access user memory for first-class :User identity in multi-tenant
        deployments.

        Pair with the ``user_identifier=`` kwarg on short-term, long-term,
        and reasoning APIs to scope reads and writes by user.
        """
        if self._users is None:
            raise NotConnectedError("Client not connected. Use 'async with' or call connect().")
        return self._users

    @property
    def schema(self) -> SchemaManager:
        """
        Access schema manager for database schema operations.

        **Bolt only.** On NAMS this returns a ``_NamsUnsupported``
        sentinel — schema operations (``adopt_existing_graph``,
        ``setup_all``, ``validate_vector_index_dimensions``, etc.) are
        server-managed by the hosted service.

        Returns:
            SchemaManager instance (bolt) or ``_NamsUnsupported`` shim (NAMS).

        Raises:
            NotConnectedError: If client is not connected (bolt path).
        """
        if self._settings.backend == "nams":
            from neo4j_agent_memory.core._unsupported import _NamsUnsupported

            # NAMS shim stands in for SchemaManager and raises on use; the
            # accessor's declared type is the bolt SchemaManager.
            return _NamsUnsupported(  # type: ignore[return-value]
                accessor="schema",
                message="Schema operations are server-managed on NAMS.",
            )
        if self._schema_manager is None:
            raise NotConnectedError("Client not connected. Use 'async with' or call connect().")
        return self._schema_manager

    @property
    def query(self) -> CypherQueryProtocol:
        """
        Read-only Cypher accessor — works on both backends.

        On bolt, forwards to :meth:`Neo4jClient.execute_read` after a
        client-side read-only validation. On NAMS, forwards to the
        Platinum ``POST /v1/query`` endpoint.

        Example::

            async with MemoryClient(settings) as client:
                rows = await client.query.cypher(
                    "MATCH (n:Entity) RETURN n.name LIMIT 10"
                )

        Returns:
            :class:`CypherQueryProtocol` instance.

        Raises:
            NotConnectedError: If client is not connected.
        """
        if self._query is None:
            raise NotConnectedError("Client not connected. Use 'async with' or call connect().")
        return self._query

    @property
    def ontology(self) -> OntologyAPI:
        """Ontology lifecycle accessor — available on **both** backends.

        Returns an :class:`~neo4j_agent_memory.ontology.protocol.OntologyAPI`
        implementation: :class:`~neo4j_agent_memory.nams.ontology.NamsOntology`
        on NAMS, :class:`~neo4j_agent_memory.ontology.store.BoltOntology` on
        bolt (v0.7). Both expose ``list``, ``get``, ``get_active``, ``clone``,
        ``create``, ``update``, ``activate``, ``delete``, ``import_``,
        ``diff``, ``migrate`` and ``get_migration``.

        Where a backend cannot honour an operation it raises
        :class:`NotSupportedError` — on bolt that is ``import_(url=...)`` and
        the extraction-backed import formats; ``migrate`` runs synchronously
        there rather than as a background job.

        Example::

            async with MemoryClient(settings) as client:
                v = await client.ontology.clone("healthcare")
                await client.ontology.activate(v.id)
                active = await client.ontology.get_active()

        Raises:
            NotConnectedError: If client is not connected.
        """
        if self._ontology is None:
            raise NotConnectedError("Client not connected. Use 'async with' or call connect().")
        return self._ontology

    @property
    def ontology_document(self) -> OntologyDocument | None:
        """The effective ontology this client extracts and validates against.

        Resolved once at connect time — see :meth:`_resolve_ontology` for the
        precedence — and handed to the extractor factory, short-term memory
        and long-term memory.

        Returns:
            The :class:`~neo4j_agent_memory.ontology.models.OntologyDocument`,
            or ``None`` before :meth:`connect` and on the NAMS backend, where
            extraction and validation run server-side. Use
            :attr:`ontology` (``client.ontology.get_active()``) there.
        """
        return self._ontology_document

    @property
    def validation_mode(self) -> Literal["permissive", "strict"]:
        """How strictly the write paths enforce :attr:`ontology_document`.

        ``"strict"`` makes ``long_term.add_entity`` / ``add_relationship``
        raise :class:`~neo4j_agent_memory.core.exceptions.ValidationError` for
        anything the ontology does not declare, and makes message ingestion
        drop undeclared entities. ``"permissive"`` (the default) writes them
        and only drops relations the ontology forbids.

        Returns:
            The resolved mode. ``"permissive"`` before :meth:`connect`.
        """
        return self._validation_mode

    @property
    def auth(self) -> Any:
        """API-key management accessor — **NAMS only**.

        Returns the :class:`~neo4j_agent_memory.nams.auth_keys.NamsAuth`
        accessor on NAMS, exposing ``list_api_keys``, ``create_api_key``,
        ``reveal_api_key``, ``rotate_api_key``, ``revoke_api_key``, and
        ``refresh_access_token``.

        On bolt, returns a sentinel whose method calls raise
        :class:`NotSupportedError` (bolt authenticates to your own Neo4j; manage
        NAMS keys from the dashboard at memory.neo4jlabs.com).

        Raises:
            NotConnectedError: If client is not connected.
        """
        if self._auth is None:
            raise NotConnectedError("Client not connected. Use 'async with' or call connect().")
        return self._auth

    @property
    def graph(self) -> Neo4jClient:
        """
        Access the underlying Neo4j graph client for custom Cypher queries.

        **Bolt only.** On NAMS this raises :class:`NotSupportedError` —
        use :attr:`query` for portable read-only Cypher.

        On bolt, returns a thin proxy around :class:`Neo4jClient` that
        emits a one-time :class:`DeprecationWarning` for ``execute_read``
        calls. The proxy passes ``execute_write``, ``vector_search``,
        and other attributes through unchanged. Scheduled removal:
        v0.6.0.

        Example::

            async with MemoryClient(settings) as client:
                # Deprecated:
                results = await client.graph.execute_read(
                    "MATCH (c:Customer) RETURN c.name AS name LIMIT 10"
                )
                # Replacement (works on both backends):
                results = await client.query.cypher(
                    "MATCH (c:Customer) RETURN c.name AS name LIMIT 10"
                )

        Returns:
            ``_DeprecatedGraphProxy`` wrapping :class:`Neo4jClient`.

        Raises:
            NotSupportedError: When ``backend == "nams"``.
            NotConnectedError: If client is not connected.
        """
        if self._settings.backend == "nams":
            raise NotSupportedError(
                backend="nams",
                method="client.graph",
                message="Direct Neo4j driver access is bolt-only.",
                workaround="Use client.query.cypher(query, params) for portable read-only Cypher.",
            )
        if self._client is None:
            raise NotConnectedError("Client not connected. Use 'async with' or call connect().")
        # Proxy wraps Neo4jClient to warn on deprecated access while
        # forwarding calls; the property's declared type is Neo4jClient.
        return _DeprecatedGraphProxy(self._client)  # type: ignore[return-value]

    async def get_context(
        self,
        query: str,
        *,
        session_id: str | None = None,
        include_short_term: bool = True,
        include_long_term: bool = True,
        include_reasoning: bool = True,
        max_items: int = 10,
        strategy: Literal["sections", "hybrid"] = "sections",
        token_budget: int = 16000,
        **assembly_options: Any,
    ) -> str:
        """
        Get combined context from all memory types for an LLM prompt.

        This method searches across all memory types and formats the results
        into a context string suitable for including in LLM prompts.

        Args:
            query: The query to search for relevant context
            session_id: Optional session ID for short-term filtering
            include_short_term: Whether to include conversation history
            include_long_term: Whether to include facts and preferences
            include_reasoning: Whether to include similar task traces
            max_items: Maximum items per memory type
            strategy: ``"sections"`` (the default) searches each memory type
                separately and concatenates the results. ``"hybrid"`` builds
                the context for one session with
                :meth:`assemble_context`: fused vector, entity and statement
                rankings, standing instructions, replaced and conflicting
                statements, a timeline and the conversation outline, within
                ``token_budget``. It needs ``session_id``.
            token_budget: Size limit for ``strategy="hybrid"``.
            **assembly_options: Further options for ``strategy="hybrid"``; see
                :meth:`~neo4j_agent_memory.memory.context.ContextAssembler.assemble`.

        Returns:
            Formatted context string suitable for LLM prompts
        """
        if strategy == "hybrid":
            if session_id is None:
                raise ValueError("get_context(strategy='hybrid') needs a session_id")
            assembled = await self.assemble_context(
                query, session_id=session_id, token_budget=token_budget, **assembly_options
            )
            return assembled.text

        parts = []

        if include_short_term:
            short_term_context = await self.short_term.get_context(
                query,
                session_id=session_id,
                max_messages=max_items,
            )
            if short_term_context:
                parts.append(f"## Conversation History\n{short_term_context}")

        if include_long_term:
            long_term_context = await self.long_term.get_context(
                query,
                max_items=max_items,
            )
            if long_term_context:
                parts.append(f"## Relevant Knowledge\n{long_term_context}")

        if include_reasoning:
            reasoning_context = await self.reasoning.get_context(
                query,
                max_traces=max_items // 2,
            )
            if reasoning_context:
                parts.append(f"## Similar Past Tasks\n{reasoning_context}")

        return "\n\n".join(parts)

    async def assemble_context(
        self, query: str, *, session_id: str, **options: Any
    ) -> AssembledContext:
        """Build the context for a question about one session.

        Returns the context text together with a record of what went into it
        (which exchanges, by which ranking; how many statements, conflicts and
        summaries). Options are those of
        :meth:`~neo4j_agent_memory.memory.context.ContextAssembler.assemble`.
        Bolt only.
        """
        if self._context_assembler is None:
            raise NotConnectedError("Client not connected. Use 'async with' or call connect().")
        return await self._context_assembler.assemble(query, session_id=session_id, **options)

    async def get_stats(self) -> dict[str, Any]:
        """
        Get memory statistics.

        Returns:
            Dictionary with counts for each memory type.

        Raises:
            NotSupportedError: When ``backend == "nams"`` — NAMS does not
                expose a stats endpoint; use ``client.query.cypher()``
                with a custom aggregation query if needed.
            NotConnectedError: If client is not connected.
        """
        if self._settings.backend == "nams":
            raise NotSupportedError(
                backend="nams",
                method="get_stats",
                workaround="Use client.query.cypher() with a counting "
                "query (e.g. 'MATCH (n) RETURN labels(n), count(n)').",
            )
        if self._client is None:
            raise NotConnectedError("Client not connected.")

        from neo4j_agent_memory.graph.queries import GET_MEMORY_STATS

        results = await self._client.execute_read(GET_MEMORY_STATS)
        if results:
            return results[0]
        return {
            "conversations": 0,
            "messages": 0,
            "entities": 0,
            "preferences": 0,
            "facts": 0,
            "traces": 0,
        }

    async def get_graph(
        self,
        *,
        memory_types: list[Literal["short_term", "long_term", "reasoning"]] | None = None,
        session_id: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        include_embeddings: bool = False,
        limit: int = 1000,
    ) -> MemoryGraph:
        """
        Export memory graph for visualization.

        This method retrieves nodes and relationships from the memory graph,
        formatted for visualization libraries like NVL (Neo4j Visualization Library).

        Args:
            memory_types: Which memory types to include. Defaults to all.
                         Options: 'short_term', 'long_term', 'reasoning'
            session_id: Filter by session ID (for short_term and reasoning)
            since: Only include data created/updated after this time
            until: Only include data created/updated before this time
            include_embeddings: Whether to include embedding vectors in properties.
                              Set to False (default) for smaller payloads.
            limit: Maximum number of nodes to return per memory type

        Returns:
            MemoryGraph with nodes, relationships, and metadata

        Raises:
            NotSupportedError: When ``backend == "nams"`` — the
                visualization export uses bolt-specific Cypher; NAMS
                exposes ``client.long_term.get_entity_graph()`` for a
                comparable hosted-side equivalent.
        """
        if self._settings.backend == "nams":
            raise NotSupportedError(
                backend="nams",
                method="get_graph",
                workaround="Use NAMS-specific endpoints via "
                "client.long_term.get_entity_provenance() or "
                "client.query.cypher() with custom MATCH queries.",
            )
        if self._client is None:
            raise NotConnectedError("Client not connected.")

        if memory_types is None:
            memory_types = cast(
                "list[Literal['short_term', 'long_term', 'reasoning']]",
                ["short_term", "long_term", "reasoning"],
            )

        all_nodes: list[GraphNode] = []
        all_relationships: list[GraphRelationship] = []
        node_ids_seen: set[str] = set()

        params = {
            "session_id": session_id,
            "since": since.isoformat() if since else None,
            "until": until.isoformat() if until else None,
            "include_embeddings": include_embeddings,
            "limit": limit,
        }

        # Fetch short-term memory graph
        if "short_term" in memory_types:
            try:
                results = await self._client.execute_read(
                    """
                    MATCH (c:Conversation)-[r:HAS_MESSAGE]->(m:Message)
                    WHERE ($session_id IS NULL OR c.session_id = $session_id)
                    WITH c, r, m
                    LIMIT $limit
                    RETURN c, r, m
                    """,
                    params,
                )
                for row in results:
                    conv = dict(row["c"])
                    msg = dict(row["m"])

                    # Add conversation node
                    if conv.get("id") and conv["id"] not in node_ids_seen:
                        props = {k: v for k, v in conv.items() if v is not None}
                        all_nodes.append(
                            GraphNode(
                                id=conv["id"],
                                labels=["Conversation"],
                                properties=props,
                            )
                        )
                        node_ids_seen.add(conv["id"])

                    # Add message node
                    if msg.get("id") and msg["id"] not in node_ids_seen:
                        props = {k: v for k, v in msg.items() if v is not None}
                        if not include_embeddings:
                            props.pop("embedding", None)
                        all_nodes.append(
                            GraphNode(
                                id=msg["id"],
                                labels=["Message"],
                                properties=props,
                            )
                        )
                        node_ids_seen.add(msg["id"])

                    # Add relationship
                    if conv.get("id") and msg.get("id"):
                        all_relationships.append(
                            GraphRelationship(
                                id=f"{conv['id']}->{msg['id']}",
                                type="HAS_MESSAGE",
                                from_node=conv["id"],
                                to_node=msg["id"],
                                properties={},
                            )
                        )
            except Exception:
                pass  # Skip if query fails

        # Fetch long-term memory graph
        if "long_term" in memory_types:
            try:
                results = await self._client.execute_read(
                    """
                    MATCH (e:Entity)
                    WITH e LIMIT $limit
                    OPTIONAL MATCH (e)-[r:RELATED_TO]-(e2:Entity)
                    RETURN e, r, e2
                    """,
                    {"limit": limit},
                )
                for row in results:
                    entity = dict(row["e"])

                    if entity.get("id") and entity["id"] not in node_ids_seen:
                        props = {k: v for k, v in entity.items() if v is not None}
                        if not include_embeddings:
                            props.pop("embedding", None)
                        all_nodes.append(
                            GraphNode(
                                id=entity["id"],
                                labels=["Entity"],
                                properties=props,
                            )
                        )
                        node_ids_seen.add(entity["id"])

                    if row.get("r") and row.get("e2"):
                        e2 = dict(row["e2"])
                        if e2.get("id") and e2["id"] not in node_ids_seen:
                            props = {k: v for k, v in e2.items() if v is not None}
                            if not include_embeddings:
                                props.pop("embedding", None)
                            all_nodes.append(
                                GraphNode(
                                    id=e2["id"],
                                    labels=["Entity"],
                                    properties=props,
                                )
                            )
                            node_ids_seen.add(e2["id"])

                        rel = dict(row["r"])
                        all_relationships.append(
                            GraphRelationship(
                                id=f"{entity['id']}->{e2['id']}",
                                type=rel.get("type", "RELATED_TO"),
                                from_node=entity["id"],
                                to_node=e2["id"],
                                properties={
                                    k: v for k, v in rel.items() if k != "type" and v is not None
                                },
                            )
                        )
            except Exception:
                pass

        # Fetch reasoning memory graph
        if "reasoning" in memory_types:
            try:
                results = await self._client.execute_read(
                    """
                    MATCH (rt:ReasoningTrace)
                    WHERE ($session_id IS NULL OR rt.session_id = $session_id)
                    WITH rt LIMIT $limit
                    OPTIONAL MATCH (rt)-[r1:HAS_STEP]->(rs:ReasoningStep)
                    OPTIONAL MATCH (rs)-[r2:USES_TOOL]->(tc:ToolCall)
                    RETURN rt, r1, rs, r2, tc
                    """,
                    params,
                )
                for row in results:
                    trace = dict(row["rt"])

                    if trace.get("id") and trace["id"] not in node_ids_seen:
                        props = {k: v for k, v in trace.items() if v is not None}
                        if not include_embeddings:
                            props.pop("task_embedding", None)
                        all_nodes.append(
                            GraphNode(
                                id=trace["id"],
                                labels=["ReasoningTrace"],
                                properties=props,
                            )
                        )
                        node_ids_seen.add(trace["id"])

                    if row.get("rs"):
                        step = dict(row["rs"])
                        if step.get("id") and step["id"] not in node_ids_seen:
                            props = {k: v for k, v in step.items() if v is not None}
                            if not include_embeddings:
                                props.pop("embedding", None)
                            all_nodes.append(
                                GraphNode(
                                    id=step["id"],
                                    labels=["ReasoningStep"],
                                    properties=props,
                                )
                            )
                            node_ids_seen.add(step["id"])

                        if trace.get("id") and step.get("id"):
                            all_relationships.append(
                                GraphRelationship(
                                    id=f"{trace['id']}->{step['id']}",
                                    type="HAS_STEP",
                                    from_node=trace["id"],
                                    to_node=step["id"],
                                    properties={},
                                )
                            )

                    if row.get("tc") and row.get("rs"):
                        tc = dict(row["tc"])
                        step = dict(row["rs"])
                        if tc.get("id") and tc["id"] not in node_ids_seen:
                            props = {k: v for k, v in tc.items() if v is not None}
                            all_nodes.append(
                                GraphNode(
                                    id=tc["id"],
                                    labels=["ToolCall"],
                                    properties=props,
                                )
                            )
                            node_ids_seen.add(tc["id"])

                        if step.get("id") and tc.get("id"):
                            all_relationships.append(
                                GraphRelationship(
                                    id=f"{step['id']}->{tc['id']}",
                                    type="USES_TOOL",
                                    from_node=step["id"],
                                    to_node=tc["id"],
                                    properties={},
                                )
                            )
            except Exception:
                pass

        return MemoryGraph(
            nodes=all_nodes,
            relationships=all_relationships,
            metadata={
                "memory_types": memory_types,
                "session_id": session_id,
                "since": since.isoformat() if since else None,
                "until": until.isoformat() if until else None,
                "include_embeddings": include_embeddings,
                "node_count": len(all_nodes),
                "relationship_count": len(all_relationships),
            },
        )

    async def get_locations(
        self,
        *,
        session_id: str | None = None,
        has_coordinates: bool = True,
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        """
        Get location entities, optionally filtered by conversation session.

        This method retrieves Location entities from the knowledge graph,
        with optional filtering to only include locations mentioned in a
        specific conversation (identified by session_id).

        Args:
            session_id: Filter to locations mentioned in this conversation.
                       When provided, only returns locations that have an
                       EXTRACTED_FROM relationship to messages in this session.
            has_coordinates: Only return locations with lat/lon coordinates.
                           Defaults to True for map visualization use cases.
            limit: Maximum number of locations to return. Defaults to 500.

        Returns:
            List of location dictionaries with:
                - id: Entity UUID
                - name: Location name
                - subtype: Location subtype (city, country, landmark, etc.)
                - description: Entity description
                - enriched_description: Enhanced description from enrichment
                - wikipedia_url: Wikipedia link if available
                - latitude: Latitude coordinate
                - longitude: Longitude coordinate
                - conversations: List of conversations mentioning this location

        Raises:
            NotSupportedError: When ``backend == "nams"`` — relies on
                bolt-specific Cypher with the ``location`` Point property.
        """
        if self._settings.backend == "nams":
            raise NotSupportedError(
                backend="nams",
                method="get_locations",
                workaround="Use client.long_term.search_locations_near() "
                "is also bolt-only. NAMS does not expose Point-property "
                "geospatial queries via the REST API. File an issue if "
                "you need this on NAMS.",
            )
        if self._client is None:
            raise NotConnectedError("Client not connected.")

        # Build the query based on whether session_id filtering is needed
        if session_id:
            # Filter to locations mentioned in the specific conversation
            # EXTRACTED_FROM direction: (Entity)-[:EXTRACTED_FROM]->(Message)
            query = """
                MATCH (e:Entity {type: 'LOCATION'})-[:EXTRACTED_FROM]->(m:Message)<-[:HAS_MESSAGE]-(c:Conversation {session_id: $session_id})
                WITH DISTINCT e
                WHERE $has_coordinates = false OR (e.location.latitude IS NOT NULL AND e.location.longitude IS NOT NULL)
                WITH e LIMIT $limit
                OPTIONAL MATCH (e)-[:EXTRACTED_FROM]->(m2:Message)<-[:HAS_MESSAGE]-(c2:Conversation)
                WITH e, collect(DISTINCT {id: c2.id, title: c2.title, session_id: c2.session_id}) as conversations
                RETURN e.id as id,
                       e.name as name,
                       e.subtype as subtype,
                       e.description as description,
                       e.enriched_description as enriched_description,
                       e.wikipedia_url as wikipedia_url,
                       e.location.latitude as latitude,
                       e.location.longitude as longitude,
                       conversations
            """
        else:
            # Return all locations (no session filtering)
            query = """
                MATCH (e:Entity {type: 'LOCATION'})
                WHERE $has_coordinates = false OR (e.location.latitude IS NOT NULL AND e.location.longitude IS NOT NULL)
                WITH e LIMIT $limit
                OPTIONAL MATCH (e)-[:EXTRACTED_FROM]->(m:Message)<-[:HAS_MESSAGE]-(c:Conversation)
                WITH e, collect(DISTINCT {id: c.id, title: c.title, session_id: c.session_id}) as conversations
                RETURN e.id as id,
                       e.name as name,
                       e.subtype as subtype,
                       e.description as description,
                       e.enriched_description as enriched_description,
                       e.wikipedia_url as wikipedia_url,
                       e.location.latitude as latitude,
                       e.location.longitude as longitude,
                       conversations
            """

        params = {
            "session_id": session_id,
            "has_coordinates": has_coordinates,
            "limit": limit,
        }

        try:
            results = await self._client.execute_read(query, params)
            locations = []
            for row in results:
                # Filter out null conversation entries
                convs = [c for c in (row.get("conversations") or []) if c.get("id")]
                locations.append(
                    {
                        "id": row["id"],
                        "name": row["name"],
                        "subtype": row.get("subtype"),
                        "description": row.get("description"),
                        "enriched_description": row.get("enriched_description"),
                        "wikipedia_url": row.get("wikipedia_url"),
                        "latitude": row.get("latitude"),
                        "longitude": row.get("longitude"),
                        "conversations": convs,
                    }
                )
            return locations
        except Exception:
            return []

    def _create_embedder(self) -> Embedder | None:
        """Create embedder from ``self._settings.embedding``.

        Handles the union type introduced in v0.3.0:

        * :class:`EmbeddingConfig` (legacy) — translated to the matching
          concrete adapter from :mod:`neo4j_agent_memory.embeddings`.
        * :class:`EmbeddingProvider` instance — wrapped in a
          :class:`_ProviderToEmbedderAdapter` so downstream memory layers
          (which still consume the legacy ``embed(text)`` /
          ``embed_batch(texts)`` API) keep working unchanged.

        The deprecation warning for legacy config use is already emitted
        by :meth:`MemorySettings._resolve_providers` at construction
        time; this method does not re-warn.
        """
        config = self._settings.embedding

        # New shape: an EmbeddingProvider. Wrap so callers see the old
        # Embedder API. The wrapper preserves ``dimensions`` and ``model``
        # attributes used by :meth:`_resolve_vector_dimensions` and logs.
        if not isinstance(config, EmbeddingConfig):
            from neo4j_agent_memory.embeddings.base import adapt_to_legacy_embedder

            # adapt_to_legacy_embedder returns `object` (accepts both Embedder
            # and EmbeddingProvider); the result always satisfies Embedder.
            return cast("Embedder", adapt_to_legacy_embedder(config))

        # Legacy EmbeddingConfig: translate to a concrete embedder.
        if config.provider == EmbeddingProvider.OPENAI:
            from neo4j_agent_memory.embeddings.openai import OpenAIEmbedder

            return OpenAIEmbedder(
                model=config.model,
                api_key=config.api_key.get_secret_value() if config.api_key else None,
                dimensions=config.dimensions if config.dimensions != 1536 else None,
                batch_size=config.batch_size,
            )
        elif config.provider == EmbeddingProvider.SENTENCE_TRANSFORMERS:
            from neo4j_agent_memory.embeddings.sentence_transformers import (
                SentenceTransformerEmbedder,
            )

            return SentenceTransformerEmbedder(
                model_name=config.model,
                device=config.device,
            )
        else:
            return None

    def _create_extractor(self) -> EntityExtractor | None:
        """Create extractor based on settings.

        Uses the extraction factory to create the appropriate extractor
        based on configuration. Supports:
        - NONE: No extraction
        - LLM: LLM-based extraction (OpenAI)
        - SPACY: spaCy NER extraction (local)
        - GLINER: GLiNER2.5 zero-shot entity and relation extraction (local)
        - PIPELINE: Multi-stage pipeline combining multiple extractors

        ``self._settings.llm`` may be an :class:`LLMConfig` (legacy) or
        an :class:`LLMProvider` instance (v0.3+); the factory handles
        both shapes transparently.
        """
        from neo4j_agent_memory.extraction.factory import create_extractor

        config = self._settings.extraction

        if config.extractor_type == ExtractorType.NONE:
            return None

        return create_extractor(
            extraction_config=config,
            schema_config=self._settings.schema_config,
            llm_config=self._settings.llm,
            ontology=self._ontology_document,
        )

    def _resolve_vector_dimensions(self) -> int:
        """Return the vector index dimensionality for schema setup.

        Resolution order:

        1. The resolved embedder's ``dimensions`` attribute (works for
           both legacy :class:`BaseEmbedder` and new
           :class:`EmbeddingProvider` instances).
        2. The legacy :class:`EmbeddingConfig.dimensions` field when
           ``self._embedder`` is ``None`` and the settings still carry
           an :class:`EmbeddingConfig`.
        3. A default of 1536 (text-embedding-3-small) as the historical
           fallback.
        """
        if self._embedder is not None:
            dim = getattr(self._embedder, "dimensions", None)
            if isinstance(dim, int) and dim > 0:
                return dim
        cfg = self._settings.embedding
        if isinstance(cfg, EmbeddingConfig):
            return cfg.dimensions
        return 1536

    def _create_resolver(self) -> EntityResolver | None:
        """Create resolver based on settings."""
        config = self._settings.resolution

        if config.strategy == ResolverStrategy.NONE:
            return None

        if config.strategy == ResolverStrategy.EXACT:
            from neo4j_agent_memory.resolution.exact import ExactMatchResolver

            return ExactMatchResolver()

        if config.strategy == ResolverStrategy.FUZZY:
            from neo4j_agent_memory.resolution.fuzzy import FuzzyMatchResolver

            return FuzzyMatchResolver(threshold=config.fuzzy_threshold)

        if config.strategy == ResolverStrategy.SEMANTIC:
            from neo4j_agent_memory.resolution.semantic import SemanticMatchResolver

            if self._embedder is None:
                return None
            return SemanticMatchResolver(
                self._embedder,
                threshold=config.semantic_threshold,
            )

        # ResolverStrategy is exhausted above; COMPOSITE is the last possible
        # value, so no trailing fallback return is reachable.
        if config.strategy == ResolverStrategy.COMPOSITE:
            if self._client is not None:
                # On bolt, COMPOSITE means the ontology-aware resolver: it
                # composes the same fuzzy/semantic strategies but blocks
                # type-constrained in Cypher, honours the ontology's aliases
                # and per-type thresholds, and can resolve a whole episode in
                # two passes. Requires a connected client, which is why
                # _create_resolver() runs after _connect_bolt() has one.
                from neo4j_agent_memory.resolution.ontology import OntologyResolver

                return OntologyResolver(
                    self._client,
                    ontology=self._ontology_document,
                    embedder=self._embedder,
                    config=config,
                )

            from neo4j_agent_memory.resolution.composite import CompositeResolver

            return CompositeResolver(
                embedder=self._embedder,
                exact_threshold=config.exact_threshold,
                fuzzy_threshold=config.fuzzy_threshold,
                semantic_threshold=config.semantic_threshold,
            )

    def _create_geocoder(self) -> Geocoder | None:
        """Create geocoder based on settings.

        Returns a configured geocoder for Location entities, or None if
        geocoding is disabled. Supports Nominatim (free, rate-limited) and
        Google (requires API key).
        """
        config = self._settings.geocoding

        if not config.enabled:
            return None

        from neo4j_agent_memory.services.geocoder import create_geocoder

        return create_geocoder(
            provider=config.provider.value,
            api_key=config.api_key.get_secret_value() if config.api_key else None,
            cache_results=config.cache_results,
            rate_limit=config.rate_limit_per_second,
            user_agent=config.user_agent,
        )

    def _create_enrichment_provider(self) -> _EnrichmentProviderProtocol | None:
        """Create enrichment provider based on settings.

        Returns a configured enrichment provider, or None if enrichment
        is disabled. Supports Wikimedia (free) and Diffbot (requires API key).
        """
        from neo4j_agent_memory.enrichment.factory import create_enrichment_service

        return create_enrichment_service(self._settings.enrichment)

    async def _create_enrichment_service(self) -> BackgroundEnrichmentService | None:
        """Create and start the background enrichment service.

        Returns a BackgroundEnrichmentService if enrichment is enabled and
        background processing is enabled, otherwise None.
        """
        if self._enrichment_provider is None:
            return None

        if not self._settings.enrichment.background_enabled:
            return None

        if self._client is None:
            return None

        from neo4j_agent_memory.enrichment.background import BackgroundEnrichmentService

        service = BackgroundEnrichmentService(
            client=self._client,
            provider=self._enrichment_provider,
            max_queue_size=self._settings.enrichment.queue_max_size,
            max_retries=self._settings.enrichment.max_retries,
            retry_delay=self._settings.enrichment.retry_delay_seconds,
            min_confidence=self._settings.enrichment.min_confidence,
            entity_types=self._settings.enrichment.entity_types or None,
        )
        await service.start()
        return service


# Backend-typed aliases: parameterized with the concrete backend classes
# directly (not sub-Protocols) so e.g. `BoltMemoryClient.long_term` exposes
# bolt-only methods (geocoding, dedup, provenance, ...) precisely.
BoltMemoryClient = MemoryClient[ShortTermMemory, LongTermMemory, ReasoningMemory]

if TYPE_CHECKING:
    # NAMS concrete classes are only needed as static type arguments here;
    # importing them for real would make httpx (the `nams` extra) a hard
    # runtime dependency of this module. See the TYPE_CHECKING import above.
    NamsMemoryClient = MemoryClient[NamsShortTermMemory, NamsLongTermMemory, NamsReasoningMemory]
else:
    NamsMemoryClient = MemoryClient


# Backend-typed construction. An overloaded `MemoryClient.__new__` returning
# `BoltMemoryClient` / `NamsMemoryClient` was tried first (it would have kept
# the `async with MemoryClient(settings) as client:` idiom); both mypy
# --strict and ty reject specializing a generic's return type through an
# overloaded `__new__` — the caller-visible type is always the widened
# `MemoryClient[Any, Any, Any]`, regardless of which `__new__` overload
# matched. A module-level overloaded factory does not have this limitation,
# since ordinary function overload resolution (not `__new__` return-type
# specialization) picks the branch. This is the shipped mechanism.
@overload
async def connect(
    settings: BoltSettings,
    *,
    embedder: Embedder | None = None,
    extractor: EntityExtractor | None = None,
    resolver: EntityResolver | None = None,
    geocoder: Geocoder | None = None,
    enrichment_provider: _EnrichmentProviderProtocol | None = None,
) -> BoltMemoryClient: ...
@overload
async def connect(
    settings: NamsSettings,
    *,
    embedder: Embedder | None = None,
    extractor: EntityExtractor | None = None,
    resolver: EntityResolver | None = None,
    geocoder: Geocoder | None = None,
    enrichment_provider: _EnrichmentProviderProtocol | None = None,
) -> NamsMemoryClient: ...
@overload
async def connect(
    settings: MemorySettings,
    *,
    embedder: Embedder | None = None,
    extractor: EntityExtractor | None = None,
    resolver: EntityResolver | None = None,
    geocoder: Geocoder | None = None,
    enrichment_provider: _EnrichmentProviderProtocol | None = None,
) -> MemoryClient[Any, Any, Any]: ...
async def connect(
    settings: MemorySettings,
    *,
    embedder: Embedder | None = None,
    extractor: EntityExtractor | None = None,
    resolver: EntityResolver | None = None,
    geocoder: Geocoder | None = None,
    enrichment_provider: _EnrichmentProviderProtocol | None = None,
) -> MemoryClient[Any, Any, Any]:
    """Construct, connect, and return a backend-typed ``MemoryClient``.

    ``await connect(BoltSettings(...))`` statically returns
    ``BoltMemoryClient``; ``await connect(NamsSettings(...))`` returns
    ``NamsMemoryClient``; a plain ``MemorySettings`` returns the
    base-Protocol-typed ``MemoryClient``.

    Equivalent to::

        client = MemoryClient(settings, ...)
        await client.connect()

    minus the free static narrowing a bare constructor call can't provide
    (see the module comment above). Callers own the connection lifecycle —
    call ``await client.close()`` when done — since this returns an
    already-connected instance rather than a context manager. Use
    ``async with MemoryClient(settings) as client:`` instead when you don't
    need the backend-typed return value.
    """
    client: MemoryClient[Any, Any, Any] = MemoryClient(
        settings,
        embedder=embedder,
        extractor=extractor,
        resolver=resolver,
        geocoder=geocoder,
        enrichment_provider=enrichment_provider,
    )
    await client.connect()
    return client
