"""neo4j-agent-memory 1.0 (in development).

Importing the package loads neither `neo4j` nor `relate`; each store imports
its engine's package when it is created.
"""

from neo4j_agent_memory.config import ContextConfig, EmbeddingConfig, LongTermConfig, MemoryConfig, SearchConfig
from neo4j_agent_memory.config import DistillConfig, ExtractConfig, FlushConfig, ResolveConfig
from neo4j_agent_memory.config import CommunitiesConfig
from neo4j_agent_memory.config import ReconcileConfig, SummarizeConfig
from neo4j_agent_memory.config import AnalyticsConfig, PathEmbeddingsConfig, SalienceConfig, StructuralConfig
from neo4j_agent_memory.config import BetweennessConfig, LinkPredictionConfig
from neo4j_agent_memory.config import CurationConfig, LearnConfig, ProceduresConfig, SkillsConfig
from neo4j_agent_memory.config import AgentsConfig, RetentionConfig, RunsConfig
from neo4j_agent_memory.config import LocalConfig, SlicesConfig, OutboxConfig
from neo4j_agent_memory.errors import (
    AgentMemoryError,
    AnalyticsUnavailableError,
    ConfigError,
    ConflictError,
    HookError,
    StaleError,
    EmbeddingLengthError,
    EmbeddingMismatchError,
    IdConflictError,
    NotFoundError,
    ProcessingError,
    ReadOnlyError,
    RemoteError,
    SchemaError,
    ScopeError,
    LocalStoreError,
    VisibilityError,
    QuotaError,
    SnapshotError,
    StoreError,
    UpgradeRequiredError,
)
from neo4j_agent_memory.memory import Memory
from neo4j_agent_memory.models import (
    ReviewItem, ReleaseResult, Ontology, OntologyRevision, DistillJob, SkillInfo,
    Agent, CriteriaRevision, Page, Run, RunSummary, TranscriptItem, CriterionResult, Verdict,
    AgentStats, DayPoint, Marker, ToolUsage, ToolGap, UnmetCriterion, RunObservation,
    RunSet, RunSetMetrics, RunSetComparison,
    Counts,
    Context,
    ContextLine,
    ContextSection,
    Conversation,
    Decision,
    Entity,
    Community,
    LookupResult,
    Observation,
    Provenance,
    Reflection,
    Rule,
    Skill,
    Fact,
    FlushResult,
    Hit,
    LegReport,
    Message,
    Preference,
    Relationship,
    Retained,
    SearchResult,
    StageReport,
    Step,
    ToolCall,
    ToolCallStatus,
    ToolStats,
    Trace,
)
from neo4j_agent_memory.schema import SchemaStatus, migrate, setup
from neo4j_agent_memory.scope import Grant, Principal, Scope, SessionContext

__all__ = [
    "AgentStats", "DayPoint", "Marker", "ToolUsage", "ToolGap", "UnmetCriterion", "RunObservation",
    "RunSet", "RunSetMetrics", "RunSetComparison",
    "Counts",
    "ReviewItem", "ReleaseResult", "Ontology", "OntologyRevision", "DistillJob", "SkillInfo", "SkillsConfig",
    # The write path (ADR 0076).
    "DistillConfig",
    "ExtractConfig",
    "FlushConfig",
    "FlushResult",
    "ProcessingError",
    "ResolveConfig",
    "StageReport",
    # Entity communities and their summaries.
    "CommunitiesConfig",
    # Reconciliation and summaries.
    "ReconcileConfig",
    "SummarizeConfig",
    # The graph analytics sections, exported under ADR 0117.
    "AnalyticsConfig",
    "SalienceConfig",
    "StructuralConfig",
    "PathEmbeddingsConfig",
    "LinkPredictionConfig",
    "BetweennessConfig",
    # Retention (the name is in ADR 0112).
    "RetentionConfig",
    "AgentsConfig", "RunsConfig", "CriterionResult", "Verdict",
    # Procedural memory (ADR 0097).
    "CurationConfig",
    "LearnConfig",
    "ProceduresConfig",
    "AgentMemoryError",
    "ConfigError",
    "ConflictError",
    "HookError",
    "StaleError",
    "Agent", "CriteriaRevision", "Page", "Run", "RunSummary", "TranscriptItem",
    "Context",
    "ContextConfig",
    "ContextLine",
    "ContextSection",
    "Conversation",
    "Decision",
    "EmbeddingConfig",
    "EmbeddingLengthError",
    "EmbeddingMismatchError",
    "Entity",
    "Community",
    "LookupResult",
    "Observation",
    "Provenance",
    "Reflection",
    "Rule",
    "Skill",
    "Fact",
    "Hit",
    "LegReport",
    "LongTermConfig",
    "Memory",
    "MemoryConfig",
    "Message",
    "NotFoundError",
    "Preference",
    "ReadOnlyError",
    "RemoteError",
    "Relationship",
    "SchemaError",
    "SchemaStatus",
    "Scope",
    "Grant",
    "Principal",
    "SessionContext",
    "ScopeError",
    "LocalStoreError",
    "LocalConfig",
    "OutboxConfig",
    "SlicesConfig",
    "VisibilityError",
    "QuotaError",
    "SearchConfig",
    "SearchResult",
    "Step",
    "StoreError",
    "ToolCall",
    "ToolStats",
    "Trace",
    "UpgradeRequiredError",
    "migrate",
    "setup",
    # Retention's audit (ADR 0114); a plain dataclass in `models`, so exporting it
    # loads nothing of retention.
    "Retained",
    # Exported like the other errors (ADR 0224).
    "AnalyticsUnavailableError",
    "SnapshotError",
    # Caller ids (ADR 0239) and the tool call's status (ADR 0257).
    "IdConflictError",
    "ToolCallStatus",
]


__version__: str


def __getattr__(name: str):
    if name == "__version__":
        from neo4j_agent_memory.remote import LIBRARY_VERSION

        return LIBRARY_VERSION
    if name == "MemoryClient":
        from neo4j_agent_memory.nams import MemoryClient

        return MemoryClient
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
