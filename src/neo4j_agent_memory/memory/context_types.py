"""Typed records and the retrieval plan for context assembly."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

Breadth = Literal["order", "summary"]
ThreadScope = Literal["summary", "broad", "all"]
OutlineDetail = Literal["auto", "stretch", "exchange"]
GraphWalk = Literal["hop", "walk"]


@dataclass
class AssembledContext:
    """The context for one question, and how it was put together."""

    text: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Relation:
    """A directed relationship between two entities in a session."""

    a: str
    b: str
    type: str = "RELATED_TO"
    support: float = 1.0
    positions: tuple[int, ...] = ()


@dataclass
class Session:
    """The skeleton of one session: order, roles, sizes, dates, entities."""

    messages: list[dict[str, Any]]
    position: dict[str, int]
    roles: list[str]
    entities: dict[str, dict[str, Any]]
    related: dict[str, set[str]] = field(default_factory=dict)
    relations: list[Relation] = field(default_factory=list)
    relations_loaded: bool = False


@dataclass(frozen=True, slots=True)
class QueryAnalysis:
    """The question's search representations and broad shape."""

    clauses: list[str]
    embeddings: list[list[float]]
    words: str
    breadth: Breadth | None
    elapsed: bool


@dataclass(frozen=True, slots=True)
class PreferenceResults:
    """Standing instructions and preferences retrieved for the question."""

    rows: list[dict[str, Any]]
    instructions: list[dict[str, Any]]
    preferences: list[dict[str, Any]]


@dataclass(frozen=True, slots=True)
class FactResults:
    """Statements retrieved for the question and their update/conflict links."""

    hits: list[dict[str, Any]]
    shown: dict[str, dict[str, Any]]
    rank: dict[str, int]
    dated: list[dict[str, Any]]
    timeline: list[dict[str, Any]]
    replaced_by: dict[str, str]
    conflicts: dict[str, list[str]]
    conflict_probability: dict[str, float]
    keyword: list[dict[str, Any]]


@dataclass(frozen=True, slots=True)
class OutlineResults:
    """The outline selected for the question and its rendering share."""

    summaries: list[dict[str, Any]]
    detail: str
    share: float


@dataclass(frozen=True, slots=True)
class EntityResults:
    """Entities near or named in the question and their local graph context."""

    question: dict[str, dict[str, Any]]
    facts: dict[str, list[dict[str, Any]]]
    relations: list[Relation]
    neighbours: list[str]


@dataclass(frozen=True, slots=True)
class DistilledMemory:
    """Output of the distilled-memory retrieval stage."""

    query: QueryAnalysis
    preferences: PreferenceResults
    facts: FactResults
    decisions: list[dict[str, Any]]
    outline: OutlineResults
    entities: EntityResults


@dataclass(frozen=True, slots=True)
class ExchangeRanking:
    """Output of the exchange-ranking stage."""

    rankings: dict[str, list[tuple[int, int]]]
    ranked: list[dict[str, Any]]
    vector: list[tuple[int, int]]
    summary_hits: list[dict[str, Any]]
    threads: list[dict[str, Any]]
    feedback: dict[str, float]


@dataclass(frozen=True, slots=True)
class GraphResults:
    """Output of graph expansion around the best exchanges."""

    entities: list[str]
    relations: list[Relation]
    rankings: dict[str, list[tuple[int, int]]]
    ranked: list[dict[str, Any]]


@dataclass(frozen=True, slots=True)
class Span:
    """The judged events and computed distance between their dates."""

    events: list[dict[str, Any]]
    days: int
    probabilities: list[float]


@dataclass(frozen=True, slots=True)
class GateDecisions:
    """Typed selections decoded from the context gate's synthetic answers."""

    shape: str
    enumerated: dict[str, Any] | None
    reported: dict[str, list[str]]
    closest: list[dict[str, Any]]
    closing: str
    decisions: list[dict[str, Any]]
    candidate_conflicts: list[str]
    applied: bool


@dataclass(frozen=True, slots=True)
class JudgedContext:
    """Output of the gate, exchange-reranking, and date-resolution stage."""

    gate: GateDecisions
    pair_probabilities: dict[tuple[int, int], float]
    rankings: dict[str, list[tuple[int, int]]]
    ranked: list[dict[str, Any]]
    timeline_facts: list[dict[str, Any]]
    span: Span | None


@dataclass(frozen=True, slots=True)
class RetrievalOptions:
    """Options that control one context retrieval and rendering run."""

    token_budget: int = 16000
    chars_per_token: float = 4.0
    top_k: int = 10
    vector_floor: int = 3
    recent_pairs: int = 2
    max_entities: int = 10
    max_statements: int = 25
    max_preferences: int = 20
    max_instructions: int = 40
    max_relations: int = 15
    max_decisions: int = 10
    conflict_depth: int = 8
    max_timeline: int = 8
    relevant_instructions: int = 3
    min_update_probability: float = 0.75
    min_conflict_probability: float = 0.5
    include_guidance: bool = True
    include_outline: bool = True
    gate: bool = True
    gate_threshold: float = 0.5
    rerank: bool = True
    rerank_candidates: int = 40
    rerank_weight: float = 3.0
    rerank_chars: int = 3000
    resolve_dates: bool = True
    date_threshold: float = 0.5
    route: bool = False
    broad_top_k: int = 24
    broad_message_chars: int = 700
    graph_walk: GraphWalk = "hop"
    entity_statements: int = 0
    judge_entities: bool = False
    enumerate_entities: bool = False
    max_enumerated: int = 60
    keyword: bool = False
    summary_search: int = 0
    preference_search: int = 0
    communities: int = 0
    thread_scope: ThreadScope = "summary"
    outline_detail: OutlineDetail = "auto"
    outline_share: float | None = None
    feedback_entities: int = 0
    feedback_pairs: int = 10
    near_match: float = 0.9
    chunk_entities: int = 0
    related_match: float = 0.3
    max_graph_relations: int = 60
    entity_neighbours: int = 0
    entity_communities: int = 0


@dataclass(frozen=True, slots=True)
class RetrievalPlan:
    """A fully typed description of one context-assembly request."""

    query: str
    session_id: str
    options: RetrievalOptions = field(default_factory=RetrievalOptions)

    @property
    def needs_session_relations(self) -> bool:
        """Whether execution reads the session's relationship graph."""
        options = self.options
        return (
            options.graph_walk == "walk"
            or options.chunk_entities > 0
            or options.entity_neighbours > 0
        )
