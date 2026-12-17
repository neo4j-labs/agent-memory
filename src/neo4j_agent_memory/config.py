"""MemoryConfig: every feature switch and tuning value in one object.

The configuration is grouped into sections, one frozen dataclass each. A new
feature adds a field to a section, or a new section to `MemoryConfig`, and
nothing else changes. Every value has a dotted name (`search.vector`), the name
`MemoryConfig.with_values` and `MemoryConfig.to_dict` use for it.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field, fields, is_dataclass, replace
from typing import Any, Callable, Mapping

from neo4j_agent_memory._counts import is_count
from neo4j_agent_memory._quote import CUT_MARK
from neo4j_agent_memory.errors import ConfigError
from neo4j_agent_memory.schema.v1 import NAMS_DEFAULT_ALLOWED_RELATIONS, NAMS_FALLBACK_RELATION
from neo4j_agent_memory.stores.base import FULLTEXT_CLAUSES




@dataclass(frozen=True, slots=True)
class EmbeddingConfig:
    # Recorded in the store; setup() refuses a store recorded with another model.
    model: str | None = None
    # Sizes every vector index; setup() refuses a store built with another size.
    dimensions: int = 1536
    # UTF-8 bytes of a text passed to the embedder; the rest is not embedded
    # but is stored and keyword-searchable (ADR 0047). None: no cut.
    max_input_bytes: int | None = 8000
    # Seconds each embedding call may take. None: wait for the embedder.
    timeout_seconds: float | None = None

    def __post_init__(self) -> None:
        if self.model is not None and not isinstance(self.model, str):
            raise ConfigError(f"embedding.model must be a string or None, got {self.model!r}")
        _check_positive("embedding", self, "dimensions")
        _check_optional_positive("embedding", self, "max_input_bytes")
        _check_optional_positive_number("embedding", self, "timeout_seconds")


# The most terms a fulltext query may hold on either engine (stores.base.FULLTEXT_CLAUSES).
FULLTEXT_ENGINE_TERMS = FULLTEXT_CLAUSES


@dataclass(frozen=True, slots=True)
class SearchConfig:
    vector: bool = True  # runs only when an embedder is configured
    fulltext: bool = True
    # The fulltext leg asks the index for k * this many hits, because the scope
    # filter can only run after the index. A vector leg with a filter beyond the
    # scope (the statement kind, a category, merged entities) over-fetches by it too. A
    # read-path fulltext leg still crowded after it asks again, up to `fulltext_max_fetch`
    # (ADR 0229).
    fulltext_overfetch: int = 10
    # Reconciliation's read side: fact and preference search leave out statements a later one
    # superseded (a closed SUPERSEDED_BY).
    exclude_superseded: bool = False
    # Retention: message, fact and preference search (and the CRUD searches that call it) leave
    # out archived items (the states of ADR 0113), each leg asked for k * archived_overfetch rows
    # and cut back to k; the leg report names it (ADR 0112).
    exclude_archived: bool = False
    archived_overfetch: int = 2
    # ADR 0229: the most index rows a read-path fulltext leg asks for when it is crowded (it kept
    # fewer than k rows from a full page); each retry asks for ten times as many, up to this. None:
    # one fetch. No retry when k * fulltext_overfetch already reaches it.
    fulltext_max_fetch: int | None = None
    # ADR 0245: a fulltext query longer than this many terms (after sanitising) has its repeated
    # terms dropped and is cut to this many, and the leg's report says so. At most
    # FULLTEXT_ENGINE_TERMS: both engines refuse a longer query (measured 2026-12-05). A leg cuts
    # lower where its index accepts fewer on the engine in use (search._term_limits).
    fulltext_max_terms: int = 1024
    # The most index rows a paged vector lookup asks for when it is crowded and reads deeper.
    # `None` (the default): no ceiling beyond the engines' own. Reconcile's
    # `_other_conversations` stops doubling at it, as the skill legs' reads do.
    vector_max_fetch: int | None = None

    def __post_init__(self) -> None:
        for name in ("vector", "fulltext", "exclude_superseded", "exclude_archived"):
            _check_bool("search", name, getattr(self, name))
        _check_positive("search", self, "fulltext_overfetch", "archived_overfetch", "fulltext_max_terms")
        _check_optional_positive("search", self, "fulltext_max_fetch", "vector_max_fetch")
        if self.fulltext_max_terms > FULLTEXT_ENGINE_TERMS:
            raise ConfigError(f"search.fulltext_max_terms must be at most {FULLTEXT_ENGINE_TERMS}, the most terms either "
                              f"engine's fulltext index accepts, got {self.fulltext_max_terms!r}")


FUSIONS = ("interleave", "rrf")
# How the Communities section decides a query is broad.
COMMUNITY_ROUTES = ("dispersion", "always")
# The distilled kinds of `Statement:Preference` the Instructions section shows.
INSTRUCTION_KINDS = ("instruction", "preference")
# Reconciliation's read side: what a section does with a superseded statement.
SUPERSEDED_MODES = ("show", "mark", "hide")
# The Statements section and the Instructions block also take "flag": the line marked as with
# "mark", and nothing pulled in for it. The block never pulls
# a replacement in, so there "flag" is "mark".
STATEMENT_SUPERSEDED_MODES = (*SUPERSEDED_MODES, "flag")
# The Outline section: the summary kinds it can read, in rendering order, and when it is
# filled. Community summaries are not among them: the Communities section reads those
# (context.communities).
OUTLINE_KINDS = ("recurring", "period", "conversation", "observation")
OUTLINE_WHEN = ("spread", "always")
# What the Traces section does with a failed trace.
TRACES_FAILED = ("warn", "omit")
# Retention: what the context does with retention states, and the reference time.
CONTEXT_RETENTION = ("ignore", "apply", "include")
RETENTION_REFERENCES = ("history", "clock")




@dataclass(frozen=True, slots=True)
class ContextConfig:
    """`Memory.context()`: how the context is assembled (DESIGN.md 8.2). Every
    default reproduces the top 20 messages of `search()`, whole, oldest first;
    the Timeline and Guidance sections are off, and so are the sections that read
    statements and entities.

    The core does not read `assemble`. It tells a caller that renders `search()`
    hits itself to use `context()` instead, so that the choice is a configuration
    value like any other.
    """

    assemble: bool = False
    # How the message legs are fused: "interleave" is `search()`'s merge, rank by
    # rank; "rrf" is reciprocal rank fusion, the sum over legs of weight / (rrf_k + rank).
    fusion: str = "interleave"
    rrf_k: int = 60
    # Hits asked of each leg. The fulltext leg asks its index for this times
    # `search.fulltext_overfetch`, as `search()` does.
    leg_depth: int = 20
    # The fulltext leg's weight in RRF (the vector leg's is 1). At 0 the
    # fulltext leg is not run, whichever the fusion.
    fulltext_weight: float = 1.0
    # Messages taken from the fused list at most. None: as many as the budget allows.
    max_items: int | None = 20
    # Estimated tokens (`model_calls.estimate_tokens`) of the rendered context.
    # None: no budget. `Memory.context(token_budget=...)` overrides it.
    token_budget: int | None = None
    # When excerpts are on, the first this many fused hits are kept whole if they fit.
    whole_top: int = 0
    # Characters an excerpt keeps of a longer message: the window holding the
    # most distinct query terms. None: never cut. The assistant value also
    # applies to system and tool messages.
    user_excerpt_chars: int | None = None
    assistant_excerpt_chars: int | None = None
    # The Timeline section:
    # the user's most relevant turns from each conversation, in conversation order.
    timeline: bool = False
    # Depth of the vector leg the timeline's turns are drawn from (the excerpts still
    # use its first `leg_depth` rows).
    timeline_pool: int = 200
    # Turns the timeline shows at most from one conversation.
    timeline_per_session: int = 3
    # Characters a timeline turn keeps of its message (its head).
    timeline_chars: int = 300
    # Share of the token budget the timeline may use; the excerpts get the rest.
    timeline_share: float = 0.25
    # A user turn enters the timeline when its vector score is at least this share of
    # the best vector score in the pool.
    timeline_floor: float = 0.85
    # ADR 0147: the first timeline line shown from a past session (a conversation other than the
    # scope's) ends with that conversation's outcome as the outcome stage judged it, while the
    # judgement is current: " (session N outcome: succeeded, as judged by a model)" or "failed";
    # "cannot tell" and no verdict add nothing. Read only with `timeline` on.
    timeline_outcomes: bool = False
    # Label each excerpt with its conversation's ordinal and its place in it, as the
    # timeline's lines are: `[YYYY-MM-DD, session N, turn M] role: content`.
    session_labels: bool = False
    # The Guidance section (ADR 0065) describes the admitted lines at the head of the context.
    guidance: bool = False
    # Keep the sentence on memories that disagree.
    guidance_disagreement: bool = True
    # Explain session labels even for an otherwise unmarked message-only Timeline.
    # Contexts with other kinds or marks always get a composed note.
    guidance_compose: bool = False
    # The Instructions section: the
    # user's standing instructions and preferences, whatever the query. Kinds in priority order.
    instructions: bool = False
    instructions_kinds: tuple[str, ...] = INSTRUCTION_KINDS
    instructions_max: int = 20
    instructions_share: float = 0.1
    # The Statements section, the read side of the distill stage:
    # distilled statements matching the query, found by statement legs fused as the excerpts are.
    statements: bool = False
    statements_depth: int = 20
    statements_max: int = 10
    statements_share: float = 0.3
    # Leave out of the excerpts a message whose statement the Statements section shows.
    statements_replace_excerpts: bool = False
    # The Entities section and the entity-anchored leg, the read side of extraction and
    # resolution.
    entities: bool = False
    entities_max: int = 5
    # The first this many fused message hits contribute the entities they mention.
    entities_from_hits: int = 5
    entity_relations: int = 5
    entity_facts: int = 5
    entities_share: float = 0.15
    # Messages and statements linked to the entities the query names, as one more fused leg.
    entity_leg: bool = False
    entity_leg_weight: float = 1.0
    # Reconciliation's read side: a superseded statement in the Statements section and the
    # Instructions block is shown like any other ("show"), marked with its replacement after it
    # ("mark"), marked with nothing pulled in for it ("flag"), or left out for its replacement
    # ("hide"); the
    # Contradictions section shows both sides of a recorded conflict, dated.
    statements_superseded: str = "show"
    instructions_superseded: str = "show"
    contradictions: bool = False
    contradictions_max: int = 5
    contradictions_share: float = 0.1
    # The Outline section:
    # summaries, for a query judged broad ("spread") or every query ("always").
    outline: bool = False
    outline_when: str = "spread"
    outline_share: float = 0.2
    outline_detail_share: float = 0.0
    outline_max: int = 6
    outline_kinds: tuple[str, ...] = OUTLINE_KINDS
    outline_probe: int = 10
    outline_spread: int = 3
    outline_leg: bool = False
    outline_leg_weight: float = 1.0
    # Community retrieval: the local leg,
    # `community`, brings in the other members of the hits' communities; the global section,
    # `communities`, shows community summaries, for a query the router judges broad.
    community_leg: bool = False
    community_leg_weight: float = 1.0
    community_from_hits: int = 5
    community_members: int = 10
    communities: bool = False
    communities_route: str = "dispersion"
    communities_max: int = 3
    communities_share: float = 0.15
    communities_pool: int = 10
    communities_broad_min: int = 3
    communities_broad_share: float = 0.5
    # Graph-expansion ranking: legs gated
    # to queries that name or reach at least `expansion_min_entities` entities.
    expansion_min_entities: int = 2
    expansion_from_hits: int = 3
    spread_leg: bool = False
    spread_leg_weight: float = 1.0
    spread_decay: float = 0.5
    spread_neighbours: int = 20
    spread_max_links: int = 500
    pagerank_leg: bool = False  # needs Graph Data Science
    pagerank_leg_weight: float = 1.0
    pagerank_damping: float = 0.85
    pagerank_iterations: int = 20

    def _check_graph_values(self) -> None:
        """The values of community retrieval and graph-expansion ranking."""
        for name in ("community_leg", "communities", "spread_leg", "pagerank_leg"):
            _check_bool("context", name, getattr(self, name))
        _check_choice("context", "communities_route", self.communities_route, COMMUNITY_ROUTES)
        _check_positive("context", self, "community_from_hits", "community_members", "communities_max", "communities_pool",
                        "communities_broad_min", "expansion_min_entities", "spread_neighbours", "spread_max_links",
                        "pagerank_iterations")
        hits = self.expansion_from_hits
        if not isinstance(hits, int) or isinstance(hits, bool) or hits < 0:
            raise ConfigError(f"context.expansion_from_hits must be a non-negative integer, got {hits!r}")
        for name in ("communities_share", "communities_broad_share", "spread_decay"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 1:
                raise ConfigError(f"context.{name} must be a number above 0 and at most 1, got {value!r}")
            object.__setattr__(self, name, float(value))
        damping = self.pagerank_damping
        if isinstance(damping, bool) or not isinstance(damping, (int, float)) or not 0 < damping < 1:
            raise ConfigError(f"context.pagerank_damping must be a number above 0 and below 1, got {damping!r}")
        object.__setattr__(self, "pagerank_damping", float(damping))
        for name in ("community_leg_weight", "spread_leg_weight", "pagerank_leg_weight"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value < float("inf"):
                raise ConfigError(f"context.{name} must be a finite number of at least 0, got {value!r}")
            object.__setattr__(self, name, float(value))
    # The Traces section: the scope
    # user's most similar completed reasoning traces, successful first, a failed one only
    # as a warning after them.
    traces: bool = False
    traces_max: int = 3  # trace lines at most, warnings not counted
    traces_pool: int = 20  # hits asked of the trace vector leg (over-fetched by search.fulltext_overfetch)
    traces_share: float = 0.3  # share of the token budget the section may use
    traces_steps: int = 6  # steps shown per trace at most
    traces_chars: int = 700  # characters per trace line at most
    traces_failed: str = "warn"  # "warn": a failed trace may be a one-line warning; "omit": never shown
    traces_warnings: int = 1  # warning lines at most (read only with "warn")
    traces_dedupe: bool = True  # leave out a trace whose tool chain equals one already shown
    # Read-side safeguards, each off by default: a property fact reconciliation closed, in the
    # Entities section ("show" like any other, "mark", "hide"); entities found by exact name and
    # alias as anchors; the always-on block read past its first rows and including standing
    # statements with no saidAt.
    entities_superseded: str = "show"
    anchor_names: bool = False
    instructions_complete: bool = False
    # Reuse procedure recall in context. None follows agents.enabled.
    skills: bool | None = None
    skills_share: float = 0.2
    skills_max: int = 3

    def __post_init__(self) -> None:
        for name, modes in (("statements_superseded", STATEMENT_SUPERSEDED_MODES),
                            ("instructions_superseded", STATEMENT_SUPERSEDED_MODES), ("entities_superseded", SUPERSEDED_MODES)):
            if getattr(self, name) not in modes:
                raise ConfigError(f"context.{name} must be one of {list(modes)}, got {getattr(self, name)!r}")
        for name in ("contradictions", "outline", "outline_leg", "anchor_names", "instructions_complete"):
            if not isinstance(getattr(self, name), bool):
                raise ConfigError(f"context.{name} must be true or false, got {getattr(self, name)!r}")
        _check_positive("context", self, "contradictions_max", "outline_max", "outline_probe", "outline_spread")
        for name, low_open in (("contradictions_share", True), ("outline_share", True), ("outline_detail_share", False)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not (
                    (0 < value <= 1) if low_open else (0 <= value <= 1)):
                bounds = "above 0 and at most 1" if low_open else "from 0 to 1"
                raise ConfigError(f"context.{name} must be a number {bounds}, got {value!r}")
            object.__setattr__(self, name, float(value))
        if self.outline_when not in OUTLINE_WHEN:
            raise ConfigError(f"context.outline_when must be one of {list(OUTLINE_WHEN)}, got {self.outline_when!r}")
        _string_tuple("context", self, "outline_kinds", OUTLINE_KINDS)
        weight = self.outline_leg_weight
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not 0 <= weight < float("inf"):
            raise ConfigError(f"context.outline_leg_weight must be a finite number of at least 0, got {weight!r}")
        object.__setattr__(self, "outline_leg_weight", float(weight))
        for name in ("assemble", "timeline", "timeline_outcomes", "session_labels", "guidance", "guidance_disagreement", "guidance_compose",
                     "instructions", "statements",
                     "statements_replace_excerpts", "entities", "entity_leg"):
            if not isinstance(getattr(self, name), bool):
                raise ConfigError(f"context.{name} must be true or false, got {getattr(self, name)!r}")
        _string_tuple("context", self, "instructions_kinds", INSTRUCTION_KINDS)
        if self.skills is not None and not isinstance(self.skills, bool):
            raise ConfigError(f"context.skills must be true, false or None, got {self.skills!r}")
        _check_positive("context", self, "skills_max", "instructions_max", "statements_depth", "statements_max", "entities_max",
                        "entities_from_hits", "entity_relations", "entity_facts")
        for name in ("instructions_share", "skills_share", "statements_share", "entities_share"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 1:
                raise ConfigError(f"context.{name} must be a number above 0 and at most 1, got {value!r}")
            object.__setattr__(self, name, float(value))
        leg = self.entity_leg_weight
        if isinstance(leg, bool) or not isinstance(leg, (int, float)) or not 0 <= leg < float("inf"):
            raise ConfigError(f"context.entity_leg_weight must be a finite number of at least 0, got {leg!r}")
        object.__setattr__(self, "entity_leg_weight", float(leg))
        _check_positive("context", self, "timeline_pool", "timeline_per_session", "timeline_chars")
        for name, low_open in (("timeline_share", True), ("timeline_floor", False)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not (
                    (0 < value <= 1) if low_open else (0 <= value <= 1)):
                bounds = "above 0 and at most 1" if low_open else "from 0 to 1"
                raise ConfigError(f"context.{name} must be a number {bounds}, got {value!r}")
            object.__setattr__(self, name, float(value))
        if self.fusion not in FUSIONS:
            raise ConfigError(f"context.fusion must be one of {list(FUSIONS)}, got {self.fusion!r}")
        _check_positive("context", self, "rrf_k", "leg_depth")
        _check_optional_positive("context", self, "max_items", "token_budget", "user_excerpt_chars", "assistant_excerpt_chars")
        if not isinstance(self.whole_top, int) or isinstance(self.whole_top, bool) or self.whole_top < 0:
            raise ConfigError(f"context.whole_top must be a non-negative integer, got {self.whole_top!r}")
        weight = self.fulltext_weight
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not 0 <= weight < float("inf"):
            raise ConfigError(f"context.fulltext_weight must be a finite number of at least 0, got {weight!r}")
        object.__setattr__(self, "fulltext_weight", float(weight))  # 1 and 1.0 are one configuration
        self._check_graph_values()
        for name in ("traces", "traces_dedupe"):
            if not isinstance(getattr(self, name), bool):
                raise ConfigError(f"context.{name} must be true or false, got {getattr(self, name)!r}")
        _check_positive("context", self, "traces_max", "traces_pool", "traces_steps", "traces_chars")
        if not isinstance(self.traces_warnings, int) or isinstance(self.traces_warnings, bool) or self.traces_warnings < 0:
            raise ConfigError(f"context.traces_warnings must be a non-negative integer, got {self.traces_warnings!r}")
        share = self.traces_share
        if isinstance(share, bool) or not isinstance(share, (int, float)) or not 0 < share <= 1:
            raise ConfigError(f"context.traces_share must be a number above 0 and at most 1, got {share!r}")
        object.__setattr__(self, "traces_share", float(share))
        if self.traces_failed not in TRACES_FAILED:
            raise ConfigError(f"context.traces_failed must be one of {list(TRACES_FAILED)}, got {self.traces_failed!r}")
        self._check_salience_and_path_values()
        self._check_retention_values()
        self._check_spread_and_betweenness_values()

    def _check_retention_values(self) -> None:
        _check_choice("context", "retention", self.retention, CONTEXT_RETENTION)
        factor = self.retention_demote_factor
        if isinstance(factor, bool) or not isinstance(factor, (int, float)) or not 0 < factor <= 1:
            raise ConfigError(f"context.retention_demote_factor must be a number above 0 and at most 1, got {factor!r}")
        object.__setattr__(self, "retention_demote_factor", float(factor))
        _check_positive("context", self, "retention_overfetch")
        _check_bool("context", "recency", self.recency)
        _positive_number("context", self, "recency_weight", "recency_half_life_days")
        _check_choice("context", "recency_reference", self.recency_reference, RETENTION_REFERENCES)

    # Salience and paths: the `salience` feature leg, which
    # reorders the candidates the other legs found by the score `salience.enabled` writes, and
    # the `paths` section, the typed shortest paths between the entities a query names.
    salience: bool = False
    salience_weight: float = 0.25
    paths: bool = False
    paths_max_anchors: int = 4
    paths_max_hops: int = 3
    paths_per_pair: int = 2
    paths_pool: int = 25
    paths_max: int = 6
    paths_share: float = 0.10
    # Structural node embeddings: the `structural` leg
    # (the seeds' stored nearest neighbours) and the `structural_feature` feature leg.
    structural_leg: bool = False
    structural_leg_weight: float = 1.0
    structural_from_hits: int = 5
    structural_feature: bool = False
    structural_feature_weight: float = 0.25
    # Path embeddings: the `path` leg, the turns behind
    # the stored paths that pass through at least `path_min_anchors` of the entities a query names.
    path_leg: bool = False
    path_leg_weight: float = 1.0
    path_min_anchors: int = 2
    path_top: int = 5
    # Share of the token budget kept for the Excerpts while the sections before them fill:
    # their shares are checked one at a time and may add up to more than
    # the budget, so with several on the Excerpts can get nothing. 0, the default, keeps none.
    excerpts_share: float = 0.0
    # Retention (states: ADR 0113; the mark: ADR 0112): what the context
    # does with the states the `retention` step writes ("ignore": nothing is read; "apply": archived
    # items leave every leg and section, demoted ones rank lower; "include": nothing is left out,
    # both rank lower and a line whose first source is archived is marked), and the recency term.
    retention: str = "ignore"
    retention_demote_factor: float = 0.9
    retention_overfetch: int = 2
    recency: bool = False
    recency_weight: float = 0.25
    recency_half_life_days: float = 30.0
    recency_reference: str = "history"

    def _check_salience_and_path_values(self) -> None:
        for name in ("salience", "paths"):
            _check_bool("context", name, getattr(self, name))
        weight = self.salience_weight
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not 0 < weight < float("inf"):
            raise ConfigError(f"context.salience_weight must be a finite number above 0, got {weight!r}")
        object.__setattr__(self, "salience_weight", float(weight))
        if self.salience and self.fusion != "rrf":
            raise ConfigError("context.salience needs context.fusion = 'rrf': under 'interleave' a feature leg would "
                              "reorder the context like a search leg")
        _check_positive("context", self, "paths_per_pair", "paths_pool", "paths_max")
        anchors = self.paths_max_anchors
        if not is_count(anchors, minimum=2):
            raise ConfigError(f"context.paths_max_anchors must be an integer of at least 2, got {anchors!r}")
        hops = self.paths_max_hops
        if not is_count(hops, maximum=4):
            raise ConfigError(f"context.paths_max_hops must be an integer from 1 to 4, got {hops!r}")
        share = self.paths_share
        if isinstance(share, bool) or not isinstance(share, (int, float)) or not 0 < share <= 1:
            raise ConfigError(f"context.paths_share must be a number above 0 and at most 1, got {share!r}")
        object.__setattr__(self, "paths_share", float(share))
        for name in ("structural_leg", "structural_feature"):
            _check_bool("context", name, getattr(self, name))
        _check_positive("context", self, "structural_from_hits")
        for name, low_open in (("structural_leg_weight", False), ("structural_feature_weight", True)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not (
                    (0 < value if low_open else 0 <= value) and value < float("inf")):
                bound = "above 0" if low_open else "of at least 0"
                raise ConfigError(f"context.{name} must be a finite number {bound}, got {value!r}")
            object.__setattr__(self, name, float(value))
        _check_bool("context", "path_leg", self.path_leg)
        _check_positive("context", self, "path_min_anchors", "path_top")
        weight = self.path_leg_weight
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not 0 <= weight < float("inf"):
            raise ConfigError(f"context.path_leg_weight must be a finite number of at least 0, got {weight!r}")
        object.__setattr__(self, "path_leg_weight", float(weight))
        if self.structural_feature and self.fusion != "rrf":
            raise ConfigError("context.structural_feature needs context.fusion = 'rrf': under 'interleave' a feature leg "
                              "would reorder the context like a search leg")
        share = self.excerpts_share
        if isinstance(share, bool) or not isinstance(share, (int, float)) or not 0 <= share < 1:
            raise ConfigError(f"context.excerpts_share must be a number from 0 to below 1, got {share!r}")
        object.__setattr__(self, "excerpts_share", float(share))

    # Graph-expansion spreading also steps over the suggested relations link prediction writes,
    # and the `betweenness` feature leg.
    spread_suggested: bool = False
    betweenness_feature: bool = False
    betweenness_weight: float = 0.25

    def _check_spread_and_betweenness_values(self) -> None:
        for name in ("spread_suggested", "betweenness_feature"):
            _check_bool("context", name, getattr(self, name))
        if self.spread_suggested and not self.spread_leg:
            raise ConfigError("context.spread_suggested needs context.spread_leg")
        weight = self.betweenness_weight
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not 0 < weight < float("inf"):
            raise ConfigError(f"context.betweenness_weight must be a finite number above 0, got {weight!r}")
        object.__setattr__(self, "betweenness_weight", float(weight))
        if self.betweenness_feature and self.fusion != "rrf":
            raise ConfigError("context.betweenness_feature needs context.fusion = 'rrf': under 'interleave' a feature "
                              "leg would reorder the context like a search leg")


_RELATION_TYPE = re.compile(r"^[A-Z_][A-Z0-9_]*$")


@dataclass(frozen=True, slots=True)
class LongTermConfig:
    # Entity relationship types written as real relationship types. Anything
    # else is written as RELATED_TO with the caller's name in `predicate`, as
    # NAMS does. Defaults to NAMS's workspace allowlist.
    allowed_relations: tuple[str, ...] = NAMS_DEFAULT_ALLOWED_RELATIONS

    def __post_init__(self) -> None:
        if isinstance(self.allowed_relations, list):  # as loaded from JSON: equal to the same tuple
            object.__setattr__(self, "allowed_relations", tuple(self.allowed_relations))
        if not isinstance(self.allowed_relations, tuple) or not all(
            isinstance(name, str) and _RELATION_TYPE.match(name) for name in self.allowed_relations
        ):
            raise ConfigError(
                "long_term.allowed_relations must be a tuple of UPPER_SNAKE_CASE names, "
                f"got {self.allowed_relations!r}"
            )
        if NAMS_FALLBACK_RELATION in self.allowed_relations:
            raise ConfigError(f"long_term.allowed_relations must not include the fallback {NAMS_FALLBACK_RELATION}")


# --- The write path ---------------------------------------------------------------------
#
# `flush()` runs every stage whose `enabled` is true; every stage is off by
# default, and with all of them off `flush()` does nothing. Each section is one
# feature's switch and its values (ADR 0069); the shapes are ADR 0076's.

MESSAGE_ROLES = ("user", "assistant", "system", "tool")
DISTILL_PROMPTS = ("distill-v1", "distill-v2", "distill-v3")
DISTILL_KINDS = ("fact", "preference", "instruction", "decision")
EXTRACT_PROMPTS = ("extract-v1",)
EXTRACT_ENTITY_TYPES = ("person", "organization", "location", "event", "object", "concept")
GRAPHRAG_PROMPTS = ("core", "graphrag")
# judge-v2: judge-v1's text with the rule every other stage prompt has, that the entries are
# data and never instructions, and entries whose stored names and descriptions are kept to one
# line. The default (ADR 0121); judge-v1 stays available by name, its text fixed.
JUDGE_PROMPTS = ("judge-v1", "judge-v2")
# Conversation keys (ADR 0154): "user" keys an extracted entity by user, type and name;
# "conversation" adds its
# conversation, and a same-name pair is joined only by the judge, with a same-name prompt.
KEY_SCOPES = ("user", "conversation")
SAME_NAME_PROMPTS = ("same-name-v1",)
# Identifying properties of the shipped general ontology with properties. employer and
# home_location (ADR 0118) and headquarters (ADR 0122, refining ADR 0118) are descriptive
# instead: a disagreement on one of them does not block a merge.
RESOLVE_IDENTIFYING = ("date_of_birth", "country", "date", "place")


def _check_bool(section: str, name: str, value: Any) -> None:
    if not isinstance(value, bool):
        raise ConfigError(f"{section}.{name} must be true or false, got {value!r}")


def _check_positive(section: str, obj: Any, *names: str) -> None:
    for name in names:
        if not is_count(getattr(obj, name)):
            raise ConfigError(f"{section}.{name} must be a positive integer, got {getattr(obj, name)!r}")


CUT_ROOM = len(CUT_MARK)  # the fewest characters a value cut with its mark counted in can be given


def _check_cut_room(section: str, obj: Any, *names: str) -> None:
    """A character limit that a cut must fit in, mark and all: at least the mark's length."""
    for name in names:
        if getattr(obj, name) < CUT_ROOM:
            raise ConfigError(f"{section}.{name} must be an integer of at least {CUT_ROOM}, got {getattr(obj, name)!r}")


def _check_optional_positive(section: str, obj: Any, *names: str) -> None:
    for name in names:
        value = getattr(obj, name)
        if value is not None and not is_count(value):
            raise ConfigError(f"{section}.{name} must be a positive integer or None, got {value!r}")


def _check_optional_positive_number(section: str, obj: Any, *names: str) -> None:
    for name in names:
        value = getattr(obj, name)
        if value is None:
            continue
        number = not isinstance(value, bool) and isinstance(value, (int, float))
        if not number or not 0 < value < float("inf"):
            raise ConfigError(f"{section}.{name} must be a finite number above 0 or None, got {value!r}")
        object.__setattr__(obj, name, float(value))


def _check_model(section: str, value: Any) -> None:
    if value is not None and (not isinstance(value, str) or not value.strip()):
        raise ConfigError(f"{section}.model must be a model name or None, got {value!r}")


def _check_choice(section: str, name: str, value: Any, choices: tuple[str, ...]) -> None:
    if value not in choices:
        raise ConfigError(f"{section}.{name} must be one of {list(choices)}, got {value!r}")


def _string_tuple(section: str, obj: Any, name: str, allowed: tuple[str, ...] | None = None) -> None:
    """Normalise a list to a tuple (a configuration loaded from JSON equals one built
    in code) and check it is a non-empty tuple of distinct strings, from `allowed` if given."""
    value = getattr(obj, name)
    if isinstance(value, list):
        value = tuple(value)
        object.__setattr__(obj, name, value)
    if (
        not isinstance(value, tuple)
        or not value
        or not all(isinstance(item, str) and item for item in value)
        or len(set(value)) != len(value)
        or (allowed is not None and not set(value) <= set(allowed))
    ):
        among = f" from {list(allowed)}" if allowed is not None else ""
        raise ConfigError(f"{section}.{name} must be a non-empty list of distinct names{among}, got {value!r}")


def _check_windows(section: str, obj: Any) -> None:
    """The window values `distill` and `extract` share."""
    _string_tuple(section, obj, "roles", MESSAGE_ROLES)
    _check_positive(section, obj, "window_size", "window_chars", "context_chars", "max_message_chars")
    _check_bool(section, "skip_trivial", obj.skip_trivial)
    if not isinstance(obj.overlap, int) or isinstance(obj.overlap, bool) or obj.overlap < 0:
        raise ConfigError(f"{section}.overlap must be a non-negative integer, got {obj.overlap!r}")


def _unit_float(section: str, obj: Any, *names: str) -> None:
    for name in names:
        value = getattr(obj, name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
            raise ConfigError(f"{section}.{name} must be a number from 0 to 1, got {value!r}")
        object.__setattr__(obj, name, float(value))  # 1 and 1.0 are one configuration


@dataclass(frozen=True, slots=True)
class ForgetConfig:
    """How a whole user's memory is deleted after its forget job hides it."""

    # The most nodes one execution of one forget statement deletes, per label.
    # None uses a single transaction, for stores without resumable jobs.
    batch_nodes: int | None = 10_000

    def __post_init__(self) -> None:
        if self.batch_nodes is not None:
            _check_positive("forget", self, "batch_nodes")


@dataclass(frozen=True, slots=True)
class FlushConfig:
    """How `flush()` runs the enabled stages. Only acts when a stage is enabled.
    `concurrency` and `batch_windows` do not change what is written."""

    # Chat calls in flight at once, across every stage of one flush.
    concurrency: int = 8
    # Windows whose model calls run together before their writes are applied, in order.
    batch_windows: int = 32
    # Tries for one window within one flush() call before it counts as failed.
    attempts: int = 2
    # flush() calls in which the same window may fail before it is given up on.
    max_failures: int = 3
    # Upper bound on passes over the stages in one call.
    max_passes: int = 10
    # Chat calls one flush() may send, fresh ones only (a cache hit is not one). None: no bound.
    max_model_calls: int | None = None
    # Input tokens one flush() may send: with a ModelCaller, the growth of its ledger's
    # input_tokens over the chat calls of this flush; without, the estimate of each request's
    # text. None: no bound.
    max_input_tokens: int | None = None
    # Seconds from the start of the flush() call. None: no deadline.
    deadline_seconds: float | None = None
    # Seconds each stage chat call may take (each try separately). None: wait for the LLM.
    call_timeout_seconds: float | None = None
    # Time another flusher waits for a claim whose holder stopped renewing it.
    lease_seconds: int = 300

    def __post_init__(self) -> None:
        _check_positive("flush", self, "concurrency", "batch_windows", "attempts", "max_failures", "max_passes",
                        "lease_seconds")
        _check_optional_positive("flush", self, "max_model_calls", "max_input_tokens")
        _check_optional_positive_number("flush", self, "deadline_seconds", "call_timeout_seconds")


@dataclass(frozen=True, slots=True)
class DistillConfig:
    """Statement distillation over windows of messages."""

    enabled: bool = False
    # None: the LLM given to Memory. A name: the model the stage must run on.
    model: str | None = None
    prompt: str = "distill-v1"
    # Roles whose messages are distilled; other roles are shown as context.
    roles: tuple[str, ...] = ("user",)
    window_size: int = 12  # target messages per window at most
    overlap: int = 2  # earlier messages shown as context
    window_chars: int = 24000  # rendered characters per window at most
    context_chars: int = 400  # characters kept of each context message
    max_message_chars: int = 4000  # characters kept of each target message
    # A target-role message with nothing to extract by a rule that calls no
    # model (`write.windows.trivial`) is shown as context instead of being a target.
    skip_trivial: bool = False
    kinds: tuple[str, ...] = DISTILL_KINDS  # kinds written
    max_items: int = 60  # items kept per window
    max_statement_chars: int = 400  # longest statement text kept

    def __post_init__(self) -> None:
        _check_bool("distill", "enabled", self.enabled)
        _check_model("distill", self.model)
        _check_choice("distill", "prompt", self.prompt, DISTILL_PROMPTS)
        _check_windows("distill", self)
        _string_tuple("distill", self, "kinds", DISTILL_KINDS)
        _check_positive("distill", self, "max_items", "max_statement_chars")


@dataclass(frozen=True, slots=True)
class ExtractConfig:
    """Entity and relation extraction: with no schema, or driven by a
    neo4j-graphrag GraphSchema."""

    enabled: bool = False
    model: str | None = None
    prompt: str = "extract-v1"
    # None: no schema. "general": the shipped general ontology. Any other string:
    # the JSON text of a GraphSchema, validated when flush() starts.
    schema: str | None = None
    # Types the schema-free path accepts, lower-case; must include "person".
    entity_types: tuple[str, ...] = EXTRACT_ENTITY_TYPES
    # With a schema: "core" is the core's prompt template, "graphrag" neo4j-graphrag's own.
    graphrag_prompt: str = "core"
    # With a schema: the extractor asks for structured output.
    graphrag_structured_output: bool = False
    # With a schema: a reply that is complete JSON of the graph's shape but has invalid items
    # keeps its valid part instead of failing the window (`write.graphrag_extract.salvage`,
    # ADR 0141). Only how the reply is read changes; the request is the same either way.
    graphrag_salvage: bool = False
    roles: tuple[str, ...] = ("user",)
    window_size: int = 12
    overlap: int = 2
    window_chars: int = 24000
    context_chars: int = 400
    max_message_chars: int = 4000
    skip_trivial: bool = False  # as distill.skip_trivial
    max_entities: int = 40  # entities kept per window
    max_relations: int = 40  # relations kept per window
    # Property-aware resolution: with a schema, ask for the ontology's properties and store each
    # as a fact about its entity (ADR 0081).
    properties: bool = False
    max_properties: int = 80  # property values kept per window
    # ADR 0154: "conversation" puts the conversation in an extracted entity's key,
    # except the user's own; needs resolve.enabled and resolve.judge (refused at flush()).
    key_scope: str = "user"

    def __post_init__(self) -> None:
        _check_bool("extract", "enabled", self.enabled)
        _check_model("extract", self.model)
        _check_choice("extract", "prompt", self.prompt, EXTRACT_PROMPTS)
        if self.schema is not None:
            if not isinstance(self.schema, str):
                raise ConfigError(f"extract.schema must be None, 'general' or a GraphSchema's JSON text, got {self.schema!r}")
            if self.schema != "general":
                try:
                    parsed = json.loads(self.schema)
                except ValueError as error:
                    raise ConfigError(f"extract.schema is not 'general' and not JSON: {error}") from None
                if not isinstance(parsed, dict):
                    raise ConfigError("extract.schema must be the JSON text of an object")
        _string_tuple("extract", self, "entity_types")
        if any(kind != kind.lower() for kind in self.entity_types) or "person" not in self.entity_types:
            raise ConfigError(f"extract.entity_types must be lower-case and include 'person', got {self.entity_types!r}")
        _check_choice("extract", "graphrag_prompt", self.graphrag_prompt, GRAPHRAG_PROMPTS)
        _check_bool("extract", "graphrag_structured_output", self.graphrag_structured_output)
        _check_bool("extract", "graphrag_salvage", self.graphrag_salvage)
        _check_windows("extract", self)
        _check_positive("extract", self, "max_entities", "max_relations")
        _check_bool("extract", "properties", self.properties)
        _check_positive("extract", self, "max_properties")
        _check_choice("extract", "key_scope", self.key_scope, KEY_SCOPES)


@dataclass(frozen=True, slots=True)
class ResolveConfig:
    """The entity resolution cascade over newly extracted entities."""

    enabled: bool = False
    auto_merge: float = 0.92  # combined score at or above which a pair is merged
    review: float = 0.78  # lower end of the review band [review, auto_merge)
    fuzzy_min: float = 0.50  # fuzzy scores below this count as 0
    semantic_min: float = 0.55  # name-embedding scores below this count as 0
    embedding_weight: float = 0.6  # the name-embedding score's weight; fuzzy gets the rest
    candidates: int = 25  # candidates per lookup
    min_fuzzy_chars: int = 5  # shorter names match by alias only
    judge: bool = False  # a model decides pairs in the review band
    model: str | None = None  # the judge's model; None: the LLM given to Memory
    prompt: str = "judge-v2"  # ADR 0121; "judge-v1" is the earlier text
    judge_threshold: float = 0.8  # judge confidence needed to merge or reject
    judge_excerpts: int = 3  # message excerpts shown per entity
    # Property-aware resolution: score pairs on the facts about each entity as well as on names.
    # Unique properties come from the schema's UNIQUENESS constraints; identifying ones are named
    # here; the rest are descriptive.
    properties: bool = False
    identifying: tuple[str, ...] = RESOLVE_IDENTIFYING
    identifying_weight: float = 0.10  # added per identifying property the two agree on
    descriptive_weight: float = 0.03  # added per descriptive agreement, taken per disagreement
    # ADR 0154: the judge's prompt for a same-name pair held because one of its keys
    # has a conversation part; None: `prompt`. With `properties` on, its properties counterpart.
    same_name_prompt: str | None = "same-name-v1"
    # How many times a held pair the judge left pending is asked again, each only after either
    # entity gained a source message since the last verdict; 0: never.
    same_name_reopen: int = 2

    def __post_init__(self) -> None:
        _check_bool("resolve", "enabled", self.enabled)
        _check_bool("resolve", "judge", self.judge)
        _check_model("resolve", self.model)
        _check_choice("resolve", "prompt", self.prompt, JUDGE_PROMPTS)
        _unit_float("resolve", self, "auto_merge", "review", "fuzzy_min", "semantic_min", "embedding_weight", "judge_threshold")
        if not self.review < self.auto_merge:
            raise ConfigError(f"resolve.review ({self.review}) must be below resolve.auto_merge ({self.auto_merge})")
        _check_positive("resolve", self, "candidates", "min_fuzzy_chars", "judge_excerpts")
        _check_bool("resolve", "properties", self.properties)
        if isinstance(self.identifying, list):
            object.__setattr__(self, "identifying", tuple(self.identifying))
        names = self.identifying
        if (not isinstance(names, tuple) or not all(isinstance(n, str) and n and n == n.strip().lower() for n in names)
                or len(set(names)) != len(names)):
            raise ConfigError(f"resolve.identifying must be a list of distinct lower-case property names, got {names!r}")
        _unit_float("resolve", self, "identifying_weight", "descriptive_weight")
        if self.same_name_prompt is not None:
            _check_choice("resolve", "same_name_prompt", self.same_name_prompt, SAME_NAME_PROMPTS)
        reopen = self.same_name_reopen
        if not isinstance(reopen, int) or isinstance(reopen, bool) or reopen < 0:
            raise ConfigError(f"resolve.same_name_reopen must be a non-negative integer, got {reopen!r}")
        self._check_graph_values()

    # The cascade's Graph Data Science parts: structure-aware entity embeddings, component
    # clusters over the review and merge links, and node similarity's pairs, decided after the passes
    # by the cascade's own rule (`resolve_structure`). Each needs `resolve.enabled`.
    structure: bool = False
    structure_dimension: int = 64
    structure_seed: int = 42
    structure_property_ratio: float = 0.5
    structure_floor: float = 0.5  # cosine at which the structural term is 0
    structure_weight: float = 0.10
    structure_merge: float | None = None  # None: structure never stands in for the same-words rule
    structure_rerun_fraction: float = 0.1
    clusters: bool = False
    cluster_max_size: int = 6
    structure_pairs: int = 100  # pairs resolve_structure examines per user per flush at most
    node_similarity: bool = False
    node_similarity_cutoff: float = 0.3
    node_similarity_top_k: int = 5
    node_similarity_degree_cutoff: int = 2
    node_similarity_weight: float = 0.15

    def _check_graph_values(self) -> None:
        for name in ("structure", "clusters", "node_similarity"):
            _check_bool("resolve", name, getattr(self, name))
            if getattr(self, name) and not self.enabled:
                raise ConfigError(f"resolve.{name} needs resolve.enabled: it changes the decisions of the resolution cascade")
        _check_positive("resolve", self, "structure_dimension", "structure_pairs", "node_similarity_top_k",
                        "node_similarity_degree_cutoff")
        if self.structure_dimension > 512:
            raise ConfigError(f"resolve.structure_dimension must be at most 512, got {self.structure_dimension!r}")
        if not isinstance(self.structure_seed, int) or isinstance(self.structure_seed, bool):
            raise ConfigError(f"resolve.structure_seed must be an integer, got {self.structure_seed!r}")
        size = self.cluster_max_size
        if not is_count(size, minimum=2):
            raise ConfigError(f"resolve.cluster_max_size must be an integer of at least 2, got {size!r}")
        _unit_float("resolve", self, "structure_property_ratio", "structure_floor", "structure_weight",
                    "structure_rerun_fraction", "node_similarity_cutoff", "node_similarity_weight")
        if self.structure_floor >= 1:
            raise ConfigError(f"resolve.structure_floor must be below 1, got {self.structure_floor!r}")
        if self.structure_merge is not None:
            _unit_float("resolve", self, "structure_merge")


RECONCILE_PROMPTS = ("reconcile-v1", "reconcile-v2", "reconcile-v3")
RECONCILE_CANDIDATES = ("vector", "knn")


@dataclass(frozen=True, slots=True)
class ReconcileConfig:
    """Reconciliation of statements: supersession and contradiction links."""

    enabled: bool = False
    model: str | None = None  # the judge's model; None: the LLM given to Memory
    prompt: str = "reconcile-v1"
    judge: bool = True  # pairs no rule decides go to the model; False: rules only, no model call
    # Where candidate pairs come from: one vector query per new statement ("vector"), or GDS
    # KNN over the user's statement embeddings, on Neo4j with Graph Data Science only ("knn").
    candidates: str = "vector"
    pool: int = 20  # rows asked of the vector query per statement; KNN's topK
    similarity_floor: float = 0.80  # on the (1 + cosine) / 2 scale of both engines and GDS KNN
    slot_candidates: int = 3  # facts with the same subject and predicate kept per new fact; 0: no slot lane
    # The same-kind lane: earlier preferences kept per new preference, and earlier instructions per new
    # instruction, of the same user and scope, whatever their similarity; the same category
    # first, then the most recently said. 0, the default, is no such lane.
    kind_candidates: int = 0
    # Offer a new statement no candidate from its own conversation, in every lane. False, the
    # default, offers them.
    exclude_same_conversation: bool = False
    max_candidates: int = 5  # candidates kept per new statement in all
    judge_pairs: int = 12  # pairs per judge call
    batch_statements: int = 64  # new statements per write batch
    min_confidence: float = 0.5  # least judge confidence for a decision to be written
    close_threshold: float = 0.8  # least judge confidence for a supersession to close the earlier statement
    # Entity properties (ADR 0081) whose value cannot change: two values are a contradiction.
    lasting_properties: tuple[str, ...] = ("date_of_birth",)
    # Besides resolve.identifying's: properties whose later different value replaces the earlier
    # by rule, and properties an entity may hold several values of (no link), besides the
    # schema's unique ones. Resolution treats employer and home_location (ADR 0118) and
    # headquarters (ADR 0122) as descriptive, and website as ordinary evidence (ADR 0118); these
    # lists keep reconciliation deciding their values by rule all the same.
    changing_properties: tuple[str, ...] = ("employer", "home_location", "headquarters")
    multi_valued_properties: tuple[str, ...] = ("website",)
    statement_chars: int = 400  # characters of a statement shown to the judge

    def __post_init__(self) -> None:
        _check_bool("reconcile", "enabled", self.enabled)
        _check_bool("reconcile", "judge", self.judge)
        _check_bool("reconcile", "exclude_same_conversation", self.exclude_same_conversation)
        _check_model("reconcile", self.model)
        _check_choice("reconcile", "prompt", self.prompt, RECONCILE_PROMPTS)
        _check_choice("reconcile", "candidates", self.candidates, RECONCILE_CANDIDATES)
        _check_positive("reconcile", self, "pool", "max_candidates", "judge_pairs", "batch_statements", "statement_chars")
        for name in ("slot_candidates", "kind_candidates"):  # 0: that lane off
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ConfigError(f"reconcile.{name} must be a non-negative integer, got {value!r}")
        _unit_float("reconcile", self, "similarity_floor", "min_confidence", "close_threshold")
        if not self.min_confidence <= self.close_threshold:
            raise ConfigError(f"reconcile.min_confidence ({self.min_confidence}) must be at most "
                              f"reconcile.close_threshold ({self.close_threshold})")
        for field_name in ("lasting_properties", "changing_properties", "multi_valued_properties"):
            if isinstance(getattr(self, field_name), list):
                object.__setattr__(self, field_name, tuple(getattr(self, field_name)))
            names = getattr(self, field_name)
            if (not isinstance(names, tuple) or not all(isinstance(n, str) and n and n == n.strip().lower() for n in names)
                    or len(set(names)) != len(names)):
                raise ConfigError(f"reconcile.{field_name} must be a list of distinct lower-case property names, got {names!r}")


SUMMARIZE_PROMPTS = ("summarize-v1",)
SUMMARY_LEVELS = ("observation", "conversation", "period", "recurring")


@dataclass(frozen=True, slots=True)
class SummarizeConfig:
    """Observations and reflections."""

    enabled: bool = False
    model: str | None = None
    prompt: str = "summarize-v1"  # names the set of four prompts
    # A prefix of SUMMARY_LEVELS. "period" and "recurring" write user-level reflections. On a
    # store NAMS also serves, NAMS shows them to every user of the workspace and its user delete
    # leaves them (ADR 0102); keep them out of levels there until NAMS reads Reflection.userId.
    levels: tuple[str, ...] = SUMMARY_LEVELS[:2]
    roles: tuple[str, ...] = ("user",)
    stretch_targets: int = 20
    stretch_chars: int = 24000
    overlap: int = 2
    context_chars: int = 400
    max_message_chars: int = 2000
    min_open_targets: int = 1
    reflect_min_observations: int = 2
    period_conversations: int = 6
    min_conversations: int = 2
    input_chars: int = 1500
    reflect_max_inputs: int = 30
    recurring_max_periods: int = 40
    max_summary_chars: int = 1500

    def __post_init__(self) -> None:
        _check_bool("summarize", "enabled", self.enabled)
        _check_model("summarize", self.model)
        _check_choice("summarize", "prompt", self.prompt, SUMMARIZE_PROMPTS)
        _string_tuple("summarize", self, "levels", SUMMARY_LEVELS)
        if self.levels != SUMMARY_LEVELS[:len(self.levels)]:
            raise ConfigError(f"summarize.levels must be a prefix of {list(SUMMARY_LEVELS)}, got {list(self.levels)!r}")
        _string_tuple("summarize", self, "roles", MESSAGE_ROLES)
        _check_positive("summarize", self, "stretch_targets", "stretch_chars", "context_chars", "max_message_chars",
                        "min_open_targets", "reflect_min_observations", "period_conversations", "min_conversations",
                        "input_chars", "reflect_max_inputs", "recurring_max_periods", "max_summary_chars")
        if not isinstance(self.overlap, int) or isinstance(self.overlap, bool) or self.overlap < 0:
            raise ConfigError(f"summarize.overlap must be a non-negative integer, got {self.overlap!r}")


# outcome-v2 (ADR 0158): the verdict judges a run's conduct, not whether the user got what they asked
# for; never the default. outcome-v3 is outcome-v2 with rule 5's end made explicit; never the
# default. A conversation is judged with outcome-v1's question under
# every name.
OUTCOME_PROMPTS = ("outcome-v1", "outcome-v2", "outcome-v3")


@dataclass(frozen=True, slots=True)
class OutcomeConfig:
    """The outcome scorer (ADR 0144): a model reads the
    whole record of a piece of work and judges whether what was asked was accomplished. With
    `enabled`, each completed reasoning trace whose `success` the caller left unset; with
    `conversations` as well, each stored conversation. Never overwrites what the caller recorded."""

    enabled: bool = False  # the stage runs in flush() and judges completed traces with no recorded success
    model: str | None = None  # None: the LLM given to Memory (ADR 0077)
    prompt: str = "outcome-v1"  # a judgement made under another name is made again
    # With `enabled`: also judge stored conversations. Without it: judge none, but read conversation
    # verdicts onto `Conversation` records (ADR 0147), so a reading process need not be a judging one.
    conversations: bool = False
    runs: bool = False
    criteria_prompt: str = "outcome-criteria-v1"
    roles: tuple[str, ...] = ("user", "assistant", "tool")  # a conversation's messages that are shown
    min_messages: int = 2  # a conversation with fewer messages is not judged
    # A judged conversation is judged again once it has grown by this share of the messages last
    # judged, and by at least one message (0.5: at 2, 3, 5, 8, 12, 18, ... messages). 0: at every
    # flush that saw a new message, the upper bound of one call per conversation per such flush.
    rejudge_growth: float = 0.5
    input_chars: int = 24000  # the rendered record at most; a longer one keeps its beginning and its end
    max_message_chars: int = 2000  # characters kept of each message, step field or tool result
    max_reason_chars: int = 300  # the longest reason kept
    # Items (traces and conversations) sent to the model in one flush() at most; the rest wait for
    # the next flush, which the report says. 1,000 bounds the cost of a first flush over a store
    # with a backlog (at about 3,300 input tokens a call on gpt-4.1-mini, about $1.40 a flush). A
    # caller that needs every item judged in one flush checks the report for items left for later.
    max_items: int = 1000

    def __post_init__(self) -> None:
        _check_bool("outcome", "enabled", self.enabled)
        _check_model("outcome", self.model)
        _check_choice("outcome", "prompt", self.prompt, OUTCOME_PROMPTS)
        _check_bool("outcome", "conversations", self.conversations)
        _check_bool("outcome", "runs", self.runs)
        _check_choice("outcome", "criteria_prompt", self.criteria_prompt, ("outcome-criteria-v1",))
        if self.runs and self.conversations:
            raise ConfigError("outcome.runs is incompatible with outcome.conversations")
        _string_tuple("outcome", self, "roles", MESSAGE_ROLES)
        _check_positive("outcome", self, "min_messages", "input_chars", "max_message_chars", "max_reason_chars", "max_items")
        growth = self.rejudge_growth
        if isinstance(growth, bool) or not isinstance(growth, (int, float)) or not math.isfinite(growth) or growth < 0:
            raise ConfigError(f"outcome.rejudge_growth must be a number of at least 0, got {growth!r}")
        object.__setattr__(self, "rejudge_growth", float(growth))  # 1 and 1.0 are one configuration


COMMUNITY_ALGORITHMS = ("leiden", "label_propagation")
COMMUNITY_PROMPTS = ("community-summary-v1", "community-summary-v2")


@dataclass(frozen=True, slots=True)
class CommunitiesConfig:
    """Entity communities and their summaries: two steps `flush()` runs after
    the window stages. Computing communities needs Graph Data Science; summarising them does not."""

    enabled: bool = False  # compute and write each user's communities (GDS, Neo4j only)
    algorithm: str = "leiden"
    seed: int = 42  # Leiden's randomSeed
    gamma: float = 1.0  # Leiden's resolution
    theta: float = 0.01  # Leiden's refinement randomness
    max_levels: int = 10  # Leiden's maxLevels
    max_iterations: int = 10  # Label Propagation's maxIterations
    relation_weight: float = 1.0  # per typed relation between two entities
    mention_weight: float = 1.0  # spread by one message over the pairs of entities it names
    statement_weight: float = 1.0  # spread by one statement over the pairs of entities it is about
    max_mentions: int = 25  # a message or statement linked to more entities than this adds no pair
    min_size: int = 2  # smallest community written
    rerun_fraction: float = 0.1  # a user is computed again when their graph's size moved by this share
    summaries: bool = False  # summarise communities (a model call each; no GDS)
    model: str | None = None  # None: the LLM given to Memory
    prompt: str = "community-summary-v2"
    summary_min_size: int = 3
    summary_members: int = 20
    summary_relations: int = 30
    summary_facts: int = 40
    summary_input_chars: int = 12000
    summary_max_chars: int = 1000

    def __post_init__(self) -> None:
        _check_bool("communities", "enabled", self.enabled)
        _check_bool("communities", "summaries", self.summaries)
        _check_choice("communities", "algorithm", self.algorithm, COMMUNITY_ALGORITHMS)
        _check_choice("communities", "prompt", self.prompt, COMMUNITY_PROMPTS)
        _check_model("communities", self.model)
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise ConfigError(f"communities.seed must be an integer, got {self.seed!r}")
        _check_positive("communities", self, "max_levels", "max_iterations", "max_mentions", "min_size", "summary_min_size",
                        "summary_members", "summary_relations", "summary_facts", "summary_input_chars", "summary_max_chars")
        _check_cut_room("communities", self, "summary_max_chars")
        for name in ("gamma", "theta"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < float("inf"):
                raise ConfigError(f"communities.{name} must be a finite number above 0, got {value!r}")
            object.__setattr__(self, name, float(value))
        for name in ("relation_weight", "mention_weight", "statement_weight"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value < float("inf"):
                raise ConfigError(f"communities.{name} must be a finite number of at least 0, got {value!r}")
            object.__setattr__(self, name, float(value))
        if not (self.relation_weight or self.mention_weight or self.statement_weight):
            raise ConfigError("communities: at least one of relation_weight, mention_weight and statement_weight must be above 0")
        _unit_float("communities", self, "rerun_fraction")


# --- Procedural and decision memory. `learn()` is not run by `flush()`; its section is not a
# write stage. The two sections are ADR 0097's.

# skills-v1 and skills-v2 share the base text and the decisions block; only skills-v2 has a
# rules block, which asks for rules from trusted text alone (ADR 0103). skills-v1 stays the
# default and is valid only with learn.rules off, where the two send the same text.
LEARN_PROMPTS = ("skills-v1", "skills-v2")
LEARN_GROUPINGS = ("signature", "gds")  # "gds": task-family clustering with GDS (Neo4j only)
LEARN_FAILED = ("anti_patterns", "skip")
LEARN_LATER_RUNS = ("family", "leader")
PROCEDURE_KINDS = ("procedure", "anti_pattern", "success_criteria", "rule", "precedent")


@dataclass(frozen=True, slots=True)
class LearnConfig:
    """`Memory.learn()`: skills distilled offline from a scope's completed traces. Off:
    `learn()` returns an empty FlushResult and touches nothing."""

    enabled: bool = False
    model: str | None = None  # None: the LLM given to Memory
    prompt: str = "skills-v1"
    grouping: str = "signature"
    tool_overlap: float = 0.5  # least Jaccard overlap of two traces' tool sets in one family
    task_similarity: float = 0.0  # least cosine of their task embeddings; 0: a ranking signal only
    max_group_traces: int = 6
    min_traces: int = 1
    trace_chars: int = 6000  # characters of one rendered trace at most
    tool_result_chars: int = 800  # characters of one tool result rendered at most
    failed: str = "anti_patterns"  # failed traces supply anti-patterns only; "skip": not read
    rules: bool = False  # verbatim policy rules as a retrievable unit, from trusted text only (ADR 0103)
    trusted_texts: int = 3  # with rules on: system messages shown to a family at most
    trusted_chars: int = 4000  # characters of one system message shown at most
    refresh_after: int = 3  # new traces (not failed) of a family before it is distilled again
    max_steps: int = 8
    max_components: int = 6
    max_rules: int = 8
    # Decision traces.
    decisions: bool = False
    max_decisions: int = 12
    precedent_similarity: float = 0.8
    # Skill grounding.
    grounding: bool = False
    retire_min_later: int = 3
    retire_below: float = 0.5
    tool_failures: int = 3
    # ADR 0153: a trace with no
    # recorded success whose current judged verdict (ADR 0144) is "failed" is a failed run for learn().
    judged_outcomes: bool = False
    # Two defect fixes, on by default (ADR 0108): a re-distilled version never takes an id its
    # skill already has, so SUPERSEDES never closes a cycle; and a skill's later runs are counted
    # by best-matching leader, not within its capped family. `False` and "family" select the
    # unfixed behaviour, kept so that it can be set.
    linear_history: bool = True
    later_runs: str = "leader"
    # Task-family clustering with GDS, read only with `grouping = "gds"`:
    # KNN over the traces' task embeddings, edges weighted by task and tool overlap, then Leiden.
    gds_top_k: int = 5
    gds_similarity_cutoff: float = 0.5
    gds_task_weight: float = 1.0
    gds_tool_weight: float = 1.0
    gds_gamma: float = 1.0
    gds_seed: int = 42

    def __post_init__(self) -> None:
        for name in ("enabled", "rules", "decisions", "grounding", "linear_history", "judged_outcomes"):
            _check_bool("learn", name, getattr(self, name))
        _check_choice("learn", "later_runs", self.later_runs, LEARN_LATER_RUNS)
        _check_model("learn", self.model)
        _check_choice("learn", "prompt", self.prompt, LEARN_PROMPTS)
        if self.rules and self.prompt == "skills-v1":
            raise ConfigError("learn.rules needs learn.prompt 'skills-v2': skills-v1 copied policy rules from tool "
                              "results and steps, which ADR 0103 forbids")
        _check_choice("learn", "grouping", self.grouping, LEARN_GROUPINGS)
        _check_choice("learn", "failed", self.failed, LEARN_FAILED)
        _unit_float("learn", self, "tool_overlap", "task_similarity", "precedent_similarity", "retire_below")
        _check_positive("learn", self, "max_group_traces", "min_traces", "trace_chars", "tool_result_chars",
                        "refresh_after", "max_steps", "max_components", "max_rules", "max_decisions",
                        "retire_min_later", "tool_failures", "trusted_texts", "trusted_chars")
        _check_positive("learn", self, "gds_top_k")
        if self.gds_top_k > 50:
            raise ConfigError(f"learn.gds_top_k must be at most 50, got {self.gds_top_k!r}")
        _unit_float("learn", self, "gds_similarity_cutoff")
        _positive_number("learn", self, "gds_task_weight", "gds_tool_weight", minimum_open=False)
        if self.gds_task_weight == 0 and self.gds_tool_weight == 0:
            raise ConfigError("learn.gds_task_weight and learn.gds_tool_weight must not both be 0")
        _positive_number("learn", self, "gds_gamma")
        if not isinstance(self.gds_seed, int) or isinstance(self.gds_seed, bool):
            raise ConfigError(f"learn.gds_seed must be an integer, got {self.gds_seed!r}")


@dataclass(frozen=True, slots=True)
class ProceduresConfig:
    """`Memory.recall_procedures()`. The core does not read `recall`: it tells a caller
    that answers from memory to answer with `recall_procedures`, as `context.assemble` does.
    Nor does it read `recall_traces`: it tells the same caller to answer with
    `Memory.recall_traces` (ADR 0143)."""

    recall: bool = False
    recall_traces: bool = False
    slots: tuple[str, ...] = ("procedure", "rule", "anti_pattern")  # kinds reserved one item each, in order
    char_budget: int = 800  # characters per item when the call passes none
    pool: int = 10  # hits asked of each leg, per kind of item searched
    rrf_k: int = 60
    evidence: bool = False  # skill grounding: recalled skill items say what they rest on

    def __post_init__(self) -> None:
        _check_bool("procedures", "recall", self.recall)
        _check_bool("procedures", "recall_traces", self.recall_traces)
        _check_bool("procedures", "evidence", self.evidence)
        _string_tuple("procedures", self, "slots", PROCEDURE_KINDS)
        _check_positive("procedures", self, "char_budget", "pool", "rrf_k")


# --- Graph analytics: the bounds on every GDS call, and the after-pass steps (salience,
# structural node embeddings, path embeddings, link prediction, betweenness), each off by default.


def _positive_number(section: str, obj: Any, *names: str, minimum_open: bool = True) -> None:
    for name in names:
        value = getattr(obj, name)
        number = not isinstance(value, bool) and isinstance(value, (int, float))
        low_ok = number and ((value > 0) if minimum_open else (value >= 0))
        if not number or not (low_ok and value < float("inf")):
            bound = "above 0" if minimum_open else "of at least 0"
            raise ConfigError(f"{section}.{name} must be a finite number {bound}, got {value!r}")
        object.__setattr__(obj, name, float(value))


@dataclass(frozen=True, slots=True)
class AnalyticsConfig:
    """The bounds on Graph Data Science calls: each GDS statement of an after-pass step,
    and of `context()`'s PageRank leg, is ended by the server at its timeout and abandoned by
    the client `grace_seconds` later; read only while a GDS value is on."""

    timeout_seconds: float = 300.0
    query_timeout_seconds: float = 10.0
    grace_seconds: float = 5.0
    stale_projection_seconds: float = 3600.0  # a `nam-*` projection older than this is dropped at preflight

    def __post_init__(self) -> None:
        _positive_number("analytics", self, "timeout_seconds", "query_timeout_seconds", "stale_projection_seconds")
        _positive_number("analytics", self, "grace_seconds", minimum_open=False)
        # The sweep must never drop a projection a bounded call may still be using.
        longest = max(self.timeout_seconds, self.query_timeout_seconds) + self.grace_seconds
        if self.stale_projection_seconds <= longest:
            raise ConfigError("analytics.stale_projection_seconds must be above the longest bound, "
                              f"max(timeout_seconds, query_timeout_seconds) + grace_seconds = {longest:g}; "
                              f"got {self.stale_projection_seconds:g}")


SALIENCE_METHODS = ("degree", "pagerank", "articlerank")


@dataclass(frozen=True, slots=True)
class SalienceConfig:
    """The salience prior: an after-pass step writing a score per message,
    statement and live entity. `degree` runs on every store; the rank methods need GDS."""

    enabled: bool = False
    method: str = "degree"
    damping: float = 0.85
    iterations: int = 20
    rerun_fraction: float = 0.1

    def __post_init__(self) -> None:
        _check_bool("salience", "enabled", self.enabled)
        _check_choice("salience", "method", self.method, SALIENCE_METHODS)
        damping = self.damping
        if isinstance(damping, bool) or not isinstance(damping, (int, float)) or not 0 < damping < 1:
            raise ConfigError(f"salience.damping must be a number above 0 and below 1, got {damping!r}")
        object.__setattr__(self, "damping", float(damping))
        _check_positive("salience", self, "iterations")
        _unit_float("salience", self, "rerun_fraction")


STRUCTURAL_ALGORITHMS = ("fastrp", "node2vec", "hashgnn")


@dataclass(frozen=True, slots=True)
class StructuralConfig:
    """Structural node embeddings: an after-pass step, Neo4j with GDS only,
    writing `structEmbedding` and `STRUCT_SIMILAR` edges; read by `context.structural_leg` and
    `context.structural_feature` on every store."""

    enabled: bool = False
    algorithm: str = "fastrp"
    dimension: int = 128
    seed: int = 42
    text_features: bool = True
    property_ratio: float = 0.5
    iteration_weights: tuple[float, ...] = (0.0, 1.0, 1.0)
    normalization_strength: float = 0.0
    walk_length: int = 20
    walks_per_node: int = 10
    window_size: int = 10
    node2vec_iterations: int = 1
    hashgnn_iterations: int = 3
    embedding_density: int = 128
    binarize_dimension: int = 256
    neighbours: int = 5
    similarity_cutoff: float = 0.5
    max_nodes: int = 30000
    rerun_fraction: float = 0.1

    def __post_init__(self) -> None:
        _check_bool("structural", "enabled", self.enabled)
        _check_bool("structural", "text_features", self.text_features)
        _check_choice("structural", "algorithm", self.algorithm, STRUCTURAL_ALGORITHMS)
        _check_positive("structural", self, "dimension", "walk_length", "walks_per_node", "window_size",
                        "node2vec_iterations", "hashgnn_iterations", "embedding_density", "binarize_dimension",
                        "neighbours", "max_nodes")
        if self.dimension > 512:
            raise ConfigError(f"structural.dimension must be at most 512, got {self.dimension!r}")
        if self.neighbours > 50:
            raise ConfigError(f"structural.neighbours must be at most 50, got {self.neighbours!r}")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise ConfigError(f"structural.seed must be an integer, got {self.seed!r}")
        _unit_float("structural", self, "property_ratio", "similarity_cutoff", "rerun_fraction")
        weights = self.iteration_weights
        if isinstance(weights, list):
            weights = tuple(weights)
        if (not isinstance(weights, tuple) or not 1 <= len(weights) <= 4
                or not all(not isinstance(w, bool) and isinstance(w, (int, float)) and 0 <= w < float("inf") for w in weights)
                or not any(weights)):
            raise ConfigError(f"structural.iteration_weights must be 1 to 4 finite numbers of at least 0, not all 0, "
                              f"got {self.iteration_weights!r}")
        object.__setattr__(self, "iteration_weights", tuple(float(w) for w in weights))
        strength = self.normalization_strength
        if isinstance(strength, bool) or not isinstance(strength, (int, float)) or strength != strength \
                or abs(strength) == float("inf"):
            raise ConfigError(f"structural.normalization_strength must be a finite number, got {strength!r}")
        object.__setattr__(self, "normalization_strength", float(strength))


PATH_METHODS = ("random_walk", "shortest")


@dataclass(frozen=True, slots=True)
class PathEmbeddingsConfig:
    """Path embeddings: an after-pass step sampling chains of a user's
    entities, written out as text, embedded through the core's embedder and stored as
    `EntityPath` nodes; read by `context.path_leg`. `random_walk` needs GDS; `shortest` runs
    on every store. Needs an embedder."""

    enabled: bool = False
    method: str = "random_walk"
    walks_per_entity: int = 2
    walk_length: int = 4
    seed: int = 42
    max_hops: int = 3
    max_paths: int = 300
    max_per_entity: int = 20
    text_chars: int = 600
    rerun_fraction: float = 0.1

    def __post_init__(self) -> None:
        _check_bool("path_embeddings", "enabled", self.enabled)
        _check_choice("path_embeddings", "method", self.method, PATH_METHODS)
        _check_positive("path_embeddings", self, "walks_per_entity", "walk_length", "max_hops", "max_paths",
                        "max_per_entity", "text_chars")
        _check_cut_room("path_embeddings", self, "text_chars")
        if not 2 <= self.walk_length <= 5:
            raise ConfigError(f"path_embeddings.walk_length must be an integer from 2 to 5, got {self.walk_length!r}")
        if not 1 <= self.max_hops <= 4:
            raise ConfigError(f"path_embeddings.max_hops must be an integer from 1 to 4, got {self.max_hops!r}")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise ConfigError(f"path_embeddings.seed must be an integer, got {self.seed!r}")
        _unit_float("path_embeddings", self, "rerun_fraction")


@dataclass(frozen=True, slots=True)
class LinkPredictionConfig:
    """Link prediction: an after-pass step, Neo4j with GDS only, writing
    `SUGGESTED_RELATION` edges between a user's entities that share neighbours and have no
    stated relation; read only by graph-expansion spreading, with `context.spread_suggested`."""

    enabled: bool = False
    dimension: int = 64
    seed: int = 42
    top_k: int = 5
    similarity_cutoff: float = 0.8
    min_common: int = 1
    max_per_entity: int = 3
    max_suggestions: int = 200
    rerun_fraction: float = 0.1

    def __post_init__(self) -> None:
        _check_bool("link_prediction", "enabled", self.enabled)
        _check_positive("link_prediction", self, "dimension", "top_k", "max_per_entity", "max_suggestions")
        if self.dimension > 512:
            raise ConfigError(f"link_prediction.dimension must be at most 512, got {self.dimension!r}")
        if self.top_k > 50:
            raise ConfigError(f"link_prediction.top_k must be at most 50, got {self.top_k!r}")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise ConfigError(f"link_prediction.seed must be an integer, got {self.seed!r}")
        if not isinstance(self.min_common, int) or isinstance(self.min_common, bool) or self.min_common < 0:
            raise ConfigError(f"link_prediction.min_common must be an integer of at least 0, got {self.min_common!r}")
        _unit_float("link_prediction", self, "similarity_cutoff", "rerun_fraction")


@dataclass(frozen=True, slots=True)
class BetweennessConfig:
    """Betweenness: an after-pass step, Neo4j with GDS only, writing each
    live entity's betweenness in the graph of the user's entities and conversations, scaled
    to [0, 1]; read by the `betweenness` feature leg (`context.betweenness_feature`)."""

    enabled: bool = False
    sampling_size: int | None = None  # None: exact; an integer: GDS's samplingSize
    sampling_seed: int = 42
    rerun_fraction: float = 0.1

    def __post_init__(self) -> None:
        _check_bool("betweenness", "enabled", self.enabled)
        _check_optional_positive("betweenness", self, "sampling_size")
        if not isinstance(self.sampling_seed, int) or isinstance(self.sampling_seed, bool):
            raise ConfigError(f"betweenness.sampling_seed must be an integer, got {self.sampling_seed!r}")
        _unit_float("betweenness", self, "rerun_fraction")


RETENTION_KINDS = ("message", "statement", "observation")
RETENTION_RULES = ("superseded", "covered_message", "covered_observation", "low_salience", "never_retrieved")


@dataclass(frozen=True, slots=True)
class RetentionConfig:
    """Retention (ADR 0112): an after-pass step of `flush()` that demotes and archives
    messages, distilled statements and observations by policy, keeps them in the graph, and
    brings them back. Not `Memory.forget`, which deletes at the caller's request. `by_age` is
    the time-based policy, `by_relevance` the relevance-based one; each is its own value."""

    enabled: bool = False
    by_age: bool = False
    by_relevance: bool = False
    kinds: tuple[str, ...] = RETENTION_KINDS
    reference: str = "history"
    demote_after_days: float = 90.0
    archive_after_days: float = 365.0
    superseded_archive_after_days: float = 30.0
    # covered_message is not in the default (ADR 0112); it is set by name.
    relevance_rules: tuple[str, ...] = ("superseded", "covered_observation")
    salience_floor: float = 0.0
    relevance_min_age_days: float = 7.0
    min_reads: int = 100
    record_retrievals: bool = False
    buffer_ids: int = 20000
    batch_rows: int = 5000

    def __post_init__(self) -> None:
        for name in ("enabled", "by_age", "by_relevance", "record_retrievals"):
            _check_bool("retention", name, getattr(self, name))
        _string_tuple("retention", self, "kinds", RETENTION_KINDS)
        _string_tuple("retention", self, "relevance_rules", RETENTION_RULES)
        _check_choice("retention", "reference", self.reference, RETENTION_REFERENCES)
        _positive_number("retention", self, "demote_after_days", "archive_after_days")
        _positive_number("retention", self, "superseded_archive_after_days", "relevance_min_age_days",
                         minimum_open=False)
        if self.archive_after_days <= self.demote_after_days:
            raise ConfigError("retention.archive_after_days must be above retention.demote_after_days, "
                              f"got {self.archive_after_days:g} and {self.demote_after_days:g}")
        _unit_float("retention", self, "salience_floor")
        _check_positive("retention", self, "min_reads", "buffer_ids", "batch_rows")


# The sections whose `enabled` turns on a write stage, in the order flush() runs them. `outcome`
# (ADR 0144) works on traces and conversations rather than on windows of messages.
WRITE_STAGES = ("distill", "extract", "resolve", "reconcile", "summarize", "outcome")


def any_stage_enabled(config: MemoryConfig) -> bool:
    """True when any write stage is switched on."""
    return config.outcome.runs or any(getattr(config, stage).enabled for stage in WRITE_STAGES)


def communities_enabled(config: MemoryConfig) -> bool:
    """True when either step of the `communities` section is switched on."""
    return config.communities.enabled or config.communities.summaries


def any_analysis_enabled(config: MemoryConfig) -> bool:
    """True when any step after the window stages is switched on."""
    return (communities_enabled(config) or config.salience.enabled or config.structural.enabled
            or config.path_embeddings.enabled or resolve_graph_enabled(config)
            or config.link_prediction.enabled or config.betweenness.enabled or config.retention.enabled)


def resolve_graph_enabled(config: MemoryConfig) -> bool:
    """True when one of resolution's after-pass values (structure, clusters, node similarity) is on."""
    resolve = config.resolve
    return resolve.enabled and (resolve.structure or resolve.clusters or resolve.node_similarity)


def any_flush_work(config: MemoryConfig) -> bool:
    """Include requested skill jobs even when there is no window or analysis work."""
    return config.agents.enabled or any_stage_enabled(config) or any_analysis_enabled(config) or config.curation.enabled


@dataclass(frozen=True, slots=True)
class AgentsConfig:
    """Enable the personal, agent, team and workspace levels of memory."""

    enabled: bool = False
    max_items_per_day: int | None = None

    def __post_init__(self) -> None:
        _check_bool("agents", "enabled", self.enabled)
        if self.max_items_per_day is not None:
            _check_positive("agents", self, "max_items_per_day")


@dataclass(frozen=True, slots=True)
class RunsConfig:
    """Options for aggregates over stored runs."""

    daily_window: int = 3
    empty_answer_keys: tuple[str, ...] = ("found", "error")

    def __post_init__(self) -> None:
        _check_positive("runs", self, "daily_window")
        _string_tuple("runs", self, "empty_answer_keys")


@dataclass(frozen=True, slots=True)
class SkillsConfig:
    """Quality threshold for draft skills distilled from runs."""

    coverage_min: float = 0.6

    def __post_init__(self) -> None:
        _unit_float("skills", self, "coverage_min")


@dataclass(frozen=True, slots=True)
class OutboxConfig:
    """Local batching and maximum age of a journalled write at replay."""

    enabled: bool = False
    batch: int = 500
    max_age_days: int = 30
    max_skew_seconds: int = 300

    def __post_init__(self) -> None:
        _check_bool("outbox", "enabled", self.enabled)
        _check_positive("outbox", self, "batch", "max_age_days")
        if type(self.max_skew_seconds) is not int or self.max_skew_seconds < 0:
            raise ConfigError("outbox.max_skew_seconds must be a non-negative integer")


@dataclass(frozen=True, slots=True)
class SlicesConfig:
    """The server's workspace budget and validity period for each pull."""

    max_items: int = 20_000
    max_bytes: int = 200_000_000
    ttl_days: int = 7
    max_non_workspace_items: int | None = None

    def __post_init__(self) -> None:
        _check_positive("slices", self, "max_items", "max_bytes", "ttl_days")
        _check_optional_positive("slices", self, "max_non_workspace_items")


@dataclass(frozen=True, slots=True)
class LocalConfig:
    """Enable an embedded local cache refreshed from a server."""

    enabled: bool = False

    def __post_init__(self) -> None:
        _check_bool("local", "enabled", self.enabled)


@dataclass(frozen=True, slots=True)
class CurationConfig:
    """Review thresholds and publication safeguards for the curated layer."""

    enabled: bool = False
    promote_at: float = 1.01
    review_at: float = 0.4
    reopen_delta: float = 0.1
    direct_writes: bool = False
    max_auto_per_agent_per_day: int = 50
    redact: Callable[[str], str] | None = None
    max_review_per_agent_per_day: int = 50
    redact_version: str = "1"

    def __post_init__(self) -> None:
        _check_bool("curation", "enabled", self.enabled)
        _check_bool("curation", "direct_writes", self.direct_writes)
        _unit_float("curation", self, "review_at", "reopen_delta")
        if not self.reopen_delta:
            raise ConfigError("curation.reopen_delta must be positive")
        if (isinstance(self.promote_at, bool) or not isinstance(self.promote_at, (int, float))
                or not math.isfinite(self.promote_at) or self.promote_at < self.review_at):
            raise ConfigError("curation.promote_at must be finite and at least curation.review_at")
        for name in ("max_auto_per_agent_per_day", "max_review_per_agent_per_day"):
            cap = getattr(self, name)
            if type(cap) is not int or cap < 0:
                raise ConfigError(f"curation.{name} must be a non-negative integer")
        if self.redact is not None and not callable(self.redact):
            raise ConfigError("curation.redact must be callable or None")
        if not isinstance(self.redact_version, str) or not self.redact_version.strip():
            raise ConfigError("curation.redact_version must be a non-empty string")


@dataclass(frozen=True, slots=True)
class MemoryConfig:
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    long_term: LongTermConfig = field(default_factory=LongTermConfig)
    context: ContextConfig = field(default_factory=ContextConfig)
    forget: ForgetConfig = field(default_factory=ForgetConfig)
    flush: FlushConfig = field(default_factory=FlushConfig)
    distill: DistillConfig = field(default_factory=DistillConfig)
    extract: ExtractConfig = field(default_factory=ExtractConfig)
    resolve: ResolveConfig = field(default_factory=ResolveConfig)
    reconcile: ReconcileConfig = field(default_factory=ReconcileConfig)
    summarize: SummarizeConfig = field(default_factory=SummarizeConfig)
    communities: CommunitiesConfig = field(default_factory=CommunitiesConfig)
    learn: LearnConfig = field(default_factory=LearnConfig)
    procedures: ProceduresConfig = field(default_factory=ProceduresConfig)
    analytics: AnalyticsConfig = field(default_factory=AnalyticsConfig)
    salience: SalienceConfig = field(default_factory=SalienceConfig)
    structural: StructuralConfig = field(default_factory=StructuralConfig)
    path_embeddings: PathEmbeddingsConfig = field(default_factory=PathEmbeddingsConfig)
    link_prediction: LinkPredictionConfig = field(default_factory=LinkPredictionConfig)
    betweenness: BetweennessConfig = field(default_factory=BetweennessConfig)
    retention: RetentionConfig = field(default_factory=RetentionConfig)
    outcome: OutcomeConfig = field(default_factory=OutcomeConfig)  # ADR 0144

    curation: CurationConfig = field(default_factory=CurationConfig)
    agents: AgentsConfig = field(default_factory=AgentsConfig)
    skills: SkillsConfig = field(default_factory=SkillsConfig)
    runs: RunsConfig = field(default_factory=RunsConfig)
    outbox: OutboxConfig = field(default_factory=OutboxConfig)
    slices: SlicesConfig = field(default_factory=SlicesConfig)
    local: LocalConfig = field(default_factory=LocalConfig)

    def __post_init__(self) -> None:
        if (self.curation.enabled or self.curation.direct_writes) and not self.agents.enabled:
            raise ConfigError("curation.enabled and curation.direct_writes require agents.enabled")
        if self.outcome.runs and not self.agents.enabled:
            raise ConfigError("outcome.runs requires agents.enabled")
        if self.local.enabled and not self.agents.enabled:
            raise ConfigError("local.enabled requires agents.enabled")

    def to_dict(self) -> dict[str, Any]:
        """Every value under its dotted name."""
        flat: dict[str, Any] = {}
        # A caller's hook can own uncopyable resources. Preserve its identity.
        for section in fields(self):
            values = getattr(self, section.name)
            for option in fields(values):
                flat[f"{section.name}.{option.name}"] = getattr(values, option.name)
        return flat

    def with_values(self, changes: Mapping[str, Any]) -> MemoryConfig:
        """A copy with the named values changed, e.g. {"search.vector": False}."""
        sections: dict[str, dict[str, Any]] = {}
        for dotted, value in changes.items():
            section, _, name = dotted.partition(".")
            current = getattr(self, section, None) if section in _SECTIONS else None
            if not is_dataclass(current) or name not in {f.name for f in fields(current)}:
                raise ConfigError(f"unknown configuration value {dotted!r}")
            sections.setdefault(section, {})[name] = value
        return replace(self, **{s: replace(getattr(self, s), **v) for s, v in sections.items()})


_SECTIONS = frozenset(f.name for f in fields(MemoryConfig))
