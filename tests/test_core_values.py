"""Scope, MemoryConfig, errors and the two checks. No database needed."""

from __future__ import annotations

import math

import pytest

from neo4j_agent_memory import (
    AgentMemoryError,
    ConfigError,
    ContextConfig,
    EmbeddingConfig,
    EmbeddingLengthError,
    EmbeddingMismatchError,
    MemoryConfig,
    SchemaError,
    Scope,
    SearchConfig,
    UpgradeRequiredError,
)
from neo4j_agent_memory.checks import EMBEDDING_PROPERTIES, check_embedding, check_embeddings, sanitise_fulltext

# --- Scope -------------------------------------------------------------------------


def test_scope_params_use_stored_names_and_shared_is_null():
    assert Scope("u1", conversation_id="c1").params() == {
        "userId": "u1", "conversationId": "c1", "workspaceId": None,
    }
    shared = Scope("")
    assert shared.shared and shared.params()["userId"] is None
    assert not Scope("u1").shared


def test_scope_is_immutable_and_hashable():
    scope = Scope("u1", conversation_id="c1", workspace_id="w1")
    with pytest.raises(AttributeError):
        scope.user_id = "u2"
    assert {scope: 1}[Scope("u1", conversation_id="c1", workspace_id="w1")] == 1


def test_scope_has_no_namespace():
    with pytest.raises(TypeError, match="namespace"):
        Scope("u1", namespace="travel")


@pytest.mark.parametrize("kwargs", [dict(user_id=None), dict(user_id=3)])
def test_scope_requires_a_string_user(kwargs):
    with pytest.raises(TypeError):
        Scope(**kwargs)


@pytest.mark.parametrize("field", ["conversation_id", "workspace_id"])
def test_scope_refuses_empty_optional_ids(field):
    with pytest.raises(ValueError):
        Scope("u1", **{field: ""})


# --- MemoryConfig ------------------------------------------------------------------


def test_config_values_have_dotted_names():
    flat = MemoryConfig().to_dict()
    assert flat == {
        "agents.enabled": False,
        "local.enabled": False,
        "outbox.enabled": False,
        "outbox.batch": 500,
        "outbox.max_age_days": 30,
        "outbox.max_skew_seconds": 300,
        "slices.max_items": 20_000,
        "slices.max_bytes": 200_000_000,
        "slices.ttl_days": 7,
        "slices.max_non_workspace_items": None,
        "curation.enabled": False,
        "curation.direct_writes": False,
        "curation.review_at": 0.4,
        "curation.promote_at": 1.01,
        "curation.reopen_delta": 0.1,
        "curation.max_auto_per_agent_per_day": 50,
        "curation.max_review_per_agent_per_day": 50,
        "curation.redact": None,
        "curation.redact_version": "1",
        "skills.coverage_min": 0.6,
        "agents.max_items_per_day": None,
        "embedding.model": None,
        "embedding.dimensions": 1536,
        "embedding.max_input_bytes": 8000,
        "embedding.timeout_seconds": None,
        "search.vector": True,
        "search.fulltext": True,
        "search.fulltext_overfetch": 10,
        "search.exclude_superseded": False,
        "long_term.allowed_relations": (
            "WORKS_AT", "FOUNDED_BY", "LIVES_IN", "LOCATED_IN", "MEMBER_OF", "SUBSIDIARY_OF", "PARTICIPATED_IN", "KNOWS",
        ),
        # Every default reproduces the plain top 20 messages, whole.
        "context.assemble": False,
        "context.fusion": "interleave",
        "context.rrf_k": 60,
        "context.leg_depth": 20,
        "context.fulltext_weight": 1.0,
        "context.max_items": 20,
        "context.token_budget": None,
        "context.whole_top": 0,
        "context.user_excerpt_chars": None,
        "context.assistant_excerpt_chars": None,
        # The Timeline section and session labels, and the Guidance section (ADR 0065), are off.
        "context.timeline": False,
        "context.timeline_pool": 200,
        "context.timeline_per_session": 3,
        "context.timeline_chars": 300,
        "context.timeline_share": 0.25,
        "context.timeline_floor": 0.85,
        "context.session_labels": False,
        "context.guidance": False,
        "context.guidance_disagreement": True,
        "context.guidance_compose": False,
        # The sections over statements and entities (step 2 of ADR 0074): every one off.
        "context.instructions": False,
        "context.instructions_kinds": ("instruction", "preference"),
        "context.instructions_max": 20,
        "context.instructions_share": 0.1,
        "context.skills": None,
        "context.skills_share": 0.2,
        "context.skills_max": 3,
        "context.statements": False,
        "context.statements_depth": 20,
        "context.statements_max": 10,
        "context.statements_share": 0.3,
        "context.statements_replace_excerpts": False,
        "context.entities": False,
        "context.entities_max": 5,
        "context.entities_from_hits": 5,
        "context.entity_relations": 5,
        "context.entity_facts": 5,
        "context.entities_share": 0.15,
        "context.entity_leg": False,
        "context.entity_leg_weight": 1.0,
        "context.statements_superseded": "show",
        "context.instructions_superseded": "show",
        "context.contradictions": False,
        "context.contradictions_max": 5,
        "context.contradictions_share": 0.1,
        "context.outline": False,
        "context.outline_when": "spread",
        "context.outline_share": 0.2,
        "context.outline_detail_share": 0.0,
        "context.outline_max": 6,
        "context.outline_kinds": ("recurring", "period", "conversation", "observation"),
        "context.outline_probe": 10,
        "context.outline_spread": 3,
        "context.outline_leg": False,
        "context.outline_leg_weight": 1.0,
        # Community retrieval and graph-expansion ranking: every leg and section off.
        "context.community_leg": False,
        "context.community_leg_weight": 1.0,
        "context.community_from_hits": 5,
        "context.community_members": 10,
        "context.communities": False,
        "context.communities_route": "dispersion",
        "context.communities_max": 3,
        "context.communities_share": 0.15,
        "context.communities_pool": 10,
        "context.communities_broad_min": 3,
        "context.communities_broad_share": 0.5,
        "context.expansion_min_entities": 2,
        "context.expansion_from_hits": 3,
        "context.spread_leg": False,
        "context.spread_leg_weight": 1.0,
        "context.spread_decay": 0.5,
        "context.spread_neighbours": 20,
        "context.spread_max_links": 500,
        "context.pagerank_leg": False,
        "context.pagerank_leg_weight": 1.0,
        "context.pagerank_damping": 0.85,
        "context.pagerank_iterations": 20,
        # The Traces section: off.
        "context.traces": False,
        "context.traces_max": 3,
        "context.traces_pool": 20,
        "context.traces_share": 0.3,
        "context.traces_steps": 6,
        "context.traces_chars": 700,
        "context.traces_failed": "warn",
        "context.traces_warnings": 1,
        "context.traces_dedupe": True,
        # The read-side fixes: each off by default.
        "context.entities_superseded": "show",
        "context.anchor_names": False,
        "context.instructions_complete": False,
        # Whole-user forget is batched; conversation forget and delete_message keep one transaction.
        "forget.batch_nodes": 10000,
        # The write path: every stage off.
        "flush.concurrency": 8,
        "flush.batch_windows": 32,
        "flush.attempts": 2,
        "flush.max_failures": 3,
        "flush.max_passes": 10,
        "flush.max_model_calls": None,
        "flush.max_input_tokens": None,
        "flush.deadline_seconds": None,
        "flush.call_timeout_seconds": None,
        "flush.lease_seconds": 300,
        "distill.enabled": False,
        "distill.model": None,
        "distill.prompt": "distill-v1",
        "distill.roles": ("user",),
        "distill.window_size": 12,
        "distill.overlap": 2,
        "distill.window_chars": 24000,
        "distill.context_chars": 400,
        "distill.max_message_chars": 4000,
        "distill.skip_trivial": False,
        "distill.kinds": ("fact", "preference", "instruction", "decision"),
        "distill.max_items": 60,
        "distill.max_statement_chars": 400,
        "extract.enabled": False,
        "extract.model": None,
        "extract.prompt": "extract-v1",
        "extract.schema": None,
        "extract.entity_types": ("person", "organization", "location", "event", "object", "concept"),
        "extract.graphrag_prompt": "core",
        "extract.graphrag_structured_output": False,
        "extract.graphrag_salvage": False,
        "extract.roles": ("user",),
        "extract.window_size": 12,
        "extract.overlap": 2,
        "extract.window_chars": 24000,
        "extract.context_chars": 400,
        "extract.max_message_chars": 4000,
        "extract.skip_trivial": False,
        "extract.max_entities": 40,
        "extract.max_relations": 40,
        "extract.properties": False,
        "extract.max_properties": 80,
        "extract.key_scope": "user",  # conversation keys (ADR 0154)
        "resolve.enabled": False,
        "resolve.auto_merge": 0.92,
        "resolve.review": 0.78,
        "resolve.fuzzy_min": 0.5,
        "resolve.semantic_min": 0.55,
        "resolve.embedding_weight": 0.6,
        "resolve.candidates": 25,
        "resolve.min_fuzzy_chars": 5,
        "resolve.judge": False,
        "resolve.model": None,
        "resolve.prompt": "judge-v2",  # ADR 0121
        "resolve.judge_threshold": 0.8,
        "resolve.judge_excerpts": 3,
        "resolve.properties": False,
        "resolve.identifying": ("date_of_birth", "country", "date", "place"),  # ADR 0122: headquarters descriptive
        "resolve.identifying_weight": 0.10,
        "resolve.descriptive_weight": 0.03,
        "resolve.same_name_prompt": "same-name-v1",  # ADR 0154
        "resolve.same_name_reopen": 2,
        # Resolution's graph-analytics parts, each off.
        "resolve.structure": False,
        "resolve.structure_dimension": 64,
        "resolve.structure_seed": 42,
        "resolve.structure_property_ratio": 0.5,
        "resolve.structure_floor": 0.5,
        "resolve.structure_weight": 0.1,
        "resolve.structure_merge": None,
        "resolve.structure_rerun_fraction": 0.1,
        "resolve.clusters": False,
        "resolve.cluster_max_size": 6,
        "resolve.structure_pairs": 100,
        "resolve.node_similarity": False,
        "resolve.node_similarity_cutoff": 0.3,
        "resolve.node_similarity_top_k": 5,
        "resolve.node_similarity_degree_cutoff": 2,
        "resolve.node_similarity_weight": 0.15,
        "reconcile.enabled": False,
        "reconcile.model": None,
        "reconcile.prompt": "reconcile-v1",
        "reconcile.judge": True,
        "reconcile.candidates": "vector",
        "reconcile.pool": 20,
        "reconcile.similarity_floor": 0.8,
        "reconcile.slot_candidates": 3,
        "reconcile.kind_candidates": 0,  # the same-kind lane, off (F14 of 2026-11-30)
        "reconcile.exclude_same_conversation": False,  # the conversation filter's default
        "reconcile.max_candidates": 5,
        "reconcile.judge_pairs": 12,
        "reconcile.batch_statements": 64,
        "reconcile.min_confidence": 0.5,
        "reconcile.close_threshold": 0.8,
        "reconcile.lasting_properties": ("date_of_birth",),
        "reconcile.changing_properties": ("employer", "home_location", "headquarters"),  # ADR 0122
        "reconcile.multi_valued_properties": ("website",),
        "reconcile.statement_chars": 400,
        "summarize.enabled": False,
        "summarize.model": None,
        "summarize.prompt": "summarize-v1",
        "summarize.levels": ("observation", "conversation"),
        "summarize.roles": ("user",),
        "summarize.stretch_targets": 20,
        "summarize.stretch_chars": 24000,
        "summarize.overlap": 2,
        "summarize.context_chars": 400,
        "summarize.max_message_chars": 2000,
        "summarize.min_open_targets": 1,
        "summarize.reflect_min_observations": 2,
        "summarize.period_conversations": 6,
        "summarize.min_conversations": 2,
        "summarize.input_chars": 1500,
        "summarize.reflect_max_inputs": 30,
        "summarize.recurring_max_periods": 40,
        "summarize.max_summary_chars": 1500,
        # Entity communities and their summaries: both steps off.
        "communities.enabled": False,
        "communities.algorithm": "leiden",
        "communities.seed": 42,
        "communities.gamma": 1.0,
        "communities.theta": 0.01,
        "communities.max_levels": 10,
        "communities.max_iterations": 10,
        "communities.relation_weight": 1.0,
        "communities.mention_weight": 1.0,
        "communities.statement_weight": 1.0,
        "communities.max_mentions": 25,
        "communities.min_size": 2,
        "communities.rerun_fraction": 0.1,
        "communities.summaries": False,
        "communities.model": None,
        "communities.prompt": "community-summary-v2",
        "communities.summary_min_size": 3,
        "communities.summary_members": 20,
        "communities.summary_relations": 30,
        "communities.summary_facts": 40,
        "communities.summary_input_chars": 12000,
        "communities.summary_max_chars": 1000,
        # Procedural and decision memory (ADR 0097): learn off, recall not used.
        "learn.enabled": False,
        "learn.model": None,
        "learn.prompt": "skills-v1",
        "learn.grouping": "signature",
        "learn.tool_overlap": 0.5,
        "learn.task_similarity": 0.0,
        "learn.max_group_traces": 6,
        "learn.min_traces": 1,
        "learn.trace_chars": 6000,
        "learn.tool_result_chars": 800,
        "learn.failed": "anti_patterns",
        "learn.rules": False,
        "learn.trusted_texts": 3,
        "learn.trusted_chars": 4000,
        "learn.refresh_after": 3,
        "learn.max_steps": 8,
        "learn.max_components": 6,
        "learn.max_rules": 8,
        "learn.decisions": False,
        "learn.max_decisions": 12,
        "learn.precedent_similarity": 0.8,
        "learn.grounding": False,
        "learn.retire_min_later": 3,
        "learn.retire_below": 0.5,
        "learn.tool_failures": 3,
        "learn.judged_outcomes": False,  # ADR 0153: off by default
        "learn.linear_history": True,  # ADR 0108: the fixes are the defaults
        "learn.later_runs": "leader",
        # Graph Data Science grouping, read only with learn.grouping "gds".
        "learn.gds_top_k": 5,
        "learn.gds_similarity_cutoff": 0.5,
        "learn.gds_task_weight": 1.0,
        "learn.gds_tool_weight": 1.0,
        "learn.gds_gamma": 1.0,
        "learn.gds_seed": 42,
        "procedures.recall": False,
        "procedures.recall_traces": False,  # ADR 0143: optional trace recall
        "procedures.slots": ("procedure", "rule", "anti_pattern"),
        "procedures.char_budget": 800,
        "procedures.pool": 10,
        "procedures.rrf_k": 60,
        "procedures.evidence": False,
        # The graph-analytics values: the GDS bounds, salience, paths and structural
        # embeddings, every switch off.
        "analytics.timeout_seconds": 300.0,
        "analytics.query_timeout_seconds": 10.0,
        "analytics.grace_seconds": 5.0,
        "analytics.stale_projection_seconds": 3600.0,
        "salience.enabled": False,
        "salience.method": "degree",
        "salience.damping": 0.85,
        "salience.iterations": 20,
        "salience.rerun_fraction": 0.1,
        "structural.enabled": False,
        "structural.algorithm": "fastrp",
        "structural.dimension": 128,
        "structural.seed": 42,
        "structural.text_features": True,
        "structural.property_ratio": 0.5,
        "structural.iteration_weights": (0.0, 1.0, 1.0),
        "structural.normalization_strength": 0.0,
        "structural.walk_length": 20,
        "structural.walks_per_node": 10,
        "structural.window_size": 10,
        "structural.node2vec_iterations": 1,
        "structural.hashgnn_iterations": 3,
        "structural.embedding_density": 128,
        "structural.binarize_dimension": 256,
        "structural.neighbours": 5,
        "structural.similarity_cutoff": 0.5,
        "structural.max_nodes": 30000,
        "structural.rerun_fraction": 0.1,
        "context.salience": False,
        "context.salience_weight": 0.25,
        "context.paths": False,
        "context.paths_max_anchors": 4,
        "context.paths_max_hops": 3,
        "context.paths_per_pair": 2,
        "context.paths_pool": 25,
        "context.paths_max": 6,
        "context.paths_share": 0.1,
        "context.structural_leg": False,
        "context.structural_leg_weight": 1.0,
        "context.structural_from_hits": 5,
        "context.structural_feature": False,
        "context.structural_feature_weight": 0.25,
        "path_embeddings.enabled": False,
        "path_embeddings.method": "random_walk",
        "path_embeddings.walks_per_entity": 2,
        "path_embeddings.walk_length": 4,
        "path_embeddings.seed": 42,
        "path_embeddings.max_hops": 3,
        "path_embeddings.max_paths": 300,
        "path_embeddings.max_per_entity": 20,
        "path_embeddings.text_chars": 600,
        "path_embeddings.rerun_fraction": 0.1,
        "context.path_leg": False,
        "context.path_leg_weight": 1.0,
        "context.path_min_anchors": 2,
        "context.path_top": 5,
        "context.excerpts_share": 0.0,
        # Retention: every value off or inert.
        "search.exclude_archived": False,
        "search.archived_overfetch": 2,
        # ADRs 0229 and 0245: one fetch unless a ceiling is set; queries cut at 1,024 terms.
        "search.fulltext_max_fetch": None,
        "search.vector_max_fetch": None,
        "search.fulltext_max_terms": 1024,
        "context.retention": "ignore",
        "context.retention_demote_factor": 0.9,
        "context.retention_overfetch": 2,
        "context.recency": False,
        "context.recency_weight": 0.25,
        "context.recency_half_life_days": 30.0,
        "context.recency_reference": "history",
        "retention.enabled": False,
        "retention.by_age": False,
        "retention.by_relevance": False,
        "retention.kinds": ("message", "statement", "observation"),
        "retention.reference": "history",
        "retention.demote_after_days": 90.0,
        "retention.archive_after_days": 365.0,
        "retention.superseded_archive_after_days": 30.0,
        "retention.relevance_rules": ("superseded", "covered_observation"),  # ADR 0112
        "retention.salience_floor": 0.0,
        "retention.relevance_min_age_days": 7.0,
        "retention.min_reads": 100,
        "retention.record_retrievals": False,
        "retention.buffer_ids": 20000,
        "retention.batch_rows": 5000,
        # Row 21 (21-gds-experiments.md parts A and B), each off.
        "context.spread_suggested": False,
        "context.betweenness_feature": False,
        "context.betweenness_weight": 0.25,
        "link_prediction.enabled": False,
        "link_prediction.dimension": 64,
        "link_prediction.seed": 42,
        "link_prediction.top_k": 5,
        "link_prediction.similarity_cutoff": 0.8,
        "link_prediction.min_common": 1,
        "link_prediction.max_per_entity": 3,
        "link_prediction.max_suggestions": 200,
        "link_prediction.rerun_fraction": 0.1,
        "betweenness.enabled": False,
        "betweenness.sampling_size": None,
        "betweenness.sampling_seed": 42,
        "betweenness.rerun_fraction": 0.1,
        # The outcome scorer (ADR 0144), both switches off.
        "outcome.enabled": False,
        "outcome.model": None,
        "outcome.prompt": "outcome-v1",
        "outcome.conversations": False,
        "outcome.runs": False,
        "outcome.criteria_prompt": "outcome-criteria-v1",
        "runs.daily_window": 3,
        "runs.empty_answer_keys": ("found", "error"),
        "outcome.roles": ("user", "assistant", "tool"),
        "outcome.min_messages": 2,
        "outcome.rejudge_growth": 0.5,
        "outcome.input_chars": 24000,
        "outcome.max_message_chars": 2000,
        "outcome.max_reason_chars": 300,
        "outcome.max_items": 1000,
        "context.timeline_outcomes": False,  # ADR 0147
    }


def test_config_with_values_changes_only_what_is_named():
    base = MemoryConfig()
    changed = base.with_values({"search.vector": False, "embedding.dimensions": 384})
    assert changed.search == SearchConfig(vector=False) and changed.embedding == EmbeddingConfig(dimensions=384)
    assert base == MemoryConfig()  # frozen; the original is untouched


def test_curation_and_slice_settings_round_trip():
    defaults = MemoryConfig()
    choices = {"curation.redact_version": "policy-2", "slices.max_non_workspace_items": 100}
    changed = defaults.with_values(choices)
    assert changed.to_dict() == defaults.to_dict() | choices
    assert defaults.with_values(changed.to_dict()) == changed
    assert changed.with_values(defaults.to_dict()) == defaults


@pytest.mark.parametrize("name", ["search.nope", "nope.vector", "search", "to_dict.x"])
def test_config_refuses_unknown_names(name):
    with pytest.raises(ConfigError, match="unknown"):
        MemoryConfig().with_values({name: 1})


@pytest.mark.parametrize(
    "build",
    [
        lambda: EmbeddingConfig(dimensions=0),
        lambda: EmbeddingConfig(dimensions="8"),
        lambda: EmbeddingConfig(dimensions=True),  # bool is an int subclass; True would size indexes to 1
        lambda: SearchConfig(fulltext_overfetch=0),
        lambda: SearchConfig(fulltext_overfetch=True),
        lambda: SearchConfig(fulltext_max_fetch=0),
        lambda: SearchConfig(fulltext_max_fetch=True),
        lambda: SearchConfig(fulltext_max_fetch=10.0),
        lambda: SearchConfig(vector_max_fetch=0),
        lambda: SearchConfig(vector_max_fetch=True),
        lambda: SearchConfig(vector_max_fetch=10.0),
        lambda: SearchConfig(fulltext_max_terms=0),
        lambda: SearchConfig(fulltext_max_terms=None),
        lambda: SearchConfig(fulltext_max_terms=False),
        lambda: SearchConfig(fulltext_max_terms=1025),
        lambda: EmbeddingConfig(max_input_bytes=0),
        lambda: EmbeddingConfig(max_input_bytes=-1),
        lambda: EmbeddingConfig(max_input_bytes=True),
        lambda: EmbeddingConfig(max_input_bytes="8000"),
        lambda: EmbeddingConfig(max_input_bytes=8000.0),
        lambda: MemoryConfig().with_values({"embedding.max_input_bytes": 0}),
        lambda: ContextConfig(fusion="sum"),
        lambda: ContextConfig(rrf_k=0),
        lambda: ContextConfig(leg_depth=True),
        lambda: ContextConfig(leg_depth=None),
        lambda: ContextConfig(max_items=0),
        lambda: ContextConfig(token_budget=-5),
        lambda: ContextConfig(token_budget=9000.0),
        lambda: ContextConfig(whole_top=-1),
        lambda: ContextConfig(user_excerpt_chars=0),
        lambda: ContextConfig(assistant_excerpt_chars="1200"),
        lambda: ContextConfig(fulltext_weight=-0.5),
        lambda: ContextConfig(fulltext_weight=float("inf")),
        lambda: ContextConfig(fulltext_weight=True),
        lambda: ContextConfig(assemble="yes"),
        lambda: ContextConfig(timeline=1),
        lambda: ContextConfig(session_labels="no"),
        lambda: ContextConfig(guidance=None),
        lambda: ContextConfig(guidance_disagreement="no"),
        lambda: ContextConfig(guidance_compose="no"),
        lambda: ContextConfig(timeline_pool=0),
        lambda: ContextConfig(timeline_per_session=True),
        lambda: ContextConfig(timeline_chars=None),
        lambda: ContextConfig(timeline_share=0),
        lambda: ContextConfig(timeline_share=1.5),
        lambda: ContextConfig(timeline_share=True),
        lambda: ContextConfig(timeline_floor=-0.1),
        lambda: ContextConfig(timeline_floor=1.01),
        lambda: ContextConfig(timeline_floor="0.85"),
        lambda: MemoryConfig().with_values({"context.fusion": "RRF"}),
        # The sections over statements and entities.
        lambda: ContextConfig(instructions="yes"),
        lambda: ContextConfig(statements=1),
        lambda: ContextConfig(entities=None),
        lambda: ContextConfig(entity_leg="on"),
        lambda: ContextConfig(statements_replace_excerpts=0),
        lambda: ContextConfig(instructions_kinds=()),
        lambda: ContextConfig(instructions_kinds=("fact",)),
        lambda: ContextConfig(instructions_kinds=("preference", "preference")),
        lambda: ContextConfig(instructions_kinds="preference"),
        lambda: ContextConfig(instructions_max=0),
        lambda: ContextConfig(skills=1),
        lambda: ContextConfig(skills_max=0),
        lambda: ContextConfig(skills_share=0),
        lambda: ContextConfig(skills_share=True),
        lambda: ContextConfig(skills_share=1.1),
        lambda: ContextConfig(statements_depth=True),
        lambda: ContextConfig(statements_max=None),
        lambda: ContextConfig(entities_max=0),
        lambda: ContextConfig(entities_from_hits=-1),
        lambda: ContextConfig(entity_relations=1.5),
        lambda: ContextConfig(entity_facts=0),
        lambda: ContextConfig(instructions_share=0),
        lambda: ContextConfig(statements_share=1.2),
        lambda: ContextConfig(entities_share=True),
        lambda: ContextConfig(entity_leg_weight=-1),
        lambda: ContextConfig(entity_leg_weight=float("inf")),
    ],
)
def test_config_refuses_invalid_values(build):
    with pytest.raises(ConfigError):
        build()


def test_context_values_take_the_candidate_settings():
    changed = MemoryConfig().with_values({
        "context.assemble": True, "context.fusion": "rrf", "context.leg_depth": 50, "context.token_budget": 9000,
        "context.max_items": None, "context.whole_top": 4, "context.assistant_excerpt_chars": 1200,
        "context.user_excerpt_chars": 2000, "context.fulltext_weight": 0,
    })
    assert changed.context.fusion == "rrf" and changed.context.max_items is None
    # A weight given as an integer is the same configuration as the same weight as a float.
    assert changed.context.fulltext_weight == 0.0 and isinstance(changed.context.fulltext_weight, float)
    assert MemoryConfig().with_values({"context.fulltext_weight": 1}) == MemoryConfig()


def test_timeline_shares_and_floors_are_floats_whatever_they_are_given_as():
    config = ContextConfig(timeline_share=1, timeline_floor=0)
    assert config.timeline_share == 1.0 and isinstance(config.timeline_share, float)
    assert config.timeline_floor == 0.0 and isinstance(config.timeline_floor, float)
    assert MemoryConfig().with_values({"context.timeline_floor": 0.85}) == MemoryConfig()


def test_the_embedding_input_limit_may_be_switched_off():
    assert EmbeddingConfig().max_input_bytes == 8000
    assert MemoryConfig().with_values({"embedding.max_input_bytes": None}).embedding.max_input_bytes is None
    assert EmbeddingConfig(max_input_bytes=1).max_input_bytes == 1


# --- Errors ------------------------------------------------------------------------


def test_error_hierarchy():
    assert issubclass(UpgradeRequiredError, SchemaError) and issubclass(EmbeddingMismatchError, SchemaError)
    assert issubclass(SchemaError, AgentMemoryError) and issubclass(EmbeddingLengthError, ValueError)
    error = UpgradeRequiredError("The store is at schema version 0", "migrate()")
    assert (error.found, error.required) == ("The store is at schema version 0", "migrate()")
    assert "Needed: migrate()" in str(error)


# --- Embedding length --------------------------------------------------------------


def test_embedding_properties_come_from_the_vector_indexes():
    assert EMBEDDING_PROPERTIES == {"embedding", "nameEmbedding", "taskEmbedding"}


def test_a_right_length_embedding_passes_as_floats():
    assert check_embedding([1, 0, 0, 0], 4) == [1.0, 0.0, 0.0, 0.0]
    assert check_embedding((0.5,) * 4, 4) == [0.5] * 4


@pytest.mark.parametrize(
    "bad",
    [
        [0.1, 0.2, 0.3],
        [0.1] * 5,
        [],
        None,
        "abcd",
        [0.1, math.nan, 0.1, 0.1],
        [math.inf] * 4,
        # Malformed values raise the library's error, not a bare ValueError or TypeError.
        {"a": 1, "b": 2, "c": 3, "d": 4},
        {"1": 1, "2": 2, "3": 3, "4": 4},  # a mapping's keys are not an embedding, even when numeric
        {0.1, 0.2, 0.3, 0.4},  # a set has no order
        0.5,
        ["a", "b", "c", "d"],
        [[0.1], [0.2], [0.3], [0.4]],
    ],
)
def test_a_wrong_embedding_is_refused(bad):
    with pytest.raises(EmbeddingLengthError):
        check_embedding(bad, 4)


def test_check_embeddings_finds_every_embedding_in_a_write():
    good = {"rows": [{"id": "m1", "props": {"embedding": [0.0] * 4, "content": "x"}}], "nameEmbedding": [1.0] * 4}
    check_embeddings(good, 4)
    check_embeddings({"rows": [{"props": {"embedding": None}}]}, 4)  # removing an embedding is fine
    nested_bad = {"rows": [{"id": "m1", "props": {"embedding": [0.0] * 4}}, {"id": "m2", "props": {"taskEmbedding": [0.0] * 3}}]}
    with pytest.raises(EmbeddingLengthError, match="3 dimensions"):
        check_embeddings(nested_bad, 4)
    with pytest.raises(EmbeddingLengthError):
        check_embeddings({"embedding": [0.0] * 8}, 4)


# --- Fulltext sanitiser -----------------------------------------------------------------------

SANITISED = [
    ("what's my budget?", "what s my budget"),
    ('budget "6,200"', "budget 6 200"),
    ("C++ (templates)", "c templates"),
    ("user:admin", "user admin"),
    ("+budget -car", "budget car"),
    ("budget AND", "budget and"),
    ("foo~", "foo"),
    ("[bracket]", "bracket"),
    ("budget/plan", "budget plan"),
    ("back\\slash", "back slash"),
    ("wild*card", "wild card"),
    ("", ""),
    ("  ?!  ", ""),
    ("NOT this OR that", "not this or that"),
    ("Café Zürich 2026", "café zürich 2026"),
]


@pytest.mark.parametrize("raw, clean", SANITISED)
def test_sanitise_fulltext(raw, clean):
    assert sanitise_fulltext(raw) == clean


def test_a_row_missing_a_column_raises_instead_of_defaulting():
    from datetime import datetime, timezone

    from neo4j_agent_memory.models import Fact

    row = {"id": "f", "identifier": None, "rev": None, "subject": "s", "predicate": "p", "object": "o", "text": "t",
           "saidAt": datetime(2026, 1, 1, tzinfo=timezone.utc), "userId": "u", "conversationId": None}
    assert Fact.from_row(row).conversation_id is None  # a null column is fine
    del row["conversationId"]
    with pytest.raises(KeyError, match="conversationId"):
        Fact.from_row(row)


def test_section_values_normalise_as_a_loaded_configuration_gives_them():
    loaded = MemoryConfig().with_values({"context.instructions_kinds": ["instruction", "preference"],
                                         "context.entity_leg_weight": 1})
    assert loaded == MemoryConfig()
    assert MemoryConfig().with_values({"context.instructions_kinds": ["preference"]}).context.instructions_kinds == ("preference",)
    assert MemoryConfig().with_values({"context.statements_share": 1}).context.statements_share == 1.0


@pytest.mark.parametrize("dotted, value", [
    ("communities.enabled", 1), ("communities.algorithm", "louvain"), ("communities.gamma", 0), ("communities.seed", 1.5),
    ("communities.min_size", 0), ("communities.rerun_fraction", 1.5), ("communities.prompt", "other"),
    ("context.communities_route", "words"), ("context.communities_share", 0), ("context.pagerank_damping", 1.0),
    ("context.expansion_from_hits", -1), ("context.spread_leg_weight", -1), ("context.community_leg", "yes"),
])
def test_the_gds_values_are_validated(dotted, value):
    with pytest.raises(ConfigError, match=dotted.replace(".", r"\.")):
        MemoryConfig().with_values({dotted: value})


def test_the_three_community_weights_cannot_all_be_zero():
    with pytest.raises(ConfigError, match="at least one of relation_weight"):
        MemoryConfig().with_values({"communities.relation_weight": 0, "communities.mention_weight": 0,
                                    "communities.statement_weight": 0})
