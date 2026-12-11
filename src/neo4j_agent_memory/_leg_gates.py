"""The context configuration's graph-leg gates, shared by planning and execution."""

from __future__ import annotations

from neo4j_agent_memory.config import ContextConfig


def graph_legs(config: ContextConfig) -> tuple[str, ...]:
    """The enabled graph search legs, in their execution and reporting order."""
    return tuple(leg for on, leg in (
        (config.community_leg, "community"),
        (config.spread_leg, "spread"),
        (config.pagerank_leg, "pagerank"),
        (config.structural_leg, "structural"),
        (config.path_leg, "path"),
    ) if on)


def feature_legs(config: ContextConfig) -> tuple[str, ...]:
    """The enabled graph feature legs, in their execution and reporting order."""
    return tuple(leg for on, leg in (
        (config.salience, "salience"),
        (config.structural_feature, "structural_feature"),
        (config.betweenness_feature, "betweenness"),
    ) if on)


def any_on(config: ContextConfig) -> bool:
    """Whether any graph search leg or the Communities section is enabled."""
    return bool(graph_legs(config)) or config.communities


def features_on(config: ContextConfig) -> bool:
    """Whether any graph feature leg is enabled."""
    return bool(feature_legs(config))
