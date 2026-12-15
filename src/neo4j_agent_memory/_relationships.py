"""Rows and persistence for entity relationships shared by local and explicit writes."""

from typing import Any, Mapping, Sequence

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.keys import RESERVED_RELATIONSHIP_PROPERTIES, relationship_id
from neo4j_agent_memory.schema.v1 import NAMS_FALLBACK_RELATION
from neo4j_agent_memory.scope import Scope


def copied_properties(properties: Mapping[str, Any]) -> dict[str, Any]:
    """Only caller fields move to the surviving entity through the property map."""
    return {k: v for k, v in properties.items() if k not in RESERVED_RELATIONSHIP_PROPERTIES}


def relationship_row(source: str, target: str, kind: str, predicate: str | None, method: str,
                     props: Mapping[str, Any], *, agent: str | None) -> dict[str, Any]:
    return {
        "sourceId": source, "targetId": target, "type": kind, "predicate": predicate,
        "id": relationship_id(source, kind, predicate, target), "method": method,
        **({"createdByAgent": agent} if agent is not None else {}), "props": props,
    }


def relationship_batch(scope: Scope, now, rows: Sequence[dict]) -> list[tuple[str, dict]]:
    typed, fallback = [], []
    for row in rows:
        (fallback if row["type"] == NAMS_FALLBACK_RELATION else typed).append(row)
    return [
        (statement, {**scope.params(), "now": now, "relationships": group})
        for statement, group in ((Q.RELATIONSHIPS_WRITE, typed), (Q.RELATED_TO_WRITE, fallback))
        if group
    ]
