"""Workspace inventory and resumable, bounded wipe."""

from __future__ import annotations

from typing import TYPE_CHECKING

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.errors import ConfigError, VisibilityError
from neo4j_agent_memory.models import Counts
from neo4j_agent_memory.schema import v1, v2
from neo4j_agent_memory.schema.erasure_records import ERASURE_PREFIX, PUBLICATION_PREFIX
from neo4j_agent_memory.scope import Scope, _SessionScope
from neo4j_agent_memory.spaces import check

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory


def _require(memory: Memory, scope: Scope, *permissions: str) -> None:
    if not memory.config.agents.enabled:
        raise ConfigError("workspace operations require agents.enabled")
    if isinstance(scope, _SessionScope):
        for permission in permissions:
            check(scope, permission, "org:")
    elif scope._wide != "workspace":
        raise VisibilityError("workspace scope required")


def _owned(node: str) -> str:
    return f"any(label IN labels({node}) WHERE label IN $owned)"


# Metadata owns edges but never contributes to node totals, even on a mixed node.
# The remaining labels follow the snapshot primary-label order.
_INVENTORY = (v1.META_LABEL, *Q.SNAPSHOT_LABELS, v2.GUARD_ABORT_LABEL)
_LABEL_COUNT = {label: f"MATCH (n:{label}) RETURN count(n) AS total" for label in _INVENTORY}
_LABEL_LINKS = {
    label: (
        f"MATCH (a:{label}) WITH a, any(l IN labels(a) WHERE l IN $earlier) AS duplicate "
        f"OPTIONAL MATCH (a)-[r]->(b) WHERE NOT duplicate AND {_owned('b')} "
        "RETURN count(r) AS edges, count(CASE WHEN duplicate THEN 1 END) AS duplicates, "
        "count(CASE WHEN duplicate AND a:PipelineMeta THEN 1 END) AS metadata"
    )
    for label in _INVENTORY
}


async def counts(memory: Memory, scope: Scope) -> Counts:
    _require(memory, scope, "share")
    labels: dict[str, int] = {}
    nodes = edges = 0
    for i, label in enumerate(_INVENTORY):
        [row] = await memory._read(_LABEL_COUNT[label], {})
        if not row["total"]:
            continue
        # Only the first matching label expands outgoing edges. A duplicate
        # contributes exactly one null row to the optional match.
        [links] = await memory._read(_LABEL_LINKS[label], {"earlier": list(_INVENTORY[:i]), "owned": list(_INVENTORY)})
        edges += links["edges"]
        if label != v1.META_LABEL:
            nodes += row["total"] - links["duplicates"]
            if total := row["total"] - links["metadata"]:
                labels[label] = total
    indexes = await v2.library_objects(memory.store)
    return Counts(nodes, edges, len(indexes), labels)


async def wipe(memory: Memory, scope: Scope, keep_workbench: bool) -> int:
    _require(memory, scope, "forget", "read")
    memory._writable()
    if type(keep_workbench) is not bool:
        raise TypeError("keep_workbench must be a bool")
    async with memory._flush_lock():
        return await clear(memory, keep_workbench)


_RETAIN = ("Tombstone", "Withdrawal")
_WORKBENCH = ("Agent", "CriteriaRevision", "Ontology", "OntologyRevision")
_WIPE_MATCH = {
    label: (
        f"MATCH (n:{label}) WHERE NOT any(l IN labels(n) WHERE l IN $keep OR "
        f"(l = 'PipelineMeta' AND (n.id IN ['schema','store'] OR n.id STARTS WITH '{ERASURE_PREFIX}' "
        f"OR n.id STARTS WITH '{PUBLICATION_PREFIX}{ERASURE_PREFIX}' OR n.id STARTS WITH 'evidence:'))) WITH n LIMIT $size "
    )
    for label in v2.LIBRARY_LABELS if label not in _RETAIN
}


async def clear(memory: Memory, keep_workbench: bool) -> int:
    """Common bounded deletion for wipe and reset. The caller holds the flush lock."""
    keep = [*_RETAIN, *_WORKBENCH] if keep_workbench else list(_RETAIN)
    size = memory.config.forget.batch_nodes or 10000
    params = {"keep": keep, "size": size}
    returning = getattr(memory.store, "_write_returning", None)
    deleted = 0
    for label, match in _WIPE_MATCH.items():
        if label in keep:
            continue
        delete = match + "DETACH DELETE n"
        while True:
            if returning is not None:
                await memory._prepare_write([(delete, params)])
                [row] = await returning(delete + " RETURN count(*) AS total", params)
            else:  # A third-party GraphStore may only support the four public methods.
                [row] = await memory._read(match + "RETURN count(n) AS total", params)
                if row["total"]:
                    await memory._write_metadata([(delete, params)])
            deleted += row["total"]
            if row["total"] < size:
                break
    await memory._write_metadata([(Q.WIPE_FINISH_ERASURES, {"now": memory._now()})])
    if memory._retrievals is not None:
        memory._retrievals.clear()
    if not keep_workbench:
        memory._retired_agents.clear()
    return deleted
