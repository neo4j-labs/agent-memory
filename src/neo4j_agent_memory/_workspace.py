"""Workspace inventory and resumable, bounded wipe."""

from __future__ import annotations

from typing import TYPE_CHECKING

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.errors import ConfigError, VisibilityError
from neo4j_agent_memory.models import Counts
from neo4j_agent_memory.schema import v2
from neo4j_agent_memory.schema.erasure_records import ERASURE_PREFIX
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


async def counts(memory: Memory, scope: Scope) -> Counts:
    _require(memory, scope, "share")
    params = {"owned": list(v2.LIBRARY_LABELS)}
    rows = await memory._read(
        f"MATCH (n) WHERE NOT n:PipelineMeta AND {_owned('n')} "
        "RETURN labels(n) AS labels, count(*) AS total", params)
    labels: dict[str, int] = {}
    for row in rows:
        for name in row["labels"]:
            if name in v2.LIBRARY_LABELS:
                labels[name] = labels.get(name, 0) + row["total"]
    [edges] = await memory._read(
        f"MATCH (a)-[r]->(b) WHERE {_owned('a')} AND {_owned('b')} RETURN count(r) AS n", params)
    indexes = await v2.library_objects(memory.store)
    return Counts(sum(r["total"] for r in rows), edges["n"], len(indexes), labels)


async def wipe(memory: Memory, scope: Scope, keep_workbench: bool) -> int:
    _require(memory, scope, "forget", "read")
    memory._writable()
    if type(keep_workbench) is not bool:
        raise TypeError("keep_workbench must be a bool")
    async with memory._flush_lock():
        return await clear(memory, keep_workbench)


async def clear(memory: Memory, keep_workbench: bool) -> int:
    """Common bounded deletion for wipe and reset. The caller holds the flush lock."""
    keep = ["Tombstone", "Withdrawal"]
    if keep_workbench:
        keep.extend(("Agent", "CriteriaRevision", "Ontology", "OntologyRevision"))
    match = (
        f"MATCH (n) WHERE {_owned('n')} AND NOT any(label IN labels(n) WHERE label IN $keep) AND NOT "
        f"(n:PipelineMeta AND (n.id IN ['schema','store'] OR n.id STARTS WITH '{ERASURE_PREFIX}' "
        "OR n.id STARTS WITH 'evidence:')) WITH n LIMIT $size "
    )
    params = {"owned": list(v2.LIBRARY_LABELS), "keep": keep, "size": memory.config.forget.batch_nodes or 10000}
    deleted = 0
    while (batch := (await memory._read(match + "RETURN count(n) AS total", params))[0]["total"]):
        await memory._write_metadata([(match + "DETACH DELETE n", params)])
        deleted += batch
    await memory._write_metadata([(Q.WIPE_FINISH_ERASURES, {"now": memory._now()})])
    if memory._retrievals is not None:
        memory._retrievals.clear()
    if not keep_workbench:
        memory._retired_agents.clear()
    return deleted
