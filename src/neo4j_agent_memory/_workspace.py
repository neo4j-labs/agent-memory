"""Workspace inventory and resumable, bounded wipe."""

from __future__ import annotations

from typing import TYPE_CHECKING

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.errors import ConfigError, VisibilityError
from neo4j_agent_memory.models import Counts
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


async def counts(memory: Memory, scope: Scope) -> Counts:
    _require(memory, scope, "share")
    rows = await memory._read(
        "MATCH (n) WHERE NOT n:PipelineMeta RETURN labels(n) AS labels, count(*) AS total", {})
    labels: dict[str, int] = {}
    for row in rows:
        for name in row["labels"]:
            labels[name] = labels.get(name, 0) + row["total"]
    relationships = (await memory._read(Q.SNAPSHOT_COUNT_RELATIONSHIPS, {}))[0]["n"]
    return Counts(sum(r["total"] for r in rows), relationships, len(await memory._read(Q.SHOW_INDEXES, {})), labels)


async def wipe(memory: Memory, scope: Scope, keep_workbench: bool) -> int:
    _require(memory, scope, "forget", "read")
    memory._writable()
    if type(keep_workbench) is not bool:
        raise TypeError("keep_workbench must be a bool")
    keep = ["Tombstone", "Withdrawal"]
    if keep_workbench:
        keep.extend(("Agent", "CriteriaRevision", "Ontology", "OntologyRevision"))
    match = (
        "MATCH (n) WHERE NOT any(label IN labels(n) WHERE label IN $keep) AND NOT "
        f"(n:PipelineMeta AND (n.id IN ['schema','store'] OR n.id STARTS WITH '{ERASURE_PREFIX}' "
        "OR n.id STARTS WITH 'evidence:')) WITH n LIMIT $size "
    )
    params = {"keep": keep, "size": memory.config.forget.batch_nodes or 10000}
    async with memory._flush_lock():
        deleted = 0
        while (batch := (await memory._read(match + "RETURN count(n) AS total", params))[0]["total"]):
            await memory._write_metadata([(match + "DETACH DELETE n", params)])
            deleted += batch
        await memory._write_metadata([(
            f"MATCH (j:PipelineMeta) WHERE j.id STARTS WITH '{ERASURE_PREFIX}' AND j.nextStatement IS NOT NULL "
            "SET j.erasedAt=$now, j.erasureReason=coalesce(j.erasureReason,'user_request') REMOVE j.nextStatement",
            {"now": memory._now()})])
        if memory._retrievals is not None:
            memory._retrievals.clear()
        if not keep_workbench:
            memory._retired_agents.clear()
        return deleted
