"""Persist immutable ontology revisions and choose one for each extraction."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from neo4j_agent_memory._local_policy import local_read, local_unsupported
from neo4j_agent_memory import keys
from neo4j_agent_memory.errors import IdConflictError, NotFoundError, VisibilityError
from neo4j_agent_memory.models import Ontology, OntologyRevision
from neo4j_agent_memory.namespaces._args import _by_arg
from neo4j_agent_memory.namespaces._ids import required_id
from neo4j_agent_memory.namespaces.agents import agent_record, workspace
from neo4j_agent_memory.queries import Workbench as W
from neo4j_agent_memory.schema import v1, v2
from neo4j_agent_memory.scope import Scope, _SessionScope
from neo4j_agent_memory.spaces import _allows, readable

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory


RESERVED = frozenset((*v1.NAMS_LABELS, *v1.CORE_LABELS, v1.COMMUNITY_LABEL, v1.ENTITY_PATH_LABEL, v1.RULE_LABEL,
                      *v2.WORKBENCH_LABELS, v2.MEMORY_REVISION_LABEL))
_DEFAULT = (
    "MATCH (o:Ontology {workspaceDefault:true})-[:HAS_REVISION]->(r:OntologyRevision) "
    "RETURN properties(r) AS rev ORDER BY r.revision DESC LIMIT 1"
)
_ASSIGNED = (
    "MATCH (c:Conversation {id:$conversation}) MATCH (a:Agent)-[:USES_ONTOLOGY]->(r:OntologyRevision) "
    "WHERE a.id = c.agentId AND a.status = 'active' RETURN properties(r) AS rev LIMIT 1"
)


def _validate(schema: str) -> tuple[str, ...]:
    from neo4j_graphrag.components.schema import GraphSchema

    if not isinstance(schema, str):
        raise ValueError("schema must be GraphSchema JSON text")
    try:
        parsed = GraphSchema.model_validate(json.loads(schema))
    except (ValueError, TypeError) as error:
        raise ValueError("schema must be valid GraphSchema JSON") from error
    for node in parsed.node_types:
        if node.label in RESERVED:
            raise ValueError(f"reserved memory label: {node.label}")
    return tuple(kind for rel in parsed.relationship_types if (kind := keys.sanitise_relation(rel.label)))


def _revision(r: dict[str, Any]) -> OntologyRevision:
    return OntologyRevision(r["id"], r["ontologyId"], r["revision"], r["schema"], r["createdAt"],
                            r.get("createdBy"), r.get("createdByKind"))


async def for_extraction(memory: Memory, conversation: str) -> OntologyRevision | None:
    """An assignment is pinned. A workspace default follows the newest revision."""
    rows = await memory._read(_ASSIGNED, {"conversation": conversation}) or await memory._read(_DEFAULT, {})
    return _revision(rows[0]["rev"]) if rows else None


def _agent_reads(scope: Scope) -> list[str] | None:
    if scope._wide == "workspace" or isinstance(scope, _SessionScope) and _allows(scope._session, "share", "org:"):
        return None
    spaces = readable(scope)
    agents = [r.space[6:] for r in spaces if r.space.startswith("agent:")]
    if not agents or not any(r.space == "user:*" for r in spaces):
        raise VisibilityError("an ontology requires a workspace or agent-wide read")
    return agents


class OntologiesMemory:
    """Numbered revisions of the GraphSchema used by the extraction stage."""

    def __init__(self, memory: Memory) -> None:
        self._m = memory

    async def _read(self, scope: Scope, ontology_id: str | None) -> list[dict]:
        agents = _agent_reads(scope)
        where = "($id IS NULL OR o.id = $id)"
        params: dict[str, Any] = {"id": ontology_id}
        match = "MATCH (o:Ontology)-[:HAS_REVISION]->(r:OntologyRevision) "
        if agents is not None:
            match += "MATCH (a:Agent)-[:USES_ONTOLOGY]->(r) "
            where += " AND ('*' IN $agents OR a.id IN $agents)"
            params["agents"] = agents
        rows = await self._m._read(match + "WHERE " + where +
                                  " WITH DISTINCT o, r RETURN properties(o) AS ontology, properties(r) AS rev "
                                  "ORDER BY o.id, r.revision DESC", params)
        if ontology_id is not None and not rows:
            raise NotFoundError("unknown ontology")
        return rows

    @staticmethod
    def _ontology(row: dict) -> Ontology:
        o = row["ontology"]
        return Ontology(o["id"], o["name"], o["source"], o["createdAt"], o["workspaceDefault"], _revision(row["rev"]))

    @local_read
    async def list(self, scope: Scope) -> list[Ontology]:
        rows = await self._read(scope, None)
        latest = {}
        for row in rows:
            latest.setdefault(row["ontology"]["id"], row)
        return [self._ontology(row) for row in latest.values()]

    @local_read
    async def get(self, scope: Scope, ontology_id: str) -> Ontology:
        return self._ontology((await self._read(scope, required_id(ontology_id, "ontology_id")))[0])

    @local_read
    async def revisions(self, scope: Scope, ontology_id: str) -> list[OntologyRevision]:
        rows = await self._read(scope, required_id(ontology_id, "ontology_id"))
        return [_revision(row["rev"]) for row in reversed(rows)]

    @local_unsupported
    async def create(self, scope: Scope, ontology_id: str, *, name: str, schema: str, source: str,
                     by: str | None = None) -> Ontology:
        workspace(scope)
        self._m._writable()
        required_id(ontology_id, "ontology_id")
        name = required_id(name, "name")
        source = required_id(source, "source")
        _validate(schema)
        by = _by_arg(by)
        async with self._m._serial("workbench:ontologies"):
            if await self._m._read("MATCH (o:Ontology {id:$id}) RETURN o.id AS id", {"id": ontology_id}):
                raise IdConflictError("ontology id already in use")
            now = self._m._now()
            create = (W.ONTOLOGY_CREATE, dict(id=ontology_id, name=name, source=source, at=now))
            rev = await self._append(scope, ontology_id, schema, by, 1, [create])
            return Ontology(ontology_id, name, source, now, False, rev)

    @local_unsupported
    async def revise(self, scope: Scope, ontology_id: str, schema: str, *, by: str | None = None) -> OntologyRevision:
        workspace(scope)
        self._m._writable()
        kinds = _validate(schema)
        by = _by_arg(by)
        async with self._m._serial("workbench:ontologies"):
            current = await self.get(scope, ontology_id)
            if current.workspace_default:
                await v2.ensure_relationship_keys(self._m.store, kinds)
            return await self._append(scope, ontology_id, schema, by, current.latest_revision.revision + 1, [])

    async def _append(self, scope: Scope, ontology_id: str, schema: str, by: str | None, number: int,
                      ops: list) -> OntologyRevision:
        actor = scope._session.principal if isinstance(scope, _SessionScope) else None
        row = dict(id=keys.derived_id("ontology", ontology_id, str(number)), ontologyId=ontology_id,
                   revision=number, schema=schema, createdAt=self._m._now(),
                   createdBy=actor.id if actor else by, createdByKind=actor.kind if actor else None)
        await self._m._write_metadata([*ops, (W.ONTOLOGY_REVISE, {"id": ontology_id, "revision": row})])
        return _revision(row)

    @local_unsupported
    async def assign(self, scope: Scope, agent_id: str, revision_id: str) -> None:
        workspace(scope)
        self._m._writable()
        required_id(agent_id, "agent_id")
        required_id(revision_id, "revision_id")
        async with self._m._serial("workbench:agents"):
            agent = await agent_record(self._m, agent_id)
            if not agent or agent["status"] == "deleted":
                raise NotFoundError("unknown agent")
            records = await self._m._read("MATCH (r:OntologyRevision {id:$id}) RETURN r.schema AS schema",
                                          {"id": revision_id})
            if not records:
                raise NotFoundError("unknown ontology revision")
            await v2.ensure_relationship_keys(self._m.store, _validate(records[0]["schema"]))
            await self._m._write_metadata([
                ("MATCH (a:Agent {id:$agent})-[old:USES_ONTOLOGY]->() DELETE old", {"agent": agent_id}),
                (W.ONTOLOGY_ASSIGN, {"agent": agent_id, "revision": revision_id}),
            ])

    @local_unsupported
    async def set_default(self, scope: Scope, ontology_id: str | None) -> None:
        workspace(scope)
        self._m._writable()
        async with self._m._serial("workbench:ontologies"):
            if ontology_id is not None:
                ontology = await self.get(scope, ontology_id)
                await v2.ensure_relationship_keys(self._m.store, _validate(ontology.latest_revision.schema))
            await self._m._write_metadata([
                ("MATCH (o:Ontology) SET o.workspaceDefault = coalesce(o.id = $id, false)", {"id": ontology_id}),
            ])
