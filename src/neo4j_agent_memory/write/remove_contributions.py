"""Retire an already selected set of agent contributions in a single transaction."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping, Sequence

from neo4j_agent_memory import forgetting, keys, queries as Q
from neo4j_agent_memory.forgetting import Op
from neo4j_agent_memory.scope import Scope
from neo4j_agent_memory.write.contributions import _choice

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory


_STALE = "entity contribution selection changed"

# Read the actual owner. ENTITY_CONTRIBUTIONS follows mergedInto, which
# would discard the merged-away entity's identity and provenance here.
_SUPPORT = (
    "OPTIONAL MATCH (c:EntityContribution)-[:CONTRIBUTES_TO]->(e) "
    # Compare timestamps in their stored representation. A driver round trip
    # can change the zone representation or discard sub-microsecond precision.
    "WITH e, collect(properties(c)) AS contributions, collect(CASE WHEN c IS NOT NULL THEN "
    "{id:c.id, rev:c.rev, agent:c.agentId, source:c.source, runs:coalesce(c.runIds,[]), "
    "description:coalesce(c.description,''), created:coalesce(toString(c.createdAt),''), "
    "updated:coalesce(toString(c.updatedAt),'')} END) AS versions "
    "OPTIONAL MATCH (e)-[:MENTIONS|EXTRACTED_FROM]-(m:Message) "
    "OPTIONAL MATCH (r:Conversation {id:m.conversationId}) "
    "WITH e, contributions, versions, collect(DISTINCT CASE WHEN m IS NOT NULL THEN "
    "{id:m.id, run:coalesce(m.conversationId,''), agent:coalesce(r.agentId,m.agentId,'')} END) AS sources "
    "OPTIONAL MATCH (member:Entity {space:'org:', mergedInto:e.id}) "
    "WITH e, contributions, versions, sources, collect(CASE WHEN member IS NOT NULL THEN "
    "{id:member.id, name:member.name, aliases:coalesce(member.aliases,[])} END) AS members "
)
_READ = (
    "UNWIND $ids AS id MATCH (e:Entity {space:'org:', id:id}) " + _SUPPORT +
    "RETURN e.id AS id, e.identifier AS identifier, e.rev AS rev, e.key AS key, e.space AS space, "
    "e.name AS name, e.aliases AS aliases, e.description AS description, e.mergedInto AS mergedInto, "
    "contributions, versions, sources, members"
)
# A run reassignment can change a contribution without writing the entity.
# Lock both in a stable order before checking their state in the same batch.
_LOCK = (
    "UNWIND $ids AS id MATCH (e:Entity {space:'org:', id:id}) WITH e ORDER BY e.id "
    "SET e.rev=e.rev WITH e MATCH (e)<-[:CONTRIBUTES_TO]-(c:EntityContribution) "
    "WITH c ORDER BY c.id SET c.rev=c.rev"
)
# New runs can be added without a revision. Check the complete contribution
# set, including unselected sources used for re-choosing, under the write lock.
# As in curation.commit, a conflicting store key aborts the entire batch.
_CHECK = (
    "UNWIND $ids AS id MATCH (e:Entity {space:'org:', id:id}) " + _SUPPORT +
    "WITH e, $expected[e.id] AS old, versions, sources, members "
    "WHERE e.identifier=old.identifier AND e.key=old.key AND e.rev=old.rev "
    "AND coalesce(e.mergedInto,'')=coalesce(old.mergedInto,'') "
    "AND size(versions)=size(old.versions) AND all(c IN versions WHERE c IN old.versions) "
    "AND size(sources)=size(old.sources) AND all(s IN sources WHERE s IN old.sources) "
    "AND size(members)=size(old.members) AND all(m IN members WHERE m IN old.members) "
    "WITH count(e) AS found FOREACH (_ IN CASE WHEN found=size($ids) THEN [] ELSE [1] END | "
    "CREATE (:PipelineMeta {id:'store', workspaceId:''}))"
)
_REPOINT = (
    "UNWIND $ids AS id MATCH (e:Entity {id:id, space:'org:'})<-[:ABOUT]-(f:Statement:Fact) "
    "WHERE f.space STARTS WITH 'agent:' "
    "MATCH (t:Entity {id:e.mergedInto, space:'org:'}) WHERE t.mergedInto IS NULL AND NOT t.id IN $ids "
    "MERGE (f)-[:ABOUT]->(t)"
)
_RESTORE_MEMBERS = (
    "UNWIND $ids AS id MATCH (s:Entity {mergedInto:id, space:'org:'}) "
    "REMOVE s.mergedInto, s.mergedAt"
)


async def _entities(memory: Memory, ids: set[str]) -> dict[str, dict]:
    rows = await memory._read(_READ, {"ids": sorted(ids)})
    for row in rows:
        # collect() has no guaranteed order. A rollback for an unrelated
        # failure must not be mistaken for a stale selection on re-read.
        for field in ("contributions", "versions", "sources", "members"):
            row[field].sort(key=lambda item: item["id"])
    return {row["id"]: row for row in rows}


def _prune_aliases(target: dict, gone: set[str], context: dict) -> list[Op]:
    """Follow the unmerge rule for names introduced by removed members."""
    remove, keep = set(), {target["name"]}
    for member in target["members"]:
        names = remove if member["id"] in gone else keep
        names.update([member["name"], *member["aliases"]])
    remove -= keep
    if not remove:
        return []
    params = {**Scope("").params(), "targetId": target["id"]}
    aliases = [name for name in target["aliases"] or () if name not in remove]
    norms = {keys.normalise_name(name) for name in remove} - {keys.normalise_name(name) for name in [*keep, *aliases]}
    ops = [(Q.UNMERGE_TARGET_ALIASES, {
        **params, **keys.mint("choose"), "aliases": aliases, "now": context["at"],
    })]
    if norms:
        ops.append((Q.DELETE_UNMERGED_ALIASES, {**params, "norms": sorted(norms)}))
    return ops


async def remove_selected(memory: Memory, agent_id: str, selected: Sequence[Mapping[str, Any]], *,
                          context: dict) -> int:
    """Remove full properties(c) records supplied by the authorised caller under the flush lock.

    The caller selects the contributions and supplies forgetting.deletion_context.
    A changed record must be selected afresh, even when its id and revision match.
    """
    memory._writable()
    if not selected:
        return 0
    wanted = {c["id"]: dict(c) for c in selected}
    if len(wanted) != len(selected) or any(
        c["agentId"] != agent_id or c["source"] == "admin" or not c.get("rev") for c in selected
    ):
        raise ValueError("expected distinct contributions from the selected agent")
    entities = await _entities(memory, {c["entityId"] for c in selected})
    current = [(e["id"], c) for e in entities.values() for c in e["contributions"] if c["id"] in wanted]
    if (len(current) != len(wanted) or {c["id"] for _, c in current} != wanted.keys()
            or any(c != wanted[c["id"]] or c["entityId"] != owner for owner, c in current)):
        raise ValueError(_STALE)

    gone = set()
    tombstones = []
    ops: list[Op] = [(Q.CONTRIBUTIONS_DELETE, {"ids": sorted(wanted)})]
    for entity in entities.values():
        removed = [c for c in entity["contributions"] if c["id"] in wanted]
        kept = [c for c in entity["contributions"] if c["id"] not in wanted]
        runs = {run for c in removed for run in c.get("runIds") or ()}
        tombstones.extend({**entity, "revision": c["rev"]} for c in removed)
        # A different run can mention the entity without contributing a description.
        if kept or any(s["agent"] != agent_id or s["run"] not in runs for s in entity["sources"]):
            ops.extend(await _choice(memory, entity["key"], entity, kept))
        else:
            gone.add(entity["id"])
            tombstones.append(entity)
    if gone:
        targets = {entities[i]["mergedInto"] for i in gone if entities[i]["mergedInto"]} - gone
        if missing := targets - entities.keys():
            entities.update(await _entities(memory, missing))
        for target in sorted(targets & entities.keys()):
            ops.extend(_prune_aliases(entities[target], gone, context))
        ops.extend([(_REPOINT, {"ids": sorted(gone)}), (_RESTORE_MEMBERS, {"ids": sorted(gone)})])
        for item in sorted(gone):
            ops.extend(forgetting.remove_ops("Entity", entities[item]["identifier"]))
    ops.append(forgetting.record_op(tombstones, **context))
    fields = ("identifier", "key", "rev", "mergedInto", "versions", "sources", "members")
    expected = {i: {field: e[field] for field in fields} for i, e in entities.items()}
    ids = sorted(entities)
    try:
        await memory._write_metadata([(_LOCK, {"ids": ids}), (_CHECK, {"ids": ids, "expected": expected}), *ops])
    except Exception:
        if await _entities(memory, set(entities)) != entities:
            raise ValueError(_STALE) from None
        raise
    return len(wanted)
