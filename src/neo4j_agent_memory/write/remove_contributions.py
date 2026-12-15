"""Retire workspace entity contributions and repair their merge groups atomically."""

from __future__ import annotations

from typing import TYPE_CHECKING, AbstractSet, Any, Mapping, Sequence

from neo4j_agent_memory import forgetting, keys, queries as Q
from neo4j_agent_memory._relationships import has_other_relationship
from neo4j_agent_memory.forgetting import Op
from neo4j_agent_memory.scope import Scope
from neo4j_agent_memory.write.contributions import _choice

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory


_STALE = "entity contribution selection changed"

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
    "UNWIND $ids AS id MATCH (e:Entity {space:'org:', id:id}) " + Q._entity_support +
    "WITH e, $expected[e.id] AS old, versions, sources, members "
    "WHERE e.identifier=old.identifier AND e.key=old.key AND e.rev=old.rev "
    "AND coalesce(e.mergedInto,'')=coalesce(old.mergedInto,'') "
    "AND size(versions)=size(old.versions) AND all(c IN versions WHERE c IN old.versions) "
    "AND size(sources)=size(old.sources) AND all(s IN sources WHERE s IN old.sources) "
    "AND size(members)=size(old.members) AND all(m IN members WHERE m IN old.members) "
    "WITH count(e) AS found FOREACH (_ IN CASE WHEN found=size($ids) THEN [] ELSE [1] END | "
    "CREATE (:PipelineMeta {id:'store', workspaceId:''}))"
)


async def read_entities(memory: Memory, ids: set[str]) -> dict[str, dict]:
    if not ids:
        return {}
    rows = await memory._read(Q.ERASE_ENTITY, {"ids": sorted(ids)})
    for row in rows:
        # collect() has no guaranteed order. A rollback for an unrelated
        # failure must not be mistaken for a stale selection on re-read.
        for field in ("contributions", "versions", "sources", "members"):
            row[field].sort(key=lambda item: item["id"])
    return {row["id"]: row for row in rows}


def _removed_norms(entities: dict[str, dict], gone: set[str], kept: dict) -> set[str]:
    # Merges flatten mergedInto. A name can have been copied onto another
    # member before both reached the current target. Only surviving identities
    # independently support their own name and its alternate surface forms.
    supported = {keys.normalise_name(entities[i]["name"]) for i in kept if entities[i]["name"]}
    retired = {keys.normalise_name(name) for i in gone
               for name in [entities[i]["name"], *(entities[i]["aliases"] or ())] if name}
    return retired - supported


async def _repair(memory: Memory, row: dict, choices: list[dict] | None, removed_norms: set[str],
                  context: dict) -> list[Op]:
    """Replace aliases and the chosen description together in one revision."""
    aliases = row["aliases"] or []
    # New spellings written after a merge appear only on the live entity.
    pruned = [a for a in aliases if keys.normalise_name(a) not in removed_norms] if removed_norms else aliases
    if pruned == aliases:
        pruned = None
    ops = []
    if choices is not None:
        ops.extend(await _choice(memory, row["key"], row, choices, aliases=pruned))
    if removed_norms:
        params = {**Scope("").params(), "targetId": row["id"]}
        if not ops and pruned is not None:
            ops.append((Q.UNMERGE_TARGET_ALIASES, {
                **params, **keys.mint("choose"), "aliases": pruned, "now": context["at"],
            }))
        ops.append((Q.DELETE_UNMERGED_ALIASES, {**params, "norms": sorted(removed_norms)}))
    return ops


async def retire_entities(memory: Memory, entities: dict[str, dict], remaining: dict[str, list[dict] | None],
                          context: dict, *, lost_messages: AbstractSet[str] = frozenset(),
                          relationships: Sequence[tuple[tuple[str, str], list[Op]]] = ()) -> list[list[Op]]:
    """Plan one atomic batch per affected live identity, including its merged members.

    Pass read_entities rows and each affected id's post-erasure contributions.
    [] retains an entity supported by mentions or relationships. None retires it.
    Extend entities with the rows used for repair so selection checks cover them too.
    """
    targets = {entities[i]["mergedInto"] or i for i in remaining}
    entities.update(await read_entities(memory, targets - entities.keys()))
    members = {m["id"] for i in targets for m in entities[i]["members"]}
    entities.update(await read_entities(memory, members - entities.keys()))
    # A retry finds an endpoint through the last relationship contribution
    # until its retirement commits. Keep unrelated relationships in separate batches.
    batches = [ops for _, ops in relationships]
    last = {i: index for index, (ends, _) in enumerate(relationships) for i in ends}
    for target_id in sorted(targets):
        target = entities[target_id]
        group = [target_id, *(m["id"] for m in target["members"])]
        gone = {i for i in group if i in remaining and remaining[i] is None}
        kept = {i: remaining.get(i, entities[i]["contributions"]) for i in group if i not in gone}
        mentions = {i: {s["id"] for s in entities[i]["sources"]} - lost_messages for i in kept}
        ops, records = [], []
        removed_ids = []
        for i in group:
            if i not in remaining:
                continue
            row = entities[i]
            current = {c["id"]: c for c in kept.get(i, [])}
            for c in row["contributions"]:
                if c["id"] not in current:
                    removed_ids.append(c["id"])
                    records.append({**row, "revision": c["rev"]})
                elif c.get("runIds") != current[c["id"]].get("runIds"):
                    ops.append((Q.ERASE_CONTRIBUTION_RUNS, {"id": c["id"], "runs": current[c["id"]]["runIds"]}))
        if removed_ids:
            ops.append((Q.CONTRIBUTIONS_DELETE, {"ids": removed_ids}))

        removed_norms = _removed_norms(entities, gone, kept) if gone and kept else set()
        for i, contributions in kept.items():
            row = entities[i]
            choices = contributions if i in remaining and row["contributions"] else None
            # Resolution fills an empty description. An intermediate target
            # can still hold the copy even though mergedInto was flattened.
            if row["description"] and not any(c.get("description") for c in contributions):
                inherited = [m for m in group[1:] if m != i and
                           (i == target_id or entities[m]["name"] in (row["aliases"] or ()))]
                copies = {m for m in inherited if entities[m]["description"] == row["description"]}
                if copies:
                    choices = ([c for m in inherited for c in kept.get(m, [])]
                               if copies.intersection(remaining) else None)
            ops.extend(await _repair(memory, row, choices, removed_norms, context))
            if len(group) > 1 or len(mentions[i]) != len(row["sources"]):
                count = len(set().union(*mentions.values())) if i == target_id else len(mentions[i])
                ops.append((Q.ERASE_MENTIONS, {"key": row["key"], "count": count}))
        if gone:
            if target_id in gone and len(group) > 1:
                ops.append((Q.ERASE_RESTORE_MEMBERS, {"target": target_id}))
            if kept:
                survivor = target_id if target_id in kept else min(kept)
                ops.append((Q.ERASE_ENTITY_FACTS, {"ids": sorted(gone), "target": survivor}))
            for i in sorted(gone):
                ops.extend(forgetting.remove_ops("Entity", entities[i]["identifier"]))
                records.append(entities[i])
        if records:
            ops.append(forgetting.record_op(records, **context))
        # A merge can give several members distinct copies of the same
        # support. Their final edges must retire with the single group repair.
        anchors = {last[i] for i in gone if i in last}
        if anchors:
            final = max(anchors)
            for earlier in anchors - {final}:
                batches[final].extend(batches[earlier])
                batches[earlier].clear()
            if len(anchors) > 1:
                last = {i: final if index in anchors else index for i, index in last.items()}
            batches[final].extend(ops)
        elif ops:
            batches.append(ops)
    return [batch for batch in batches if batch]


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
    entities = await read_entities(memory, {c["entityId"] for c in selected})
    current = [(e["id"], c) for e in entities.values() for c in e["contributions"] if c["id"] in wanted]
    if (len(current) != len(wanted) or {c["id"] for _, c in current} != wanted.keys()
            or any(c != wanted[c["id"]] or c["entityId"] != owner for owner, c in current)):
        raise ValueError(_STALE)

    remaining = {}
    for entity in entities.values():
        removed = [c for c in entity["contributions"] if c["id"] in wanted]
        kept = [c for c in entity["contributions"] if c["id"] not in wanted]
        runs = {run for c in removed for run in c.get("runIds") or ()}
        # A different run can mention the entity without contributing a description.
        other = any(s["agent"] != agent_id or s["run"] not in runs for s in entity["sources"])
        if not kept and not other:
            other = await has_other_relationship(memory, entity["key"])
        remaining[entity["id"]] = kept if kept or other else None
    batches = await retire_entities(memory, entities, remaining, context)
    ops = [op for batch in batches for op in batch]
    fields = ("identifier", "key", "rev", "mergedInto", "versions", "sources", "members")
    expected = {i: {field: e[field] for field in fields} for i, e in entities.items()}
    ids = sorted(entities)
    try:
        await memory._write_metadata([(_LOCK, {"ids": ids}), (_CHECK, {"ids": ids, "expected": expected}), *ops])
    except Exception:
        if await read_entities(memory, set(entities)) != entities:
            raise ValueError(_STALE) from None
        raise
    return len(wanted)
