"""Retire workspace entity contributions and repair their merge groups atomically."""

from __future__ import annotations

from typing import TYPE_CHECKING, AbstractSet, Any, Mapping, NamedTuple, Sequence

from neo4j_agent_memory import forgetting, keys, queries as Q
from neo4j_agent_memory._relationships import has_other_relationship, merge_copies, undo_support
from neo4j_agent_memory.errors import StaleError
from neo4j_agent_memory.forgetting import Op
from neo4j_agent_memory.scope import Scope
from neo4j_agent_memory.write.contributions import _choices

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


def _removed_norms(entities: dict[str, dict], gone: set[str], kept: set[str], target: str) -> set[str]:
    # The live target and intermediate targets can hold copies. A different
    # member's own spellings, including normalized variants, are independent.
    supported = {keys.normalise_name(entities[i]["name"]) for i in kept if entities[i]["name"]}
    retired = {keys.normalise_name(name) for i in gone
               for name in [entities[i]["name"], *(entities[i].get("aliases") or ())] if name}
    for i in kept - {target}:
        aliases = entities[i].get("aliases") or ()
        if not any(entities[m]["name"] in aliases for m in gone):
            supported.update(keys.normalise_name(a) for a in aliases)
    return retired - supported


class Survivor(NamedTuple):
    """A None field leaves the stored aliases or description (and embedding) alone."""

    aliases: list[str] | None
    removed_norms: set[str]
    choices: list[dict] | None


def survivor_choices(entities: dict[str, dict], group: list[str], remaining: dict[str, list[dict] | None],
                     *, detached: str | None = None) -> dict[str, Survivor]:
    """Select evidence before changing the group. The first id is the live target.

    A missing entry in remaining leaves its contributions alone. None removes
    the owner. An undo separates one member without removing its own evidence.
    A removed target separates every member. Neither operation should let a
    former intermediate target carry a copy into its new, independent identity.
    """
    target, *members = group
    gone = {i for i in group if i in remaining and remaining[i] is None}
    kept = {i: remaining.get(i, entities[i]["contributions"]) for i in group if i not in gone}
    separate = {detached} if detached else set()
    if target in gone:
        separate = set(kept)
    excluded = gone | separate
    shared = kept.keys() - separate
    norms = _removed_norms(entities, excluded, shared, target) if excluded and shared else set()
    result = {}
    for i, contributions in kept.items():
        row = entities[i]
        aliases = row.get("aliases") or []
        # Flattening leaves copies on an intermediate target. Its own
        # spellings were copied to the live target, never the reverse.
        inherited = [m for m in members if m != i and (i == target or entities[m]["name"] in aliases)]
        lost = set(inherited) if i in separate else excluded
        removed_norms = _removed_norms(entities, lost, {i}, i) if i in separate else norms
        pruned = [a for a in aliases if keys.normalise_name(a) not in removed_norms] if removed_norms else aliases

        choices = contributions if i in remaining and row["contributions"] else None
        # Resolution only fills an empty description. Re-choose a copy from
        # remaining members, never from a detached owner or a stale copy on
        # another intermediate target. Direct merges do not copy text.
        if row.get("description") and not any(c.get("description") for c in contributions):
            copies = {m for m in inherited if entities[m].get("description") == row["description"]}
            if copies:
                choices = ([c for m in inherited if m not in lost for c in kept[m]]
                           if copies.intersection(remaining) or copies & lost else None)
        result[i] = Survivor(None if pruned == aliases else pruned, removed_norms, choices)
    return result


async def _repair(memory: Memory, row: dict, selection: Survivor, context: dict,
                  identity: dict | None) -> list[Op]:
    """Replace aliases and the chosen description together in one revision."""
    pruned, removed_norms, choices = selection
    ops = []
    if choices is not None:
        ops.extend(await _choices(memory, [(row["key"], row, choices)], aliases=pruned, identity=identity))
    if removed_norms:
        params = {**Scope("").params(), "targetId": row["id"]}
        if not ops and pruned is not None:
            ops.append((Q.UNMERGE_TARGET_ALIASES, {
                **params, **(identity or keys.mint("choose")), "aliases": pruned, "now": context["at"],
            }))
        ops.append((Q.DELETE_UNMERGED_ALIASES, {**params, "norms": sorted(removed_norms)}))
    return ops


async def retire_entities(memory: Memory, entities: dict[str, dict], remaining: dict[str, list[dict] | None],
                          context: dict, *, lost_messages: AbstractSet[str] = frozenset(),
                          detached: str | None = None, identity: dict | None = None,
                          relationships: Sequence[tuple[tuple[str, str], list[Op]]] = ()) -> list[list[Op]]:
    """Plan one atomic batch per affected live identity, including its merged members.

    Pass read_entities rows and each affected id's post-erasure contributions.
    [] retains an entity supported by mentions or relationships. None retires it.
    Extend entities with the rows used for repair so selection checks cover them too.
    """
    targets = {entities[i]["mergedInto"] or i for i in remaining}
    if detached:
        targets.add(entities[detached]["mergedInto"])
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
        kept = survivor_choices(entities, group, remaining, detached=detached)
        gone = set(group) - kept.keys()
        mentions = {i: {s["id"] for s in entities[i]["sources"]} - lost_messages for i in kept}
        ops, records = [], []
        removed_ids = []
        for i in group:
            if i not in remaining:
                continue
            row = entities[i]
            current = {c["id"]: c for c in remaining[i] or []}
            for c in row["contributions"]:
                if c["id"] not in current:
                    removed_ids.append(c["id"])
                    records.append({**row, "revision": c["rev"]})
                elif c.get("runIds") != current[c["id"]].get("runIds"):
                    ops.append((Q.ERASE_CONTRIBUTION_RUNS, {"id": c["id"], "runs": current[c["id"]]["runIds"]}))
        if removed_ids:
            ops.append((Q.CONTRIBUTIONS_DELETE, {"ids": removed_ids}))

        for i, selection in kept.items():
            row = entities[i]
            ops.extend(await _repair(memory, row, selection, context, identity if i == target_id else None))
            if not detached and (len(group) > 1 or len(mentions[i]) != len(row["sources"])):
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


async def separate_member(memory: Memory, entities: dict[str, dict], source: str, context: dict, *,
                          review: dict | None = None) -> list[Op]:
    """Undo retains the source. Whole-identifier erasure also removes its own evidence."""
    target = entities[source]["mergedInto"]
    entity = entities[target]
    others = [m["id"] for m in entity["members"] if m["id"] != source]
    copies, shared = await merge_copies(memory, Scope(""), source, target, others)
    ops, removed = await undo_support(memory, copies, shared, source, target, context)
    remaining = {} if review else {source: None}
    # The target may have outlived its creator solely through these copies.
    if (removed and entity["identifier"] and not entity["contributions"] and not entity["sources"]
            and not await has_other_relationship(memory, entity["key"], removed=removed)):
        remaining[target] = None
    batches = await retire_entities(memory, entities, remaining, context,
                                     detached=source if review else None, identity=review)
    return ops + [op for batch in batches for op in batch]


async def forget_entity(memory: Memory, props: dict, rev: str | None, context: dict) -> list[Op] | None:
    """Match the contribution on its actual owner. A revision never erases the identifier."""
    key = props["id"]
    target = props.get("mergedInto")
    entities = await read_entities(memory, {key, target} if target and rev is None else {key})
    if target and rev is None:
        return await separate_member(memory, entities, key, context)
    keep = None
    if rev is not None:
        contributions = entities[key]["contributions"]
        keep = [c for c in contributions if c.get("rev") != rev]
        if len(keep) == len(contributions):
            return None  # An entity head or its parent follows the ordinary revision path.
    batches = await retire_entities(memory, entities, {key: keep}, context)
    return [op for batch in batches for op in batch]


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
        raise StaleError(_STALE)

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
            raise StaleError(_STALE) from None
        raise
    return len(wanted)
