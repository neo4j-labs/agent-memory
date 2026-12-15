"""Rows and persistence for entity relationships shared by local and explicit writes."""

from typing import Any, Mapping, Sequence

from neo4j_agent_memory import keys, queries as Q
from neo4j_agent_memory.keys import RESERVED_RELATIONSHIP_PROPERTIES, relationship_id
from neo4j_agent_memory.schema.v1 import NAMS_FALLBACK_RELATION
from neo4j_agent_memory.scope import Scope


def check_relationship_properties(properties: Mapping[str, Any] | None) -> None:
    reserved = sorted(RESERVED_RELATIONSHIP_PROPERTIES.intersection(properties or ()))
    if reserved:
        raise ValueError(f"relationship properties {reserved} are set by the core")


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


def relationship_batch(scope: Scope, now, rows: Sequence[dict], *, merge_target: str | None = None) -> list[tuple[str, dict]]:
    typed, fallback = [], []
    for row in rows:
        (fallback if row["type"] == NAMS_FALLBACK_RELATION else typed).append(row)
    if merge_target is None:
        params = scope.params()
        queries = Q.RELATIONSHIPS_WRITE, Q.RELATED_TO_WRITE
    else:
        params = {"targetId": merge_target}
        queries = Q.MERGED_RELATIONSHIPS_WRITE, Q.MERGED_RELATED_TO_WRITE
    return [(statement, {**params, "now": now, "relationships": group})
            for statement, group in zip(queries, (typed, fallback)) if group]


def _support(row, agent, user, run, props, position):
    # Keep values in the store's native property types. An absent value with
    # a position is an explicit deletion, distinct from an untouched field.
    key = keys.derived_id("relationship-contribution", row["id"], keys.derived_id(agent),
                          keys.derived_id(user or ""), run or "")
    item = dict(id=key, entityId=row["id"], agentId=agent, forUserId=user or None,
                source="relationship", runIds=[run] if run and user else [], rev=keys.new_rev())
    return dict(item=item, positions=dict.fromkeys(props, position), values=props)


def _position(contributions):
    return max((i for c in contributions for i in c["positions"].values()), default=0)


def _original(row, source, target):
    a, b = (source, row["targetId"]) if row["sourceId"] == target else (row["sourceId"], source)
    return dict(sourceId=a, targetId=b, id=relationship_id(a, row["type"], row["predicate"], b))


def _copy_id(edge, contribution):
    # Even the same writer and conversation can independently support both edges.
    return keys.derived_id("relationship-copy", edge, contribution)


def _origin(item):
    # A copy at both ends must have the same key in either merge order.
    return item.get("copiedSource") or item.get("copiedTarget") or item["id"]


async def support_ops(memory, rows, now, *, writer=None, merged=None):
    """Record explicit support or copy it, marking new message ids on the merge rows."""
    from neo4j_agent_memory.forgetting import deletion_context

    ops, writes = [], []
    for row in rows:
        old = await memory._read(Q.RELATION_CONTRIBUTIONS, row)
        current = old[0]["contributions"] if old else []
        previous = old[0]["edge"] if old else {}
        patches = []
        if old and not current and previous.get("method") != "llm" and not previous.get("mergedMessages"):
            # The first attributed update of a pre-existing edge must not
            # make its previous, unattributed properties the new user's.
            prior = copied_properties(previous)
            patches.append(_support(row, "", None, None, prior, 0))
        position = _position(current) + 1
        if writer is not None:
            patches.append(_support(row, writer.agent_id or "", writer.user_id, writer.conversation_id,
                                    row["props"], position))
        else:
            original = _original(row, merged["sourceId"], merged["targetId"])
            end = "copiedSource" if row["sourceId"] == merged["targetId"] else "copiedTarget"
            for entry in await memory._read(Q.RELATION_CONTRIBUTIONS, original):
                # A member already merged into this endpoint is repointed to the
                # new survivor. Move its copy, retaining the original assignment
                # id so undo can still address that member independently.
                moved = {}
                for c in entry["contributions"]:
                    item = c["item"]
                    patch = _support(row, item["agentId"], item.get("forUserId"),
                                     next(iter(item["runIds"]), None), c["values"], position)
                    origin = _origin(item)
                    for field in ("copiedSource", "copiedTarget"):
                        if field == end or field in item:
                            patch["item"][field] = origin
                    patch["item"]["id"] = _copy_id(row["id"], origin)
                    if end in item:
                        moved[item["id"]] = item["rev"]
                    patch["positions"] = {k: v + position for k, v in c["positions"].items()}
                    patches.append(patch)

                if row.get("sourceMessages"):
                    # Only the resolver unions messages. Mark the ids that
                    # were absent before the union, even on a pre-existing edge.
                    added = [i for i in row["sourceMessages"] if i not in previous.get("sourceMessages", ())]
                    if added:
                        row["props"]["mergedMessages"] = [*previous.get("mergedMessages", ()), *added]
                transferred = set()
                # Repoint only evidence from members at this end. A merge at
                # the opposite end still needs its copy here until undone.
                if added_messages := entry["edge"].get("mergedMessages"):
                    params = {**Scope.workspace().params(), "entityId": merged["sourceId"]}
                    for member in await memory._read(Q.RESOLVE_TOMBSTONES, params):
                        prior = _original(row, member["id"], merged["targetId"])
                        for r in await memory._read(Q.RELATION_CONTRIBUTIONS, prior):
                            transferred.update(set(added_messages).intersection(r["edge"].get("sourceMessages", ())))
                if moved or transferred:
                    stamp = merged["stamp"]
                    context = await deletion_context(memory, Scope.workspace(), "error", stamp.get("principalId"))
                    context["by_kind"] = stamp.get("principalKind")
                    ops.extend(_retire_support(original, entry["contributions"], moved, context,
                                               current=entry["edge"], removed=transferred))
        writes.extend(dict(patch, sourceId=row["sourceId"], targetId=row["targetId"]) for patch in patches)
    if writes:
        ops.append((Q.RELATION_CONTRIBUTIONS_WRITE, {"rows": writes, "now": now}))
    return ops


def surviving_properties(contributions, lost):
    """For each affected key reinstate the most recent surviving assignment, including null."""
    values = {}
    for key in {k for c in contributions if c["item"]["id"] in lost for k in c["positions"]}:
        winner = max((c for c in contributions if c["item"]["id"] not in lost and key in c["positions"]),
                     key=lambda c: c["positions"][key], default=None)
        values[key] = winner["values"].get(key) if winner else None
    return values


def _retire_support(edge, held, lost, context, *, current=None, removed=()):
    """Remove private links, rechoose public properties and record the cut in one transaction."""
    from neo4j_agent_memory.forgetting import record_op

    props = surviving_properties(held, lost)
    if removed:
        props["sourceMessages"] = [i for i in current["sourceMessages"] if i not in removed]
        props["mergedMessages"] = [i for i in current["mergedMessages"] if i not in removed] or None
    unsupported = all(c["item"]["id"] in lost for c in held)
    ops = [(Q.ERASE_RELATION_CHOICE, dict(edge, props=props, unsupported=unsupported))]
    if lost:
        ops.insert(0, (Q.CONTRIBUTIONS_DELETE, {"ids": sorted(lost)}))
        records = [dict(identifier=edge["id"], revision=rev, space="org:") for rev in lost.values() if rev]
        if records:
            ops.append(record_op(records, **context))
    return ops


async def has_other_relationship(memory, key, *, user=None, conversation=None, removed=()):
    params = {"key": key, "user": user, "run": conversation, "ids": list(removed)}
    return bool(await memory._read(Q.ERASE_OTHER_RELATIONS, params))


async def merge_copies(memory, scope, source_id, target_id, others):
    """Project member relationships onto the live target and collect other members' evidence."""
    params = scope.params()
    relation_types = [*memory.config.long_term.allowed_relations, NAMS_FALLBACK_RELATION]

    async def own(entity_id: str):
        rels = await memory._read(Q.ENTITY_RELATIONSHIPS, {**params, "entityId": entity_id, "relationTypes": relation_types})
        for r in sorted(rels, key=lambda r: repr((r["type"], r["predicate"], r["otherId"], r["outgoing"]))):
            other = r["otherId"]
            if other == target_id:
                continue
            a, b = (target_id, other) if r["outgoing"] else (other, target_id)
            key = relationship_id(a, r["type"], r["predicate"], b)
            copy = dict(sourceId=a, targetId=b, type=r["type"], predicate=r["predicate"])
            yield key, copy, set(r["properties"].get("sourceMessages") or ())

    others_rels = {}
    for member in others:
        async for key, _, messages in own(member):
            others_rels.setdefault(key, set()).update(messages)
    copies = {key: (copy, messages) async for key, copy, messages in own(source_id)}
    return copies, others_rels


async def undo_support(memory, copies, others, source, target, context):
    """Undo just this member's copies, preserving direct writes and other members' support."""

    # A live relationship can carry just messages. A missing relationship
    # can still have private assignments. Retire each destination only once.
    edges = {key: dict(sourceId=row["sourceId"], targetId=row["targetId"], id=key)
             for key, (row, _) in copies.items()}
    for edge in await memory._read(Q.UNDO_RELATION_COPIES, {"sourceId": source, "targetId": target}):
        edges[edge["id"]] = edge

    ops, removed = [], []
    for key, edge in edges.items():
        lost = {c["id"]: c["rev"] for c in edge.pop("lost", ())}
        for row in await memory._read(Q.RELATION_CONTRIBUTIONS, edge):
            held, current = row["contributions"], row["edge"]
            # Without the original edge the survivor's merge markers are
            # the remaining evidence. Keep messages held by other members.
            merged = set(current.get("mergedMessages", ()))
            messages = copies[key][1] if key in copies else merged
            removed_messages = (merged & messages) - others.get(key, set())
            # Erasing the last writer changes a message-backed copy to "llm".
            # Undo must still retire it if the last message came from this merge.
            if not (lost or removed_messages) and (current.get("method") != "merge" or key in others):
                continue
            ops.extend(_retire_support(edge, held, lost, context, current=current, removed=removed_messages))
            if len(held) == len(lost) and removed_messages.issuperset(current.get("sourceMessages", ())):
                removed.append(key)

    return ops, removed


async def erase_support(memory, user, conversation, context):
    """Return each affected endpoint pair and its atomic relationship retirement."""
    batches = []
    for edge in await memory._read(Q.ERASE_USER_RELATIONS, {"user": user, "run": conversation}):
        lost = {c["id"]: c["rev"] for c in edge.pop("lost")}
        rows = await memory._read(Q.RELATION_CONTRIBUTIONS, edge)
        held = rows[0]["contributions"] if rows else []
        batches.append(((edge["sourceId"], edge["targetId"]), _retire_support(edge, held, lost, context)))
    return batches
