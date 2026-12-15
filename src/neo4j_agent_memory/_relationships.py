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


def relationship_batch(scope: Scope, now, rows: Sequence[dict]) -> list[tuple[str, dict]]:
    typed, fallback = [], []
    for row in rows:
        (fallback if row["type"] == NAMS_FALLBACK_RELATION else typed).append(row)
    return [
        (statement, {**scope.params(), "now": now, "relationships": group})
        for statement, group in ((Q.RELATIONSHIPS_WRITE, typed), (Q.RELATED_TO_WRITE, fallback))
        if group
    ]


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


async def support_ops(memory, rows, now, *, writer=None, merged=None):
    """Record explicit support or copy it together with the materialized relationship."""
    writes = []
    for row in rows:
        old = await memory._read(Q.RELATION_CONTRIBUTIONS, row)
        current = old[0]["contributions"] if old else []
        patches = []
        if old and not current and old[0]["edge"].get("method") != "llm":
            # The first attributed update of a pre-existing edge must not
            # make its previous, unattributed properties the new user's.
            prior = copied_properties(old[0]["edge"])
            patches.append(_support(row, "", None, None, prior, 0))
        position = _position(current) + 1
        if writer is not None:
            patches.append(_support(row, writer.agent_id or "", writer.user_id, writer.conversation_id,
                                    row["props"], position))
        else:
            source, target = merged
            a, b = (source, row["targetId"]) if row["sourceId"] == target else (row["sourceId"], source)
            original = dict(sourceId=a, targetId=b, id=relationship_id(a, row["type"], row["predicate"], b))
            for entry in await memory._read(Q.RELATION_CONTRIBUTIONS, original):
                for c in entry["contributions"]:
                    item = c["item"]
                    patch = _support(row, item["agentId"], item.get("forUserId"),
                                     next(iter(item["runIds"]), None), c["values"], position)
                    patch["positions"] = {k: v + position for k, v in c["positions"].items()}
                    patches.append(patch)
        writes.extend(dict(patch, sourceId=row["sourceId"], targetId=row["targetId"]) for patch in patches)
    return [(Q.RELATION_CONTRIBUTIONS_WRITE, {"rows": writes, "now": now})] if writes else []


def surviving_properties(contributions, lost):
    """For each affected key reinstate the most recent surviving assignment, including null."""
    values = {}
    for key in {k for c in contributions if c["item"]["id"] in lost for k in c["positions"]}:
        winner = max((c for c in contributions if c["item"]["id"] not in lost and key in c["positions"]),
                     key=lambda c: c["positions"][key], default=None)
        values[key] = winner["values"].get(key) if winner else None
    return values


async def erase_support(memory, user, conversation, context):
    """Erase one user's relationship support, with each edge repair and its evidence in one batch."""
    from neo4j_agent_memory.forgetting import record_op

    batches = []
    for edge in await memory._read(Q.ERASE_USER_RELATIONS, {"user": user, "run": conversation}):
        for row in await memory._read(Q.RELATION_CONTRIBUTIONS, edge):
            held = row["contributions"]
            lost = {c["item"]["id"]: c["item"]["rev"] for c in held if c["item"].get("forUserId") == user
                    and (not conversation or conversation in c["item"]["runIds"])}
            if not lost:
                continue
            batches.append([
                (Q.CONTRIBUTIONS_DELETE, {"ids": sorted(lost)}),
                (Q.ERASE_RELATION_CHOICE, dict(edge, props=surviving_properties(held, lost),
                                               unsupported=len(lost) == len(held))),
                record_op([dict(identifier=edge["id"], revision=rev, space="org:") for rev in lost.values()], **context),
            ])
    return batches
