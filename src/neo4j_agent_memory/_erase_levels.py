"""Prune dependent records before erasing their grounding edges."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from neo4j_agent_memory import keys, queries as Q
from neo4j_agent_memory.forgetting import (
    Op, archived_skill, emptied, record_op, record_targets, remove_ops, retire_proposal,
)
from neo4j_agent_memory.scope import Scope
from neo4j_agent_memory.spaces import sole_supporting_user

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory


async def _candidates(memory: Memory, runs: list[str], user: str, message: str | None,
                      summaries: tuple[str, ...], whole: bool) -> dict[str, set[str]]:
    """Only evidence loss propagates to restatements. Binding changes stay with the item."""
    ids = {label: set() for label in Q.ERASE_SUPPORT}
    statements = ids["Statement"]
    for run in runs:
        params = {"run": run, "message": message, "ids": list(summaries)}
        sources = [Q.ERASE_MESSAGE_STATEMENTS] if message else Q.ERASE_STATEMENTS.values()
        for query in sources:
            statements.update(row["id"] for row in await memory._read(query, params))
        if not message or summaries:
            ids["Reflection"].update(row["id"] for row in await memory._read(Q.ERASE_REFLECTIONS, params))
        if not message:
            ids["Skill"].update(row["id"] for row in await memory._read(Q.ERASE_SKILLS, params))
    for key in sorted(statements):
        statements.update(row["id"] for row in await memory._read(Q.ERASE_PEERS, {"id": key}))
    if not message:
        for run in runs:
            statements.update(row["id"] for row in await memory._read(Q.ERASE_DIRECT, {"run": run}))
    if whole:
        statements.update(row["id"] for row in await memory._read(Q.ERASE_BOUND, {"user": user}))
        for row in await memory._read(Q.ERASE_PREVIOUS, {"user": user}):
            for label in row["labels"]:
                if label in ids:
                    ids[label].add(row["id"])
    return ids


async def _retain_skill(memory: Memory, row: dict, left: list, removed: list, context: dict) -> list[Op]:
    """Version grounding is independent. A sibling version cannot keep erased text alive."""
    counts = {source["version"]: 0 for source in removed}
    for source in left:
        if source["version"] in counts:
            counts[source["version"]] += 1
    ops: list[Op] = []
    kept = [{"id": key, "count": count} for key, count in counts.items() if count]
    if kept:
        ops.append((Q.ERASE_VERSION_COUNTS, {"counts": kept}))
    lost = [key for key, count in counts.items() if not count]
    if lost:
        versions = await memory._read(
            Q.ERASE_LOST_VERSIONS,
            {"identifier": row["identifier"], "lost": lost},
        )
        for record in versions:
            skill, version = record["skill"], record["version"]
            ops.extend([
                (Q.ERASE_VERSION_PARTS, {"id": version["id"]}),
                (Q.ERASE_VERSION, {"id": version["id"], "props": emptied(version)}),
            ])
            if skill.get("latestVersionId") == version["id"]:
                ops.append((Q.ERASE_ARCHIVE, {"identifier": row["identifier"], "props": archived_skill(skill)}))
            if version.get("rev"):
                ops.append(record_op([{**row, "revision": version["rev"]}], **context))
    return ops


async def _retained(memory: Memory, label: str, row: dict, binding: str | None, removed: list,
                    runs: list[str], context: dict, *, message: str | None) -> list[Op]:
    bind = row["space"].startswith("agent:")
    clear = not message and row["direct"] in runs
    ops = []
    key = {"identifier": row["identifier"]}
    if bind or clear or (label == "Reflection" and removed):
        ops.append((Q.ERASE_RETAIN[label], {**key, "bind": bind, "user": binding, "clearRun": clear,
                                           "gone": sorted({s["id"] for s in removed})}))
    if label == "Statement":
        records = await record_targets(memory, [(Q.ERASE_HISTORY_TARGETS, key)], context)
        if records:
            ops.extend([(Q.ERASE_HISTORY, key), *records])
    return ops


def _drop(label: str, props: dict, context: dict) -> list[Op]:
    return [*remove_ops(label, props["identifier"]), record_op([props], **context)]


async def _entities(memory: Memory, params: dict, context: dict, *, whole: bool, agent: str | None = None,
                    user: str | None = None, conversation: str | None = None):
    from neo4j_agent_memory._relationships import erase_support, has_other_relationship

    batches = []
    ids = set()
    relationships = []
    endpoints = set()
    if agent is not None:
        ids.update(row["id"] for row in await memory._read(Q.CONTRIBUTION_ENTITIES, {"agentId": agent}))
    else:
        if user and not params["message"]:
            ids.update(row["id"] for row in await memory._read(
                Q.ERASE_USER_CONTRIBUTIONS, {"user": user, "run": conversation}))
        shape = "message" if params["message"] else "run"
        for run in params["runs"]:
            source = {"run": run, "message": params["message"]}
            ids.update(row["id"] for row in await memory._read(Q.ERASE_ENTITY_KEYS[shape], source))
            batches.append([(Q.ERASE_RELATION_SOURCES[shape], source)])
        if user and not params["message"]:
            relationships = await erase_support(memory, user, conversation, context)
            endpoints = {i for ends, _ in relationships for i in ends if i}
            ids.update(endpoints)
    if not ids and not relationships:
        return batches

    from neo4j_agent_memory.write.remove_contributions import read_entities, retire_entities

    entities = await read_entities(memory, ids)
    survivors, lost_messages = {}, set()
    for row in entities.values():
        if not row["identifier"]:
            continue
        gone = {s["id"] for s in row["sources"] if s["run"] in params["runs"]
                and (not params["message"] or s["id"] == params["message"])}
        lost_messages.update(gone)
        other_runs = {s["run"] for s in row["sources"] if s["id"] not in gone}
        keep, removed = [], []
        for item in row["contributions"]:
            runs = item.get("runIds") or []
            remaining = [r for r in runs if r not in params["runs"] or r in other_runs]
            # An administrator and Unassigned both have the empty agent id.
            owned = agent is not None and item["source"] != "admin" and item["agentId"] == agent
            served = (user and item.get("forUserId") == user and
                      (whole or (not params["message"] and item["source"] == "explicit" and conversation in runs)))
            if owned or served or (item["source"] == "extract" and runs and not remaining):
                removed.append(item)
            else:
                if remaining != runs and item["source"] == "extract":
                    item = {**item, "runIds": remaining}
                keep.append(item)
        endpoint = row["id"] in endpoints
        changed = bool(gone) or keep != row["contributions"]
        if not endpoint and not changed:
            continue
        # A narrower deletion that removes a workspace entity's last supporting message
        # retires it too: afterwards no evidence would lead the user's erasure back to it.
        drop = (not other_runs and not keep
                and (whole or endpoint or bool(gone) or any(c["source"] == "explicit" for c in removed))
                and not await has_other_relationship(memory, row["key"], user=user, conversation=conversation))
        if drop or changed:
            survivors[row["id"]] = None if drop else keep

    batches.extend(await retire_entities(memory, entities, survivors, context, lost_messages=lost_messages,
                                         relationships=relationships))
    return batches


async def erase_agent(memory: Memory, agent: str, context: dict) -> None:
    params = {"space": "agent:" + agent, "agentId": agent}
    batches = await _entities(memory, {"runs": [], "message": None}, context, whole=True, agent=agent)
    gone = set()
    for label, query in Q.ERASE_AGENT_ITEMS.items():
        for row in await memory._read(query, params):
            if row["identifier"]:
                if label in ("Statement", "Observation", "Reflection") and row["id"]:
                    gone.add(row["id"])
                batches.append(_drop(label, row, context))
    if gone:
        # The source runs remain personal. Only the erased agent's derived
        # items and their contributions to the review queue disappear.
        batches.insert(0, await _proposals(memory, gone, gone, {}, [], None, "", context))
    for query in (*Q.ERASE_AGENT_RECORDS.values(), *Q.ERASE_AGENT_ASSIGNMENTS.values()):
        batches.append([(query, params)])
    await memory._write_metadata([op for batch in batches for op in batch])


async def _proposals(memory: Memory, touched: set[str], gone: set[str], bindings: dict[str, str | None],
                     runs: list[str], message: str | None, user: str, context: dict) -> list[Op]:
    from neo4j_agent_memory.write.curation import recount, score

    proposals = {}
    params = {"ids": sorted(touched), "gone": sorted(gone)}
    for query in (*Q.ERASE_PROPOSALS.values(), Q.ERASE_MERGED_PROPOSALS):
        for row in await memory._read(query, params):
            proposals[row["props"]["id"]] = row["props"]
    ops = []
    for p in proposals.values():
        if p["status"] in ("removed", "erased"):
            continue
        if p["itemId"] in gone or p.get("targetId") in gone:
            if p["status"] in ("proposed", "rejected"):
                ops.append((Q.ERASE_PROPOSAL, {"id": p["id"]}))
                continue
            changes = retire_proposal(context)
        else:
            revisions = dict(zip(p["supportIds"], p.get("supportRevs", ())))
            ids, inputs = await recount(memory, [i for i in p["supportIds"] if i not in gone],
                                        excluding_runs=() if message else runs, excluding_message=message,
                                        proposal=p)
            changes = dict(inputs=json.dumps(inputs, sort_keys=True), score=score(inputs),
                           supportIds=ids, supportRevs=[revisions[i] for i in ids if i in revisions])
            if p["status"] == "proposed" and (ids != p["supportIds"] or changes["inputs"] != p["inputs"]):
                # An approval of the old evidence cannot publish the smaller group.
                changes.update(id=keys.new_id(), band="review")
            if not message and p.get("previousConversation") in runs:
                changes.update(previousConversation=None, previousMessageIndex=None)
            if p.get("previousBinding") == user and p["itemId"] in bindings:
                changes["previousBinding"] = bindings[p["itemId"]]
        ops.append((Q.ERASE_RECOUNT, {"id": p["id"], "changes": changes}))
    return ops


async def across_levels(memory: Memory, scope: Scope, context: dict, message: str | None = None, *,
                        summaries: tuple[str, ...] = ()) -> list[list[Op]]:
    """Each inner group is committed together. Source runs are removed by the caller afterwards."""
    space = "user:" + scope.user_id if scope.user_id else "org:"
    query = Q.for_user(scope, user=Q.ERASE_LEVEL_RUNS_USER, shared=Q.ERASE_LEVEL_RUNS_SHARED)
    found = await memory._read(query, {**scope.params(), "message": message, "drawnSummaries": list(summaries)})
    runs = [r["id"] for r in found]
    gone = {i for r in found for i in r["proposedSummaries"]}
    touched = set(gone)
    bindings = {}
    drops = {}
    binding_only = []
    whole = scope.conversation_id is None and message is None
    batches = await _entities(memory, {"runs": runs, "message": message}, context, whole=whole,
                              user=scope.user_id, conversation=scope.conversation_id)
    if not runs and not whole:
        return batches
    candidates = await _candidates(memory, runs, scope.user_id, message, summaries, whole)
    for label, ids in candidates.items():
        for key in sorted(ids):
            rows = await memory._read(Q.ERASE_SUPPORT[label], {"id": key})
            if not rows:
                continue
            row = rows[0]
            removed, left = [], []
            for source in row["sources"]:
                lost = source["run"] in runs and (
                    not message or (label == "Statement" and source["id"] == message)
                    or (label == "Reflection" and source["id"] in summaries))
                (removed if lost else left).append(source)
            binding = row["bound"] == scope.user_id or scope.user_id in row["bindings"]
            private = not message and row["privateRun"] in runs
            direct = private or (not message and row["direct"] in runs)
            served = whole and row.get("served") == scope.user_id
            if not removed and not (whole and binding) and not direct and not served:
                continue
            # Independent evidence can retain a derived statement. A team
            # write made for this user goes with them even after publication.
            drop = served or not left
            survivor = sole_supporting_user({s["user"] for s in left})
            if label == "Statement" or row["proposed"]:
                touched.add(row["id"])
                if drop:
                    gone.add(row["id"])
                elif scope.user_id in row["bindings"]:
                    bindings[row["id"]] = survivor
            if drop:
                ops = _drop(label, row, context)
                if label == "Statement":
                    drops[key] = ops
            elif label == "Skill":
                ops = await _retain_skill(memory, row, left, removed, context)
            else:
                ops = await _retained(memory, label, row, survivor, removed, runs, context, message=message)
            if not removed and (private or (not direct and scope.user_id in row["bindings"])):
                # The private binding or source run may be the last way to find
                # this item. Finish its erasure in the batch that clears it.
                binding_only.append(ops)
            elif ops:
                batches.append(ops)
    if sources := touched.intersection(candidates["Statement"]):
        # A different member supplied this head's words. Retire the head in
        # the same batch that scrubs the private link to its wording source.
        for row in await memory._read(Q.ERASE_WORDING, {"ids": sorted(sources)}):
            key = row["id"]
            if key not in gone:
                gone.add(key)
                touched.add(key)
                drops[key] = _drop("Statement", row, context)
                binding_only.append(drops[key])
    if drops:
        # Avoid sending every deleted id again with every owner's batch.
        for row in await memory._read(Q.ERASE_MEMBERS, {"ids": sorted(drops)}):
            returning = [i for i in row["members"] if i not in gone]
            if returning:
                owner = row["owner"]
                drops[owner].insert(0, (Q.ERASE_UNHIDE, {"owner": owner, "ids": returning}))
    if touched:
        # Scrub the private review copy before deleting its source. A resumed
        # batch must never depend on a grounding link that has already gone.
        updates = await _proposals(memory, touched, gone, bindings, runs, message, scope.user_id, context)
        updates.extend(op for batch in binding_only for op in batch)
        if updates:
            batches.insert(0, updates)
    if message is None:
        heads = {}
        routes = [("conversationId", run) for run in runs]
        if whole:
            routes.extend([("space", space), ("boundUserId", scope.user_id), ("userId", scope.user_id)])
        for field, value in routes:
            for row in await memory._read(Q.ERASE_EMPTY_HEADS[field], {"id": value}):
                heads[row["identifier"]] = row
        for row in heads.values():
            batches.append(_drop("MemoryRevision", row, context))
        for run in runs:
            batches.append([(Q.ERASE_SETS, {"id": run}), (Q.ERASE_VERDICTS, {"id": run})])
    return batches
