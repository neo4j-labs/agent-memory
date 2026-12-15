"""Prune dependent records before erasing their grounding edges."""

from __future__ import annotations

import json
from collections import defaultdict
from typing import TYPE_CHECKING

from neo4j_agent_memory import keys, queries as Q
from neo4j_agent_memory.forgetting import Op, archived_skill, emptied, record_op, record_targets, remove_ops
from neo4j_agent_memory.scope import Scope

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory


_SETS = (
    "MATCH (c:Conversation {id:$id})<-[i:INCLUDES]-(r:RunSet) "
    "SET r.erasedMembers=coalesce(r.erasedMembers,0)+1 DELETE i"
)
_VERDICTS = "MATCH (c:Conversation {id:$id})-[:HAS_VERDICT]->(v:Verdict) DETACH DELETE v"

_EMPTY_HEADS = (
    "MATCH (r:MemoryRevision) WHERE r.emptied=true AND r.head=true AND r.space IS NOT NULL "
    "AND (r.conversationId IN $runs OR ($whole AND "
    "(r.space=$space OR r.boundUserId=$user OR r.userId=$user))) "
    "RETURN r.identifier AS identifier, r.space AS space"
)

_TRIM_RELATION_SOURCES = (
    "MATCH (m:Message) WHERE m.conversationId IN $runs AND ($message IS NULL OR m.id=$message) "
    "WITH collect(m.id) AS gone MATCH (e:Entity {space:'org:'})-[r]->(:Entity) "
    "WHERE any(id IN r.sourceMessages WHERE id IN gone) SET r.sourceMessages=[id IN r.sourceMessages WHERE NOT id IN gone]"
)
_ENTITIES = (
    "MATCH (e:Entity {space:'org:'}) "
    "OPTIONAL MATCH (e)-[:MENTIONS|EXTRACTED_FROM]-(m:Message) "
    "WITH e, collect(DISTINCT m.id) AS sources, "
    "collect(DISTINCT CASE WHEN m.conversationId IN $runs AND ($message IS NULL OR m.id=$message) "
    "THEN m.id END) AS gone, collect(DISTINCT CASE WHEN $message IS NULL OR m.id<>$message "
    "THEN m.conversationId END) AS otherRuns "
    "OPTIONAL MATCH (e)<-[:CONTRIBUTES_TO]-(c:EntityContribution) "
    "RETURN e.key AS key, e.name AS name, e.description AS description, e.identifier AS identifier, "
    "e.space AS space, sources, gone, otherRuns, collect(properties(c)) AS contributions"
)


def _support(label: str, path: str) -> str:
    # Resolve a restatement through the other statement's evidence, not
    # through a user binding (a reviewer may already have released it).
    extra = ""
    peers = ""
    if label == "Statement":
        peers = "OPTIONAL MATCH (n)-[:RESTATES]-(peer:Statement) WHERE peer.space=n.space "
        extra = ", collect(DISTINCT peer.id) AS peers, n.mergedInto AS owner"
    if label == "Skill":
        path = "[:HAS_VERSION]->(v:SkillVersion)-[:DISTILLED_FROM]"
    version = ", version:v.id" if label == "Skill" else ""
    return (
        f"MATCH (n:{label}) WHERE n.identifier IS NOT NULL AND NOT n.space STARTS WITH 'user:' "
        f"{peers}OPTIONAL MATCH (n)<-[:PROPOSES]-(p:Proposal) "
        f"OPTIONAL MATCH (n)-{path}->(s) "
        "OPTIONAL MATCH (c:Conversation {id:s.conversationId}) "
        "RETURN n.identifier AS identifier, n.id AS id, n.space AS space, n.boundUserId AS bound, "
        "n.conversationId AS direct, count(p)>0 AS proposed, collect(DISTINCT p.previousBinding) AS bindings, "
        "collect(DISTINCT CASE WHEN c.id IS NOT NULL THEN "
        f"{{id:s.id, run:c.id, user:c.userId{version}}} END) AS sources{extra}"
    )


async def _retain_skill(memory: Memory, row: dict, left: list, removed: list, context: dict) -> list[Op]:
    """Version grounding is independent. A sibling version cannot keep erased text alive."""
    counts = {source["version"]: 0 for source in removed}
    for source in left:
        if source["version"] in counts:
            counts[source["version"]] += 1
    ops: list[Op] = []
    kept = [{"id": key, "count": count} for key, count in counts.items() if count]
    if kept:
        ops.append(("UNWIND $counts AS row MATCH (v:SkillVersion {id:row.id}) SET v.memberCount=row.count",
                    {"counts": kept}))
    lost = [key for key, count in counts.items() if not count]
    if lost:
        versions = await memory._read(
            "MATCH (s:Skill {identifier:$identifier})-[:HAS_VERSION]->(v:SkillVersion) WHERE v.id IN $lost "
            "RETURN properties(s) AS skill, properties(v) AS version",
            {"identifier": row["identifier"], "lost": lost},
        )
        for record in versions:
            skill, version = record["skill"], record["version"]
            ops.extend([
                ("MATCH (v:SkillVersion {id:$id})-[:HAS_STEP|HAS_COMPONENT]->(part) DETACH DELETE part",
                 {"id": version["id"]}),
                ("MATCH (v:SkillVersion {id:$id}) SET v = $props", {"id": version["id"], "props": emptied(version)}),
            ])
            if skill.get("latestVersionId") == version["id"]:
                ops.append(("MATCH (s:Skill {identifier:$identifier}) SET s = $props",
                            {"identifier": row["identifier"], "props": archived_skill(skill)}))
            if version.get("rev"):
                ops.append(record_op([{**row, "revision": version["rev"]}], **context))
    return ops


async def _retained(memory: Memory, label: str, row: dict, binding: str | None, removed: list,
                    runs: list[str], context: dict, *, message: str | None) -> list[Op]:
    changes = []
    params = {"identifier": row["identifier"]}
    if row["space"].startswith("agent:"):
        prop = "userId" if label == "Reflection" else "boundUserId"
        changes.append(f"n.{prop}=$user")
        params["user"] = binding
    if not message and row["direct"] in runs:
        changes.append("n.conversationId=null")
    if label == "Reflection" and removed:
        changes.append("n.sourceIds=[i IN n.sourceIds WHERE NOT i IN $gone]")
        params["gone"] = sorted({s["id"] for s in removed})
    ops = []
    if changes:
        ops.append((f"MATCH (n:{label} {{identifier:$identifier}}) SET " + ", ".join(changes), params))
    if label == "Statement":
        # A direct conversation or a former user binding can be the only
        # surviving link to the owner of older, ungrounded text.
        history = ("MATCH (n:Statement {identifier:$identifier})-[:EARLIER_REVISION]->(r:MemoryRevision) "
                   "WHERE r.head=false ")
        target = history + "RETURN n.identifier AS identifier, n.space AS space, r.rev AS revision"
        key = {"identifier": row["identifier"]}
        records = await record_targets(memory, [(target, key)], context)
        if records:
            ops.extend([(history + "DETACH DELETE r", key), *records])
    return ops


def _drop(label: str, props: dict, context: dict) -> list[Op]:
    return [*remove_ops(label, props["identifier"]), record_op([props], **context)]


async def _entities(memory: Memory, params: dict, context: dict, *, whole: bool, agent: str | None = None):
    batches = []
    rows = await memory._read(_ENTITIES, params)
    for row in rows:
        if not row["identifier"]:
            continue
        keep, removed, ops = [], [], []
        for item in row["contributions"]:
            runs = item.get("runIds") or []
            remaining = [r for r in runs if r not in params["runs"] or (params["message"] and r in row["otherRuns"])]
            # An administrator and Unassigned both have the empty agent id.
            owned = item["source"] != "admin" and item["agentId"] == agent
            if owned or (item["source"] == "extract" and runs and not remaining):
                removed.append(item)
                ops.append((Q.CONTRIBUTIONS_DELETE, {"ids": [item["id"]]}))
            else:
                if remaining != runs:
                    ops.append(("MATCH (c:EntityContribution {id:$id}) SET c.runIds=$runs",
                                {"id": item["id"], "runs": remaining}))
                    item["runIds"] = remaining
                keep.append(item)
        if not ops and not row["gone"]:
            continue
        left = len(set(row["sources"]) - set(row["gone"]))
        if whole and not left and not keep:
            batches.append(_drop("Entity", row, context))
            continue
        if removed:
            ops.append(record_op([{**row, "revision": c["rev"]} for c in removed], **context))
        if row["gone"]:
            ops.append(("MATCH (e:Entity {key:$key}) SET e.mentionCount=$count", {"key": row["key"], "count": left}))
        if row["contributions"]:
            from neo4j_agent_memory.write.contributions import _choice

            ops.extend(await _choice(memory, row["key"], row, keep))
        batches.append(ops)
    return batches


async def erase_agent(memory: Memory, agent: str, context: dict) -> None:
    params = {"space": "agent:" + agent, "agent": agent}
    batches = await _entities(memory, {"runs": [], "message": None}, context, whole=True, agent=agent)
    gone = set()
    for label in ("Statement", "Observation", "Reflection", "Skill", "Entity", "Community", "MemoryRevision"):
        for row in await memory._read(f"MATCH (n:{label} {{space:$space}}) "
                                      "RETURN n.id AS id, n.identifier AS identifier, n.space AS space", params):
            if row["identifier"]:
                if label in ("Statement", "Observation", "Reflection") and row["id"]:
                    gone.add(row["id"])
                batches.append(_drop(label, row, context))
    if gone:
        # The source runs remain personal. Only the erased agent's derived
        # items and their contributions to the review queue disappear.
        batches.insert(0, await _proposals(memory, gone, gone, {}, [], None, "", context))
    for label in ("RunSet", "Marker", "DistillationRun"):
        batches.append([(f"MATCH (n:{label} {{agentId:$agent}}) DETACH DELETE n", params)])
    for label in ("Conversation", "Message", "ReasoningTrace", "AgentStep", "ToolCall"):
        batches.append([(f"MATCH (n:{label} {{agentId:$agent}}) SET n.formerAgentId=$agent, n.agentId=''", params)])
    await memory._write_metadata([op for batch in batches for op in batch])


async def _proposals(memory: Memory, touched: set[str], gone: set[str], bindings: dict[str, str | None],
                     runs: list[str], message: str | None, user: str, context: dict) -> list[Op]:
    from neo4j_agent_memory.write.curation import recount, score

    rows = await memory._read(
        "MATCH (p:Proposal) WHERE p.itemId IN $ids OR any(i IN p.supportIds WHERE i IN $ids) "
        "OR p.targetId IN $gone RETURN properties(p) AS props", {"ids": sorted(touched), "gone": sorted(gone)})
    ops = []
    for row in rows:
        p = row["props"]
        if p["status"] in ("removed", "erased"):
            continue
        if p["itemId"] in gone or p.get("targetId") in gone:
            if p["status"] in ("proposed", "rejected"):
                ops.append(("MATCH (p:Proposal {id:$id}) DETACH DELETE p", {"id": p["id"]}))
                continue
            changes = dict(status="erased", inputs="{}", supportIds=[], supportRevs=[], score=None,
                           reviewText=None, previousBinding=None, priorPromotion=None, reason=None,
                           decidedAt=context["at"], decidedBy=context["by"], decidedByKind=context["by_kind"])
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
            if p.get("previousBinding") == user and p["itemId"] in bindings:
                changes["previousBinding"] = bindings[p["itemId"]]
        ops.append(("MATCH (p:Proposal {id:$id}) SET p += $changes", {"id": p["id"], "changes": changes}))
    return ops


async def across_levels(memory: Memory, scope: Scope, context: dict, message: str | None = None, *,
                        summaries: tuple[str, ...] = ()) -> list[list[Op]]:
    """Each inner group is committed together. Source runs are removed by the caller afterwards."""
    found = await memory._read(Q.ERASE_LEVEL_RUNS, {**scope.params(), "message": message})
    runs = [r["id"] for r in found]
    gone = {i for r in found for i in r.get("proposedSummaries", ()) if not message or i in summaries}
    touched = set(gone)
    bindings = {}
    binding_only = []
    whole = scope.conversation_id is None and message is None
    if not runs and not whole:
        return []
    params = {"runs": runs, "message": message, "user": scope.user_id, "whole": whole}
    batches = await _entities(memory, params, context, whole=whole)
    if runs:
        batches.append([(_TRIM_RELATION_SOURCES, params)])
    for label, path in (
        ("Statement", "[:GROUNDED_IN|EXTRACTED_FROM]"),
        ("Reflection", "[:GROUNDED_IN*1..2]"),
        ("Skill", "[:HAS_VERSION|DISTILLED_FROM*2]"),
    ):
        rows = await memory._read(_support(label, path), {})
        by_id = {row["id"]: row["sources"] for row in rows}
        members = defaultdict(list)
        drops = {}
        for row in rows:
            if row.get("owner"):
                members[row["owner"]].append(row["id"])
        for row in rows:
            # A merge corroborates the proposal. Only this statement and its
            # same-space restatements supply evidence for its own wording.
            sources = [*row["sources"], *(s for peer in row.get("peers", ()) for s in by_id.get(peer, ()))]
            removed, left = [], []
            for source in sources:
                lost = source["run"] in runs and (
                    not message or (label == "Statement" and source["id"] == message)
                    or (label == "Reflection" and source["id"] in summaries))
                (removed if lost else left).append(source)
            binding = row["bound"] == scope.user_id or scope.user_id in row["bindings"]
            direct = not message and row["direct"] in runs
            if not removed and not (whole and binding) and not direct:
                continue
            users = {s["user"] for s in left}
            survivor = next(iter(users)) if len(users) == 1 else None
            # Only the representative has a PROPOSES link. Until a decision,
            # the other statements are named solely in Proposal.supportIds.
            if label == "Statement" or row["proposed"] or row.get("owner"):
                touched.add(row["id"])
                if not left:
                    gone.add(row["id"])
                elif scope.user_id in row["bindings"]:
                    bindings[row["id"]] = survivor
            if not left:
                ops = _drop(label, row, context)
                if row["id"] in members:
                    drops[row["id"]] = ops
            elif label == "Skill":
                ops = await _retain_skill(memory, row, left, removed, context)
            else:
                ops = await _retained(memory, label, row, survivor, removed, runs, context, message=message)
            if not removed and not direct and scope.user_id in row["bindings"]:
                # The private binding may be the last way to find this item on
                # restart. Finish its erasure in the batch that clears the binding.
                binding_only.append(ops)
            elif ops:
                batches.append(ops)
        for owner, ops in drops.items():
            returning = [i for i in members[owner] if i not in gone]
            if returning:
                ops.insert(0, ("UNWIND $ids AS id MATCH (m:Statement {id:id, mergedInto:$owner}) "
                               "REMOVE m.mergedInto", {"ids": returning, "owner": owner}))
    if touched:
        # Scrub the private review copy before deleting its source. A resumed
        # batch must never depend on a grounding link that has already gone.
        updates = await _proposals(memory, touched, gone, bindings, runs, message, scope.user_id, context)
        updates.extend(op for batch in binding_only for op in batch)
        if updates:
            batches.insert(0, updates)
    if message is None:
        space = "user:" + scope.user_id if scope.user_id else "org:"
        # An emptied primary no longer has a node under its old memory label.
        # A later erasure must still retire the identifier and its history.
        for row in await memory._read(_EMPTY_HEADS, {"runs": runs, "whole": whole, "space": space, "user": scope.user_id}):
            batches.append(_drop("MemoryRevision", row, context))
        for run in runs:
            batches.append([(_SETS, {"id": run}), (_VERDICTS, {"id": run})])
    return batches
