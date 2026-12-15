"""Move only memories supported entirely by the reassigned runs."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Any, Sequence

from neo4j_agent_memory import _identity, keys, queries as Q
from neo4j_agent_memory.errors import NotFoundError
from neo4j_agent_memory.forgetting import withdrawal_op
from neo4j_agent_memory.namespaces._ids import required_id
from neo4j_agent_memory.namespaces.agents import agent_record, workspace
from neo4j_agent_memory.scope import Scope
from neo4j_agent_memory.spaces import sole_supporting_user
from neo4j_agent_memory.write.contributions import reassign

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory


Op = tuple[str, dict[str, Any]]


async def _moves(memory: Memory, scope: Scope, previous: str, agent: str, users: dict[str, str],
                 destinations: dict[str, dict]) -> list[Op]:
    """Plan all changes before committing. Shared support always wins over a direct link."""
    ops: list[Op] = []
    selected = set(users)
    moved, affected = [], []
    for label in ("Statement", "Entity", "Observation", "Reflection", "Skill"):
        # A statement may have a direct conversation and explicit grounding as
        # well. Reflections can reach runs through observations, skills through
        # their version and traces. Keep links to runs left with another agent.
        rows = await memory._read(
            f"MATCH (n:{label} {{space: $space}}) WHERE n.mergedInto IS NULL "
            "OPTIONAL MATCH (n)-[:EXTRACTED_FROM|GROUNDED_IN|DISTILLED_FROM|HAS_VERSION|HAS_STEP|HAS_COMPONENT*1..3]->(x) "
            "OPTIONAL MATCH (m:Message)-[:MENTIONS]->(n) "
            "OPTIONAL MATCH (c:Conversation)-[:HAS_OBSERVATION|HAS_REFLECTION]->(n) "
            "RETURN n.id AS id, n.identifier AS identifier, n.rev AS rev, n.key AS key, "
            "labels(n) AS kinds, n.conversationId AS direct, collect(DISTINCT m.conversationId) AS mentions, "
            "n.name AS name, n.aliases AS aliases, n.description AS description, "
            "collect(DISTINCT c.id) AS conversations, collect(DISTINCT x.conversationId) AS sources",
            {"space": "agent:" + previous},
        )
        for row in rows:
            support = set(row["conversations"]) | set(row["sources"]) | set(row["mentions"])
            if row["direct"]:
                support.add(row["direct"])
            if label == "Statement" and support & selected:
                affected.append(row["id"])
            if not support or not support <= selected:
                continue
            kind = next((k for k in row["kinds"] if k in ("Fact", "Preference", "Decision", "Rule")), label)
            params = {**keys.mint("assign", scope=scope), "id": row["id"], "old": "agent:" + previous,
                      "agentId": agent, "space": "agent:" + agent, "now": memory._now()}
            if row["identifier"] and row["rev"]:
                ops.append(await withdrawal_op(memory, identifier=row["identifier"], rev=row["rev"], space=params["old"],
                                               by=params["stamp"]["principalId"], by_kind=params["stamp"]["principalKind"]))
            if label == "Entity" and row["key"]:
                new_key = keys._key_part("a:" + agent) + "|" + row["key"].partition("|")[2]
                # Look through earlier moves in this batch as well as stored keys.
                # There may be several source agents and only one destination.
                target = destinations.get(new_key)
                if target is None:
                    found = await memory._read(
                        "MATCH (e:Entity {key: $key}) WITH coalesce(e.mergedInto, e.id) AS live "
                        "MATCH (t:Entity {id: live}) RETURN t.id AS id, t.name AS name, t.description AS description",
                        {"key": new_key},
                    )
                    target = found[0] if found else None
                if target:
                    from neo4j_agent_memory.write.resolve import merge_ops

                    shared = Scope("")
                    merge, _ = await merge_ops(memory, shared, row, target, params, params["now"],
                                               workspace_merge=False)
                    ops.extend(merge)
                    if row["description"] and not target["description"]:
                        ops.append((Q.RESOLVE_TARGET_DESCRIPTION, {
                            **params, **shared.params(), "targetId": target["id"],
                            "description": row["description"], "embedding": None,
                        }))
                    ops.append((Q.MENTION_COUNTS_WRITE_SHARED, {**shared.params(), "entityIds": [target["id"]]}))
                    continue
                destinations[new_key] = row
                params["newKey"] = new_key
            text = (f"MATCH (n:{label} {{id: $id}}) WHERE n.space = $old "
                    + _identity.update("n", kind, changed="true")
                    + "SET n.space = $space, n.agentId = $agentId")
            if label in ("Statement", "Observation", "Reflection"):
                params["binding"] = sole_supporting_user({users[run] for run in support})
                if label == "Statement":
                    text += ", n.boundUserId = $binding"
                    moved.append(row["id"])
                else:
                    text += ", n.userId = $binding"
            if "newKey" in params:
                text += ", n.key = $newKey"
            if label == "Entity":
                text += " WITH n MATCH (a:Alias)-[:ALIAS_OF]->(n) SET a.space = $space"
            elif label == "Skill":
                # Draft access follows the owning agent's reviewer grants. Move
                # every part with that owner and leave the draft unpublished.
                text += (
                    " WITH n MATCH (n)-[:HAS_VERSION]->(v:SkillVersion) WHERE v.space = $old "
                    "SET v.space = $space, v.agentId = $agentId "
                    "WITH v MATCH (v)-[:HAS_STEP|HAS_COMPONENT]->(part) "
                    "SET part.space = $space, part.agentId = $agentId"
                )
            ops.append((text, params))
    if affected:
        ops.append((Q.ASSIGN_REBIND, {"ids": affected, "space": "agent:" + previous, "agentId": previous}))
    if moved:
        # Earlier source agents in this batch are already in the destination.
        ops.append((Q.CORROBORATE_STATEMENTS, {"ids": moved}))
    return ops


async def assign(memory: Memory, scope: Scope, conversation_ids: Sequence[str], agent_id: str) -> int:
    workspace(scope)
    required_id(agent_id, "agent_id")
    if isinstance(conversation_ids, (str, bytes)):
        raise TypeError("conversation_ids must be a sequence of ids")
    ids = list(dict.fromkeys(required_id(cid, "conversation_id") for cid in conversation_ids))
    memory._writable()
    async with memory._serial("workbench:agents"):
        agent = await agent_record(memory, agent_id)
        if not agent or agent["status"] != "active":
            raise NotFoundError(f"unknown active agent {agent_id}")
        rows = await memory._read(
            "UNWIND $ids AS id MATCH (c:Conversation {id: id}) WHERE c.userId IS NOT NULL AND NOT c.userId IN $excluded "
            "RETURN c.id AS id, c.agentId AS agent, c.userId AS user",
            {"ids": ids, "excluded": sorted(await memory._forget.excluded_users())},
        )
        missing = set(ids).difference(r["id"] for r in rows)
        if missing:
            raise NotFoundError(f"unknown runs {sorted(missing)}")
        users = {r["id"]: r["user"] for r in rows}
        by_agent = defaultdict(list)
        for row in rows:
            if row["agent"] != agent_id:
                by_agent[row["agent"] or ""].append(row["id"])
        ops = await reassign(memory, by_agent, agent_id, scope=scope)
        if by_agent:
            ops.append((Q.Workbench.ASSIGN, {"ids": ids, "agentId": agent_id}))
            destinations: dict[str, dict] = {}
            for previous, run_ids in sorted(by_agent.items()):
                owners = {cid: users[cid] for cid in run_ids}
                ops.extend(await _moves(memory, scope, previous, agent_id, owners, destinations))
            await memory._write_metadata(ops)
        return sum(map(len, by_agent.values()))
