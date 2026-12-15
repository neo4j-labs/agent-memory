"""One description per agent and served user. Materialize the winner on the live entity."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from neo4j_agent_memory import keys
from neo4j_agent_memory import queries as Q

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory
    from neo4j_agent_memory.scope import Scope


Op = tuple[str, dict[str, Any]]


async def agent_of(memory: Memory, conversation_id: str) -> str:
    """The run's current assignment, even for a flush scheduled without an agent."""
    rows = await memory._read(Q.CONVERSATION_AGENT, {"conversationId": conversation_id})
    return (rows[0]["agentId"] if rows else None) or ""


async def _winning_item(memory: Memory, contributions: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    from neo4j_agent_memory.namespaces.runs import successful_runs

    # Explicit writes name their conversation for erasure only. A successful
    # run counts towards the rank of an extracted description alone.
    runs = sorted({r for item in contributions if item["source"] == "extract" for r in item["runIds"]})
    successes = await successful_runs(memory, runs) if len(contributions) > 1 else set()

    def rank(item: Mapping[str, Any]) -> tuple:
        support = set(item["runIds"]) if item["source"] == "extract" else set()
        return (item.get("description") is not None, item.get("source") == "admin",
                len(support & successes), len(support), item["updatedAt"], item["id"])

    return max(contributions, key=rank)


async def _winner(memory: Memory, contributions: Sequence[Mapping[str, Any]]) -> str | None:
    return (await _winning_item(memory, contributions)).get("description") if contributions else None


def _contribution_id(entity: str, agent: str, user: str | None, admin: bool = False) -> str:
    if user:
        # An opaque component prevents separators in either id from
        # crossing the boundary between the two, even for Unassigned.
        return keys.derived_id("user-contribution", entity, keys.derived_id(agent), user)
    return keys.derived_id("admin-contribution" if admin else "entity-contribution", entity, agent)


async def prepare(
    memory: Memory, rows: list[dict[str, Any]], agent: str, now: datetime, *, user: str | None,
    run_id: str | None = None, admin: bool = False, explicit: bool = False,
) -> list[Op]:
    """Replace each proposed description with the chosen one before embedding it.

    The entity's own write and each contribution write share the window's transaction.
    For a replay, keep the original support and time as well as the revision.
    """
    writes: list[dict[str, Any]] = []
    for row in rows:
        found = await memory._read(Q.ENTITY_CONTRIBUTIONS, {"key": row["key"]})
        stored = found[0] if found else {}
        # Administrator descriptions and Unassigned use different contribution
        # identities even though neither has a named agent.
        contributions = {c["id"]: c for c in stored.get("contributions", ())}
        if stored:
            row["id"] = stored["id"]
            row["canonical"] = stored["name"]
        key = _contribution_id(row["id"], agent, user, admin)
        previous = contributions.get(key, {})
        # A name alone can be poisoned. Preserve its attribution without
        # taking precedence over a description or clearing an existing one.
        if row.get("description") is not None or ((explicit or memory.config.curation.enabled) and not previous.get("description")):
            row.setdefault("description", None)
            source = "admin" if admin else "explicit" if explicit else "extract"
            support = [run_id] if run_id and not admin else []
            if source == previous.get("source") == "extract":
                support = sorted(set(previous["runIds"]).union(support))
            if (previous.get("description"), previous.get("source"), previous.get("runIds")) != (
                row["description"], source, support
            ):
                item = {
                    "id": key, "agentId": agent, "forUserId": user or None,
                    "source": source, "description": row["description"], "runIds": support,
                    "updatedAt": now, "rev": keys.new_rev(), "stamp": row["stamp"],
                }
                contributions[key] = item
                writes.append({"key": stored.get("key", row["key"]), **item})
        if contributions:
            row["description"] = await _winner(memory, list(contributions.values()))
    return [(Q.CONTRIBUTIONS_WRITE, {"contributions": writes, "now": now})] if writes else []


async def _choice(memory: Memory, key: str, entity: Mapping[str, Any], remaining: list[dict[str, Any]],
                  *, aliases: list[str] | None = None, identity: dict | None = None) -> list[Op]:
    description = await _winner(memory, remaining)
    if description == entity["description"]:
        return []
    name = entity["name"]
    vector, = await memory._embed([f"{name}: {description}" if description else name])
    return [(Q.CONTRIBUTION_CHOICE, {
        **(identity or keys.mint("choose")), "key": key, "description": description, "embedding": vector,
        "aliases": aliases, "now": memory._now(),
    })]


async def _entities(memory: Memory, agent: str):
    for row in await memory._read(Q.CONTRIBUTION_ENTITIES, {"agentId": agent}):
        key = row["key"]
        current = await memory._read(Q.ENTITY_CONTRIBUTIONS, {"key": key})
        if current:
            yield key, current[0]


async def remove(memory: Memory, agent: str, *, since: datetime | None = None) -> int:
    """Remove one agent's versions and re-choose without disturbing other contributors."""
    memory._writable()
    ops: list[Op] = []
    removed = 0
    async for key, entity in _entities(memory, agent):
        contributions = entity["contributions"]
        ids = [c["id"] for c in contributions if c["source"] != "admin" and c["agentId"] == agent
               and (since is None or c["updatedAt"] >= since)]
        if not ids:
            continue
        remaining = [c for c in contributions if c["id"] not in ids]
        ops.append((Q.CONTRIBUTIONS_DELETE, {"ids": ids}))
        ops.extend(await _choice(memory, key, entity, remaining))
        if not remaining:
            ops.append((Q.UNSUPPORTED_ENTITY_DELETE, {"key": key}))
        removed += len(ids)
    if ops:
        await memory._write_metadata(ops)
    return removed


async def reassign(memory: Memory, moves: Mapping[str, Sequence[str]], new_agent: str, *, scope: Scope) -> list[Op]:
    """Combine all sources of an entity once, even when a batch moves runs from several agents."""
    selected = {agent: set(ids) for agent, ids in moves.items()}
    ops: list[Op] = []
    seen: set[str] = set()
    for previous in selected:
        async for key, entity in _entities(memory, previous):
            if key in seen:
                continue
            seen.add(key)
            remaining = {c["id"]: c for c in entity["contributions"]}
            # Reassignment can converge several agents, but never their users.
            groups: dict[str | None, list[dict]] = {}
            for item in entity["contributions"]:
                if (item["source"] == "extract" and item["runIds"]
                        and set(item["runIds"]) <= selected.get(item["agentId"], set())):
                    groups.setdefault(item.get("forUserId"), []).append(remaining.pop(item["id"]))
            for user, moving in groups.items():
                into = _contribution_id(entity["id"], new_agent, user)
                target = remaining.get(into)
                candidates = [*moving, target] if target else moving
                winner = await _winning_item(memory, candidates)
                if not target:
                    # Keep the winning revision when only the owning agent changes.
                    ops.append((Q.CONTRIBUTION_MOVE, {"id": winner["id"], "newId": into, "agentId": new_agent}))
                combined = {**winner, "id": into, "key": key, "agentId": new_agent,
                            "runIds": sorted({cid for item in candidates for cid in item["runIds"]})}
                if len(candidates) > 1:
                    obsolete = [item["id"] for item in moving if target or item["id"] != winner["id"]]
                    ops.append((Q.CONTRIBUTIONS_DELETE, {"ids": obsolete}))
                    combined.update(keys.mint("assign", scope=scope))
                    ops.append((Q.CONTRIBUTIONS_WRITE, {"contributions": [combined], "now": memory._now()}))
                remaining[into] = combined
            if groups:
                ops.extend(await _choice(memory, key, entity, list(remaining.values())))
    return ops


async def refresh(memory: Memory, run_id: str | None = None) -> None:
    """Re-evaluate support when a run's effective verdict changes."""
    ops = []
    for row in await memory._read(Q.CONTRIBUTION_REFRESH, {"runId": run_id}):
        key = row["key"]
        current = await memory._read(Q.ENTITY_CONTRIBUTIONS, {"key": key})
        if current:
            ops += await _choice(memory, key, current[0], current[0]["contributions"])
    if ops:
        await memory._write_metadata(ops)
