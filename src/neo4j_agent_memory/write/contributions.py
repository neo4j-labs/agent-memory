"""One description per agent and served user. Materialize the winner on the live entity."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Sequence

from neo4j_agent_memory import keys
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory._batching import batches
from neo4j_agent_memory._verdict_read import outcomes

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory
    from neo4j_agent_memory.scope import Scope


Op = tuple[str, dict[str, Any]]


async def agent_of(memory: Memory, conversation_id: str) -> str:
    """The run's current assignment, even for a flush scheduled without an agent."""
    rows = await memory._read(Q.CONVERSATION_AGENT, {"conversationId": conversation_id})
    return (rows[0]["agentId"] if rows else None) or ""


async def _successful_support(memory: Memory, groups: Iterable[Sequence[Mapping[str, Any]]],
                              known: dict[str, str | None]) -> set[str]:
    # Explicit writes name their conversation for erasure only. Only competing
    # descriptions need a verdict lookup, shared across all entities.
    runs = {r for items in groups if len(items) > 1 for item in items
            if item["source"] == "extract" for r in item["runIds"]}
    known.update(await outcomes(memory, sorted(runs.difference(known))))
    return {cid for cid in runs if known[cid] == "success"}


def _winning_item(contributions: Sequence[Mapping[str, Any]], successes: set[str]) -> Mapping[str, Any]:
    def rank(item: Mapping[str, Any]) -> tuple:
        support = set(item["runIds"]) if item["source"] == "extract" else set()
        return (item.get("description") is not None, item.get("source") == "admin",
                len(support & successes), len(support), item["updatedAt"], item["id"])

    return max(contributions, key=rank)


async def _stored(memory: Memory, keys: Iterable[str]) -> dict[str, dict]:
    # A merged-away key and its live key can be requested together.
    result = {}
    for group in batches(dict.fromkeys(keys)):
        for row in await memory._read(Q.ENTITY_CONTRIBUTIONS, {"keys": group}):
            result[row["requested"]] = row
    return result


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
    current = await _stored(memory, (r["key"] for r in rows))
    pending = []
    for row in rows:
        stored = current.get(row["key"], {})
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
            pending.append((row, list(contributions.values())))
    successes = await _successful_support(memory, (group for _, group in pending), {})
    for row, group in pending:
        row["description"] = _winning_item(group, successes).get("description")
    return [(Q.CONTRIBUTIONS_WRITE, {"contributions": writes, "now": now})] if writes else []


async def _choices(memory: Memory, candidates: list[tuple[str, Mapping[str, Any], list[dict]]], *,
                   known: dict[str, str | None] | None = None,
                   aliases: list[str] | None = None, identity: dict | None = None) -> list[Op]:
    """Re-embed and write only changed winners, preserving one revision per entity."""
    successes = await _successful_support(memory, (items for _, _, items in candidates),
                                          known if known is not None else {})
    updates = []
    texts = []
    for key, entity, remaining in candidates:
        description = _winning_item(remaining, successes).get("description") if remaining else None
        if description == entity["description"]:
            continue
        name = entity["name"]
        texts.append(f"{name}: {description}" if description else name)
        updates.append({"key": key, "description": description, "aliases": aliases})
    if not updates:
        return []
    for row, vector in zip(updates, await memory._embed(texts), strict=True):
        row.update(identity or keys.mint("choose"))
        row.update(embedding=vector, now=memory._now())
    return [(Q.CONTRIBUTION_CHOICE, {"rows": updates})]


async def _entities(memory: Memory, agent: str):
    rows = await memory._read(Q.CONTRIBUTION_ENTITIES, {"agentId": agent})
    for group in batches(row["key"] for row in rows):
        stored = await _stored(memory, group)
        for key in group:
            if key in stored:
                yield key, stored[key]


async def remove(memory: Memory, agent: str, *, since: datetime | None = None) -> int:
    """Remove one agent's versions and re-choose without disturbing other contributors."""
    memory._writable()
    ops: list[Op] = []
    known: dict[str, str | None] = {}
    removed = 0
    async for key, entity in _entities(memory, agent):
        contributions = entity["contributions"]
        ids = [c["id"] for c in contributions if c["source"] != "admin" and c["agentId"] == agent
               and (since is None or c["updatedAt"] >= since)]
        if not ids:
            continue
        remaining = [c for c in contributions if c["id"] not in ids]
        ops.append((Q.CONTRIBUTIONS_DELETE, {"ids": ids}))
        ops.extend(await _choices(memory, [(key, entity, remaining)], known=known))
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
    known: dict[str, str | None] = {}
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
                winner = _winning_item(candidates, await _successful_support(memory, [candidates], known))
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
                ops.extend(await _choices(memory, [(key, entity, list(remaining.values()))], known=known))
    return ops


async def refresh(memory: Memory, run_id: str | None = None) -> None:
    """Re-evaluate support when a run's effective verdict changes."""
    ops = []
    known: dict[str, str | None] = {}
    rows = await memory._read(Q.CONTRIBUTION_REFRESH, {"runId": run_id})
    for group in batches(r["key"] for r in rows):
        stored = await _stored(memory, group)
        candidates = [(key, stored[key], stored[key]["contributions"]) for key in group if key in stored]
        ops.extend(await _choices(memory, candidates, known=known))
    if ops:
        await memory._write_metadata(ops)
