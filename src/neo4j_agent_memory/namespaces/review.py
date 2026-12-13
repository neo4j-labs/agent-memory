"""Workbench review of the resolver's pending pairs and bound statements."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, Sequence

from neo4j_agent_memory import keys
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory._quote import quote_block, quote_line
from neo4j_agent_memory.checks import check_count
from neo4j_agent_memory.errors import NotFoundError
from neo4j_agent_memory.models import ReleaseResult, ReviewItem
from neo4j_agent_memory.namespaces._args import _text_arg
from neo4j_agent_memory.namespaces._ids import required_id
from neo4j_agent_memory.namespaces.agents import workspace
from neo4j_agent_memory.scope import Scope, _SessionScope
from neo4j_agent_memory.spaces import check

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory


_PAIRS = (
    "MATCH (a:Entity)-[r:SAME_AS]->(b:Entity) WHERE a.space = 'org:' AND b.space = 'org:' "
    "AND (r.status <> 'pending' OR (a.mergedInto IS NULL AND b.mergedInto IS NULL)) "
    "RETURN a.id AS aid, a.name AS aname, a.type AS atype, b.id AS bid, b.name AS bname, b.type AS btype, "
    "properties(r) AS pair"
)
_RELEASE = (
    "UNWIND $ids AS id MATCH (s:Statement {id:id}) WHERE s.space STARTS WITH 'agent:' AND s.boundUserId IS NOT NULL "
    "REMOVE s.boundUserId SET s.releasedBy = $by, s.releasedByKind = $kind, s.releasedAt = $at"
)


def _access(scope: Scope) -> None:
    workspace(scope)
    if isinstance(scope, _SessionScope):
        check(scope, "read", "org:")


def _decision(scope: Scope, by: str | None, reason: str | None = None) -> dict[str, Any]:
    actor = scope._session.principal if isinstance(scope, _SessionScope) else None
    return dict(reviewedBy=actor.id if actor else _text_arg(by, "by"),
                reviewedByKind=actor.kind if actor else None, reviewReason=_text_arg(reason, "reason"))


def _validate(decision: str, threshold: float = 0) -> None:
    if decision not in ("confirm", "reject"):
        raise ValueError("decision must be confirm or reject")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
        raise ValueError("min_similarity must be a number from 0 to 1")


def _item(row: dict) -> ReviewItem:
    pair = row["pair"]
    return ReviewItem(
        keys.derived_id("same_as", row["aid"], row["bid"]), "entity_pair", row["aid"], row["bid"],
        quote_line(row["aname"]), quote_line(row["bname"]), quote_line(row["atype"]), pair.get("confidence") or 0.0,
        pair.get("method"), quote_block(pair["evidence"]) if pair.get("evidence") else None, pair["status"],
        quote_block(pair["reviewReason"]) if pair.get("reviewReason") else None,
        pair.get("reviewedBy"), pair.get("reviewedAt"), pair["createdAt"],
        quote_line(row["btype"]), pair.get("reviewedByKind"),
    )


class ReviewMemory:
    """Apply a member's decision with the resolver's merge rules."""

    def __init__(self, memory: Memory) -> None:
        self._m = memory

    async def _pairs(self, scope: Scope) -> list[ReviewItem]:
        _access(scope)
        return [_item(row) for row in await self._m._read(_PAIRS, {})]

    async def pending(self, scope: Scope, *, kind: str = "entity_pair", min_similarity: float | None = None,
                      limit: int = 100) -> list[ReviewItem]:
        _access(scope)
        check_count(limit, "limit", minimum=0)
        if kind != "entity_pair":
            raise ValueError("kind must be entity_pair")
        threshold = 0 if min_similarity is None else min_similarity
        _validate("confirm", threshold)
        pairs = [p for p in await self._pairs(scope) if p.status == "pending" and p.similarity >= threshold]
        pairs.sort(key=lambda p: p.id)
        return sorted(pairs, key=lambda p: p.created_at, reverse=True)[:limit]

    async def history(self, scope: Scope, *, limit: int = 100) -> list[ReviewItem]:
        _access(scope)
        check_count(limit, "limit", minimum=0)
        pairs = [p for p in await self._pairs(scope) if p.status in ("confirmed", "rejected")]
        pairs.sort(key=lambda p: p.id)
        return sorted(pairs, key=lambda p: p.decided_at or p.created_at, reverse=True)[:limit]

    async def counts(self, scope: Scope) -> dict[str, int]:
        totals = dict(pending=0, confirmed=0, rejected=0, auto_merged=0)
        for p in await self._pairs(scope):
            if p.status != "pending" and p.decided_by_kind is None and p.decided_by in ("resolver", "judge"):
                if p.status == "confirmed":
                    totals["auto_merged"] += 1
            elif p.status in totals:
                totals[p.status] += 1
        return totals

    async def decide(self, scope: Scope, item_id: str, decision: str, *, reason: str | None = None,
                     by: str | None = None) -> ReviewItem:
        _access(scope)
        _validate(decision)
        self._m._writable()
        async with self._m._flush_lock():
            item = next((p for p in await self._pairs(scope) if p.id == item_id), None)
            if item is None:
                raise NotFoundError("unknown review item")
            if item.status != "pending" or not await self._apply(scope, item, decision, by, reason):
                raise ValueError("review item is no longer pending")
            return next(p for p in await self._pairs(scope) if p.id == item_id)

    async def _apply(self, scope: Scope, item: ReviewItem, decision: str, by: str | None, reason: str | None) -> bool:
        review = _decision(scope, by, reason)
        shared = Scope("")
        params = shared.params()
        if decision == "reject":
            now = self._m._now()
            props = {**review, "status": "rejected", "reviewedAt": now}
            await self._m._write_metadata([(Q.SAME_AS_UPDATE, {**params, "now": now, "sameAs": props,
                                            "fromId": item.source_id, "toId": item.target_id})])
            return True
        from neo4j_agent_memory.write.resolve import ResolveStage, Scored
        from neo4j_agent_memory.write.stage_run import StageRun

        rows = await self._m._read(Q.RESOLVE_ENTITIES_BY_IDS, {**params, "entityIds": [item.source_id, item.target_id]})
        if len(rows) != 2 or any(row["mergedInto"] for row in rows):
            return False
        stage = ResolveStage(self._m)
        stage.calls_model = False
        run = StageRun(self._m, stage, asyncio.Semaphore(1))
        best = Scored(rows[1], item.similarity, item.method or "review")
        return await stage._merge(run, shared, rows[0], best, reviewed_by=review["reviewedBy"], review=review,
                                  identity=keys.mint("review", scope=scope, by=by))

    async def decide_many(self, scope: Scope, *, min_similarity: float, decision: str, by: str | None = None) -> int:
        _access(scope)
        _validate(decision, min_similarity)
        self._m._writable()
        async with self._m._flush_lock():
            pairs = [p for p in await self._pairs(scope) if p.status == "pending" and p.similarity >= min_similarity]
            count = 0
            for item in sorted(pairs, key=lambda p: (-p.similarity, p.id)):
                count += await self._apply(scope, item, decision, by, None)
            return count

    async def unmerge(self, scope: Scope, entity_id: str, *, by: str | None = None) -> None:
        _access(scope)
        self._m._writable()
        from neo4j_agent_memory.write.resolve import unmerge

        async with self._m._flush_lock():
            await unmerge(self._m, Scope(""), entity_id, review=_decision(scope, by),
                          identity=keys.mint("review", scope=scope, by=by))

    async def release(self, scope: Scope, ids: Sequence[str], *, by: str | None = None) -> ReleaseResult:
        _access(scope)
        self._m._writable()
        if isinstance(ids, (str, bytes)):
            raise TypeError("ids must be a sequence of ids")
        ids = list(dict.fromkeys(required_id(i, "id") for i in ids))
        review = _decision(scope, by)
        released, skipped = [], []
        async with self._m._flush_lock():
            from neo4j_agent_memory._lookup import visibility

            visible = await visibility(self._m, scope)
            bound = {}
            others = set()
            for label in ("Statement", "Observation", "Reflection", "Entity", "Skill", "Community"):
                if not visible.keys[label]:
                    continue
                query = (f"UNWIND $ids AS id MATCH (n:{label} {{id:id}}) WHERE "
                         + visible.visible("n", label))
                if label == "Skill":
                    query += " AND n.status = 'published'"
                if label == "Statement":
                    query += " RETURN n.id AS id, n.boundUserId AS bound"
                    rows = await self._m._read(query, {**visible.params, "ids": ids})
                    bound = {r["id"]: r["bound"] for r in rows}
                else:
                    query += " RETURN n.id AS id"
                    rows = await self._m._read(query, {**visible.params, "ids": ids})
                    others.update(r["id"] for r in rows)
            for key in ids:
                if key not in bound:
                    skipped.append((key, "not_a_statement" if key in others else "not_found"))
                elif bound[key] is None:
                    skipped.append((key, "not_bound"))
                else:
                    released.append(key)
            if released:
                await self._m._write_metadata([(_RELEASE, dict(ids=released, by=review["reviewedBy"],
                                                   kind=review["reviewedByKind"], at=self._m._now()))])
        return ReleaseResult(tuple(released), tuple(skipped))
