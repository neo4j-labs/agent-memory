"""Workbench review of entity pairs, promotion proposals and bound statements."""

from __future__ import annotations

import asyncio
import json
import re
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal, Sequence

from neo4j_agent_memory._local_policy import local_read, local_unsupported
from neo4j_agent_memory import _batching, keys
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory._quote import quote_block, quote_line
from neo4j_agent_memory._write_batch import CommitCondition, WriteOutcome
from neo4j_agent_memory.checks import check_count
from neo4j_agent_memory.errors import ConfigError, NotFoundError, ScopeError, StaleError, VisibilityError
from neo4j_agent_memory.models import ReleaseResult, ReviewItem
from neo4j_agent_memory.namespaces._args import _by_arg, _text_arg
from neo4j_agent_memory.namespaces._ids import required_id
from neo4j_agent_memory.namespaces.agents import workspace
from neo4j_agent_memory.schema.manager import require_schema_record
from neo4j_agent_memory.scope import Scope, _SessionScope
from neo4j_agent_memory.spaces import _check_record, check, readable

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory


_RELEASE = (
    "UNWIND $ids AS id MATCH (s:Statement {id:id}) WHERE s.space STARTS WITH 'agent:' AND s.boundUserId IS NOT NULL "
    "REMOVE s.boundUserId SET s.releasedBy = $by, s.releasedByKind = $kind, s.releasedAt = $at"
)


def _access(scope: Scope) -> None:
    workspace(scope)
    if isinstance(scope, _SessionScope):
        check(scope, "read", "org:")


def _promotion_target(scope: Scope, level: str) -> str:
    workspace(scope)
    if level == "workspace":
        return "org:"
    if level != "team":
        raise ValueError("level must be workspace or team")
    if not isinstance(scope, _SessionScope) or not scope.team_id:
        raise ScopeError("team promotion requires a session with team_id")
    target = "team:" + scope.team_id
    check(scope, "share", target)
    return target


def _decision(scope: Scope, by: str | None, reason: str | None = None) -> dict[str, Any]:
    actor = scope._session.principal if isinstance(scope, _SessionScope) else None
    return dict(reviewedBy=actor.id if actor else _by_arg(by),
                reviewedByKind=actor.kind if actor else None, reviewReason=_text_arg(reason, "reason"))


def _validate(decision: str, threshold: float = 0) -> None:
    if decision not in ("confirm", "reject"):
        raise ValueError("decision must be confirm or reject")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
        raise ValueError("min_similarity must be a number from 0 to 1")


def _item(row: dict) -> ReviewItem:
    pair = row["pair"]
    return ReviewItem(
        pair["itemId"], "entity_pair", row["aid"], row["bid"],
        quote_line(row["aname"]), quote_line(row["bname"]), quote_line(row["atype"]), pair.get("confidence") or 0.0,
        pair.get("method"), quote_block(pair["evidence"]) if pair.get("evidence") else None, pair["status"],
        quote_block(pair["reviewReason"]) if pair.get("reviewReason") else None,
        pair.get("reviewedBy"), pair.get("reviewedAt"), pair["createdAt"],
        quote_line(row["btype"]), pair.get("reviewedByKind"),
    )


async def _promotion_rows(memory: Memory, scope: Scope, proposals: list[dict]) -> list[ReviewItem]:
    """Apply the exact-read filter to each source separately, including bound statements.

    For a summary, return only the redacted text from the proposal. Never
    read a summary's original content or the text of a source message.
    """
    from neo4j_agent_memory._lookup import _visible, visibility
    from neo4j_agent_memory.write.curation_candidates import WORDING_FIELDS, wordings_differ
    from neo4j_agent_memory.write.curation_queries import LABELS

    allowed = await visibility(memory, scope)
    texts = {}
    for label in set(LABELS.values()):
        ids = {i for p in proposals if LABELS[p["kind"]] == label for i in p["supportIds"]}
        if label == "Statement":
            ids.update(p[k] for p in proposals for k in ("targetId", "supersedesId") if p.get(k))
        if not ids or not allowed.keys[label]:
            continue
        content = ", ".join(f"n.{k} AS {k}" for k in WORDING_FIELDS) if label == "Statement" else "null AS text"
        query = (f"UNWIND $ids AS id MATCH (n:{label} {{id:id}}) WHERE " + _visible(label, allowed) +
                 f" RETURN n.id AS id, {content}")
        rows = await memory._read(query, {**allowed.params, "ids": sorted(ids)})
        texts.update(((label, r["id"]), r) for r in rows)

    result = []
    for p in proposals:
        inputs = json.loads(p["inputs"])
        inputs.pop("redaction", None)
        label = LABELS[p["kind"]]

        def quoted(i: str, field: str = "text") -> str | None:
            if (label, i) not in texts:
                return None
            text = texts[label, i][field] if label == "Statement" else p.get("reviewText")
            return quote_block(text) if text is not None else None

        # Pending proposals from older stores may predate the wording block.
        blocked = inputs.get("blocked", [])
        if p["kind"] == "fact" and p["status"] == "proposed" and "wording" not in blocked:
            visible = [texts[label, i] for i in p["supportIds"] if (label, i) in texts]
            if wordings_differ(visible):
                blocked.append("wording")
        differ = "wording" in blocked
        fields = WORDING_FIELDS if differ else ("text",)
        support = tuple({**row, **{k: quoted(row["id"], k) for k in fields}} for row in inputs.pop("support", ()))
        target = p.get("targetId") or p.get("supersedesId") or ""
        target_text = texts.get(("Statement", target), {}).get("text")
        result.append(ReviewItem(
            id=p["id"], kind="promotion", source_id=p["itemId"], target_id=target,
            source_name="", target_name=quote_block(target_text) if target_text else "",
            entity_type="", similarity=0.0, method=None, evidence=None,
            status=p["status"], reason=quote_block(p["reason"]) if p.get("reason") else None,
            decided_by=p.get("decidedBy"), decided_at=p.get("decidedAt"), created_at=p["createdAt"],
            target_type="fact" if target else "", decided_by_kind=p.get("decidedByKind"),
            item_id=p["itemId"], item_kind=p["kind"], text=quoted(p["itemId"]), score=p["score"],
            wordings_differ=differ, inputs=inputs, support=support, target_space=p["targetSpace"],
            stage=p["stage"], rule=p.get("rule"),
        ))
    return result


class ReviewMemory:
    """Review shared entity pairs and proposals to publish agent memories."""

    def __init__(self, memory: Memory) -> None:
        self._m = memory

    @local_unsupported
    async def remove_by_agent(self, scope: Scope, agent_id: str, since: datetime, *,
                              reason: str = "error", by: str | None = None) -> int:
        """Remove workspace entity contributions from one agent since the given time."""
        if not self._m.config.curation.enabled:
            raise ConfigError("agent contribution removal requires curation.enabled")
        from neo4j_agent_memory.namespaces.curation import remove_by_agent

        return await remove_by_agent(self._m, scope, agent_id, since, reason=reason, by=by)

    def _workspace(self, scope: Scope) -> None:
        if not self._m.config.agents.enabled:
            raise ConfigError("this review operation requires agents.enabled")
        _access(scope)

    def _pair_access(self, scope: Scope, *, write: bool = False) -> None:
        if self._m.config.agents.enabled:
            _access(scope)
            return
        scope._check_enabled(self._m.config)
        if not scope.user_id:
            raise VisibilityError("entity pair review requires a user scope")
        if isinstance(scope, _SessionScope):
            if write:
                check(scope, "write", "user:" + scope.user_id)
            elif not any(space.part is None for space in readable(scope)):
                raise VisibilityError("full user read required to review entity pairs")

    async def _pairs(self, scope: Scope, workspace_query: str, user_query: str, **params: Any) -> list[ReviewItem]:
        await require_schema_record(self._m.store)
        if self._m.config.agents.enabled:
            rows = await self._m._read(workspace_query, {"space": "org:", **params})
        else:
            rows = await self._m._read_scoped(scope, user_query, {**scope.params(), **params})
        return [_item(row) for row in rows]

    async def _pair(self, scope: Scope, item_id: str) -> ReviewItem:
        # Only pass a canonical UUID to SEARCH. Unknown ids never become fulltext expressions.
        if isinstance(item_id, str) and re.fullmatch("[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}", item_id):
            matches = await self._pairs(scope, Q.REVIEW_WORKSPACE_ITEM, Q.REVIEW_USER_ITEM,
                                        id=item_id, text=f'"{item_id}"')
            if matches:
                return matches[0]
        raise NotFoundError("unknown review item")

    @local_read
    async def pending(self, scope: Scope, *, kind: str = "entity_pair", min_similarity: float | None = None,
                      limit: int = 100) -> list[ReviewItem]:
        self._pair_access(scope)
        check_count(limit, "limit", minimum=0)
        if kind == "promotion":
            if not self._m.config.curation.enabled:
                raise ConfigError("promotion review requires curation.enabled")
            from neo4j_agent_memory.write.curation_eligibility import current

            if min_similarity is not None:
                raise ValueError("min_similarity is only available for entity pairs")
            live = []
            offset = 0
            while len(live) < limit:
                remaining = limit - len(live)
                rows = await self._m._read(Q.REVIEW_PROMOTIONS, {"skip": offset, "limit": remaining})
                if not rows:
                    break
                live.extend(await current(self._m, [row["proposal"] for row in rows], show_changed=True))
                if len(rows) < remaining:
                    break
                offset += len(rows)
            return await _promotion_rows(self._m, scope, live) if live else []
        if kind != "entity_pair":
            raise ValueError("kind must be entity_pair or promotion")
        threshold = 0 if min_similarity is None else min_similarity
        _validate("confirm", threshold)
        if not limit:
            return []
        return await self._pairs(scope, Q.REVIEW_WORKSPACE_PAIRS, Q.REVIEW_USER_PAIRS,
                                 minSimilarity=threshold, limit=limit)

    @local_read
    async def history(self, scope: Scope, *, limit: int = 100) -> list[ReviewItem]:
        self._workspace(scope)
        check_count(limit, "limit", minimum=0)
        if not limit:
            return []
        await require_schema_record(self._m.store)
        return [_item(row) for row in await self._m._read(Q.REVIEW_HISTORY, {"space": "org:", "limit": limit})]

    @local_read
    async def counts(self, scope: Scope) -> dict[str, int]:
        self._workspace(scope)
        [totals] = await self._m._read(Q.REVIEW_COUNTS, {"space": "org:"})
        return totals

    async def _proposal(self, item_id: str) -> dict | None:
        rows = await self._m._read("MATCH (p:Proposal {id:$id}) RETURN properties(p) AS proposal", {"id": item_id})
        return rows[0]["proposal"] if rows else None

    async def _decide_promotion(self, scope: Scope, proposal: dict, decision: str, target: str,
                                reason: str | None, by: str | None, wording: str | None, text: str | None) -> ReviewItem:
        from neo4j_agent_memory.write.curation_eligibility import current

        if isinstance(scope, _SessionScope):
            _check_record(scope, "read", "agent:" + proposal["agentId"])
        if proposal["status"] != "proposed" or not await current(self._m, [proposal]):
            raise StaleError("review item is no longer pending")
        [item] = await _promotion_rows(self._m, scope, [proposal])
        if item.text is None:
            raise VisibilityError("read permission required on the proposed item")
        review = _decision(scope, by, reason)
        if decision == "reject":
            from neo4j_agent_memory.write.curation_publication import commit_decision
            from neo4j_agent_memory.write.curation_queries import DECIDE

            props = dict(status="rejected", decidedBy=review["reviewedBy"], decidedByKind=review["reviewedByKind"],
                         reason=review["reviewReason"], decidedAt=self._m._now())
            await commit_decision(self._m, proposal, [(DECIDE, {"id": proposal["id"], "decision": props})])
        else:
            from neo4j_agent_memory.write.curation_publication import move

            readable = {s["id"] for s in item.support if s["text"] is not None}
            if not readable.issuperset(proposal["supportIds"]):
                raise VisibilityError("read permission required on every supporting item")
            if wording is not None and wording not in proposal["supportIds"]:
                raise ValueError("wording must identify a supporting item")
            if item.wordings_differ and wording is None and text is None:
                raise ValueError("choose a wording or supply edited text")
            if proposal["kind"] != "fact" and (wording is not None or text is not None):
                raise ValueError("wording and text apply only to fact promotions")
            if text is not None and (not review["reviewedBy"] or not _text_arg(text, "text")):
                raise ValueError("edited text requires a reviewer and nonblank text")
            await move(self._m, scope, proposal, target=target, reason=review["reviewReason"], by=by,
                       wording=wording, text=text)
        updated = await self._proposal(proposal["id"])
        if updated is None:
            raise NotFoundError("unknown review item")
        if decision == "reject" and any(updated.get(k) != v for k, v in props.items()):
            raise StaleError("review item is no longer pending")
        return (await _promotion_rows(self._m, scope, [updated]))[0]

    @local_unsupported
    async def decide(self, scope: Scope, item_id: str, decision: str, *, reason: str | None = None,
                     by: str | None = None, level: str = "workspace",
                     wording: str | None = None, text: str | None = None) -> ReviewItem:
        if wording is not None or text is not None:
            if decision != "promote" or (wording is not None and text is not None):
                raise ValueError("choose either wording or text for a promotion")
        if decision == "promote" or (decision == "reject" and self._m.config.curation.enabled):
            target = _promotion_target(scope, level)
            if not self._m.config.curation.enabled:
                raise ConfigError("promotion review requires curation.enabled")
            self._m._writable()
            async with self._m._flush_lock():
                proposal = await self._proposal(item_id)
                if proposal is not None:
                    return await self._decide_promotion(scope, proposal, decision, target, reason, by, wording, text)
                if decision == "promote":
                    raise NotFoundError("unknown review item")
        self._pair_access(scope, write=True)
        if level != "workspace":
            raise ValueError("level is only available for promotion decisions")
        _validate(decision)
        self._m._writable()
        if not self._m.config.agents.enabled:
            await self._m._refuse_forgetting(scope)
        async with self._m._flush_lock():
            item = await self._pair(scope, item_id)
            if item.status != "pending":
                raise StaleError("review item is no longer pending")
            pair = dict(aid=item.source_id, bid=item.target_id, itemId=item.id,
                        confidence=item.similarity, method=item.method)
            review = _decision(scope, by, reason)
            if decision == "reject":
                applied = await self._reject(scope, [pair], review, 0)
            else:
                applied = await self._confirm(scope, pair, review, by, 0)
            if not applied:
                raise StaleError("review item is no longer pending")
            return await self._pair(scope, item_id)

    def _pair_write(self, scope: Scope, pairs: list[dict], review: dict, threshold: float,
                    status: Literal["rejected", "confirmed"], now: datetime
                    ) -> tuple[tuple[str, dict[str, Any]], CommitCondition | None]:
        """Keep the pending pair's evidence and confidence, guarding workspace decisions at commit."""
        props = {**review, "status": status, "reviewedAt": now}
        if status == "confirmed":
            props["mergedAt"] = now
        if not self._m.config.agents.enabled:
            [pair] = pairs
            return (Q.SAME_AS_UPDATE, {**scope.params(), "now": now, "sameAs": props,
                                       "fromId": pair["aid"], "toId": pair["bid"]}), None
        params = dict(space="org:", reviewPairs=pairs, minSimilarity=threshold)
        condition = CommitCondition((Q.REVIEW_PENDING_GUARD, params), WriteOutcome.PRECONDITION_FAILED)
        return (Q.REVIEW_DECISION, {**params, "now": now, "sameAs": props}), condition

    async def _reject(self, scope: Scope, pairs: list[dict], review: dict, threshold: float) -> bool:
        op, condition = self._pair_write(scope, pairs, review, threshold, "rejected", self._m._now())
        if condition is None:
            async with self._m._scoped_write(scope) as commit:
                return bool(await commit([op]))
        return bool(await self._m._write_guarded_metadata([op], condition))

    async def _confirm(self, scope: Scope, pair: dict, review: dict, by: str | None, threshold: float) -> bool:
        from neo4j_agent_memory.write.resolve import Confirmation, ResolveStage, Scored
        from neo4j_agent_memory.write.stage_run import StageRun

        owner = Scope("") if self._m.config.agents.enabled else scope
        params = {**owner.params(), "entityIds": [pair["aid"], pair["bid"]]}
        rows = await self._m._read(Q.RESOLVE_ENTITIES_BY_IDS, params)
        if len(rows) != 2 or any(row["mergedInto"] for row in rows):
            return False
        stage = ResolveStage(self._m)
        stage.calls_model = False
        run = StageRun(self._m, stage, asyncio.Semaphore(1))
        best = Scored(rows[1], pair["confidence"], pair["method"] or "review")
        now = self._m._now()
        op, condition = self._pair_write(scope, [pair], review, threshold, "confirmed", now)
        confirmation = Confirmation(keys.mint("review", scope=scope, by=by), now, lambda: [op], condition)
        return await stage._merge(run, owner, rows[0], best, confirmation=confirmation)

    @local_unsupported
    async def decide_many(self, scope: Scope, *, min_similarity: float, decision: str, by: str | None = None) -> int:
        self._workspace(scope)
        _validate(decision, min_similarity)
        review = _decision(scope, by)
        self._m._writable()
        async with self._m._flush_lock():
            await require_schema_record(self._m.store)
            count = 0
            params: dict[str, Any] = dict(space="org:", minSimilarity=min_similarity, limit=_batching.BATCH_SIZE,
                                          afterConfidence=None, afterId=None)
            while rows := await self._m._read(Q.REVIEW_BULK, params):
                for pairs in _batching.batches(rows):
                    if decision == "reject":
                        if not await self._reject(scope, pairs, review, min_similarity):
                            # A peer changed the page. Reselect from the last committed key.
                            break
                        count += len(pairs)
                    else:
                        for pair in pairs:
                            count += await self._confirm(scope, pair, review, by, min_similarity)
                    last = pairs[-1]
                    params.update(afterConfidence=last["confidence"], afterId=last["itemId"])
                else:
                    if len(rows) < _batching.BATCH_SIZE:
                        break
            return count

    @local_unsupported
    async def unmerge(self, scope: Scope, entity_id: str, *, by: str | None = None) -> None:
        self._workspace(scope)
        self._m._writable()
        from neo4j_agent_memory.write.resolve import unmerge

        async with self._m._flush_lock():
            await unmerge(self._m, Scope(""), entity_id, review=_decision(scope, by),
                          identity=keys.mint("review", scope=scope, by=by))

    @local_unsupported
    async def release(self, scope: Scope, ids: Sequence[str], *, by: str | None = None) -> ReleaseResult:
        self._workspace(scope)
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
