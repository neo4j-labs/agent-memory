"""Prepare and commit human and automatic publication under the flush lock."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any, Sequence

from neo4j_agent_memory import forgetting, keys, queries as Q, revisions
from neo4j_agent_memory._lookup import _visible
from neo4j_agent_memory._scope_filter import SpaceFilter, seek_ids
from neo4j_agent_memory.errors import ConflictError, HookError, NotFoundError, StaleError
from neo4j_agent_memory.scope import Scope
from neo4j_agent_memory.search import _used
from neo4j_agent_memory.write.curation_candidates import (
    WORDING_FIELDS, check_comparisons, comparison_fields, wordings_differ,
)
from neo4j_agent_memory.write.curation_eligibility import (
    REDACTION_CHANGED, admitted, commit, current,
)
from neo4j_agent_memory.write.curation_queries import (
    CHARGE, CHECK_ONE, DECIDE, INVALIDATE, LABELS, PENDING_DECISION, quota_id,
)
from neo4j_agent_memory.write.distill import speaker_reference
from neo4j_agent_memory.write.redaction import redact_text

if TYPE_CHECKING:
    from neo4j_agent_memory._write_batch import Op
    from neo4j_agent_memory.memory import Memory


def _item_query(label: str, allowed: SpaceFilter | None) -> str:
    query = seek_ids("n", label)
    if allowed is not None:
        query += " WHERE " + _visible(label, allowed, exact=True)
    return query + " RETURN properties(n) AS props, labels(n) AS labels"


async def load_items(memory: Memory, ids: Sequence[str], *, allowed: SpaceFilter | None = None) -> list[dict]:
    """Internal batches without a caller scope need all affected items."""
    wanted = list(dict.fromkeys(ids))
    found = {}
    for label in dict.fromkeys(LABELS.values()):
        if allowed is not None and not allowed.keys[label]:
            continue
        query = _item_query(label, allowed)
        params = _used(query, allowed.params) if allowed is not None else {}
        rows = await memory._read(query, {**params, "ids": wanted})
        for row in rows:
            item = row["props"]
            if item["id"] in found:
                raise ConflictError("ambiguous memory id")
            kind = next((k for k in LABELS if k.title() in row["labels"]), None)
            found[item["id"]] = dict(item, label=label, itemKind=kind)
    if len(found) != len(wanted):
        raise NotFoundError("unknown memory id")
    return [found[i] for i in wanted]


def decision_fields(scope: Scope, by: str | None, reason: str | None, status: str, now: datetime) -> dict:
    actor, kind = forgetting.actor(scope, by, "error")
    return dict(status=status, decidedAt=now, decidedBy=actor, decidedByKind=kind, reason=reason)


def _revision(item: dict, fields: dict, decision: dict) -> Op:
    """Capture the previous head before changing its space. No member gets a revision."""
    stage = "review" if decision.get("textEditedBy") else "curation"
    fields.update(stage=stage, prompt=None, model=None, principalId=decision["decidedBy"],
                  principalKind=decision["decidedByKind"])
    label = item["label"]
    archive = revisions.archive_statement("n", item["itemKind"].title(), "true") if label == "Statement" else ""
    return (f"MATCH (n:{label} {{id:$id}}) WHERE n.rev=$previous " + archive +
            "SET n += $fields, n.parentRevs=[$previous], n.revAt=$now",
            dict(id=item["id"], previous=item["rev"], now=decision["decidedAt"], fields=fields))


def _merge_members(owner: str, members: list[str]) -> list[Op]:
    if not members:
        return []
    return [(Q.CURATION_MERGE_MEMBERS, {"id": owner, "ids": members})]


def _supersede(earlier: str, later: str, decision: dict, *, undo: bool) -> list[Op]:
    op: Op
    if undo:
        op = ("MATCH (s:Statement {id:$earlier})-[r:SUPERSEDED_BY]->(:Statement {id:$later}) "
              "WHERE r.stage='curation' DELETE r", {"earlier": earlier, "later": later})
    else:
        props = {k: decision[k] for k in ("decidedAt", "decidedBy", "reason")}
        row = {"earlierId": earlier, "laterId": later, "props": dict(props, stage="curation", closed=True)}
        op = (Q.SUPERSEDED_BY_WRITE, {"userId": None, "decisions": [row]})
    return [op, (Q.RECONCILE_VALID_UNTIL, {"userId": None, "statementIds": [earlier]})]


def _review_params(proposal: dict) -> dict:
    return dict(id=proposal["id"], inputs=proposal["inputs"], revs=proposal["supportRevs"],
                ids=proposal["supportIds"], text=proposal.get("reviewText"))


async def commit_decision(memory: Memory, proposal: dict, ops: list[Op]) -> None:
    """Check the exact review under the same origin lock as invalidation, before any effects."""
    if not await commit(memory, proposal, [(PENDING_DECISION, _review_params(proposal)), *ops]):
        raise StaleError("review item is no longer pending")


async def _failure(memory: Memory, proposal: dict, reason: str, *, redaction: bool = False) -> None:
    # Never write a hook's exception text. It can include the rejected input.
    if redaction and "reviewText" in proposal:
        await memory._write_metadata([(INVALIDATE, dict(_review_params(proposal), reason=reason))])
        return
    await memory._write_metadata([(
        "MATCH (p:Proposal {id:$id, status:'proposed'}) SET p.reason=$reason, p.band='review'",
        {"id": proposal["id"], "reason": reason},
    )])


async def check_promotion(memory: Memory, proposal: dict) -> list[dict]:
    """Refuse a changed group or an unresolved head before publishing any text."""
    if (proposal["status"] != "proposed" or not await current(memory, [proposal])
            or not await admitted(memory, proposal)):
        raise StaleError("review item is no longer pending")
    items = await load_items(memory, proposal["supportIds"])
    if [item["rev"] for item in items] != proposal["supportRevs"]:
        raise StaleError("review item is no longer pending")
    if any(item.get("conflictId") for item in items):
        reason = "resolve the conflicting revisions before promotion"
        await _failure(memory, proposal, reason)
        raise StaleError(reason) from None
    return items


async def _empty_history(memory: Memory, item: dict, context: dict) -> list[Op]:
    """Empty even the revision archived earlier in the same transaction."""
    versions = await memory._read(
        "MATCH (n:Statement {id:$id})-[:EARLIER_REVISION]->(r:MemoryRevision) "
        "WHERE NOT coalesce(r.emptied,false) RETURN properties(r) AS props", {"id": item["id"]})
    old = forgetting.emptied(item)
    old.update(id=item["identifier"] + ":" + item["rev"], head=False, kind=item["itemKind"].title())
    old.pop("space", None)
    prior = [forgetting.emptied(r["props"]) for r in versions] + [old]
    return [
        ("UNWIND $versions AS v MATCH (r:MemoryRevision {identifier:v.identifier,rev:v.rev}) SET r=v",
         {"versions": prior}),
        forgetting.record_op([dict(identifier=v["identifier"], revision=v["rev"], space=item["space"])
                              for v in prior], **context),
    ]


class PromotionRefused(ValueError):
    """A promotion this item cannot take as it stands; callers see a plain ValueError."""


def _charges(memory: Memory, proposal: dict, now: datetime) -> list[tuple[str, dict]]:
    """Roll back the whole move if a concurrent writer wins."""
    return [(CHARGE, dict(id=quota_id(now, agent), limit=memory.config.curation.max_auto_per_agent_per_day,
                          amount=1)) for agent in sorted(proposal["autoAgents"])]


def _check_wording(item: dict, edited: bool) -> None:
    if (any(speaker_reference(item.get(k)) for k in ("subject", "object"))
            or edited and any(speaker_reference(word) for word in re.findall(r"\w+", item["text"]))):
        raise PromotionRefused("cannot publish a fact about the speaker")


@dataclass(frozen=True)
class _Wording:
    replacement: dict[str, str]
    attribution: dict[str, str]
    edited: bool = False


async def _redacted(memory: Memory, item: dict, proposal: dict, selection: _Wording) -> dict:
    hook = memory.config.curation.redact
    replacement = selection.replacement
    if not replacement and hook is None:
        return {}
    candidate = {**item, **replacement}
    if replacement:
        _check_wording(candidate, selection.edited)

    failure = "redaction failed during promotion"

    def apply(text: str) -> str:
        return redact_text(hook, text, failure) if hook is not None else text

    fields: dict[str, Any] = {}
    try:
        for name in revisions._CONTENT[item["itemKind"].title()]:
            value = candidate.get(name)
            if isinstance(value, str):
                fields[name] = apply(value)
            elif isinstance(value, (list, tuple)):
                fields[name] = [apply(s) for s in value]
    except HookError:
        await _failure(memory, proposal, failure, redaction=True)
        raise
    if "reviewText" in proposal and fields.get("content") != proposal["reviewText"]:
        await _failure(memory, proposal, REDACTION_CHANGED, redaction=True)
        raise StaleError(REDACTION_CHANGED) from None
    if hook is not None and item["itemKind"] == "fact":
        _check_wording(fields, selection.edited)
    if replacement or any(value != item.get(name) for name, value in fields.items()):
        # Drop a stale vector even when this Memory has no embedder.
        fields["embedding"], = await memory._embed([fields.get("text", fields.get("content"))])
        return fields
    return {}


@dataclass(frozen=True)
class _Join:
    owner: str
    members: list[str]
    links: list[Op]
    decision: dict
    support: list[Op]


@dataclass(frozen=True)
class _Revision:
    revision: dict
    links: list[Op]
    decision: dict
    support: list[Op]
    supersedes: str | None


def _support(proposal: dict, item: dict) -> list[Op]:
    if item["label"] != "Statement":
        return []
    return [(Q.PROPOSAL_SUPPORT, {"ids": [proposal["id"]]})]


def _revision_plan(proposal: dict, item: dict, decision: dict, selection: _Wording) -> _Revision:
    target = decision["targetSpace"]
    if target == "org:":
        members = proposal["supportIds"]
        links = _merge_members(item["id"], [i for i in members if i != item["id"]])
        team_id = None
        supersedes = proposal["supersedesId"] if proposal.get("closeEarlier") else None
    else:
        # Only the representative moves. Keep replacement sources for erasure,
        # and guard the original evidence at commit regardless of stored support.
        decision.update(comparison_fields((), None, None, False))
        if not selection.replacement:
            decision.update(supportIds=[item["id"]], supportRevs=[item["rev"]])
        links = [("MATCH (p:Proposal {id:$id})-[r:TARGETS]->() DELETE r", {"id": proposal["id"]})]
        team_id = target[5:]
        supersedes = None

    decision.update(selection.attribution)
    rev = keys.new_rev()
    revision = dict(space=target, teamId=team_id, rev=rev, agentId=None, boundUserId=None, userId=None,
                    conversationId=None, messageIndex=None, curated=True,
                    promotedFrom=item.get("promotedFrom", item.get("agentId")), promotedAt=decision["decidedAt"])
    decision.update(promotedRev=rev, previousBinding=item.get("boundUserId") or item.get("userId"),
                    previousConversation=item.get("conversationId"), previousMessageIndex=item.get("messageIndex"))
    return _Revision(revision=revision, links=links, decision=decision, support=_support(proposal, item),
                     supersedes=supersedes)


async def promotion_ops(memory: Memory, scope: Scope, proposal: dict, item: dict, plan: _Revision | _Join,
                        changes: dict, by: str | None) -> list[Op]:
    decision = plan.decision
    ops = list(plan.links)
    if isinstance(plan, _Join):
        ops.extend(_merge_members(plan.owner, plan.members))
    else:
        fields = dict(changes, **plan.revision)
        ops.append(_revision(item, fields, decision))
        if changes and item["label"] == "Statement":
            context = await forgetting.deletion_context(memory, scope, "user_request", by)
            ops.extend(await _empty_history(memory, item, context))
        if plan.supersedes is not None:
            ops.extend(_supersede(plan.supersedes, item["id"], decision, undo=False))
    ops.append((DECIDE, {"id": proposal["id"], "decision": decision}))
    ops.extend(plan.support)
    return ops


async def team_promotion_ops(memory: Memory, scope: Scope, proposal: dict, item: dict, *,
                             reason: str | None, by: str | None) -> list[Op]:
    """Create the team's attributed proposal and its links in the publication batch."""
    decision = decision_fields(scope, by, reason, "promoted", memory._now())
    selection = _Wording(replacement={}, attribution={})
    changes = await _redacted(memory, item, proposal, selection)
    prior = await _active(memory, item) if item.get("curated") else None
    decision.update(targetSpace="org:", sourceSpace=item["space"], priorPromotion=prior["id"] if prior else None)
    ops: list[Op] = [(f"MATCH (n:{item['label']} {{id:$itemId}}) CREATE (p:Proposal) SET p=$props "
                      "MERGE (p)-[:PROPOSES]->(n)", {"itemId": item["id"], "props": proposal})]
    plan: _Join | _Revision
    if owner := proposal.get("targetId"):
        plan = _Join(owner=owner, members=proposal["supportIds"], decision=decision,
                     links=[(Q.PROPOSAL_TARGET, {"id": proposal["id"], "target": owner})],
                     support=_support(proposal, item))
    else:
        plan = _revision_plan(proposal, item, decision, selection)
    ops.extend(await promotion_ops(memory, scope, proposal, item, plan, changes, by))
    return ops


async def move(memory: Memory, scope: Scope, proposal: dict, *, target: str,
               reason: str | None, by: str | None, automatic: bool = False,
               wording: str | None = None, text: str | None = None) -> None:
    """Run hooks without a database lock. Admit exactly this review at commit."""
    items = await check_promotion(memory, proposal)
    if wordings_differ(items) and wording is None and text is None:
        raise PromotionRefused("choose a wording or supply edited text")
    members = {item["id"]: item for item in items}
    item = members[proposal["itemId"]]
    source = item if wording is None else members[wording]

    if target == "org:" and not automatic and proposal["kind"] == "fact":
        await check_comparisons(memory, proposal, proposal["supportIds"])
    now = memory._now()
    decision = decision_fields(scope, by, reason, "promoted", now)
    if text is not None:
        selection = _Wording(replacement={"text": text}, attribution={"textEditedBy": decision["decidedBy"]},
                             edited=True)
    else:
        replacement = {} if source["id"] == item["id"] else {k: source[k] for k in WORDING_FIELDS}
        attribution = {"textFrom": source["id"]} if item["itemKind"] == "fact" else {}
        selection = _Wording(replacement=replacement, attribution=attribution)
    changes = await _redacted(memory, item, proposal, selection)
    ops: list[Op] = []
    if automatic:
        decision.update(rule="score", autoAgents=proposal["autoAgents"], autoAt=now)
        ops.extend(_charges(memory, proposal, now))
    decision.update(targetSpace=target, sourceSpace=item["space"], priorPromotion=None)
    plan: _Join | _Revision
    if target == "org:" and (owner := proposal.get("targetId")):
        # The pending proposal already has target and support links.
        plan = _Join(owner=owner, members=proposal["supportIds"], decision=decision, links=[], support=[])
    else:
        plan = _revision_plan(proposal, item, decision, selection)
    ops.extend(await promotion_ops(memory, scope, proposal, item, plan, changes, by))
    await commit_decision(memory, dict(proposal, _publishing=True), ops)


async def _active(memory: Memory, item: dict) -> dict:
    rows = await memory._read(
        "MATCH (p:Proposal {itemId:$id, status:'promoted', promotedRev:$rev, targetSpace:$space}) "
        "RETURN properties(p) AS p", {k: item[k] for k in ("id", "rev", "space")})
    if len(rows) != 1 or item.get("conflictId") or item.get("mergedInto") or not item.get("curated"):
        raise ConflictError("demotion requires an unchanged promoted item")
    return rows[0]["p"]


async def demotion_ops(memory: Memory, item: dict, decision: dict) -> list[Op]:
    proposal = await _active(memory, item)
    source = proposal["sourceSpace"]
    agent = source.startswith("agent:")
    now = decision["decidedAt"]
    rev = keys.new_rev()
    previous = proposal.get("previousBinding")
    fields = dict(rev=rev, space=source, agentId=source[6:] if agent else None,
                  teamId=None if agent else source[5:], curated=None, promotedAt=None, promotedFrom=None,
                  conversationId=proposal.get("previousConversation", item.get("conversationId")),
                  messageIndex=proposal.get("previousMessageIndex", item.get("messageIndex")),
                  boundUserId=previous if item["label"] == "Statement" else None,
                  userId=previous if item["label"] != "Statement" else None)
    ops: list[Op] = [(
        "MATCH (p:Proposal {id:$id, status:'promoted', promotedRev:$rev}) " + CHECK_ONE,
        {"id": proposal["id"], "rev": item["rev"]},
    )]
    if prior := proposal.get("priorPromotion"):
        # An intermediate team step is still an active promotion. Its new
        # revision, minted below, is now the only one that may be demoted.
        [record] = await memory._read(
            "MATCH (p:Proposal {id:$id, status:'promoted'}) RETURN properties(p) AS p", {"id": prior})
        fields.update(curated=True, promotedAt=record["p"]["decidedAt"], promotedFrom=record["p"]["agentId"])
        ops.append(("MATCH (p:Proposal {id:$id}) SET p.promotedRev=$rev", {"id": prior, "rev": rev}))
    ops.append(_revision(item, fields, decision))
    if item["label"] == "Statement":
        ops.append(("MATCH (m:Statement)-[r:PROMOTED_FROM]->(:Statement {id:$id}) "
                    "REMOVE m.mergedInto DELETE r", {"id": item["id"]}))
        if proposal.get("closeEarlier"):
            ops.extend(_supersede(proposal["supersedesId"], item["id"], decision, undo=True))
    ops.append(("MATCH (p:Proposal) WHERE (p.id=$proposal OR p.targetId=$id) AND p.status='promoted' "
                "SET p.status='demoted', p.demotedAt=$at, p.demotedBy=$by, p.demotedByKind=$kind, "
                "p.demotionReason=$reason" + Q._PRUNE_SUPPORT,
                dict(proposal=proposal["id"], id=item["id"], at=now, by=decision["decidedBy"],
                     kind=decision["decidedByKind"], reason=decision["reason"])))
    ops.append(await forgetting.withdrawal_op(memory, identifier=item["identifier"], space=item["space"],
                                              rev=item["rev"], by=decision["decidedBy"],
                                              by_kind=decision["decidedByKind"]))
    return ops
