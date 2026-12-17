"""Apply a review decision and its graph edits in one batch under the flush lock."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from typing import TYPE_CHECKING, Any, Sequence

from neo4j_agent_memory._local_policy import local_unsupported
from neo4j_agent_memory._lookup import _visible
from neo4j_agent_memory._scope_filter import SpaceFilter, scoped, seek_ids
from neo4j_agent_memory import forgetting, keys, queries as Q, revisions
from neo4j_agent_memory.errors import ConflictError, HookError, NotFoundError, StaleError, VisibilityError
from neo4j_agent_memory.namespaces._ids import required_id
from neo4j_agent_memory.scope import Scope, _SessionScope
from neo4j_agent_memory.schema.manager import ensure_batch_guard
from neo4j_agent_memory.search import _used
from neo4j_agent_memory.spaces import _check_record, check
from neo4j_agent_memory.stores.base import _guard_abort_slot, abort_on_refusal
from neo4j_agent_memory.write.curation import LABELS, REDACTION_CHANGED, WORDING_FIELDS, redact_text, wordings_differ
from neo4j_agent_memory.write.distill import speaker_reference

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory


Op = tuple[str, dict[str, Any]]


def _workspace(scope: Scope) -> None:
    if not isinstance(scope, _SessionScope) and scope._wide != "workspace":
        raise VisibilityError("curation requires a workspace scope")


def _require(scope: Scope, permission: str, space: str) -> None:
    _workspace(scope)
    if isinstance(scope, _SessionScope):
        _check_record(scope, permission, space)
        _check_record(scope, "read", space)


def _ids(ids: Sequence[str]) -> list[str]:
    if isinstance(ids, (str, bytes)) or not isinstance(ids, Sequence):
        raise TypeError("ids must be a sequence of memory ids")
    return list(dict.fromkeys(required_id(i, "id") for i in ids))


def _item_query(label: str, allowed: SpaceFilter | None) -> str:
    query = seek_ids("n", label)
    if allowed is not None:
        query += " WHERE " + _visible(label, allowed, exact=True)
    return query + " RETURN properties(n) AS props, labels(n) AS labels"


async def _items(memory: Memory, ids: Sequence[str], *, scope: Scope | None = None) -> list[dict]:
    """Resolve caller ids before checking permissions. Internal batches need all affected items."""
    wanted = _ids(ids)
    allowed = await memory._reader(scope, ("statement",)).store.visibility() if scope is not None else None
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


def _decided(scope: Scope, by: str | None, reason: str | None, status: str, now: datetime) -> dict:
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
    if undo:
        op = ("MATCH (s:Statement {id:$earlier})-[r:SUPERSEDED_BY]->(:Statement {id:$later}) "
              "WHERE r.stage='curation' DELETE r", {"earlier": earlier, "later": later})
    else:
        props = {k: decision[k] for k in ("decidedAt", "decidedBy", "reason")}
        row = {"earlierId": earlier, "laterId": later, "props": dict(props, stage="curation", closed=True)}
        op = (Q.SUPERSEDED_BY_WRITE, {"userId": None, "decisions": [row]})
    return [op, (Q.RECONCILE_VALID_UNTIL, {"userId": None, "statementIds": [earlier]})]


_REVIEWED = (
    "MATCH (p:Proposal {id:$id, status:'proposed'}) "
    "WHERE p.inputs=$inputs AND p.supportRevs=$revs AND p.supportIds=$ids "
    "AND (p.reviewText=$text OR (p.reviewText IS NULL AND $text IS NULL)) "
)
_DECIDE = scoped("MATCH (p:Proposal {id:$id}) SET p += $decision", exact=True)
_INVALIDATE = scoped(Q._FORGET_LOCK + _REVIEWED +
                     "SET p.reason=$reason, p.band='review' REMOVE p.reviewText", exact=True)
_PENDING = abort_on_refusal(scoped(
    _REVIEWED + "WITH CASE WHEN count(p)=1 THEN 'committed' ELSE 'stale' END AS outcome RETURN outcome",
    exact=True), ("stale",))


def _review_params(proposal: dict) -> dict:
    return dict(id=proposal["id"], inputs=proposal["inputs"], revs=proposal["supportRevs"],
                ids=proposal["supportIds"], text=proposal.get("reviewText"))


async def commit_decision(memory: Memory, proposal: dict, ops: list[Op]) -> None:
    """Check the exact review under the same origin lock as invalidation, before any effects."""
    from neo4j_agent_memory.write.curation import commit

    await ensure_batch_guard(memory.store)
    try:
        if await commit(memory, proposal, [(_PENDING, _review_params(proposal)), *ops]):
            return
    except Exception as error:
        # Only this guard's rollback key signals a stale review. Preserve other store errors.
        if _guard_abort_slot(error) != 0:
            raise
    raise StaleError("review item is no longer pending")


async def _failure(memory: Memory, proposal: dict, reason: str, *, redaction: bool = False) -> None:
    # Never write a hook's exception text. It can include the rejected input.
    if redaction and "reviewText" in proposal:
        await memory._write_metadata([(_INVALIDATE, dict(_review_params(proposal), reason=reason))])
        return
    await memory._write_metadata([(
        "MATCH (p:Proposal {id:$id, status:'proposed'}) SET p.reason=$reason, p.band='review'",
        {"id": proposal["id"], "reason": reason},
    )])


async def check_promotion(memory: Memory, proposal: dict) -> list[dict]:
    """Refuse a changed group or an unresolved head before publishing any text."""
    from neo4j_agent_memory.write.curation import admitted, current

    if (proposal["status"] != "proposed" or not await current(memory, [proposal])
            or not await admitted(memory, proposal)):
        raise StaleError("review item is no longer pending")
    items = await _items(memory, proposal["supportIds"])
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


def _removal_checks(items: Sequence[dict], members: Sequence[dict]) -> list[Op]:
    """Check the authorized versions and the complete membership, including newly attached members."""
    checks = []
    for label in dict.fromkeys(i["label"] for i in items):
        rows = [{key: i[key] for key in ("id", "identifier", "rev", "space")} for i in items if i["label"] == label]
        selection = (f"UNWIND $rows AS row MATCH (n:{label} {{id:row.id}}) "
                     "WHERE n.identifier=row.identifier AND n.space=row.space AND n.rev=row.rev AND n.curated=true "
                     "WITH count(n) AS found ")
        checks.append((selection, {"rows": rows, "expected": len(rows)}))
    owners = [i["id"] for i in items if i["label"] == "Statement"]
    if owners:
        selection = (
            "UNWIND $owners AS id MATCH (m:Statement)-[:PROMOTED_FROM]->(n:Statement {id:id}) "
            "WITH count(m) AS total, count(CASE WHEN m.mergedInto=id AND "
            "{owner:id, identifier:m.identifier, id:m.id, rev:m.rev, space:m.space} IN $members THEN m END) AS known "
            "WITH CASE WHEN total=known THEN total ELSE -1 END AS found "
        )
        checks.append((selection, {"owners": owners, "members": members, "expected": len(members)}))
    return checks


@asynccontextmanager
async def removal(memory: Memory, items: Sequence[dict], context: dict) -> AsyncIterator[list[Op]]:
    """Prepare the removal and report a stale selection only if its transaction fails."""
    owners = [i["id"] for i in items if i["label"] == "Statement"]
    members = await memory._read(
        "UNWIND $owners AS id MATCH (m:Statement)-[:PROMOTED_FROM]->(:Statement {id:id}) "
        "RETURN id AS owner, m.identifier AS identifier, m.id AS id, m.rev AS rev, m.space AS space",
        {"owners": owners})
    targets = [*items, *(dict(m, label="Statement") for m in members)]
    ids = [i["id"] for i in targets]
    previous = await memory._read(
        "UNWIND $owners AS id MATCH (s:Statement)-[r:SUPERSEDED_BY]->(:Statement {id:id}) "
        "WHERE r.closed=true RETURN DISTINCT s.id AS id", {"owners": owners})
    ops: list[Op] = [(
        "MATCH (p:Proposal) WHERE p.itemId IN $ids OR p.targetId IN $owners "
        "SET p += $changes" + Q._PRUNE_SUPPORT,
        dict(ids=ids, owners=owners, changes=forgetting.retire_proposal(context, removal=True)),
    )]
    for item in targets:
        ops.extend(forgetting.remove_ops(item["label"], item["identifier"]))
    if previous:
        ops.append((Q.RECONCILE_VALID_UNTIL, {"userId": None, "statementIds": [r["id"] for r in previous]}))
    ops.append(forgetting.record_op(targets, **context))
    # Serialize with promotion and erasure across Memory instances. As with
    # proposal admission, a failed guard aborts the entire batch, including
    # tombstones and changes to earlier claims.
    checks = _removal_checks(items, members)
    abort = ("FOREACH (_ IN CASE WHEN found=$expected THEN [] ELSE [1] END | "
             "CREATE (:PipelineMeta {id:'store', workspaceId:''}))")
    guards = [(Q._FORGET_LOCK + query + abort, params) for query, params in checks]
    try:
        yield [*guards, *ops]
    except Exception:
        for query, params in checks:
            if await memory._read(query + "RETURN found=$expected AS ok", params) == [{"ok": False}]:
                raise StaleError("curated item or membership changed before removal") from None
        raise


# Demotion checks the active promotion revision before changing the graph.
_ABORT = ("WITH count(*) AS found FOREACH (_ IN CASE WHEN found=1 THEN [] ELSE [1] END | "
          "CREATE (:PipelineMeta {id:'store', workspaceId:''}))")


def _check_wording(item: dict, edited: bool) -> None:
    if (any(speaker_reference(item.get(k)) for k in ("subject", "object"))
            or edited and any(speaker_reference(word) for word in re.findall(r"\w+", item["text"]))):
        raise ValueError("cannot publish a fact about the speaker")


async def _redacted(memory: Memory, item: dict, proposal: dict, replacement: dict, edited: bool) -> dict:
    hook = memory.config.curation.redact
    if not replacement and hook is None:
        return {}
    candidate = {**item, **replacement}
    if replacement:
        _check_wording(candidate, edited)

    failure = "redaction failed during promotion"

    def apply(text: str) -> str:
        return redact_text(hook, text, failure) if hook is not None else text

    fields = {}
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
        _check_wording(fields, edited)
    if replacement or any(value != item.get(name) for name, value in fields.items()):
        # Drop a stale vector even when this Memory has no embedder.
        fields["embedding"], = await memory._embed([fields.get("text", fields.get("content"))])
        return fields
    return {}


async def _promotion(memory: Memory, scope: Scope, proposal: dict, item: dict, *, target: str,
                     reason: str | None, by: str | None, automatic: bool, team_source: bool,
                     wording: dict | None = None, text: str | None = None) -> list[Op]:
    from neo4j_agent_memory.write.curation import charges

    now = memory._now()
    decision = _decided(scope, by, reason, "promoted", now)
    replacement = {}
    if text is not None:
        replacement["text"] = text
    elif wording and wording["id"] != item["id"]:
        replacement = {k: wording[k] for k in WORDING_FIELDS}
    changes = await _redacted(memory, item, proposal, replacement, text is not None)
    ops = []
    if team_source:
        ops.append((f"MATCH (n:{item['label']} {{id:$itemId}}) CREATE (p:Proposal) SET p=$props "
                    "MERGE (p)-[:PROPOSES]->(n)",
                    {"itemId": item["id"], "props": proposal}))
        if proposal.get("targetId"):
            ops.append((Q.PROPOSAL_TARGET, {"id": proposal["id"], "target": proposal["targetId"]}))
    if automatic:
        decision.update(rule="score", autoAgents=proposal["autoAgents"], autoAt=now)
        ops.extend(charges(memory, proposal, now))

    owner = proposal.get("targetId")
    prior = None
    if item.get("curated") and team_source:
        prior = await _active(memory, item)
    decision.update(targetSpace=target, sourceSpace=item["space"], priorPromotion=prior["id"] if prior else None)
    if target != "org:":
        # A team decision covers only the representative. Leave the rest
        # available to the scorer and never close a workspace comparison.
        owner = None
        decision.update(targetId=None, supersedesId=None, comparisonRevs=[], closeEarlier=False)
        if not replacement:
            decision.update(supportIds=[item["id"]], supportRevs=[item["rev"]])
        ops.append(("MATCH (p:Proposal {id:$id})-[r:TARGETS]->() DELETE r", {"id": proposal["id"]}))
    else:
        ops.extend(_merge_members(owner or item["id"], [i for i in proposal["supportIds"]
                                                      if owner or i != item["id"]]))
    if not owner:
        # Joining an existing workspace fact does not publish new wording.
        if text is not None:
            decision["textEditedBy"] = decision["decidedBy"]
        elif item["itemKind"] == "fact" and not team_source:
            decision["textFrom"] = wording["id"] if wording else item["id"]
        rev = keys.new_rev()
        decision.update(promotedRev=rev, previousBinding=item.get("boundUserId") or item.get("userId"),
                        previousConversation=item.get("conversationId"), previousMessageIndex=item.get("messageIndex"))
        fields = dict(changes, rev=rev, space=target, agentId=None, boundUserId=None, userId=None,
                      conversationId=None, messageIndex=None,
                      teamId=target[5:] if target.startswith("team:") else None, curated=True,
                      promotedFrom=item.get("promotedFrom", item.get("agentId")), promotedAt=now)
        ops.append(_revision(item, fields, decision))
        if changes and item["label"] == "Statement":
            context = await forgetting.deletion_context(memory, scope, "user_request", by)
            ops.extend(await _empty_history(memory, item, context))
        if target == "org:" and proposal.get("closeEarlier"):
            ops.extend(_supersede(proposal["supersedesId"], item["id"], decision, undo=False))
    ops.append((_DECIDE, {"id": proposal["id"], "decision": decision}))
    if item["label"] == "Statement" and (team_source or not owner):
        ops.append((Q.PROPOSAL_SUPPORT, {"ids": [proposal["id"]]}))
    return ops


async def move(memory: Memory, scope: Scope, proposal: dict, *, target: str,
               reason: str | None, by: str | None, automatic: bool = False,
               wording: str | None = None, text: str | None = None) -> None:
    """Run hooks without a database lock. Admit exactly this review at commit."""
    items = await check_promotion(memory, proposal)
    if wordings_differ(items) and wording is None and text is None:
        raise ValueError("choose a wording or supply edited text")
    members = {item["id"]: item for item in items}
    if target == "org:" and proposal["kind"] == "fact" and not automatic:
        from neo4j_agent_memory.write.curation import _comparable, _statements, equivalence

        candidates = await _statements(memory, "Statement", members)
        curated = await _comparable(memory, candidates)
        candidate = candidates.get(proposal["itemId"])
        key = equivalence(candidate) if candidate and candidate["entities"] else None
        if candidate and not candidate["sourced"]:
            if len(members) > 1 and (not key or any(
                i not in candidates or equivalence(candidates[i]) != key for i in members
            )):
                raise StaleError("support changed, refresh the review queue")
            if proposal.get("targetId") and not any(
                other["id"] == proposal["targetId"] and key and equivalence(other) == key for other in curated
            ):
                raise StaleError("workspace comparison changed, refresh the review queue")
        if key and any(other["id"] not in (proposal.get("targetId"), proposal.get("supersedesId"))
                       and (other_key := equivalence(other)) and other_key[:-1] == key[:-1] for other in curated):
            raise StaleError("workspace comparison changed, refresh the review queue")
    ops = await _promotion(memory, scope, proposal, members[proposal["itemId"]], target=target, reason=reason,
                           by=by, automatic=automatic, team_source=False,
                           wording=members[wording] if wording is not None else None, text=text)
    await commit_decision(memory, dict(proposal, _publishing=True), ops)


async def _active(memory: Memory, item: dict) -> dict:
    rows = await memory._read(
        "MATCH (p:Proposal {itemId:$id, status:'promoted', promotedRev:$rev, targetSpace:$space}) "
        "RETURN properties(p) AS p", {k: item[k] for k in ("id", "rev", "space")})
    if len(rows) != 1 or item.get("conflictId") or item.get("mergedInto") or not item.get("curated"):
        raise ConflictError("demotion requires an unchanged promoted item")
    return rows[0]["p"]


async def _demotion(memory: Memory, item: dict, decision: dict) -> list[Op]:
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
    ops = [("MATCH (p:Proposal {id:$id, status:'promoted', promotedRev:$rev}) " + _ABORT,
            {"id": proposal["id"], "rev": item["rev"]})]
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


def _cutoff(agent_id: str, since: datetime) -> dict:
    if not isinstance(since, datetime) or since.utcoffset() is None:
        raise ValueError("since must be a timezone-aware datetime")
    return {"agent": required_id(agent_id, "agent_id"), "since": since}


async def remove_by_agent(memory: Memory, scope: Scope, agent_id: str, since: datetime, *,
                          reason: str, by: str | None) -> int:
    from neo4j_agent_memory.write.remove_contributions import remove_selected

    _require(scope, "forget", "org:")
    memory._writable()
    params = _cutoff(agent_id, since)
    context = await forgetting.deletion_context(memory, scope, reason, by)
    async with memory._flush_lock():
        rows = await memory._read(
            "MATCH (c:EntityContribution {agentId:$agent})-[:CONTRIBUTES_TO]->(:Entity) WHERE c.source <> 'admin' "
            "RETURN properties(c) AS props", params)
        # Compare instants in Python. Cypher also orders equal instants
        # by zone representation, which may change on a driver round trip.
        selected = [r["props"] for r in rows if r["props"].get("createdAt") and r["props"]["createdAt"] >= since]
        return await remove_selected(memory, agent_id, selected, context=context)


class CurationMemory:
    """Reviewers move shared memories. Administrators can also erase them."""

    def __init__(self, memory: Memory):
        self._m = memory

    @local_unsupported
    async def promote(self, scope: Scope, ids: Sequence[str], *, reason: str | None = None,
                      by: str | None = None) -> int:
        """Publish team memories to the workspace without a scoring step."""
        from neo4j_agent_memory.write.curation import team_proposals, commit_many

        _workspace(scope)
        forgetting.actor(scope, by, "error")
        self._m._writable()
        async with self._m._flush_lock():
            items = await _items(self._m, ids, scope=scope)
            if isinstance(scope, _SessionScope):
                check(scope, "share", "org:")
            for item in items:
                if (not item["space"].startswith("team:") or not item["itemKind"]
                        or item.get("mergedInto") or item.get("conflictId") or item.get("validUntil")):
                    raise ConflictError("promotion requires current team items")
            proposals = await team_proposals(self._m, items)
            ops = []
            for proposal, item in zip(proposals, items, strict=True):
                if target := proposal.pop("_batchTarget", None):
                    proposal = dict(proposal, targetId=target)
                ops.extend(await _promotion(self._m, scope, proposal, item, target="org:", reason=reason,
                                             by=by, automatic=False, team_source=True))
            checked = [dict(p, _publishing=True) for p in proposals]
            if ops and not await commit_many(self._m, checked, ops):
                raise StaleError("team item changed before promotion")
        return len(items)

    @local_unsupported
    async def demote(self, scope: Scope, ids: Sequence[str], reason: str, *, by: str | None = None) -> int:
        """Withdraw unchanged promoted items one step and restore merged members."""
        _workspace(scope)
        self._m._writable()
        async with self._m._flush_lock():
            items = await _items(self._m, ids, scope=scope)
            return await self._demote(scope, items, reason, by)

    async def _demote(self, scope: Scope, items: list[dict], reason: str, by: str | None) -> int:
        from neo4j_agent_memory.write.curation import commit_many

        decision = _decided(scope, by, required_id(reason, "reason"), "demoted", self._m._now())
        groups, ops = [], []
        for item in items:
            _require(scope, "share", item["space"])
            groups.append(dict(kind=item["itemKind"], supportIds=[item["id"]], supportRevs=[item["rev"]]))
            ops.extend(await _demotion(self._m, item, decision))
        if ops and not await commit_many(self._m, groups, ops):
            raise StaleError("item changed before demotion")
        return len(items)

    @local_unsupported
    async def demote_by_agent(self, scope: Scope, agent_id: str, since: datetime, *,
                              reason: str = "error", by: str | None = None) -> int:
        """Demote workspace and team items supported by this agent at or after the cutoff."""
        _require(scope, "share", "org:")
        self._m._writable()
        params = _cutoff(agent_id, since)
        async with self._m._flush_lock():
            ids = []
            for query in Q.CURATION_BY_AGENT.values():
                rows = await self._m._read(query, {"agentId": params["agent"]})
                ids.extend(r["id"] for r in rows if r["created"] and r["created"] >= since)
            # These ids come from the store. Require grants on every affected team.
            items = await _items(self._m, ids)
            return await self._demote(scope, items, reason, by)

    @local_unsupported
    async def remove(self, scope: Scope, ids: Sequence[str], *, reason: str = "error", by: str | None = None) -> int:
        """Forget curated items and their merged members, including all revisions."""
        _workspace(scope)
        self._m._writable()
        context = await forgetting.deletion_context(self._m, scope, reason, by)
        async with self._m._flush_lock():
            items = await _items(self._m, ids, scope=scope)
            for item in items:
                _require(scope, "forget", item["space"])
                if not item.get("curated") or not item["space"].startswith(("org:", "team:")):
                    raise ConflictError("remove requires a curated item")
            if items:
                async with removal(self._m, items, context) as ops:
                    await self._m._write_metadata(ops)
        return len(items)
