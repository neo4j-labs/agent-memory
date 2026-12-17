"""Authorize workspace curation and apply administrative actions under the flush lock."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from typing import TYPE_CHECKING, Any, Sequence

from neo4j_agent_memory import forgetting, queries as Q
from neo4j_agent_memory._local_policy import local_unsupported
from neo4j_agent_memory._lookup import visibility
from neo4j_agent_memory.errors import ConflictError, StaleError, VisibilityError
from neo4j_agent_memory.namespaces._ids import required_id
from neo4j_agent_memory.scope import Scope, _SessionScope
from neo4j_agent_memory.spaces import _check_record, check
from neo4j_agent_memory.write import curation_publication as publication
from neo4j_agent_memory.write.curation import team_proposals
from neo4j_agent_memory.write.curation_eligibility import commit_many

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


async def _items(memory: Memory, scope: Scope, ids: Sequence[str]) -> list[dict]:
    """Resolve all caller ids in the caller's scope before checking action permissions."""
    if isinstance(ids, (str, bytes)) or not isinstance(ids, Sequence):
        raise TypeError("ids must be a sequence of memory ids")
    wanted = [required_id(i, "id") for i in ids]
    allowed = await visibility(memory, scope, ("statement",))
    return await publication.load_items(memory, wanted, allowed=allowed)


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
        _workspace(scope)
        forgetting.actor(scope, by, "error")
        self._m._writable()
        async with self._m._flush_lock():
            items = await _items(self._m, scope, ids)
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
                ops.extend(await publication.promotion_ops(
                    self._m, scope, proposal, item, target="org:", reason=reason,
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
            items = await _items(self._m, scope, ids)
            return await self._demote(scope, items, reason, by)

    async def _demote(self, scope: Scope, items: list[dict], reason: str, by: str | None) -> int:
        decision = publication.decision_fields(scope, by, required_id(reason, "reason"), "demoted", self._m._now())
        groups, ops = [], []
        for item in items:
            _require(scope, "share", item["space"])
            groups.append(dict(kind=item["itemKind"], supportIds=[item["id"]], supportRevs=[item["rev"]]))
            ops.extend(await publication.demotion_ops(self._m, item, decision))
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
            items = await publication.load_items(self._m, ids)
            return await self._demote(scope, items, reason, by)

    @local_unsupported
    async def remove(self, scope: Scope, ids: Sequence[str], *, reason: str = "error", by: str | None = None) -> int:
        """Forget curated items and their merged members, including all revisions."""
        _workspace(scope)
        self._m._writable()
        context = await forgetting.deletion_context(self._m, scope, reason, by)
        async with self._m._flush_lock():
            items = await _items(self._m, scope, ids)
            for item in items:
                _require(scope, "forget", item["space"])
                if not item.get("curated") or not item["space"].startswith(("org:", "team:")):
                    raise ConflictError("remove requires a curated item")
            if items:
                async with removal(self._m, items, context) as ops:
                    await self._m._write_metadata(ops)
        return len(items)
