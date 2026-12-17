"""Authorize workspace curation and apply administrative actions under the flush lock."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Sequence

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
                plan = await forgetting.removal(self._m, items, context)
                batch = await self._m._prepare_batch(plan.ops, "metadata")
                await forgetting.commit_deletion(self._m.store, plan.guards, batch, plan.stale_message)
        return len(items)
