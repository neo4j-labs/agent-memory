"""Apply a review decision and its graph edits in one batch under the flush lock."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from typing import TYPE_CHECKING, Any, Sequence

from neo4j_agent_memory import forgetting, keys, queries as Q, revisions
from neo4j_agent_memory.errors import NotFoundError, VisibilityError
from neo4j_agent_memory.namespaces._ids import required_id
from neo4j_agent_memory.scope import Scope, _SessionScope
from neo4j_agent_memory.spaces import check
from neo4j_agent_memory.write.curation import LABELS

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory


Op = tuple[str, dict[str, Any]]


def _workspace(scope: Scope) -> None:
    if not isinstance(scope, _SessionScope) and scope._wide != "workspace":
        raise VisibilityError("curation requires a workspace scope")


def _require(scope: Scope, permission: str, space: str) -> None:
    _workspace(scope)
    if isinstance(scope, _SessionScope):
        check(scope, permission, space)
        check(scope, "read", space)


def _ids(ids: Sequence[str]) -> list[str]:
    if isinstance(ids, (str, bytes)) or not isinstance(ids, Sequence):
        raise TypeError("ids must be a sequence of memory ids")
    return list(dict.fromkeys(required_id(i, "id") for i in ids))


async def _items(memory: Memory, ids: Sequence[str]) -> list[dict]:
    """Require an unambiguous internal id. Only fixed label names enter the queries."""
    wanted = _ids(ids)
    found = {}
    for label in dict.fromkeys(LABELS.values()):
        rows = await memory._read(
            f"UNWIND $ids AS id MATCH (n:{label} {{id:id}}) RETURN properties(n) AS props, labels(n) AS labels",
            {"ids": wanted},
        )
        for row in rows:
            item = row["props"]
            if item["id"] in found:
                raise ValueError("ambiguous memory id")
            kind = next((k for k in LABELS if k.title() in row["labels"]), None)
            found[item["id"]] = dict(item, label=label, itemKind=kind)
    if len(found) != len(wanted):
        raise NotFoundError("unknown memory id")
    return [found[i] for i in wanted]


def _decided(scope: Scope, by: str | None, reason: str | None, status: str, now: datetime) -> dict:
    actor, kind = forgetting.actor(scope, by, "error")
    return dict(status=status, decidedAt=now, decidedBy=actor, decidedByKind=kind, reason=reason)


def _revision(item: dict, fields: dict, now: datetime) -> Op:
    """Capture the previous head before changing its space. No member gets a revision."""
    label = item["label"]
    archive = revisions.archive_statement("n", item["itemKind"].title(), "true") if label == "Statement" else ""
    return (f"MATCH (n:{label} {{id:$id}}) WHERE n.rev=$previous " + archive +
            "SET n += $fields, n.parentRevs=[$previous], n.revAt=$now",
            dict(id=item["id"], previous=item["rev"], now=now, fields=fields))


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


async def _failure(memory: Memory, proposal: dict, reason: str) -> None:
    # Never write a hook's exception text. It can include the rejected input.
    await memory._write_metadata([(
        "MATCH (p:Proposal {id:$id, status:'proposed'}) SET p.reason=$reason, p.band='review'",
        {"id": proposal["id"], "reason": reason},
    )])
    raise ValueError(reason)


async def check_promotion(memory: Memory, proposal: dict) -> None:
    """Refuse a changed group or an unresolved head before publishing any text."""
    from neo4j_agent_memory.write.curation import admitted, current

    if (proposal["status"] != "proposed" or not await current(memory, [proposal])
            or not await admitted(memory, proposal)):
        raise ValueError("review item is no longer pending")
    items = await _items(memory, proposal["supportIds"])
    if any(item.get("conflictId") for item in items):
        await _failure(memory, proposal, "resolve the conflicting revisions before promotion")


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
        "SET p.status=$status, p.decidedAt=$at, p.decidedBy=$by, p.decidedByKind=$kind, "
        "p.inputs='{}', p.supportIds=[], p.supportRevs=[], p.reason=$reason "
        "REMOVE p.reviewText, p.previousBinding, p.priorPromotion, p.score",
        dict(ids=ids, owners=owners, status="removed", by=context["by"], kind=context["by_kind"],
             reason=context["reason"], at=context["at"]),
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
                raise ValueError("curated item or membership changed before removal") from None
        raise


class CurationMemory:
    """Reviewers move shared memories. Administrators can also erase them."""

    def __init__(self, memory: Memory):
        self._m = memory

    async def remove(self, scope: Scope, ids: Sequence[str], *, reason: str = "error", by: str | None = None) -> int:
        """Forget curated items and their merged members, including all revisions."""
        _workspace(scope)
        self._m._writable()
        context = await forgetting.deletion_context(self._m, scope, reason, by)
        async with self._m._flush_lock():
            items = await _items(self._m, ids)
            for item in items:
                _require(scope, "forget", item["space"])
                if not item.get("curated") or not item["space"].startswith(("org:", "team:")):
                    raise ValueError("remove requires a curated item")
            if items:
                async with removal(self._m, items, context) as ops:
                    await self._m._write_metadata(ops)
        return len(items)
