"""Check curation evidence and commit under the contributors' erasure guards."""

from __future__ import annotations

import json
from collections import defaultdict
from contextlib import AsyncExitStack
from typing import TYPE_CHECKING, Callable, Sequence

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory._scope_filter import scoped
from neo4j_agent_memory.errors import HookError
from neo4j_agent_memory.forgetting import job_versions
from neo4j_agent_memory.schema.erasure_records import ERASURE_PREFIX, erasure_id
from neo4j_agent_memory.stores.base import GuardRefused, guarded_batch
from neo4j_agent_memory.write.curation_cursor import policy
from neo4j_agent_memory.write.curation_queries import (
    CHECK_JOBS, CURATED, GUARD_REASONS, LABELS, PRIVATE, STATEMENT, source_guard,
)

if TYPE_CHECKING:
    from neo4j_agent_memory._write_batch import Op
    from neo4j_agent_memory.config import CurationConfig
    from neo4j_agent_memory.memory import Memory


def support(items: Sequence[dict]) -> dict:
    return {"kind": items[0]["kind"], "supportIds": [i["id"] for i in items],
            "supportRevs": [i["rev"] for i in items],
            # Ephemeral. If an erasure already detached a source, abandon this
            # score instead of publishing the evidence counted before the cut.
            "_users": {s["user"] for i in items for s in i.get("sources", ()) if s["user"]}}


_OWNERS = {
    label: scoped(
        f"UNWIND $ids AS id MATCH (n:{label} {{id:id}})<-[:PROMOTED_FROM*0..1]-(item:{label}) "
        "OPTIONAL MATCH (item)<-[:PROPOSES]-(p:Proposal {status:'promoted'}) "
        "OPTIONAL MATCH (direct:Conversation {id:coalesce(item.conversationId,p.previousConversation)}) "
        "OPTIONAL MATCH (item)-[:EXTRACTED_FROM|GROUNDED_IN*1..2]->(source) "
        "OPTIONAL MATCH (c:Conversation {id:source.conversationId}) "
        "RETURN n.id AS id, n.rev AS rev, item.boundUserId AS bound, item.userId AS owner, "
        f"{'item.forUserId' if label == 'Statement' else 'null'} AS served, "
        "direct.userId AS direct, collect(DISTINCT c.userId) AS users", exact=True)
    for label in set(LABELS.values())
}


async def owner_index(memory: Memory, label: str, ids) -> dict[tuple, set[str]]:
    owners: dict[tuple, set[str]] = defaultdict(set)
    for row in await memory._read(_OWNERS[label], {"ids": list(ids)}):
        owners[row["id"], row["rev"]].update(user for user in (
            row["bound"], row["owner"], row["served"], row["direct"], *row["users"]) if user)
    return owners


async def owners_for(memory: Memory, proposal: dict) -> set[str] | None:
    """Resolve the exact support revisions to their users, without copying those users to the queue.

    A team statement may record only the user it serves. A curated fact also
    depends on its merged members. A period reflection can reach multiple
    users via conversation summaries or another period reflection.
    """
    ids = proposal["supportIds"]
    revs = proposal["supportRevs"]
    if not ids or len(ids) != len(revs):
        return None
    label = LABELS[proposal["kind"]]
    owners = await owner_index(memory, label, ids)
    return support_users(proposal, owners)


def support_users(proposal: dict, owners: dict) -> set[str] | None:
    users = set()
    for pair in zip(proposal["supportIds"], proposal["supportRevs"]):
        if pair not in owners:
            return None
        users.update(owners[pair])
    return users if users.issuperset(proposal.get("_users", ())) else None


async def admitted(memory: Memory, proposal: dict) -> bool:
    """Check before sending a group's text to a hook, model or reviewer."""
    group = await _dependencies(memory, proposal)
    if group is None:
        return False
    users = await owners_for(memory, group)
    return users is not None and (not users or await job_versions(memory, users) is not None)


async def excluded_users(memory: Memory) -> set[str]:
    # A different worker can have started a bounded job even if this one
    # has single-transaction erasure configured.
    if memory._forget.batch_nodes is None:
        return {r["id"].removeprefix(ERASURE_PREFIX) for r in await memory._read(Q.FORGET_JOBS, {})}
    return await memory._forget.excluded_users()


def _comparison_ids(proposal: dict) -> set[str]:
    return {proposal[key] for key in ("targetId", "supersedesId") if proposal.get(key)}


async def _comparisons(memory: Memory, ids: set[str]) -> dict[str, str]:
    if not ids:
        return {}
    rows = await memory._read(
        "UNWIND $ids AS id MATCH (n:Statement {id:id}) WHERE " + CURATED +
        "RETURN n.id AS id, n.rev AS rev", {"ids": sorted(ids)})
    return {r["id"]: r["rev"] for r in rows}


def _same_comparisons(proposal: dict, live: dict[str, str]) -> bool:
    ids = sorted(_comparison_ids(proposal))
    return all(i in live for i in ids) and [live[i] for i in ids] == proposal.get("comparisonRevs", [])


async def _dependencies(memory: Memory, proposal: dict) -> dict | None:
    """Guard each comparison like an input without counting it as corroboration."""
    ids = _comparison_ids(proposal)
    if not ids:
        return proposal
    compared = await _comparisons(memory, ids)
    if proposal["kind"] != "fact" or not _same_comparisons(proposal, compared):
        return None
    return dict(proposal, supportIds=[*proposal["supportIds"], *compared],
                supportRevs=[*proposal["supportRevs"], *compared.values()])


def redaction_text(value: object) -> str:
    if not isinstance(value, str):
        raise HookError("curation.redact must return text", hook="curation.redact")
    return value


def redact_text(hook: Callable[[str], str], value: str, failure: str) -> str:
    """Raise outside the handler so the hook exception cannot survive as context."""
    try:
        result = hook(value)
    except Exception:
        pass
    else:
        return redaction_text(result)
    raise HookError(failure, hook="curation.redact")


REDACTION_CHANGED = "redaction changed, refresh the review queue"


def reviewed_summary(proposal: dict, config: CurationConfig, *, show_changed: bool = False) -> bool:
    # Only the queue can display a change notice without any reviewable text.
    visible = "reviewText" in proposal or (show_changed and proposal.get("reason") == REDACTION_CHANGED)
    return (visible and config.redact is not None and
            json.loads(proposal["inputs"]).get("redaction") == policy(config))


async def current(memory: Memory, proposals: Sequence[dict], *, show_changed: bool = False) -> list[dict]:
    """A decision covers exactly the versions the reviewer saw, including other agents' support."""
    valid: set[tuple[str, str, str]] = set()
    for label in dict.fromkeys(LABELS.values()):
        ids = {i for p in proposals if LABELS[p["kind"]] == label for i in p["supportIds"]}
        if not ids or (label != "Statement" and memory.config.curation.redact is None):
            continue
        guard = STATEMENT if label == "Statement" else "true"
        rows = await memory._read(
            f"UNWIND $ids AS id MATCH (n:{label} {{id:id}}) WHERE " + PRIVATE + "AND " + guard +
            " RETURN n.id AS id, n.rev AS rev", {"ids": sorted(ids)})
        valid.update((label, row["id"], row["rev"]) for row in rows)
    compared = await _comparisons(memory, {i for p in proposals for i in _comparison_ids(p)})
    excluded = await excluded_users(memory)
    return [p for p in proposals if p["supportIds"] and len(p.get("supportRevs", ())) == len(p["supportIds"])
            and all((LABELS[p["kind"]], i, rev) in valid for i, rev in zip(p["supportIds"], p["supportRevs"]))
            and (LABELS[p["kind"]] == "Statement" or reviewed_summary(p, memory.config.curation, show_changed=show_changed))
            and _same_comparisons(p, compared)
            and (not excluded or await admitted(memory, p))]


async def commit(memory: Memory, proposal: dict, ops: Sequence[Op]) -> bool:
    """Admit this entire batch, including any quota charge, for all its contributors.

    Hold only the short commit boundary. Whole-user erasure acquires these
    same locks before erasing cross-level support. A model or hook never
    holds a lock that could block a user's forget.
    """
    return await commit_many(memory, [proposal], ops)


async def _all_owners(memory: Memory, groups: Sequence[dict]) -> set[str] | None:
    users = set()
    for group in groups:
        owners = await owners_for(memory, group)
        if owners is None:
            return None
        users.update(owners)
    return users


async def commit_many(memory: Memory, proposals: Sequence[dict], ops: Sequence[Op]) -> bool:
    """Admit all affected groups together, even for a batch of different kinds."""
    groups, checks = [], []
    for proposal in proposals:
        group = await _dependencies(memory, proposal)
        if group is None:
            return False
        groups.append(group)
        compared = _comparison_ids(group)
        revisions = [{"id": i, "rev": rev} for i, rev in zip(group["supportIds"], group["supportRevs"])]
        label = LABELS[group["kind"]]
        check = source_guard(label, compared=bool(compared), publishing=bool(proposal.get("_publishing")))
        checks.append((check, {"revisions": revisions, "compared": sorted(compared)}))
    users = await _all_owners(memory, groups)
    if users is None:
        return False
    async with AsyncExitStack() as stack:
        for user in sorted(users):
            await stack.enter_async_context(memory._serial(erasure_id(user)))
        jobs = await job_versions(memory, users) if users else []
        if jobs is None or users != await _all_owners(memory, groups):
            return False
        try:
            async with guarded_batch(memory.store, reasons=GUARD_REASONS):
                await memory._write_metadata([(CHECK_JOBS, {"jobs": jobs}), *checks, *ops])
        except GuardRefused as refusal:
            if refusal.reason in ("erased", "stale"):
                return False
            raise
    return True
