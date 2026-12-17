"""Compare agent memories across spaces. Only this stage can create a proposal.

Evidence is read through the sources, never inferred from the number of votes
or the number of copies. The queue keeps counts, never transcript text.
"""

from __future__ import annotations

import asyncio
import json
import unicodedata
from collections import Counter, defaultdict
from contextlib import AsyncExitStack, nullcontext
from datetime import datetime, timezone
from heapq import heappop, heappush
from typing import TYPE_CHECKING, Callable, Collection, Sequence

from neo4j_agent_memory import keys, queries as Q
from neo4j_agent_memory._scope_filter import scoped, seek_ids
from neo4j_agent_memory.errors import ConfigError, ConflictError, HookError, StaleError
from neo4j_agent_memory.forgetting import JOB_VERSIONS, job_versions as _jobs
from neo4j_agent_memory.namespaces._run_read import batches
from neo4j_agent_memory.namespaces.aggregates import verdict_query
from neo4j_agent_memory.scope import Scope
from neo4j_agent_memory.schema.erasure_records import ERASURE_PREFIX, erasure_id
from neo4j_agent_memory.write.analyse import fingerprint
from neo4j_agent_memory.write.curation_cursor import (
    CURATED as _CURATED, DROPS, LIVE as _LIVE, PRIVATE as _PRIVATE, STATEMENT as _STATEMENT,
    Cursor, dependencies, names, policy,
)
from neo4j_agent_memory.write.distill import speaker_reference
from neo4j_agent_memory.write.llm import UserForgotten
from neo4j_agent_memory.write.reconcile_candidates import Item, Lane, Pair
from neo4j_agent_memory.write.stage_run import StageRun

if TYPE_CHECKING:
    from neo4j_agent_memory.config import CurationConfig
    from neo4j_agent_memory.memory import Memory
    from neo4j_agent_memory.models import StageReport
    from neo4j_agent_memory.write.flush_budget import FlushBudget


# Counts are capped independently. An adverse verdict never subtracts corroboration.
COUNTS = (("agents", 0.35, 3), ("users", 0.25, 3), ("runs", 0.20, 5))
VERDICT_WEIGHT = 0.20
LABELS = {"fact": "Statement", "decision": "Statement", "observation": "Observation", "reflection": "Reflection"}


def _support(items: Sequence[dict]) -> dict:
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


async def _owner_index(memory: Memory, label: str, ids) -> dict[tuple, set[str]]:
    owners = defaultdict(set)
    for row in await memory._read(_OWNERS[label], {"ids": list(ids)}):
        owners[row["id"], row["rev"]].update(user for user in (
            row["bound"], row["owner"], row["served"], row["direct"], *row["users"]) if user)
    return owners


async def _owners(memory: Memory, proposal: dict) -> set[str] | None:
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
    owners = await _owner_index(memory, label, ids)
    return _support_users(proposal, owners)


def _support_users(proposal: dict, owners: dict) -> set[str] | None:
    users = set()
    for pair in zip(proposal["supportIds"], proposal["supportRevs"]):
        if pair not in owners:
            return None
        users.update(owners[pair])
    return users if users.issuperset(proposal.get("_users", ())) else None


async def admitted(memory: Memory, proposal: dict) -> bool:
    """Check before sending a group's text to a hook, model or reviewer."""
    proposal = await _dependencies(memory, proposal)
    if proposal is None:
        return False
    users = await _owners(memory, proposal)
    return users is not None and (not users or await _jobs(memory, users) is not None)


async def _excluded(memory: Memory) -> set[str]:
    # A different worker can have started a bounded job even if this one
    # has single-transaction erasure configured.
    if memory._forget.batch_nodes is None:
        return {r["id"].removeprefix(ERASURE_PREFIX) for r in await memory._read(Q.FORGET_JOBS, {})}
    return await memory._forget.excluded_users()


# Lock against erasure starts and check every source in the write transaction.
# Skill drafts consume the guard result directly. A stale curation batch
# deliberately violates uniqueness, as QUOTA_CHARGE does, to roll back.
_CHECK_JOBS = JOB_VERSIONS + (
    "FOREACH (_ IN CASE WHEN changed>0 THEN [1] ELSE [] END | CREATE (:PipelineMeta {id:'store', workspaceId:''}))"
)


async def commit(memory: Memory, proposal: dict, ops: Sequence[tuple[str, dict]]) -> bool:
    """Admit this entire batch, including any quota charge, for all its contributors.

    Hold only the short commit boundary. Whole-user erasure acquires these
    same locks before erasing cross-level support. A model or hook never
    holds a lock that could block a user's forget.
    """
    return await commit_many(memory, [proposal], ops)


async def _all_owners(memory: Memory, groups: Sequence[dict]) -> set[str] | None:
    users = set()
    for group in groups:
        owners = await _owners(memory, group)
        if owners is None:
            return None
        users.update(owners)
    return users


async def commit_many(memory: Memory, proposals: Sequence[dict], ops: Sequence[tuple[str, dict]]) -> bool:
    """Admit all affected groups together, even for a batch of different kinds."""
    groups, checks = [], []
    comparisons = set()
    for proposal in proposals:
        group = await _dependencies(memory, proposal)
        if group is None:
            return False
        groups.append(group)
        compared = _comparison_ids(group)
        comparisons.update(compared)
        revisions = [{"id": i, "rev": rev} for i, rev in zip(group["supportIds"], group["supportRevs"])]
        label = LABELS[group["kind"]]
        # Reconciliation can close a fact without changing its content revision.
        guard = "AND (NOT n.id IN $compared OR (" + _CURATED + ")) " if compared else ""
        if proposal.get("_publishing"):
            eligible = _STATEMENT if label == "Statement" else "true "
            guard += "AND n.conflictId IS NULL AND (n.id IN $compared OR (" + _LIVE + "AND " + eligible + ")) "
        check = (
            f"UNWIND $revisions AS row MATCH (n:{label} {{id:row.id}}) WHERE n.rev=row.rev " + guard +
            "WITH count(n) AS found FOREACH (_ IN CASE WHEN found=size($revisions) THEN [] ELSE [1] END | "
            "CREATE (:PipelineMeta {id:'store', workspaceId:''}))"
        )
        checks.append((check, {"revisions": revisions, "compared": sorted(compared)}))
    users = await _all_owners(memory, groups)
    if users is None:
        return False
    async with AsyncExitStack() as stack:
        for user in sorted(users):
            await stack.enter_async_context(memory._serial(erasure_id(user)))
        jobs = await _jobs(memory, users) if users else []
        if jobs is None or users != await _all_owners(memory, groups):
            return False
        try:
            await memory._write_metadata([(_CHECK_JOBS, {"jobs": jobs}), *checks, *ops])
        except Exception:
            if (users and await _jobs(memory, users) != jobs) or users != await _all_owners(memory, groups):
                return False
            if comparisons and (await _comparisons(memory, comparisons)).keys() != comparisons:
                return False
            raise
    return True


def score(inputs: dict) -> float:
    base = sum(weight * min(inputs[key] / limit, 1) for key, weight, limit in COUNTS)
    return base + VERDICT_WEIGHT * max(inputs["verdict_balance"], 0)


def equivalence(item: dict) -> tuple | None:
    """Workspace entity ids, normalised relation and object, and polarity."""
    if item["kind"] != "fact" or not item.get("subject"):
        return None
    relation = keys.sanitise_relation(item.get("predicate") or "")
    value = keys.normalise_name(item.get("object") or "")
    if not relation or not value:
        return None
    entities = item.get("entities", {})
    matches = [eid for eid, names in entities.items() if value in names]
    obj = ("entity", matches[0]) if len(matches) == 1 else ("text", value)
    return tuple(sorted(entities)), relation, obj, bool(item.get("denial"))


WORDING_FIELDS = ("subject", "predicate", "object", "text")


def wordings_differ(items: Sequence[dict]) -> bool:
    """Compare the original spellings, independently of claim equivalence."""
    return len({tuple(unicodedata.normalize("NFC", item[k]) if item.get(k) is not None else None
                      for k in WORDING_FIELDS) for item in items}) > 1


def _inputs(items: Sequence[dict], verdicts: dict[str, str | None]) -> dict:
    """Only a message from a conversation establishes the user behind an item."""
    agents = set()
    users = set()
    runs = set()
    trusted = True
    support = []
    for item in items:
        agent = item.get("promotedFrom") or item.get("agentId")
        if agent:
            agents.add(agent)
        own = set()
        if not item.get("sources"):
            trusted = False
        for source in item.get("sources", ()):
            if source["role"] not in ("user", "assistant") or source["agent"] != agent:
                trusted = False
            if source["user"]:
                users.add(source["user"])
            own.add(source["run"])
        runs.update(own)
        support.append({"id": item["id"], "agent_id": agent, "runs": len(own),
                        "verdicts": dict(Counter(verdicts.get(cid) or "none" for cid in own))})
    balance = sum((verdicts.get(cid) == "success") - (verdicts.get(cid) == "failure") for cid in runs)
    return {"agents": len(agents), "agent_ids": sorted(agents), "users": len(users), "runs": len(runs),
            "verdict_balance": balance / len(runs) if runs else 0.0, "trusted": int(trusted),
            "contradicts_curated": 0, "support": support, "blocked": []}


async def _evidence(memory: Memory, items: dict[str, dict], *, excluding_runs: Sequence[str] = (),
                    excluding_message: str | None = None, hidden: set[str] | None = None,
                    known_runs: Collection[str] = ()) -> dict:
    """Collect all eligible sources and return only verdicts missing from this pass."""
    peers = bool(excluding_runs or excluding_message)
    rows = await memory._read(Q.ERASE_SUPPORT_MESSAGES[peers], {"ids": list(items)})
    affected = set()
    runs = set()
    for row in rows:
        if row["run"] in excluding_runs or row["message"] == excluding_message:
            affected.add(row["id"])
            continue
        items[row["id"]].setdefault("sources", []).append(row)
        if hidden and row["user"] in hidden:
            # Preserve grouping so the surviving subset cannot independently
            # promote this item. Do not retrieve the user's verdicts.
            items[row["id"]]["_hidden"] = True
            continue
        # A prior lookup counts even when the run had no effective verdict.
        if row["run"] not in known_runs:
            runs.add(row["run"])
    for item_id in affected:
        if not items[item_id].get("sources"):
            del items[item_id]
    values: dict[str, str | None] = dict.fromkeys(sorted(runs))
    for ids in batches(values):
        rows = await memory._read(verdict_query("outcome"), {"ids": ids})
        values.update((row["id"], row["effective"]) for row in rows)
    return values


async def recount(memory: Memory, support_ids: Sequence[str], *, excluding_runs: Sequence[str] = (),
                  excluding_message: str | None = None, proposal: dict | None = None) -> tuple[list[str], dict]:
    """Rebuild the support totals after erasure, including surviving merged members."""
    items = {}
    for label, query in Q.ERASE_SUPPORT_ITEMS.items():
        rows = await memory._read(query, {"ids": list(support_ids)})
        items.update((row["id"], row) for row in rows
                     if label == "Statement" or row["conversationId"] not in excluding_runs)
    verdicts = await _evidence(memory, items, excluding_runs=excluding_runs, excluding_message=excluding_message)
    ids = [i for i in support_ids if i in items]
    inputs = _inputs([items[i] for i in ids], verdicts)
    if proposal and proposal["status"] in ("proposed", "rejected"):
        # An erasure changes corroboration. It does not reconcile the
        # remaining claim against the workspace or resolve a contradiction.
        inputs["contradicts_curated"] = int(bool(proposal.get("supersedesId")))
        previous = json.loads(proposal["inputs"]).get("blocked", ())
        inputs["blocked"] = [b for b in previous if b in ("structured_fact", "about", "sources")]
        if wordings_differ([items[i] for i in ids]):
            inputs["blocked"].append("wording")
        _support_blocks(inputs)
        if "daily_cap" in previous and not inputs["blocked"]:
            inputs["blocked"].append("daily_cap")
    return ids, inputs


def proposable(item: dict) -> bool:
    """Mirror the query guard for normalised spellings and linked speaker entities."""
    if item["kind"] in ("observation", "reflection"):
        return item.get("reviewText") is not None
    if item["kind"] not in ("fact", "decision") or item.get("aboutSpeaker"):
        return False
    return not any(speaker_reference(item.get(key)) for key in ("subject", "object"))


def _names(row: dict) -> set[str]:
    return {keys.normalise_name(name) for name in [row["name"], row["norm"], *(row["aliases"] or ())] if name}


async def _resolve_explicit(memory: Memory, items: Sequence[dict]) -> None:
    """Attach unique live workspace matches to the comparison only, never to the stored fact."""
    wanted = defaultdict(list)
    for item in items:
        if item["kind"] == "fact" and not item["sourced"] and not item["entities"]:
            for field in ("subject", "object"):
                if name := keys.normalise_name(item[field] or ""):
                    wanted[name].append(item)
    if not wanted:
        return
    matches = defaultdict(set)
    aliases = {}
    for row in await memory._read(Q.CURATION_ENTITIES, {"space": "org:", "norms": sorted(wanted)}):
        aliases[row["entity"]] = _names(row)
        for name in aliases[row["entity"]] & wanted.keys():
            matches[name].add(row["entity"])
    for name, entities in matches.items():
        if len(entities) == 1:
            (entity,) = entities
            for item in wanted[name]:
                item["entities"].setdefault(entity, set()).add(name)
                item.setdefault("aliases", set()).update(aliases[entity])


_STATEMENTS = {
    kind: scoped(seek_ids("n", "Statement") + " WHERE " + guard +
                 "RETURN n.id AS id, n.rev AS rev, n.space AS space, n.agentId AS agentId, n.boundUserId AS bound, "
                 "EXISTS { MATCH (n)-[:EXTRACTED_FROM]->(:Message) } AS sourced, "
                 "EXISTS { MATCH (n)-[:EXTRACTED_FROM]->(:Message)<-[:HAS_MESSAGE]-(:Conversation) } AS evidence, "
                 "n.conversationId AS conversationId, n.subject AS subject, n.predicate AS predicate, n.object AS object, "
                 "n.denial AS denial, n.conflictId AS conflictId, labels(n) AS labels, n.saidAt AS saidAt, n.text AS text",
                 exact=True)
    for kind, guard in (("Statement", _PRIVATE + "AND " + _STATEMENT),
                        ("Curated", _CURATED), ("Team", "n.space STARTS WITH 'team:' AND " + _LIVE + "AND " + _STATEMENT))
}
_ABOUT = scoped(
    "UNWIND $ids AS id MATCH (n:Statement {id:id})-[:ABOUT*1..1]->(e:Entity {space:'org:'}) "
    "RETURN id, e.id AS entity, e.name AS name, e.normName AS norm, e.aliases AS aliases", exact=True)


async def _statements(memory: Memory, kind: str, ids) -> dict[str, dict]:
    if not ids:
        return {}
    items = {}
    for row in await memory._read(_STATEMENTS[kind], {"ids": sorted(ids)}):
        row["kind"] = "fact" if "Fact" in row["labels"] else "decision"
        row["entities"] = {}
        if kind == "Curated" or proposable(row):
            items[row["id"]] = row
    for row in await memory._read(_ABOUT, {"ids": list(items)}):
        items[row["id"]]["entities"][row["entity"]] = _names(row)
    for item in items.values():
        item["linked"] = bool(item["entities"])
    if kind != "Team":
        await _resolve_explicit(memory, list(items.values()))
    return items


async def _catalogue(memory: Memory, cursor: Cursor) -> tuple[dict[str, dict], list[dict]]:
    """Expand old and new dependencies before fetching evidence for the affected groups."""
    for eid, entity in (await cursor.discover("Entity")).items():
        tokens = names(_names(entity)) | {fingerprint({"entity": eid})}
        cursor.comparisons.update(tokens)
        cursor.record("Entity", eid, tokens=tokens)
    changed = await cursor.discover("Curated")
    await cursor.related("Curated", tokens=cursor.comparisons)
    curated = await _statements(memory, "Curated", changed)
    for item in curated.values():
        tokens = dependencies(item)
        cursor.record("Curated", item["id"], tokens=tokens)
        cursor.comparisons.update(tokens)

    dirty = await cursor.discover("Statement")
    await cursor.related("Statement", tokens=cursor.comparisons)
    comparisons = list(curated.values())
    return await _expand_groups(memory, cursor, dirty, comparisons), comparisons


async def _expand_groups(memory: Memory, cursor: Cursor, dirty, curated: list[dict]) -> dict[str, dict]:
    """Load all members of newly touched groups and their other comparisons."""
    candidates = await _statements(memory, "Statement", dirty)
    groups = {fingerprint({"group": _group_key(i)}) for i in candidates.values()}
    extra = await cursor.related("Statement", groups=groups | cursor.previous)
    candidates.update(await _statements(memory, "Statement", extra))
    tokens = {t for item in candidates.values() for t in dependencies(item)}
    extra = await cursor.related("Curated", tokens=tokens)
    curated.extend((await _statements(memory, "Curated", extra)).values())
    return candidates


# Manual approval cannot rely on a prior pass. Look up linked facts directly.
# Explicit facts can lack ABOUT, and a slot comparison can use different
# entities. Match a necessary substring before Python's exact normalization.
_LINKED = scoped(
    "UNWIND $entities AS id MATCH (e:Entity {id:id, space:'org:'})<-[:ABOUT]-(n:Statement) "
    "WHERE " + _CURATED + "RETURN DISTINCT n.id AS id", exact=True)


_UNLINKED = scoped(
    "MATCH (n:Statement {space:'org:'}) WITH n WHERE " + _CURATED +
    "WITH n, reduce(s=toLower(n.subject), c IN $strip | replace(s,c,'')) AS subject, "
    "reduce(s=toLower(n.object), c IN $strip | replace(s,c,'')) AS object, "
    "reduce(s=toLower(n.predicate), c IN $strip | replace(s,c,'')) AS predicate "
    "WHERE any(slot IN $slots WHERE subject CONTAINS slot.subject AND predicate CONTAINS slot.predicate) "
    "OR (NOT EXISTS { MATCH (n)-[:ABOUT]->(:Entity {space:'org:'}) } "
    "AND NOT EXISTS { MATCH (n)-[:EXTRACTED_FROM]->(:Message) } "
    "AND any(name IN $names WHERE subject CONTAINS name OR object CONTAINS name)) RETURN n.id AS id", exact=True)


async def _comparable(memory: Memory, candidates: dict[str, dict]) -> list[dict]:
    items = [i for i in candidates.values() if i["entities"] and equivalence(i)]
    if not items:
        return []
    entities = {eid for i in items for eid in i["entities"]}
    rows = await memory._read(_LINKED, {"entities": sorted(entities)})
    aliases = {name for i in items for ns in i["entities"].values() for name in ns}
    aliases.update(name for i in items for name in i.get("aliases", ()))
    slots = {Item(i).slot()[:2] for i in items}
    rows += await memory._read(_UNLINKED, {
        "strip": sorted(keys._STRIPPABLE),
        "slots": [dict(subject=max(s.split(), key=len, default=""), predicate=max(p.split(), key=len, default=""))
                  for s, p in sorted(slots)],
        "names": sorted(max(s.split(), key=len) for s in aliases if s),
    })
    return list((await _statements(memory, "Curated", {r["id"] for r in rows})).values())


def _comparison_ids(proposal: dict) -> set[str]:
    return {proposal[key] for key in ("targetId", "supersedesId") if proposal.get(key)}


async def _comparisons(memory: Memory, ids: set[str]) -> dict[str, str]:
    if not ids:
        return {}
    rows = await memory._read(
        "UNWIND $ids AS id MATCH (n:Statement {id:id}) WHERE " + _CURATED +
        "RETURN n.id AS id, n.rev AS rev", {"ids": sorted(ids)})
    return {r["id"]: r["rev"] for r in rows}


def _same_comparisons(proposal: dict, live: dict[str, str]) -> bool:
    ids = sorted(_comparison_ids(proposal))
    return all(i in live for i in ids) and [live[i] for i in ids] == proposal.get("comparisonRevs", [])


def _comparison_fields(curated: Sequence[dict], target: str | None, contrary: str | None, close: bool) -> dict:
    revisions = {i["id"]: i["rev"] for i in curated if i["id"] in (target, contrary)}
    return dict(targetId=target, supersedesId=contrary, closeEarlier=close,
                comparisonRevs=[revisions[i] for i in sorted(revisions)])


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


def _redaction_text(value: object) -> str:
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
        return _redaction_text(result)
    raise HookError(failure, hook="curation.redact")


_SUMMARIES = {
    label: scoped(seek_ids("n", label) + " WHERE " + _PRIVATE +
                  "RETURN n.id AS id, n.rev AS rev, n.agentId AS agentId, n.content AS content, "
                  "n.userId AS bound, n.conversationId AS conversationId", exact=True)
    for label in ("Observation", "Reflection")
}
_PENDING = {
    label: scoped(f"UNWIND $ids AS id MATCH (n:{label} {{id:id}})<-[:PROPOSES]-(p:Proposal) "
                  "WHERE p.status IN ['proposed','rejected'] AND p.itemId=id "
                  "RETURN properties(p) AS proposal ORDER BY p.createdAt, p.status DESC, p.id", exact=True)
    for label in set(LABELS.values())
}


async def _pending(memory: Memory, label: str, ids) -> dict:
    if not ids:
        return {}
    rows = await memory._read(_PENDING[label], {"ids": sorted(ids)})
    return {row["proposal"]["itemId"]: row["proposal"] for row in rows}


REDACTION_CHANGED = "redaction changed, refresh the review queue"


def _reviewed(proposal: dict, config: CurationConfig, *, show_changed: bool = False) -> bool:
    # Only the queue can display a change notice without any reviewable text.
    visible = "reviewText" in proposal or (show_changed and proposal.get("reason") == REDACTION_CHANGED)
    return (visible and config.redact is not None and
            json.loads(proposal["inputs"]).get("redaction") == policy(config))


async def _summaries(run: StageRun, scope: Scope | None, cursor: Cursor, pending: dict) -> list[dict]:
    memory = run.memory
    config = memory.config.curation
    if config.redact is None:
        return []
    summaries = []
    for label in _SUMMARIES:
        changed = await cursor.discover(label)
        if not changed:
            continue
        rows = await memory._read(_SUMMARIES[label], {"ids": sorted(changed)})
        # Summaries are independent. Leave unselected cursors alone so a
        # scoped pass cannot turn a pending review into a source retry.
        rows = [row for row in rows if _selected(scope, row)]
        if not rows:
            continue
        ids = [row["id"] for row in rows]
        pending.update(await _pending(memory, label, ids))
        owners = await _owner_index(memory, label, ids)
        excluded = await _excluded(memory)
        for row in rows:
            users = owners.get((row["id"], row["rev"]))
            if users is None or excluded.intersection(users) or any(memory._forget.interrupted(u) for u in users):
                continue
            row["kind"] = label.lower()
            previous = pending.get(row["id"])
            if previous and previous["supportRevs"] == [row["rev"]] and _reviewed(previous, config):
                row["reviewText"] = previous["reviewText"]
            summaries.append(row)
    return summaries


def _selected(scope: Scope | None, item: dict) -> bool:
    """A scoped flush selects the groups to reconsider, never part of their evidence."""
    if scope is None or scope._wide == "workspace":
        return True
    if scope.agent_id is not None and scope.agent_id != item["agentId"]:
        return False
    if scope.conversation_id is not None:
        return item["conversationId"] == scope.conversation_id
    if scope.user_id:
        return item["bound"] == scope.user_id or any(s["user"] == scope.user_id for s in item.get("sources", ()))
    return scope._wide == "agent"


def _group_key(item: dict) -> tuple:
    key = equivalence(item)
    if not key or not item["entities"]:
        return ("single", item["id"])
    return key if item["evidence"] else ("explicit", key)


def _charged(items: Sequence[dict], inputs: dict) -> list[str]:
    return inputs["agent_ids"]


def _quota_id(now: datetime, agent: str, *, review: bool = False) -> str:
    prefix = "curation-review" if review else "curation"
    return f"{prefix}:{now.astimezone(timezone.utc).date().isoformat()}:{agent}"


def charges(memory: Memory, proposal: dict, now: datetime) -> list[tuple[str, dict]]:
    """The quota constraint rolls back the whole move if a concurrent writer wins."""
    return [(Q.QUOTA_CHARGE, dict(id=_quota_id(now, agent), limit=memory.config.curation.max_auto_per_agent_per_day,
                                  amount=1)) for agent in sorted(proposal["autoAgents"])]


async def _today(memory: Memory, agents: Sequence[str], *, review_time: datetime | None = None) -> Counter:
    """Only committed admissions or automatic moves spend their respective allowances."""
    now = review_time or memory._now()
    rows = await memory._read(
        "UNWIND $ids AS id MATCH (q:PipelineMeta {id:id.key, workspaceId:''}) "
        "RETURN id.agent AS agent, q.used AS used",
        {"ids": [dict(key=_quota_id(now, a, review=review_time is not None), agent=a) for a in agents]})
    return Counter({row["agent"]: row["used"] for row in rows})


def _support_blocks(inputs: dict) -> None:
    blocked = inputs["blocked"]
    for key in ("agents", "users"):
        if inputs[key] < 2:
            blocked.append(key)
    if not inputs["trusted"]:
        blocked.append("trusted")
    if inputs["contradicts_curated"]:
        blocked.append("contradicts_curated")


def _band(items: Sequence[dict], inputs: dict, config: CurationConfig, spent: Counter) -> str | None:
    item = items[0]
    blocked = inputs["blocked"]
    if not equivalence(item):
        blocked.append("structured_fact")
    elif not item["entities"] or not item.get("sources"):
        blocked.append("about" if not item["entities"] else "sources")
    if wordings_differ(items):
        blocked.append("wording")
    elif not blocked and score(inputs) < config.review_at:
        return None
    _support_blocks(inputs)
    if score(inputs) >= config.promote_at and not blocked:
        if all(spent[agent] < config.max_auto_per_agent_per_day for agent in _charged(items, inputs)):
            return "promote"
        blocked.append("daily_cap")
    return "review"


async def _targets(run: StageRun, items: Sequence[dict], curated: Sequence[dict]) -> tuple[str | None, str | None, bool]:
    """Ask reconciliation for its decisions, without writing links or closing any fact."""
    from neo4j_agent_memory.write.reconcile import ReconcileStage

    key = equivalence(items[0])
    if key is None or not items[0]["entities"]:
        return None, None, False
    pairs = []
    compared = []
    target = contrary = None
    close = False
    for other in curated:
        other_key = equivalence(other)
        if key == other_key:
            target = other["id"]
            compared.append(other)
        elif other_key and key[:-1] == other_key[:-1]:
            contrary = other["id"]
            close = True  # reconciliation closes a direct denial by rule
            compared.append(other)
        else:
            for item in items:
                if Item(item).slot()[:2] == Item(other).slot()[:2]:
                    pairs.append(Pair(Item(item), Item(other), Lane("slot")))
                    compared.append(other)
    # Dropping a hidden contradiction would make an automatic promotion
    # appear safe. Skip the comparison and the proposal together instead.
    if not compared:
        return None, None, False
    group = _support([*items, *compared])
    users = await _owners(run.memory, group)
    if users is None or (users and await _jobs(run.memory, users) is None):
        raise UserForgotten("curation")
    if not contrary and pairs and run.memory.config.reconcile.enabled:
        stage = ReconcileStage(run.memory)
        inner = StageRun(run.memory, stage, run.semaphore, budget=run.budget)

        def interrupted() -> bool:
            # The judge may queue several calls or retry an earlier one.
            if any(run.memory._forget.interrupted(user) for user in users):
                raise UserForgotten("curation")
            return False

        try:
            with inner.user_work(min(users), abandoned=interrupted) if users else nullcontext():
                decisions = await stage._decide(inner, pairs)
        finally:
            run.absorb(inner)
        if not await admitted(run.memory, group):
            raise UserForgotten("curation")
        if decisions:
            decision = decisions[0]
            contrary = decision.pair.candidate.id
            close = decision.closed and decision.pair.ordered[0].id == contrary
    return target, contrary, close


async def team_proposals(memory: Memory, items: Sequence[dict]) -> list[dict]:
    """Match team items to workspace facts. The human decision has no numeric score."""
    candidates = await _statements(memory, "Team", [i["id"] for i in items if i["label"] == "Statement"])
    curated = await _comparable(memory, candidates)
    run = StageRun(memory, _Stage(), asyncio.Semaphore(1))
    proposals = []
    owners = {}
    for item in items:
        proposal = dict(id=keys.new_id(), kind=item["itemKind"], itemId=item["id"], inputs="{}",
                        supportIds=[item["id"]], supportRevs=[item["rev"]], targetSpace="org:",
                        agentId=item.get("promotedFrom"), stage="curation", createdAt=memory._now(),
                        status="proposed")
        if not await admitted(memory, proposal):
            raise StaleError("team item is no longer available")
        if item["label"] == "Statement":
            candidate = candidates.get(item["id"])
            if not candidate:
                raise ConflictError("ineligible team statement")
            if candidate["entities"]:
                target, contrary, close = await _targets(run, [candidate], curated)
                proposal.update(_comparison_fields(curated, target, contrary, close))
                key = equivalence(candidate)
                if key and not target:
                    # The first item in this batch becomes the workspace
                    # owner. It is still a team item at admission time.
                    if key in owners:
                        proposal["_batchTarget"] = owners[key]
                        proposal.update(_comparison_fields(curated, None, None, False))
                    else:
                        owners[key] = item["id"]
        elif memory.config.curation.redact is None:
            raise ConfigError("team summaries require a redaction hook")
        proposals.append(proposal)
    return proposals


def _proposal_write(label: str, replace: bool) -> str:
    guard = _STATEMENT if label == "Statement" else "$redacted"
    tail = Q._PROPOSAL_WRITE_TAIL
    if replace:
        # Keep the old review (and its retry signal) unless this exact pending
        # row is still attached and a new proposal can take its place.
        tail = (
            "MATCH (old:Proposal {id:$prior, status:'proposed'})-[:PROPOSES]->(item) "
            # Bolt can return a zone name for a stored offset. Compare the instant separately.
            "WHERE old.createdAt.epochSeconds=$expected.createdAt.epochSeconds "
            "AND old.createdAt.nanosecond=$expected.createdAt.nanosecond "
            "AND old{.*, createdAt:$expected.createdAt}=$expected "
            "CREATE (p:Proposal {id:$id}) SET p += $fields CREATE (p)-[:PROPOSES]->(item) DETACH DELETE old"
        )
    return scoped(
        f"UNWIND $members AS member MATCH (n:{label} {{id:member.id}}) "
        "WHERE n.rev = member.rev AND " + _PRIVATE + "AND " + guard +
        " WITH count(n) AS found WHERE found = size($members) "
        f"MATCH (item:{label} {{id:$item}}) " + tail, exact=True)


async def _write(memory: Memory, proposal: dict, items: Sequence[dict], *, review_agents: Sequence[str] = (),
                 replace: dict | None = None) -> bool:
    """Recheck every member and its revision before letting the queue reference it."""
    label = LABELS[proposal["kind"]]
    query = _proposal_write(label, replace is not None)
    params = dict(members=[{"id": item["id"], "rev": item["rev"]} for item in items],
                  redacted=memory.config.curation.redact is not None and "reviewText" in proposal,
                  item=proposal["itemId"], id=proposal["id"], fields=proposal)
    if replace is not None:
        params.update(prior=replace["id"], expected=replace)
    ops = [(query, params)]
    # The guarded write can match no members. Only charge if it created the proposal.
    for agent in review_agents:
        ops.append(("MATCH (:Proposal {id:$proposal, status:'proposed'}) " + Q.QUOTA_CHARGE, dict(
            proposal=proposal["id"], id=_quota_id(proposal["createdAt"], agent, review=True),
            limit=memory.config.curation.max_review_per_agent_per_day, amount=1)))
    if label == "Statement":
        ops.append((Q.PROPOSAL_SUPPORT, {"ids": [proposal["id"]]}))
    if proposal["targetId"]:
        ops.append((Q.PROPOSAL_TARGET, dict(id=proposal["id"], target=proposal["targetId"])))
    group = dict(_support(items), targetId=proposal["targetId"], supersedesId=proposal["supersedesId"],
                 comparisonRevs=proposal["comparisonRevs"])
    if not await commit(memory, group, ops):
        return False
    return bool(await memory._read(
        "MATCH (p:Proposal {id:$id}) WHERE p.status='proposed' AND p.inputs=$inputs "
        "AND p.supportRevs=$revs RETURN p.id AS id",
        {"id": proposal["id"], "inputs": proposal["inputs"], "revs": proposal["supportRevs"]}))


async def current(memory: Memory, proposals: Sequence[dict], *, show_changed: bool = False) -> list[dict]:
    """A decision covers exactly the versions the reviewer saw, including other agents' support."""
    valid = set()
    for label in dict.fromkeys(LABELS.values()):
        ids = {i for p in proposals if LABELS[p["kind"]] == label for i in p["supportIds"]}
        if not ids or (label != "Statement" and memory.config.curation.redact is None):
            continue
        guard = _STATEMENT if label == "Statement" else "true"
        rows = await memory._read(
            f"UNWIND $ids AS id MATCH (n:{label} {{id:id}}) WHERE " + _PRIVATE + "AND " + guard +
            " RETURN n.id AS id, n.rev AS rev", {"ids": sorted(ids)})
        valid.update((label, row["id"], row["rev"]) for row in rows)
    compared = await _comparisons(memory, {i for p in proposals for i in _comparison_ids(p)})
    excluded = await _excluded(memory)
    return [p for p in proposals if p["supportIds"] and len(p.get("supportRevs", ())) == len(p["supportIds"])
            and all((LABELS[p["kind"]], i, rev) in valid for i, rev in zip(p["supportIds"], p["supportRevs"]))
            and (LABELS[p["kind"]] == "Statement" or _reviewed(p, memory.config.curation, show_changed=show_changed))
            and _same_comparisons(p, compared)
            and (not excluded or await admitted(memory, p))]


async def _discard(memory: Memory, proposal: dict) -> None:
    """Only an undecided row may disappear. Never overwrite a completed decision."""
    await memory._write_metadata([(
        "MATCH (p:Proposal {id:$id, status:'proposed'}) DETACH DELETE p", {"id": proposal["id"]})])


class _Stage:
    name = "curation"
    calls_model = False


async def execute(memory: Memory, scope: Scope | None, budget: FlushBudget | None = None, *,
                  full: bool = False) -> StageReport:
    """Consider each equivalent set once. Callers hold the flush lock."""
    run = StageRun(memory, _Stage(), asyncio.Semaphore(1), budget=budget)
    if not run.checkpoint():
        return run.report()
    started = memory._timer()
    config = memory.config.curation
    cursor = Cursor(memory, full)
    candidates, curated = await _catalogue(memory, cursor)
    pending = {}
    summaries = await _summaries(run, scope, cursor, pending)
    hidden = await _excluded(memory)
    verdicts, owners = {}, {}
    agents = []
    spent = Counter()
    review_day = None
    review_spent = Counter()
    queue = []

    async def enqueue(statements, summaries=(), *, after=()):
        nonlocal review_day
        if statements:
            pending.update(await _pending(memory, "Statement", statements))
            verdicts.update(await _evidence(memory, statements, hidden=hidden, known_runs=verdicts))
            owners.update(await _owner_index(memory, "Statement", statements))
        groups = defaultdict(list)
        ordered = sorted(statements.values(), key=lambda row: (row["agentId"], row["id"]))
        for item in [*ordered, *summaries]:
            groups[_group_key(item)].append(item)
        new_agents = set()
        for pos, (key, items) in enumerate(groups.items()):
            # A full pass visits each group at its first (agent, id), then summaries.
            # A new workspace fact only affects comparisons later in that order.
            first = items[0]
            order = (1, pos) if "content" in first else (0, first["agentId"], first["id"])
            if order <= after:
                continue
            heappush(queue, (order, items))
            group = fingerprint({"group": key})
            for item in items:
                new_agents.add(item["agentId"])
                cursor.record(LABELS[item["kind"]], item["id"], tokens=dependencies(item),
                              group=group, skipped="retry")
        new_agents.difference_update(agents)
        if new_agents:
            agents.extend(sorted(new_agents))
            spent.update(await _today(memory, sorted(new_agents)))
            review_day = None

    await enqueue(candidates, summaries)
    while queue:
        order, items = heappop(queue)
        if not any(_selected(scope, item) for item in items):
            continue
        if not run.checkpoint():
            break
        if LABELS[items[0]["kind"]] == "Statement":
            users = _support_users(_support(items), owners)
            if (users is None or hidden.intersection(users) or any(memory._forget.interrupted(u) for u in users)
                    or any(item.get("_hidden") for item in items)):
                run.drop("the user is being forgotten")
                continue
        # Keep a stable representative if more agents corroborate an existing proposal.
        items.sort(key=lambda item: (item["id"] not in pending, item["agentId"], item["id"]))
        head = items[0]
        previous = pending.get(head["id"])
        for item in items[1:]:
            if item["id"] in pending:
                await _discard(memory, pending[item["id"]])
        inputs = _inputs(items, verdicts)
        value = score(inputs)
        if previous and previous["status"] == "rejected" and abs(previous["score"] - value) <= config.reopen_delta:
            cursor.cover(items)
            continue
        try:
            target, contrary, close = await _targets(run, items, curated)
        except UserForgotten:
            run.drop("the user is being forgotten")
            continue
        inputs["contradicts_curated"] = int(contrary is not None)
        band = _band(items, inputs, config, spent)
        if band is None:
            if previous:
                await _discard(memory, previous)
            cursor.cover(items)
            continue
        if previous and previous["status"] == "rejected":
            previous = None  # preserve the previous reviewer's decision
        # A refresh can require a fresh id to invalidate the old decision.
        unscored = not previous and value < config.review_at and any(
            code in inputs["blocked"] for code in ("structured_fact", "about", "sources"))
        if unscored:
            charged = _charged(items, inputs)
            limit = config.max_review_per_agent_per_day
            created = memory._now()
            day = created.astimezone(timezone.utc).date()
            if day != review_day:
                review_spent = await _today(memory, agents, review_time=created)
                review_day = day
            if any(review_spent[a] >= limit for a in charged):
                cursor.cover(items, cursor.review)
                continue
        if "content" in head:
            if config.redact is None:
                continue
            if "reviewText" not in head:
                # The invalidated proposal is the retry signal, even on a
                # refused replacement. A source retry would outlive withdrawal.
                if previous and "reviewText" not in previous:
                    cursor.cover(items)
                # A peer may have started erasure since discovery, including during quota reads.
                if not await admitted(memory, _support([head])):
                    continue
                try:
                    text = config.redact(head.pop("content"))
                except Exception:
                    run.drop("redaction failed")
                    continue
                head["reviewText"] = _redaction_text(text)
            inputs["redaction"] = policy(config)
        comparison = _comparison_fields(curated, target, contrary, close)
        revs = [item["rev"] for item in items]
        ids = [item["id"] for item in items]
        replace = None
        if previous and (previous.get("supportRevs") != revs or previous.get("supportIds") != ids
                         or any(previous.get(k) != v for k, v in comparison.items())
                         or previous.get("reviewText") != head.get("reviewText")
                         or ("reviewText" in head and not _reviewed(previous, config))):
            replace, previous = previous, None  # a stale review id cannot approve a changed item
        proposal = dict(
            id=previous["id"] if previous else keys.new_id(), kind=head["kind"], itemId=head["id"],
            agentId=head["agentId"], supportIds=ids, supportRevs=revs,
            score=value, inputs=json.dumps(inputs, sort_keys=True), targetSpace="org:", stage="curation",
            band=band, status="proposed", createdAt=previous["createdAt"] if previous else (created if unscored else memory._now()),
            **comparison,
        )
        if "reviewText" in head:
            proposal["reviewText"] = head["reviewText"]
        if unscored:
            try:
                if not await _write(memory, proposal, items, review_agents=charged):
                    continue
            except Exception:
                # A competing transaction can spend the last slot after preflight.
                review_spent = await _today(memory, agents, review_time=created)
                if all(review_spent[a] < limit for a in charged):
                    raise
                cursor.cover(items, cursor.review)
                continue
            review_spent.update(charged)
            run.count("proposals")
        elif replace:
            if not await _write(memory, proposal, items, replace=replace):
                continue
            run.count("proposals")
        elif not previous or any(previous.get(k) != v for k, v in proposal.items()):
            if not await _write(memory, proposal, items):
                continue
            run.count("proposals")
        if band == "promote":
            from neo4j_agent_memory.namespaces.curation import move

            proposal["autoAgents"] = _charged(items, inputs)
            try:
                await move(memory, Scope.workspace(), proposal, target="org:", reason=None, by=None, automatic=True)
            except ValueError:
                # A failed hook or unresolved heads leave the item for human review.
                run.drop("review")
                continue
            except Exception:
                # The atomic charge failed if another writer just consumed the last slot.
                spent = await _today(memory, agents)
                if all(spent[a] < config.max_auto_per_agent_per_day for a in proposal["autoAgents"]):
                    raise
                inputs["blocked"].append("daily_cap")
                await memory._write_metadata([(
                    "MATCH (p:Proposal {id:$id, status:'proposed'}) SET p.band='review', p.inputs=$inputs",
                    dict(id=proposal["id"], inputs=json.dumps(inputs, sort_keys=True)))])
                cursor.cover(items, cursor.auto)
                continue
            spent.update(proposal["autoAgents"])
            run.count("promoted")
            if not target:
                # A move mints a revision and may replace the searchable text.
                moved = await _statements(memory, "Curated", [head["id"]])
                for fact in moved.values():
                    curated.append(fact)
                    extra = await cursor.related("Statement", tokens=dependencies(fact))
                    if extra:
                        await enqueue(await _expand_groups(memory, cursor, extra, curated), after=order)
        cursor.cover(items, cursor.auto if "daily_cap" in inputs["blocked"] else None)
    await cursor.finish()
    # Include prior same-day drops even when no group needed to be scored.
    params: dict[str, object] = {"review": cursor.review}
    if narrow := scope is not None and scope._wide != "workspace":
        params.update(agent=scope.agent_id, run=scope.conversation_id, viewer=scope.user_id or None,
                      wide=scope._wide == "agent")
    for label in dict.fromkeys(LABELS.values()):
        if label == "Statement" or config.redact is not None:
            [row] = await memory._read(DROPS[label, narrow], params)
            run.drop("review_cap", row["total"])
    return run.report(started=started)
