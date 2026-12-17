"""Load and group curation candidates and revalidate workspace comparisons."""

from __future__ import annotations

import unicodedata
from collections import defaultdict
from typing import TYPE_CHECKING, Collection, Sequence

from neo4j_agent_memory import keys, queries as Q
from neo4j_agent_memory._batching import read_group
from neo4j_agent_memory._scope_filter import scoped, seek_ids
from neo4j_agent_memory.errors import HookError, StaleError
from neo4j_agent_memory.write.analyse import fingerprint
from neo4j_agent_memory.write.curation_cursor import Cursor, policy
from neo4j_agent_memory.write.curation_eligibility import (
    admitted, excluded_users, owner_index, reviewed_summary, support,
)
from neo4j_agent_memory.write.curation_queries import CURATED, LABELS, LIVE, PRIVATE, STATEMENT
from neo4j_agent_memory.write.distill import speaker_reference
from neo4j_agent_memory.write.reconcile_candidates import Item
from neo4j_agent_memory.write.redaction import call_redactor, redaction_text

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory
    from neo4j_agent_memory.scope import Scope
    from neo4j_agent_memory.write.stage_run import StageRun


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


def same_claim(key: tuple, other: tuple | None) -> bool:
    """Compare the same fact independent of polarity."""
    return other is not None and key[:-1] == other[:-1]


def group_key(item: dict) -> tuple:
    key = equivalence(item)
    if not key or not item["entities"]:
        return ("single", item["id"])
    return key if item["evidence"] else ("explicit", key)


def names(values) -> set[str]:
    return {fingerprint({"name": name}) for name in values if name}


def dependencies(item: dict) -> set[str]:
    """Find comparisons through ABOUT, inferred explicit names and reconciliation slots."""
    if item["kind"] != "fact":
        return set()
    tokens = {fingerprint({"entity": e}) for e in item["entities"]}
    tokens.add(fingerprint({"slot": Item(item).slot()[:2]}))
    if not item["sourced"] and not item["linked"]:
        tokens.update(names(keys.normalise_name(item[field] or "") for field in ("subject", "object")))
    return tokens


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
    for kind, guard in (("Statement", PRIVATE + "AND " + STATEMENT),
                        ("Curated", CURATED), ("Team", "n.space STARTS WITH 'team:' AND " + LIVE + "AND " + STATEMENT))
}
_ABOUT = scoped(
    "UNWIND $ids AS id MATCH (n:Statement {id:id})-[:ABOUT*1..1]->(e:Entity {space:'org:'}) "
    "RETURN id, e.id AS entity, e.name AS name, e.normName AS norm, e.aliases AS aliases", exact=True)


async def load_statements(memory: Memory, kind: str, ids) -> dict[str, dict]:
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


async def catalogue(memory: Memory, cursor: Cursor) -> tuple[dict[str, dict], list[dict]]:
    """Expand old and new dependencies before fetching evidence for the affected groups."""
    for eid, entity in (await cursor.discover("Entity")).items():
        tokens = names(_names(entity)) | {fingerprint({"entity": eid})}
        cursor.comparisons.update(tokens)
        cursor.record("Entity", eid, tokens=tokens)
    changed = await cursor.discover("Curated")
    await cursor.related("Curated", tokens=cursor.comparisons)
    curated = await load_statements(memory, "Curated", changed)
    for item in curated.values():
        tokens = dependencies(item)
        cursor.record("Curated", item["id"], tokens=tokens)
        cursor.comparisons.update(tokens)

    dirty = await cursor.discover("Statement")
    await cursor.related("Statement", tokens=cursor.comparisons)
    comparisons = list(curated.values())
    return await expand_groups(memory, cursor, dirty, comparisons), comparisons


async def expand_groups(memory: Memory, cursor: Cursor, dirty, curated: list[dict]) -> dict[str, dict]:
    """Load all members of newly touched groups and their other comparisons."""
    candidates = await load_statements(memory, "Statement", dirty)
    groups = {fingerprint({"group": group_key(i)}) for i in candidates.values()}
    extra = await cursor.related("Statement", groups=groups | cursor.previous)
    candidates.update(await load_statements(memory, "Statement", extra))
    tokens = {t for item in candidates.values() for t in dependencies(item)}
    extra = await cursor.related("Curated", tokens=tokens)
    curated.extend((await load_statements(memory, "Curated", extra)).values())
    return candidates


# Manual approval cannot rely on a prior pass. Look up linked facts directly.
# Explicit facts can lack ABOUT, and a slot comparison can use different
# entities. Match a necessary substring before Python's exact normalization.
_LINKED = scoped(
    "UNWIND $entities AS id MATCH (e:Entity {id:id, space:'org:'})<-[:ABOUT]-(n:Statement) "
    "WHERE " + CURATED + "RETURN DISTINCT n.id AS id", exact=True)


_UNLINKED = scoped(
    "MATCH (n:Statement {space:'org:'}) WITH n WHERE " + CURATED +
    "WITH n, reduce(s=toLower(n.subject), c IN $strip | replace(s,c,'')) AS subject, "
    "reduce(s=toLower(n.object), c IN $strip | replace(s,c,'')) AS object, "
    "reduce(s=toLower(n.predicate), c IN $strip | replace(s,c,'')) AS predicate "
    "WHERE any(slot IN $slots WHERE subject CONTAINS slot.subject AND predicate CONTAINS slot.predicate) "
    "OR (NOT EXISTS { MATCH (n)-[:ABOUT]->(:Entity {space:'org:'}) } "
    "AND NOT EXISTS { MATCH (n)-[:EXTRACTED_FROM]->(:Message) } "
    "AND any(name IN $names WHERE subject CONTAINS name OR object CONTAINS name)) RETURN n.id AS id", exact=True)


async def comparable(memory: Memory, candidates: dict[str, dict]) -> list[dict]:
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
    return list((await load_statements(memory, "Curated", {r["id"] for r in rows})).values())


def comparison_fields(curated: Sequence[dict], target: str | None, contrary: str | None, close: bool) -> dict:
    revisions = {i["id"]: i["rev"] for i in curated if i["id"] in (target, contrary)}
    return dict(targetId=target, supersedesId=contrary, closeEarlier=close,
                comparisonRevs=[revisions[i] for i in sorted(revisions)])


async def check_comparisons(memory: Memory, proposal: dict, members: Collection[str]) -> None:
    """Rebuild explicit support and check for competing facts before manual approval."""
    candidates = await load_statements(memory, "Statement", members)
    curated = await comparable(memory, candidates)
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
                   and same_claim(key, equivalence(other)) for other in curated):
        raise StaleError("workspace comparison changed, refresh the review queue")


_SUMMARIES = {
    label: scoped(seek_ids("n", label) + " WHERE " + PRIVATE +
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


async def pending_for(memory: Memory, label: str, ids) -> dict:
    if not ids:
        return {}
    rows = await memory._read(_PENDING[label], {"ids": sorted(ids)})
    return {row["proposal"]["itemId"]: row["proposal"] for row in rows}


async def summaries_for(memory: Memory, scope: Scope | None, cursor: Cursor, pending: dict) -> list[dict]:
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
        rows = [row for row in rows if selected(scope, row)]
        if not rows:
            continue
        ids = [row["id"] for row in rows]
        async with read_group() as reads:
            proposals = reads.create_task(pending_for(memory, label, ids))
            contributors = reads.create_task(owner_index(memory, label, ids))
        pending.update(proposals.result())
        owners = contributors.result()
        excluded = await excluded_users(memory)
        for row in rows:
            users = owners.get((row["id"], row["rev"]))
            if users is None or excluded.intersection(users) or any(memory._forget.interrupted(u) for u in users):
                continue
            row["kind"] = label.lower()
            previous = pending.get(row["id"])
            if previous and previous["supportRevs"] == [row["rev"]] and reviewed_summary(previous, config):
                row["reviewText"] = previous["reviewText"]
            summaries.append(row)
    return summaries


def selected(scope: Scope | None, item: dict) -> bool:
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


async def prepare_summary(run: StageRun, cursor: Cursor, items: list[dict], previous: dict | None,
                          inputs: dict) -> str | None:
    """Reuse or redact review text, preserving the retry signal on hook failure."""
    head = items[0]
    config = run.memory.config.curation
    if "reviewText" in head:
        text = head["reviewText"]
    else:
        # An invalidated review carries its own retry signal. A source
        # retry would outlive withdrawal by another reviewer.
        if previous and "reviewText" not in previous:
            cursor.cover(items)
        if config.redact is None or not await admitted(run.memory, support(items)):
            return None
        try:
            value = call_redactor(config.redact, head.pop("content"), "redaction failed")
        except HookError:
            run.drop("redaction failed")
            return None
        text = redaction_text(value)
    inputs["redaction"] = policy(config)
    return text
