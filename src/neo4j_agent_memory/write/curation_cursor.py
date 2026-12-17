"""Content-free curation progress on PipelineMeta, one cursor per live input.

Wall-clock watermarks miss equal timestamps, deletes and changes to provenance
without a content revision. Compare structural stamps inside the store instead.
Only changed keys cross the store boundary. Save the stamp observed at discovery,
never the state of the graph after scoring, so a concurrent change stays pending.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
from datetime import timezone
from typing import TYPE_CHECKING

from neo4j_agent_memory import keys
from neo4j_agent_memory._scope_filter import scoped
from neo4j_agent_memory.write.analyse import fingerprint
from neo4j_agent_memory.write.reconcile_candidates import Item

if TYPE_CHECKING:
    from neo4j_agent_memory._write_batch import Op
    from neo4j_agent_memory.config import CurationConfig
    from neo4j_agent_memory.memory import Memory


LIVE = "n.mergedInto IS NULL AND n.validUntil IS NULL AND n.supersededById IS NULL "
PRIVATE = "n.space = 'agent:' + n.agentId AND " + LIVE
CURATED = "n:Fact AND n.space='org:' AND n.curated=true AND " + LIVE
# Use *1..1 for ABOUT from a bound statement here and in curation._ABOUT.
# Otherwise Relate can scan all candidate entities once per statement.
STATEMENT = (
    "(n:Fact OR n:Decision) AND NOT n:Preference AND n.userId IS NULL "
    "AND NOT coalesce(n.aboutSpeaker, false) AND NOT coalesce(n.kind,'') IN ['preference','instruction'] "
    "AND NOT toLower(trim(coalesce(n.subject,''))) IN ['user','the user'] "
    "AND NOT toLower(trim(coalesce(n.object,''))) IN ['user','the user'] "
    "AND NOT EXISTS { MATCH (n)-[:ABOUT*1..1]->(e:Entity) WHERE "
    "toLower(trim(e.type)) = 'person' AND toLower(trim(coalesce(e.normName,e.name))) = 'user' } "
)

# A half-open range includes agent spaces without a registered Agent.
_AGENT = "n.space >= 'agent:' AND n.space < 'agent;' AND " + PRIVATE
_SPACE = {
    "Statement": ("Statement", _AGENT + "AND " + STATEMENT),
    "Curated": ("Statement", CURATED),
    "Entity": ("Entity", "n.space='org:' AND n.mergedInto IS NULL"),
    "Observation": ("Observation", _AGENT),
    "Reflection": ("Reflection", _AGENT),
}


def _changes(kind: str) -> str:
    label, guard = _SPACE[kind]
    match = f"MATCH (n:{label}) WHERE {guard} "
    if kind == "Curated":
        match = "MATCH (n:Statement {space:'org:'}) WITH n WHERE " + guard
    state = "n.space, coalesce(n.rev,''), coalesce(n.conflictId,'')"
    if kind == "Entity":
        state += ", toString(size(coalesce(n.aliases,[]))), coalesce(toString(n.updatedAt),'')"
    elif label == "Statement":
        # Verdicts are append-only. Counts change on source erasure and
        # reassignment too. Never retrieve a verdict or message in discovery.
        match += (
            "OPTIONAL MATCH (n)-[:ABOUT*1..1]->(e:Entity {space:'org:'}) "
            "WITH n, collect(DISTINCT e.id) AS entities "
            "OPTIONAL MATCH (n)-[:EXTRACTED_FROM]->(m:Message) "
            "OPTIONAL MATCH (m)<-[:HAS_MESSAGE]-(c:Conversation) "
            "OPTIONAL MATCH (c)-[:HAS_VERDICT]->(v:Verdict) "
            "WITH n, entities, count(DISTINCT m) AS sources, count(DISTINCT v) AS votes, "
            "count(DISTINCT CASE WHEN c.agentId=n.agentId THEN m END) AS own "
        )
        state += ", toString(sources), toString(votes), toString(own)"
    extension = " + entities" if label == "Statement" else ""
    extra = ", n.name AS name, n.normName AS norm, n.aliases AS aliases" if kind == "Entity" else ""
    # Publication can invalidate a summary after scoring but before finish().
    # A stale cursor save must not acknowledge the missing review text.
    invalidated = ""
    if kind in ("Observation", "Reflection"):
        invalidated = (
            "OR EXISTS { MATCH (n)<-[:PROPOSES*1..1]-(q:Proposal {status:'proposed'}) "
            "WHERE q.itemId=n.id AND q.reviewText IS NULL } "
        )
    # Bind both key components. A literal workspaceId makes Relate
    # look up every metadata row for each input.
    return scoped(
        match + f"WITH n, [{state}]{extension} AS stamp, '' AS workspace "
        "OPTIONAL MATCH (p:PipelineMeta {id:$prefix+n.id}) WHERE p.workspaceId=workspace "
        "WITH n, p, stamp WHERE $full OR p IS NULL OR p.unitState<>stamp OR p.runConfig<>$config "
        "OR p.skipped='retry' OR (p.skipped IS NOT NULL AND p.skipped<>$review AND p.skipped<>$auto) "
        f"{invalidated}RETURN n.id AS id, stamp, p.runHash AS previous, p.digest AS tokens" + extra, exact=True)


def _records(kind: str) -> str:
    return f"MATCH (p:PipelineMeta) WHERE p.workspaceId='' AND p.id >= 'curate:{kind}:' AND p.id < 'curate:{kind};' "


def _drops(label: str, narrow: bool) -> str:
    # Mirror _selected for the count. Keep the whole group distinct when more
    # than one member belongs to this agent or user.
    query = _records(label) + "AND p.skipped=$review "
    if narrow:
        user = ("n.boundUserId=$viewer OR EXISTS { MATCH (n)-[:EXTRACTED_FROM]->(:Message)"
                "<-[:HAS_MESSAGE]-(:Conversation {userId:$viewer}) }" if label == "Statement" else "n.userId=$viewer")
        query += (
            f"MATCH (n:{label} {{id:p.throughId}}) WHERE ($agent IS NULL OR n.agentId=$agent) "
            "AND (n.conversationId=$run OR ($run IS NULL AND "
            f"($wide OR ($viewer IS NOT NULL AND ({user}))))) "
        )
    return scoped(query + "RETURN count(DISTINCT p.runHash) AS total", exact=True)


CHANGES = {kind: _changes(kind) for kind in _SPACE}
GONE = {
    kind: scoped("MATCH (p:PipelineMeta) WHERE p.workspaceId='' AND p.id >= $prefix AND p.id < $end "
                 f"AND NOT EXISTS {{ MATCH (n:{label} {{id:p.throughId}}) WHERE {guard} }} "
                 "RETURN p.throughId AS id, p.runHash AS previous, p.digest AS tokens, p.id AS key", exact=True)
    for kind, (label, guard) in _SPACE.items()
}
RELATED = {
    kind: scoped(_records(kind) +
                 "AND (p.runHash IN $groups OR any(t IN p.digest WHERE t IN $tokens)) "
                 "RETURN p.throughId AS id, p.unitState AS stamp, p.runHash AS previous, p.digest AS tokens", exact=True)
    for kind in ("Statement", "Curated")
}
DROPS = {
    (kind, narrow): _drops(kind, narrow)
    for kind in ("Statement", "Observation", "Reflection") for narrow in (False, True)
}
SAVE = scoped("UNWIND $rows AS row MERGE (p:PipelineMeta {id:row.id,workspaceId:''}) SET p += row", exact=True)
REMOVE = scoped("UNWIND $keys AS key MATCH (p:PipelineMeta {id:key,workspaceId:''}) DELETE p", exact=True)


def policy(config: CurationConfig) -> str:
    return fingerprint({"enabled": config.redact is not None, "version": config.redact_version})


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


class Cursor:
    def __init__(self, memory: Memory, full: bool):
        self.memory = memory
        self.full = full
        config = memory.config.curation
        self.config = fingerprint({
            "review": config.review_at, "promote": config.promote_at, "delta": config.reopen_delta,
            "automatic": config.max_auto_per_agent_per_day, "review_limit": config.max_review_per_agent_per_day,
            "policy": policy(config), "reconcile": asdict(memory.config.reconcile),
        })
        day = memory._now().astimezone(timezone.utc).date().isoformat()
        self.review = "review:" + day
        self.auto = "auto:" + day
        self.rows: dict[str, dict[str, dict]] = defaultdict(dict)
        self.removed: list[str] = []
        self.previous: set[str] = set()
        self.comparisons: set[str] = set()
        self.save: dict[str, dict] = {}

    async def discover(self, kind: str) -> dict[str, dict]:
        params = dict(full=self.full, prefix=f"curate:{kind}:", config=self.config,
                      review=self.review, auto=self.auto)
        rows = await self.memory._read(CHANGES[kind], params)
        gone = await self.memory._read(GONE[kind], {"prefix": params["prefix"], "end": f"curate:{kind};"})
        self.removed.extend(row["key"] for row in gone)
        self.rows[kind].update((row["id"], row) for row in rows)
        for row in rows + gone:
            if kind == "Statement" and row["previous"]:
                self.previous.add(row["previous"])
            if kind in ("Entity", "Curated"):
                self.comparisons.update(row["tokens"] or ())
        return self.rows[kind]

    async def related(self, kind: str, *, groups=(), tokens=()) -> set[str]:
        if self.full or not (groups or tokens):
            return set()
        rows = await self.memory._read(RELATED[kind], {"groups": sorted(groups), "tokens": sorted(tokens)})
        extra = set()
        for row in rows:
            if row["id"] not in self.rows[kind]:
                self.rows[kind][row["id"]] = row
                extra.add(row["id"])
            if kind == "Statement":
                self.previous.add(row["previous"])
            else:
                self.comparisons.update(row["tokens"] or ())
        return extra

    def record(self, kind: str, item: str, *, tokens=(), group=None, skipped=None) -> None:
        key = f"curate:{kind}:{item}"
        self.save[key] = dict(id=key, throughId=item, unitState=self.rows[kind][item]["stamp"],
                              digest=sorted(tokens), runHash=group, runConfig=self.config, skipped=skipped)

    def cover(self, items: list[dict], skipped: str | None = None) -> None:
        for item in items:
            label = "Statement" if item["kind"] in ("fact", "decision") else item["kind"].title()
            self.save[f"curate:{label}:{item['id']}"]["skipped"] = skipped

    async def finish(self) -> None:
        # No progress is visible until the batch commits. Skipped work carries
        # an explicit retry marker even if its revision did not change.
        ops: list[Op] = []
        if self.removed:
            ops.append((REMOVE, {"keys": self.removed}))
        if self.save:
            for row in self.save.values():
                if row["skipped"] == "retry":
                    # Keep the dependency keys but never claim coverage for
                    # a revision or policy we have not successfully handled.
                    row["unitState"] = row["runConfig"] = None
            ops.append((SAVE, {"rows": list(self.save.values())}))
        if ops:
            await self.memory._write_metadata(ops)
