"""Shared visibility predicates and guard statements for curation transactions."""

from datetime import datetime, timezone

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory._scope_filter import scoped
from neo4j_agent_memory.forgetting import GUARD_JOBS
from neo4j_agent_memory.stores.base import abort_on_refusal


LABELS = {"fact": "Statement", "decision": "Statement", "observation": "Observation", "reflection": "Reflection"}


LIVE = "n.mergedInto IS NULL AND n.validUntil IS NULL AND n.supersededById IS NULL "
PRIVATE = "n.space = 'agent:' + n.agentId AND " + LIVE
CURATED = "n:Fact AND n.space='org:' AND n.curated=true AND " + LIVE
# Use *1..1 for ABOUT from a bound statement here and in curation_candidates._ABOUT.
# Otherwise Relate can scan all candidate entities once per statement.
STATEMENT = (
    "(n:Fact OR n:Decision) AND NOT n:Preference AND n.userId IS NULL "
    "AND NOT coalesce(n.aboutSpeaker, false) AND NOT coalesce(n.kind,'') IN ['preference','instruction'] "
    "AND NOT toLower(trim(coalesce(n.subject,''))) IN ['user','the user'] "
    "AND NOT toLower(trim(coalesce(n.object,''))) IN ['user','the user'] "
    "AND NOT EXISTS { MATCH (n)-[:ABOUT*1..1]->(e:Entity) WHERE "
    "toLower(trim(e.type)) = 'person' AND toLower(trim(coalesce(e.normName,e.name))) = 'user' } "
)


# Quota checks can follow a conditional proposal write, so the guards share
# the ordered metadata batch, including on stores with only write_batch.
GUARD_REASONS = ("erased", "stale", "quota")
CHECK_JOBS = abort_on_refusal(GUARD_JOBS, GUARD_REASONS)


def source_guard(label: str, *, compared: bool, publishing: bool) -> str:
    # Reconciliation can close a fact without changing its content revision.
    guard = "AND (NOT n.id IN $compared OR (" + CURATED + ")) " if compared else ""
    if publishing:
        eligible = STATEMENT if label == "Statement" else "true "
        guard += "AND n.conflictId IS NULL AND (n.id IN $compared OR (" + LIVE + "AND " + eligible + ")) "
    return abort_on_refusal(scoped(
        f"UNWIND $revisions AS row MATCH (n:{label} {{id:row.id}}) WHERE n.rev=row.rev " + guard +
        "WITH CASE WHEN count(n)=size($revisions) THEN 'committed' ELSE 'stale' END AS outcome RETURN outcome",
        exact=True), GUARD_REASONS)


def quota_id(now: datetime, agent: str, *, review: bool = False) -> str:
    prefix = "curation-review" if review else "curation"
    return f"{prefix}:{now.astimezone(timezone.utc).date().isoformat()}:{agent}"


# A proposal write may match no eligible members. In that case the review
# charge matches nothing and the aggregate still returns one successful outcome.
CHARGE = abort_on_refusal(
    Q._QUOTA_INCREMENT + "WITH count(CASE WHEN q.used > $limit THEN 1 END) AS overflow "
    "WITH CASE WHEN overflow=0 THEN 'committed' ELSE 'quota' END AS outcome RETURN outcome", GUARD_REASONS)
REVIEW_CHARGE = "MATCH (:Proposal {id:$proposal, status:'proposed'}) " + CHARGE


def proposal_write(label: str, replace: bool) -> str:
    guard = STATEMENT if label == "Statement" else "$redacted"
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
    else:
        tail = (
            "MERGE (p:Proposal {id:$id}) WITH p, item WHERE p.status IS NULL OR p.status='proposed' "
            "SET p += $fields MERGE (p)-[:PROPOSES]->(item) "
            "WITH p OPTIONAL MATCH (p)-[r:TARGETS]->() DELETE r"
        )
    return scoped(
        f"UNWIND $members AS member MATCH (n:{label} {{id:member.id}}) "
        "WHERE n.rev = member.rev AND " + PRIVATE + "AND " + guard +
        " WITH count(n) AS found WHERE found = size($members) "
        f"MATCH (item:{label} {{id:$item}}) " + tail, exact=True)


_REVIEWED = (
    "MATCH (p:Proposal {id:$id, status:'proposed'}) "
    "WHERE p.inputs=$inputs AND p.supportRevs=$revs AND p.supportIds=$ids "
    "AND (p.reviewText=$text OR (p.reviewText IS NULL AND $text IS NULL)) "
)
DECIDE = scoped("MATCH (p:Proposal {id:$id}) SET p += $decision", exact=True)
INVALIDATE = scoped(Q._FORGET_LOCK + _REVIEWED +
                    "SET p.reason=$reason, p.band='review' REMOVE p.reviewText", exact=True)
PENDING_DECISION = abort_on_refusal(scoped(
    _REVIEWED + "WITH CASE WHEN count(p)=1 THEN 'committed' ELSE 'stale' END AS outcome RETURN outcome",
    exact=True), GUARD_REASONS)


# Demotion and erasure both require exactly one active publication.
CHECK_ONE = ("WITH count(*) AS found FOREACH (_ IN CASE WHEN found=1 THEN [] ELSE [1] END | "
             "CREATE (:PipelineMeta {id:'store', workspaceId:''}))")
