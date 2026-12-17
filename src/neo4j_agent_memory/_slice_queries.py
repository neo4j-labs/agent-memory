"""Portable server slice reads. A workspace page carries its rank cursor and payload together."""

from __future__ import annotations

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory._scope_filter import SpaceFilter, seek_ids, selected_spaces
from neo4j_agent_memory._slice_format import RESERVED
from neo4j_agent_memory.schema import v2
from neo4j_agent_memory.schema.erasure_records import PUBLICATION_PREFIX
from neo4j_agent_memory.schema.slices import LABELS
from neo4j_agent_memory.stores.base import PropertyProjection

PAGE = 128

# Serialize admission on the existing store row, even before a user's first
# job. Markers survive the transaction and the loss of a database session.
GUARD_ORIGIN = Q._FORGET_LOCK + (
    "WITH CASE WHEN origin.origin=$origin THEN 'committed' ELSE 'erased' END AS outcome RETURN outcome"
)
MARK = (
    f"UNWIND $jobs AS row MERGE (p:PipelineMeta {{id:'{PUBLICATION_PREFIX}'+row.id, workspaceId:''}}) "
    "SET p.publishers=CASE WHEN $token IN coalesce(p.publishers,[]) THEN p.publishers "
    "ELSE coalesce(p.publishers,[])+[$token] END"
)
RELEASE = Q._FORGET_LOCK + (
    f"UNWIND $jobs AS row MATCH (p:PipelineMeta {{id:'{PUBLICATION_PREFIX}'+row.id, workspaceId:''}}) "
    "SET p.publishers=[t IN p.publishers WHERE t<>$token] "
    "FOREACH (_ IN CASE WHEN size(p.publishers)=0 THEN [1] ELSE [] END | DELETE p)"
)

TIERS = (("Entity",), ("Statement", "Observation", "Reflection"), ("Skill",))
RUNS = ("Conversation", "Message", "AgentStep", "ReasoningTrace", "ToolCall")
PERSONAL = (*RUNS, "Statement", "Entity", "Community", "EntityPath")
TEAM = ("Statement", "Observation", "Reflection", "Skill")
AGENT = (*TEAM, "Community")
TEAM_LABELS = (*v2.SPACE_LABELS, "MemoryRevision", "Tombstone", "Withdrawal")

METADATA = (
    "MATCH (n:Agent {id:$agent})",
    "MATCH (a:Agent {id:$agent})-[:HAS_CRITERIA]->(n:CriteriaRevision) WHERE n.revision=a.criteriaRevision",
    "MATCH (:Agent {id:$agent})-[:USES_ONTOLOGY]->(n:OntologyRevision)",
    "MATCH (o:Ontology {workspaceDefault:true})-[:HAS_REVISION]->(n:OntologyRevision) "
    "WITH n ORDER BY n.revision DESC LIMIT 1",
)
CHILDREN = {
    "OntologyRevision": "MATCH (p)<-[:HAS_REVISION]-(n:Ontology)",
    "Skill": "MATCH (p)-[:HAS_VERSION]->(n:SkillVersion) WHERE n.id=p.publishedVersionId",
    "SkillVersion": "MATCH (p)-[:HAS_STEP|HAS_COMPONENT]->(n)",
    "ToolCall": "MATCH (p)-[:INSTANCE_OF]->(n:Tool)",
    "Entity": "MATCH (p)<-[:ALIAS_OF]-(n:Alias)",
}
# Insertion order of the old, label-by-label traversal is the file's link order.
ORDER = (*RUNS, "Statement", "Entity", "Observation", "Reflection", "Skill", "Community", "EntityPath",
         "Agent", "CriteriaRevision", "OntologyRevision", "Ontology", "SkillVersion", "SkillStep",
         "SkillComponent", "Tool", "Alias")

WITHDRAWALS = (
    "MATCH (w:Withdrawal) WHERE w.space IN $spaces AND w.withdrawnAt > $since AND w.withdrawnAt <= $at "
    "RETURN w.identifier AS identifier, w.rev AS rev, w.origin AS origin, w.space AS space, w.withdrawnAt AS at"
)
_PAYLOAD = " RETURN labels(n) AS labels, properties(n) AS props"


def _valid(var: str) -> str:
    return f"{var}.mergedInto IS NULL AND all(l IN labels({var}) WHERE l IN {list(LABELS)!r})"


def _eligible(label: str, visible: SpaceFilter, var: str = "n") -> str:
    guard = visible.visible(var, label, exact=True) + " AND " + _valid(var)
    if label == "Skill":
        guard += f" AND {var}.status='published'"
    if label in ("Observation", "Reflection"):
        guard += " AND coalesce(n.supersededById,'')=''"
    if label in RUNS:
        guard += " AND n.agentId=$agent"
    return guard


def workspace() -> SpaceFilter:
    return SpaceFilter({label: ("org:",) for tier in TIERS for label in tier}, (), set(), None)


def required(label: str, visible: SpaceFilter, *, vectors: bool, exact_spaces: bool) -> str:
    # Exact personal/team keys constrain the wildcard in visible(). Only the
    # wildcard's common predicates (e.g. curated team summaries) are needed.
    match = selected_spaces("n", label) if exact_spaces else f"MATCH (n:{label})"
    guard = _eligible(label, visible)
    if label in ("AgentStep", "ToolCall"):
        match = f"MATCH (n:{label} {{agentId:$agent}})"
        guard += " AND n.space IN $spaces"
    projection = "properties(n)"
    if not vectors:
        labels = (label, "Fact", "Preference", "Decision") if label == "Statement" else (label,)
        allowed = set().union(*(LABELS[name] for name in labels)) - RESERVED
        projection = "n{" + ",".join("." + k for k in sorted(allowed) if not k.lower().endswith("embedding")) + "}"
    return f"{match} WHERE {guard} RETURN labels(n) AS labels, {projection} AS props"


def rank_arm(label: str, visible: SpaceFilter, *, union: bool) -> str:
    score = {"Entity": "coalesce(n.salience,n.mentionCount,0)", "Statement": "coalesce(n.salience,0)"}.get(label, "0")
    times = {"Statement": "CASE WHEN n:Decision THEN n.updatedAt END,n.saidAt",
             "Observation": "n.createdAt"}.get(label, "n.updatedAt,n.createdAt")
    stamp = f"datetime({{datetime:coalesce({times},$epoch),timezone:'UTC'}})"
    project = "RETURN" if union else "WITH"
    return (f"MATCH (n:{label}) WHERE {_eligible(label, visible)} "
            f"{project} n, '{label}' AS kind, {score} AS score, {stamp} AS stamp, n.id AS key")


def ranked(tier: tuple[str, ...], visible: SpaceFilter, *, mentions: bool, after: bool) -> str:
    arms = [rank_arm(label, visible, union=len(tier) > 1) for label in tier]
    start = ("CALL () { " + " UNION ALL ".join(arms) + " } WITH n,kind,score,stamp,key" if len(arms) > 1
             else arms[0])
    boost = "0"
    if mentions:
        # The ranking boost uses bare ids, including e.g. an equally named Statement.
        entity = "(n)" if tier == TIERS[0] else "(e:Entity {id:key})"
        guard = _valid("m")
        if tier != TIERS[0]:
            guard += (" AND (e.space IN $personal OR e.space=$space0) AND " +
                      _valid("e"))
        boost = (f"CASE WHEN EXISTS {{ MATCH (m:Message)-[:MENTIONS]->{entity} "
                 f"WHERE m.space IN $runs AND m.agentId=$agent AND {guard} }} THEN 1 ELSE 0 END")
    cursor = (" WHERE boost<$boost OR (boost=$boost AND (score<$score OR (score=$score AND "
              "(stamp<$stamp OR (stamp=$stamp AND (kind>$kind OR (kind=$kind AND key>$key)))))))" if after else "")
    order = " ORDER BY boost DESC, score DESC, stamp DESC, kind, key"
    return PropertyProjection(
        f"{start} WITH n,kind,score,stamp,key,{boost} AS boost{cursor}{order} LIMIT $limit"
        + _PAYLOAD + ", boost, score, stamp, kind, key, "
        "EXISTS { MATCH (n)-[r]-() WHERE size($wire)=0 OR type(r) IN $wire } AS linked" + order)


def source_ids(label: str, visible: SpaceFilter) -> str:
    return f"{seek_ids('n', label)} WHERE {_eligible(label, visible)} RETURN n.id AS id"


def expand(clause: str) -> str:
    return clause + " WITH DISTINCT n WHERE " + _valid("n") + _PAYLOAD


def children(label: str) -> str:
    return seek_ids("p", label) + " " + CHILDREN[label]


def group(label: str, visible: SpaceFilter, *, incoming: bool) -> str:
    """Distinct nodes for closure. Parallel edges count separately during byte charging."""
    if incoming:
        allowed = " OR ".join(f"(n:{kind} AND {_eligible(kind, visible)})" for kind in ("Entity", *TEAM))
        # A pinned step or call can also ground a published workspace procedure.
        if label in ("AgentStep", "ToolCall"):
            owner = _eligible("Skill", visible, "owner")
            allowed += (f" OR (n.space=$space0 AND {_valid('n')} AND EXISTS {{ "
                        "MATCH (owner:Skill)-[:HAS_VERSION]->(v:SkillVersion)-[:HAS_STEP|HAS_COMPONENT]->(n) "
                        f"WHERE {owner} AND v.id=owner.publishedVersionId AND {_valid('v')} }})")
        start = (f"UNWIND $ids AS x MATCH (p:{label} {{{Q.snapshot_key(label)}:x}}) WITH p "
                 "MATCH (p)<-[:ABOUT|GROUNDED_IN]-(n) WHERE " + allowed)
    else:
        start = children(label) + " WITH n WHERE " + _valid("n")
    return (start + " WITH DISTINCT n ORDER BY n.id, labels(n) SKIP $skip LIMIT $limit" + _PAYLOAD)


_PIN_PARENT = {
    "Alias": "MATCH (n)-[:ALIAS_OF]->(p:Entity)",
    "SkillVersion": "MATCH (p:Skill)-[:HAS_VERSION]->(n:SkillVersion) WITH p,n,n AS v",
    "SkillStep": "MATCH (p:Skill)-[:HAS_VERSION]->(v:SkillVersion)-[:HAS_STEP]->(n)",
    "SkillComponent": "MATCH (p:Skill)-[:HAS_VERSION]->(v:SkillVersion)-[:HAS_COMPONENT]->(n)",
}
PIN_LABELS = ("Entity", *TEAM, *_PIN_PARENT)


def pin(label: str, field: str, visible: SpaceFilter) -> str:
    start = f"UNWIND $ids AS value MATCH (n:{label} {{{field}:value}}) WITH n "
    if label in _PIN_PARENT:
        parent = "Entity" if label == "Alias" else "Skill"
        start += _PIN_PARENT[label] + " WHERE " + _eligible(parent, visible, "p")
        if parent == "Skill":
            start += " AND v.id=p.publishedVersionId"
        start += " AND " + _valid("n")
    else:
        start += "WHERE " + _eligible(label, visible)
    return start + _PAYLOAD


def forwarding(field: str) -> str:
    return (f"UNWIND $ids AS value MATCH (n:Entity {{{field}:value}}) "
            "WHERE n.space IN $spaces AND n.mergedInto IS NOT NULL AND "
            f"all(l IN labels(n) WHERE l IN {list(LABELS)!r}) "
            "RETURN n.id AS key, n.space AS space, n.identifier AS identifier, n.mergedInto AS survivor")


def links(label: str, *, incoming: bool, emit: bool) -> str:
    """Both endpoints must be selected. Incoming seeks charge earlier roots pointing to new nodes."""
    key = Q.snapshot_key(label)
    # An UNWIND visits sources in rank order. For the file retain the
    # source-label traversal of snapshot_relationships_read instead.
    if emit and label in ("Entity", *TEAM):
        start = selected_spaces("a", label) + " WHERE coalesce(a.id,a.toolName) IN $keys "
    else:
        start = f"UNWIND $keys AS x MATCH (a:{label} {{{key}:x}}) WITH a "
    match = "MATCH (a)<-[r]-(b)" if incoming else "MATCH (a)-[r]->(b)"
    return (start + match + " WHERE coalesce(b.id,b.toolName) IN $targets "
            "AND (size($wire)=0 OR type(r) IN $wire) "
            f"RETURN a.{key} AS source, type(r) AS type, properties(r) AS props, "
            "labels(b) AS targetLabels, coalesce(b.id,b.toolName) AS target SKIP $skip LIMIT $limit")
