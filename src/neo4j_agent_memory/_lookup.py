"""Exact, unranked reads. Apply the same visibility test to a revision as to its owner."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from neo4j_agent_memory._levels import SpaceReader, filters
from neo4j_agent_memory._scope_filter import SpaceFilter
from neo4j_agent_memory.errors import NotFoundError
from neo4j_agent_memory.forgetting import forgotten
from neo4j_agent_memory.models import (
    Community, Decision, Entity, Fact, LookupResult, Observation, Preference, Provenance, Reflection, Rule, Skill,
)
from neo4j_agent_memory.revisions import _CONTENT, _STATEMENTS
from neo4j_agent_memory.schema.v2 import MEMORY_LABELS, STAMP_PROPERTIES, read_origin
from neo4j_agent_memory.scope import Principal, Scope
from neo4j_agent_memory.search import _used
from neo4j_agent_memory.spaces import readable

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory
    from neo4j_agent_memory.models import Context, ContextLine


# An exact revision uses the compound constraint. For concurrent heads expand
# only the links of the requested memory.
HELD = "MATCH (r:MemoryRevision {identifier:$identifier, rev:$rev}) RETURN properties(r) AS props"
SKILL_VERSION = (
    "MATCH (n:Skill {identifier:$identifier})-[:HAS_VERSION]->(v:SkillVersion) "
    "WHERE v.rev = $rev RETURN properties(v) AS props"
)
CONTRIBUTION = (
    "MATCH (n:Entity {identifier:$identifier})<-[:CONTRIBUTES_TO]-(c:EntityContribution) "
    "WHERE c.rev = $rev RETURN properties(c) AS props"
)


def heads(label: str) -> str:
    key = "identifier:$identifier, rev:$rev" if label == "MemoryRevision" else "identifier:$identifier"
    return (f"MATCH (n:{label} {{{key}}})-[:EARLIER_REVISION]->(r:MemoryRevision) "
            "WHERE r.head = true RETURN properties(r) AS props ORDER BY r.rev")


def _visible(label: str, f: SpaceFilter, *, exact: bool = False) -> str:
    condition = f.visible("n", label, exact=exact)
    if f.conversation and label in ("Observation", "Reflection"):
        condition += (" AND (n.conversationId IS NULL OR n.conversationId = $conversationId)" if label == "Reflection"
                      else " AND n.conversationId = $conversationId")
    return condition


def empty_head(f: SpaceFilter) -> str:
    """The content-free record left when a primary head was forgotten.

    A surviving sibling or older revision has the same access rules as before.
    The compound index also covers this prefix lookup when rev is non-null.
    """
    allowed = []
    for label in MEMORY_LABELS:
        if f.keys[label]:
            kinds = list(_STATEMENTS) if label == "Statement" else [label]
            allowed.append(f"(n.kind IN {kinds!r} AND {_visible(label, f)})")
    return ("MATCH (n:MemoryRevision {identifier:$identifier}) WHERE n.rev IS NOT NULL "
            "AND n.emptied=true AND n.head=true AND (" + (" OR ".join(allowed) or "false") +
            ") RETURN properties(n) AS props")


def match(label: str, f: SpaceFilter) -> str:
    """A constrained seek, then a permission check. No joins to sources."""
    query = f"MATCH (n:{label} {{identifier:$identifier}}) WHERE {_visible(label, f, exact=True)}"
    if label == "Skill":
        # Drafts are a workbench-only view, even for a workspace reviewer.
        # A job writes no status. Withdrawal then records 'unpublished'.
        query += (" AND (n.status = 'published' OR (n.agentId IS NULL AND coalesce(n.status, '') <> 'draft') "
                  "OR (n.retiredReason = 'forgotten' AND n.publishedAt IS NOT NULL)) ")
        query += ("OPTIONAL MATCH (n)-[:HAS_VERSION]->(v:SkillVersion) WHERE v.id = n.latestVersionId "
                  "RETURN properties(n) AS props, labels(n) AS labels, v.skillMd AS skillMd, "
                  "v.version AS version, v.emptied AS versionEmptied")
        return query
    return query + " RETURN properties(n) AS props, labels(n) AS labels"


async def visibility(memory: Memory, scope: Scope) -> SpaceFilter:
    if memory.config.agents.enabled:
        reader = SpaceReader(memory.store, memory._forget, scope, (), retired=memory._retired_agents)
        return filters(reader.spaces, await memory._forget.excluded_users(), reader.conversation,
                       curated=memory.config.curation.enabled)
    # Without agents the single partition also owns summaries and skills.
    spaces = readable(scope, enabled=False)
    keys = tuple(s.space for s in spaces if s.part is None)
    return SpaceFilter(dict.fromkeys(MEMORY_LABELS, keys), (), set(), scope.conversation_id)


def _missing(identifier: str) -> NotFoundError:
    return NotFoundError(f"no memory {identifier!r}")


async def find_memory(memory: Memory, scope: Scope, identifier: str) -> tuple[str, dict[str, Any]]:
    """Return the visible owner. The caller checks tombstones for the requested revisions."""
    if not isinstance(identifier, str):
        raise TypeError("identifier must be a string")
    try:
        identifier.encode("utf-8")
    except UnicodeError:
        raise _missing(identifier) from None
    f = await visibility(memory, scope)
    for label in MEMORY_LABELS:
        if not f.keys[label]:
            continue
        query = match(label, f)
        rows = await memory._read(query, _used(query, {**f.params, "identifier": identifier}))
        if rows:
            row = rows[0]
            props = {**row["props"], "labels": row["labels"]}
            if label == "Skill":
                props.update(version=row["version"], skillMd=row["skillMd"], emptied=row["versionEmptied"])
            return label, props
    query = empty_head(f)
    records = await memory._read(query, _used(query, {**f.params, "identifier": identifier}))
    if records:
        props = records[0]["props"]
        level, _, value = props["space"].partition(":")
        if level == "user":
            props["userId"] = value
        elif level == "agent":
            props["agentId"] = value
        return "MemoryRevision", {**props, "labels": [props["kind"]]}
    raise _missing(identifier)


def _item(kind: str, p: dict[str, Any]) -> Fact | Preference | Decision | Rule | Entity | Observation | Reflection | Community | Skill:
    """Project only reader fields. Never carry link ids from a stored row into a decision."""
    get = p.get
    if kind == "Fact":
        return Fact(p["id"], get("subject"), get("predicate"), get("object"), get("text"), get("saidAt"),
                    get("userId"), get("conversationId"), p["identifier"], p["rev"], get("mergedInto"))
    if kind == "Preference":
        return Preference(p["id"], get("category"), get("preference"), get("saidAt"), get("context"),
                          get("kind") or "preference", get("userId"), get("conversationId"), p["identifier"], p["rev"])
    if kind == "Decision":
        return Decision.from_row({**p, "traceId": None})
    if kind == "Rule":
        return Rule(p["id"], get("text"), get("category"), get("saidAt"), get("userId"))
    if kind == "Entity":
        return Entity(p["id"], get("name"), get("type"), get("createdAt"), get("description"), get("canonicalName"),
                      tuple(get("aliases") or ()), get("key"), get("userId"), get("updatedAt"), get("mergedInto"),
                      p["identifier"], p["rev"])
    if kind == "Observation":
        return Observation(p["id"], get("content"), get("conversationId"), get("startTime"), get("endTime"), get("createdAt"))
    if kind == "Reflection":
        return Reflection(p["id"], get("content"), get("conversationId"), get("kind"), get("supersededById"),
                          get("createdAt"), get("updatedAt"))
    if kind == "Community":
        return Community(p["id"], get("name"), get("summary"), get("size"), get("userId"))
    if kind == "Skill":
        return Skill(p["id"], get("name"), get("description"), get("status"), get("version"), get("skillMd"))
    raise _missing(p["identifier"])


def _result(kind: str, p: dict[str, Any], origin: str, enabled: bool) -> LookupResult:
    actor = (Principal(p["principalId"], p["principalKind"]) if p.get("principalKind") and p.get("principalId") else None)
    provenance = Provenance(p.get("stage"), p.get("prompt"), p.get("model"), actor,
                            p.get("userId"), p.get("agentId"), p.get("principalId"))
    return LookupResult(p["identifier"], p["rev"], tuple(p.get("parentRevs") or ()), p.get("revAt"), origin,
                        p.get("space") if enabled else None, p.get("conflictId"), provenance, _item(kind, p))


def _earlier(kind: str, owner: dict[str, Any], prior: dict[str, Any], *, version: bool = False) -> dict[str, Any]:
    """Use the local id and routing from the memory and the content and writer from the revision."""
    if version:
        fields = ("description", "agentId") if kind == "Entity" else ("version", "skillMd")
    else:
        fields = _CONTENT[kind]
    values = {k: prior.get(k) for k in (*fields, "rev", "parentRevs", "revAt", "emptied", *STAMP_PROPERTIES)}
    if kind == "Preference":
        values["kind"] = prior.get("preferenceKind")
    if kind in _STATEMENTS and "saidAt" in prior:
        values["saidAt"] = prior["saidAt"]
    if kind == "Skill" and not version:
        values["version"] = None
    return {**owner, **values}


async def lookup(memory: Memory, scope: Scope, identifier: str, *, rev: str | None,
                 origin: str | None) -> list[LookupResult]:
    from neo4j_agent_memory.schema.manager import require_schema_record

    await require_schema_record(memory.store)
    if not isinstance(identifier, str):
        raise TypeError("identifier must be a string")
    own = memory.origin or await read_origin(memory.store)
    if not own or (not memory.config.local.enabled and origin is not None and origin != own):
        raise _missing(identifier)
    if rev is not None:
        if not isinstance(rev, str) or not rev:
            raise _missing(identifier)
        try:
            rev.encode("utf-8")
        except UnicodeError:
            raise _missing(identifier) from None

    async def read() -> list[LookupResult]:
        label, owner = await find_memory(memory, scope, identifier)
        source = own
        if memory.config.local.enabled and owner.get("syncState") == "pulled":
            from neo4j_agent_memory.slices import record

            held_slice = await record(memory)
            if not held_slice or held_slice["sliceId"] != owner.get("sliceId"):
                raise _missing(identifier)
            source = held_slice["origin"]
        if origin is not None and origin != source:
            raise _missing(identifier)
        kind = (owner["kind"] if label == "MemoryRevision" else
                next((k for k in _STATEMENTS if k in owner["labels"]), label))
        params = {"identifier": identifier, "rev": rev}
        rows = [owner] if rev is None or rev == owner.get("rev") else []
        if rev is None and owner.get("conflictId"):
            params = {"identifier": identifier}
            if label == "MemoryRevision":
                params["rev"] = owner["rev"]
            others = await memory._read(heads(label), params)
            rows.extend(_earlier(kind, owner, r["props"]) for r in others)
        if rev is not None and not rows:
            held = await memory._read(HELD, params)
            if held:
                rows = [_earlier(kind, owner, held[0]["props"])]
            elif kind in ("Skill", "Entity"):
                versions = await memory._read(SKILL_VERSION if kind == "Skill" else CONTRIBUTION, params)
                rows = [_earlier(kind, owner, r["props"], version=True) for r in versions]
        refs = [(identifier, r["rev"]) for r in rows if r.get("rev") and not r.get("emptied")]
        hidden = await forgotten(memory, refs)
        return [_result(kind, r, source, memory.config.agents.enabled) for r in rows
                if r.get("rev") and not r.get("emptied") and (identifier, r["rev"]) not in hidden]

    results = await memory._read_scope(scope, read, hidden=[])
    if not results:
        raise NotFoundError(f"no memory {identifier!r}")
    return results


def conflicts(label: str, f: SpaceFilter) -> str:
    """Resolve conflict and publication marks under the same read filter as the item."""
    return (f"UNWIND $ids AS id MATCH (n:{label} {{id:id}}) WITH n WHERE {f.visible('n', label)} "
            "AND (n.conflictId IS NOT NULL OR n.curated=true) RETURN n.id AS id, n.conflictId AS conflict, "
            "n.curated AS curated, n.promotedFrom AS agent")


def publication(agent: str | None) -> str:
    """Keep the entire provenance marker on one line, even for untrusted agent names."""
    from neo4j_agent_memory._quote import quote_line

    return quote_line(f"(curated, promoted from agent {agent})" if agent else "(curated)")


async def annotate(memory: Memory, scope: Scope, context: Context) -> Context:
    from dataclasses import replace

    from neo4j_agent_memory.model_calls import estimate_tokens

    def sources(line: ContextLine):
        # Statements may also be rendered in an entity's supporting facts.
        if line.kind == "entity":
            yield "Entity", line.sources[:1]
            yield "Statement", line.sources[1:]
        elif line.kind == "summary":
            yield "Observation", line.sources[:1]
            yield "Reflection", line.sources[:1]
        elif line.kind in ("statement", "contradiction"):
            yield "Statement", line.sources[:2 if line.kind == "contradiction" else 1]
        elif line.kind == "community":
            yield "Community", line.sources[:1]

    shown: dict[str, set[str]] = {}
    for section in context.sections:
        for line in section.lines:
            for label, ids in sources(line):
                if ids:
                    shown.setdefault(label, set()).update(ids)
    if not shown:
        return context
    f = await visibility(memory, scope)
    found = {}
    for label, ids in shown.items():
        if not f.keys[label]:
            continue
        query = conflicts(label, f)
        rows = await memory._read(query, _used(query, {**f.params, "ids": sorted(ids)}))
        found.update({(label, row["id"]): row for row in rows})
    if not found:
        return context

    # Spend available headroom on provenance. If it cannot fit, omit the
    # complete curated line instead of stripping its mark or clipping the id.
    remaining = context.token_budget
    size = len(context.text)
    sections = []
    for section in context.sections:
        lines = []
        for line in section.lines:
            matches = [found[label, i] for label, ids in sources(line) for i in ids if (label, i) in found]
            conflict = next((m["conflict"] for m in matches if m["conflict"]), None)
            marks = dict.fromkeys(publication(m["agent"]) for m in matches if m["curated"])
            if marks:
                suffix = " " + " ".join(marks)
                if remaining is not None and size + len(suffix) > remaining * 4:
                    size -= len(line.text)
                    continue
                size += len(suffix)
                line = replace(line, text=line.text + suffix)
            lines.append(replace(line, conflict_id=conflict) if conflict else line)
        if lines:
            sections.append(replace(section, lines=tuple(lines)))
    if all(s.name == "guidance" for s in sections):
        sections = []
    text = "\n\n".join(section.text for section in sections)
    return replace(context, sections=tuple(sections), text=text, tokens=estimate_tokens(text))
