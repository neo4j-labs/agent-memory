"""Internal receiving rule and statement history.

A memory's own node holds the searchable head. Other heads and replaced
statements hang off it, so none acquires a second copy of its keys or edges.
"""

from __future__ import annotations

from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, Literal, Mapping

from neo4j_agent_memory import keys
from neo4j_agent_memory._write_batch import RevisionEffect, RevisionKind
from neo4j_agent_memory.errors import NotFoundError, StoreError
from neo4j_agent_memory.scope import Scope

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory

# Only these properties belong to a revision. Never copy an embedding, the
# owning space, a grant, a derived score or an arbitrary caller-supplied key.
_STATEMENTS = {
    "Fact": ("subject", "predicate", "object", "text", "denial", "eventDate"),
    "Preference": ("preference", "text", "category", "context", "kind"),
    "Decision": ("text", "chosen", "alternatives", "reason", "outcome", "status", "effectiveDate"),
    "Rule": ("text", "category"),
}
_CONTENT = {
    **_STATEMENTS,
    "Entity": ("name", "type", "description", "canonicalName", "aliases"),
    "Observation": ("content",),
    "Reflection": ("content",),
    "Community": ("name", "summary"),
    "Skill": ("name", "description", "skillMd"),
}


# The receiving operation supplies the identity before the domain writer builds its batch.
receiving_identity: ContextVar[tuple[Memory, RevisionKind, str, str] | None] = ContextVar(
    "receiving_revision_identity", default=None
)


def write_candidate(memory: Memory, kind: RevisionKind, graph_id: str, candidate: dict,
                    content: Mapping[str, Any]) -> tuple[dict, RevisionEffect]:
    identity = receiving_identity.get()
    if identity and identity[0] is memory and identity[1] == kind:
        candidate = {**candidate, "identifier": identity[2], "rev": identity[3]}
    effect = RevisionEffect(graph_id, kind, candidate["identifier"], candidate["rev"], candidate["stamp"],
                            {key: content[key] for key in _CONTENT[kind] if key in content})
    return candidate, effect


def edit_content(effect: RevisionEffect, old: Mapping[str, Any]) -> dict[str, Any]:
    """The same proposed content is used by journaling and by hosted reception."""
    if effect.kind != "Entity":
        return dict(effect.content)
    name = effect.content["name"]
    aliases = old.get("aliases")
    if name not in (old.get("name"), *(aliases or ())):
        aliases = [*(aliases or ()), name]
    props = {"aliases": aliases}
    if effect.content.get("description") is not None:
        props["description"] = effect.content["description"]
    return props


def has_edit(effect: RevisionEffect, old: Mapping[str, Any]) -> bool:
    return any(old.get(key) != value for key, value in edit_content(effect, old).items())


def archive_statement(variable: str, kind: str, changed: str) -> str:
    """Copy the before-image in the same statement that changes the head.

    The kind on the revision is the label. Keep the preference/instruction
    distinction separately. The snapshot key combines a fixed-width UUID
    and an opaque revision, as a revision alone is unique only per memory.
    """
    fields = ("identifier", "rev", "parentRevs", "revAt", "saidAt",
              *keys.STAMP_PROPERTIES, *_STATEMENTS[kind])
    props = ", ".join(f"{'preferenceKind' if p == 'kind' else p}: {variable}.{p}" for p in fields)
    return (
        f" FOREACH (_ IN CASE WHEN {variable}.rev IS NOT NULL AND ({changed}) THEN [1] ELSE [] END | "
        f"CREATE ({variable})-[:EARLIER_REVISION]->(prior:MemoryRevision "
        f"{{id: {variable}.identifier + ':' + {variable}.rev, kind: '{kind}', head: false, {props}}})) "
    )


Outcome = Literal["applied", "held", "stale", "branched", "resolved", "forgotten"]


def _match(kind: str) -> str:
    # Always seek on the constrained label. Only the known, static labels
    # above reach this builder.
    label = "Statement" if kind in _STATEMENTS else kind
    precise = f" WHERE m:{kind}" if kind in _STATEMENTS else ""
    return f"MATCH (m:{label} {{identifier: $identifier}}){precise} "


def _read_history(kind: str) -> str:
    versions = (
        "OPTIONAL MATCH (m)-[:HAS_VERSION]->(v:SkillVersion) "
        "WITH m, collect(v.rev) AS versions, collect(v.parentRevs) AS ancestors "
        if kind == "Skill" else "WITH m, [] AS versions, [] AS ancestors "
    )
    return (
        _match(kind) + versions
        + "OPTIONAL MATCH (m)-[:EARLIER_REVISION]->(r:MemoryRevision) "
        "RETURN m.rev AS rev, m.parentRevs AS parents, m.userId AS owner, m.conflictId AS conflict, "
        "versions, ancestors, collect(r.rev) AS history, collect(r.parentRevs) AS earlier, "
        "collect(CASE WHEN r.head THEN r.rev END) AS heads"
    )


def _write_revision(kind: str, *, replace: bool, retiring: bool) -> str:
    # First acquire a write lock and check that the set of heads still
    # matches our read. An overlapping writer is retried by the receiver.
    query = (
        _match(kind)
        + "SET m.rev = m.rev WITH m "
        "OPTIONAL MATCH (m)-[:EARLIER_REVISION]->(h:MemoryRevision) WHERE h.head = true "
        "WITH m, collect(h.rev) AS heads WHERE m.rev = $previous AND size(heads) = size($heads) "
        "AND all(head IN heads WHERE head IN $heads) "
    )
    if replace:
        if kind in _STATEMENTS:
            query += archive_statement("m", kind, "true")
        if kind == "Skill":
            query += (
                "OPTIONAL MATCH (m)-[:HAS_VERSION]->(v:SkillVersion) WHERE v.id = m.latestVersionId "
                "CREATE (sv:SkillVersion {id: $versionId, skillId: m.id, space: m.space, rev: $props.rev, "
                "parentRevs: $props.parentRevs, skillMd: $body, distilledAt: $props.revAt, revAt: $props.revAt, "
                "stage: $props.stage, prompt: $props.prompt, model: $props.model, "
                "principalId: $props.principalId, principalKind: $props.principalKind}) "
                "MERGE (m)-[:HAS_VERSION]->(sv) "
                "FOREACH (_ IN CASE WHEN v IS NULL THEN [] ELSE [1] END | MERGE (sv)-[:SUPERSEDES]->(v)) "
                "SET m.latestVersionId = sv.id, m.publishedVersionId = CASE WHEN m.status = 'published' "
                "THEN sv.id ELSE m.publishedVersionId END "
            )
        query += "SET m += $props, m.embedding = null, m.conflictId = $conflict "
    else:
        query += (
            "CREATE (m)-[:EARLIER_REVISION]->(r:MemoryRevision) "
            "SET r += $props, r.head = true, r.kind = $kind, r.identifier = $identifier, "
            "r.id = $identifier + ':' + $props.rev, r.conflictId = $conflict, m.conflictId = $conflict "
        )
    if retiring:
        query += (
            "WITH m MATCH (m)-[:EARLIER_REVISION]->(old:MemoryRevision) "
            "WHERE old.head = true AND old.rev IN $retired "
        )
        if kind in _STATEMENTS or kind == "Skill":
            query += "SET old.head = false REMOVE old.conflictId"
        else:
            query += "DETACH DELETE old"
    return query


def _known(row: Mapping[str, Any], rev: str) -> Outcome | None:
    if rev == row["rev"] or rev in row["history"] or rev in row["versions"]:
        return "held"
    if rev in (row["parents"] or ()) or any(rev in parents for parents in (*row["earlier"], *row["ancestors"])):
        return "stale"
    return None


async def revise(memory: Memory, kind: str, identifier: str, revision: Mapping[str, Any]) -> Outcome:
    """Receive an externally minted revision of an existing memory.

    The trusted caller authorizes the memory before calling. The revision
    uses stored names (rev, parentRevs, optional revAt and content fields).
    Parent links alone determine ordering. In particular an unknown chain
    is concurrent, even when its timestamp predates the current revision.
    """
    memory._writable()
    kind = kind.capitalize()
    if kind not in _CONTENT:
        raise ValueError(f"unknown memory kind {kind!r}")
    rev = revision.get("rev")
    if not isinstance(rev, str) or not rev:
        raise ValueError("rev must be a non-empty string")
    parents = revision.get("parentRevs", ())
    if (not isinstance(parents, (list, tuple)) or any(not isinstance(x, str) or not x for x in parents)
            or rev in parents or len(set(parents)) != len(parents)):
        raise ValueError("parentRevs must be distinct non-empty revisions other than rev")
    content = revision["content"] if isinstance(revision.get("content"), Mapping) else revision
    values = {p: content[p] for p in _CONTENT[kind] if p in content}
    # Absent fields clear the previous writer. Do not treat stamps in the
    # content map as trusted metadata from the receiving protocol.
    values.update({p: revision.get(p) for p in keys.STAMP_PROPERTIES})

    from neo4j_agent_memory.forgetting import forgotten
    async with memory._serial(f"revision:{identifier}"):
        if await forgotten(memory, [(identifier, rev)]):
            return "forgotten"
        while True:
            rows = await memory._read(_read_history(kind), {"identifier": identifier})
            if not rows:
                return await _restore_head(memory, kind, identifier, rev, list(parents), values, revision.get("revAt"))
            row = rows[0]
            if not row["rev"]:
                raise StoreError("cannot revise a memory that lacks a current revision")
            known = _known(row, rev)
            if known:
                return known

            heads = set(row["heads"])
            retired = heads.intersection(parents)
            replace = row["rev"] in parents
            resolved = bool(heads) and replace and retired == heads
            branched = not replace and not retired
            conflict = None if replace and retired == heads else row["conflict"] or keys.new_rev()
            props = {**values, "rev": rev, "parentRevs": list(parents), "revAt": revision.get("revAt") or memory._now()}
            params = {
                "identifier": identifier, "previous": row["rev"], "heads": list(heads), "retired": list(retired),
                "props": props, "conflict": conflict, "kind": kind,
            }
            if not replace and "kind" in props:
                props["preferenceKind"] = props.pop("kind")
            if replace and kind == "Skill":
                params["body"] = props.pop("skillMd", None)
                params["versionId"] = "sv-" + keys.derived_id("revision", identifier, rev)
            query = _write_revision(kind, replace=replace, retiring=bool(retired))
            async with memory._scoped_write(Scope(row["owner"] or "")) as commit:
                await commit([(query, params)])
            # GraphStore writes return no rows. An unchanged head check can
            # have lost a race to another writer. Retry against the new set.
            after = await memory._read(_read_history(kind), {"identifier": identifier})
            if after and _known(after[0], rev):
                return "resolved" if resolved else "branched" if branched else "applied"
            if after and after[0]["rev"] == row["rev"] and set(after[0]["heads"]) == heads:
                raise StoreError("revision write made no progress")


def decode_head(shell: dict) -> dict:
    """Keep a team statement's erasure key out of user ownership and public provenance."""
    if shell["kind"] in _STATEMENTS and shell["space"].startswith(("team:", "org:")) and "userId" in shell:
        shell["forUserId"] = shell.pop("userId")
    return shell


async def _restore_head(memory: Memory, kind: str, identifier: str, rev: str, parents: list[str],
                        values: dict[str, Any], at: Any) -> Outcome:
    """Only a child of an emptied primary head can recreate the searchable record."""
    rows = await memory._read(
        "MATCH (r:MemoryRevision {identifier:$identifier}) WHERE r.head=true AND r.emptied=true "
        "AND r.kind=$kind AND r.space IS NOT NULL AND r.rev IS NOT NULL "
        "OPTIONAL MATCH (r)-[:EARLIER_REVISION]->(p:MemoryRevision) "
        "RETURN properties(r) AS shell, collect(p.rev) AS held, collect(CASE WHEN p.head THEN p.rev END) AS heads",
        {"kind": kind, "identifier": identifier})
    if not rows:
        raise NotFoundError(f"no {kind} with identifier {identifier}")
    shell = decode_head(rows[0]["shell"])
    if rev in rows[0]["held"]:
        return "held"
    if rev in (shell.get("parentRevs") or ()):
        return "stale"
    if shell["rev"] not in parents:
        raise NotFoundError(f"no {kind} with identifier {identifier}")
    others = set(rows[0]["heads"])
    resolved = bool(others) and others.issubset(parents)
    space = shell["space"]
    level, _, value = space.partition(":")
    prop = {"user": "userId", "agent": "agentId", "team": "teamId"}.get(level)
    now = at or memory._now()
    owner = {k: shell[k] for k in ("boundUserId", "userId", "forUserId", "conversationId") if k in shell}
    if prop:
        owner[prop] = value
    labels = f"Statement:{kind}" if kind in _STATEMENTS else kind
    props = {**values, **owner, "id": keys.new_id(), "space": space, "identifier": identifier,
             "createdAt": now, "revAt": now, "rev": rev, "parentRevs": parents}
    if kind in _STATEMENTS:
        props["saidAt"] = now
    if kind == "Entity":
        props["key"] = keys.derived_id("revived", identifier)
    if others and not resolved:
        props["conflictId"] = shell["conflictId"]
    query = (
        "MATCH (r:MemoryRevision {identifier:$identifier, rev:$old}) WHERE r.head=true "
        f"CREATE (m:{labels}) SET m += $props, r.head=false "
        "REMOVE r.space, r.boundUserId, r.conversationId, r.userId, r.conflictId "
        "CREATE (m)-[:EARLIER_REVISION]->(r) WITH m,r "
        "MATCH (r)-[edge:EARLIER_REVISION]->(prior:MemoryRevision) "
        "DELETE edge CREATE (m)-[:EARLIER_REVISION]->(prior)"
    )
    ops = [(query, {"identifier": identifier, "old": shell["rev"], "props": props})]
    retired = others.intersection(parents)
    if retired:
        action = ("SET old.head=false REMOVE old.conflictId" if kind in _STATEMENTS or kind == "Skill"
                  else "DETACH DELETE old")
        ops.append((_match(kind) + "MATCH (m)-[:EARLIER_REVISION]->(old:MemoryRevision) WHERE old.rev IN $retired "
                    + action, {"identifier": identifier, "retired": sorted(retired)}))
    user = owner.get("userId") or owner.get("boundUserId") or owner.get("forUserId") or ""
    async with memory._scoped_write(Scope(user)) as commit:
        await commit(ops)
    return "resolved" if resolved else "applied"
