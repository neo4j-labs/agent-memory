"""Keys and ids the core derives on the client.

Name normalisation and relation-type sanitising are the ones NAMS's resolver
applies, so an entity written by either side gets the same `normName`, and a
relation type lands as the same typed edge or `RELATED_TO` fallback.
"""

from __future__ import annotations

import re
import uuid

from neo4j_agent_memory.schema.v1 import NAMS_FALLBACK_RELATION, STAGE_CURSOR_ID_PREFIX
from neo4j_agent_memory.scope import Scope

# Fixed namespace for the core's deterministic (version 5) UUIDs.
ID_NAMESPACE = uuid.UUID("5d0c4c3e-8f0e-4a8e-9a43-6a1f2b7d9c10")

_STRIPPABLE = frozenset(",.'\"`()!?;:")
_CORPORATE_SUFFIXES = (
    "inc", "incorporated", "llc", "ltd", "limited", "corp", "corporation",
    "co", "company", "plc", "gmbh", "ag", "sa", "nv", "bv",
)
_ARTICLES = ("the", "an", "a")
_SEPARATORS = frozenset("- /.,\t")
# The prefix of an `Entity.key`'s conversation part (ADR 0154): an extracted entity's key with
# `extract.key_scope = "conversation"` is `<user>|<type>|<normName>|@c=<conversation id>`.
CONVERSATION_PART = "@c="
_ESCAPED = re.compile("%(25|7C)")


def derived_id(*parts: str) -> str:
    """A UUID that is the same every time for the same parts."""
    return str(uuid.uuid5(ID_NAMESPACE, "\x1f".join(parts)))


def cursor_id(stage: str, conversation_id: str) -> str:
    return f"{STAGE_CURSOR_ID_PREFIX}{stage}:{conversation_id}"


def review_item_id(source_id: str, target_id: str) -> str:
    """A SAME_AS item's stable key follows the stored direction, even if the merge runs backwards."""
    return derived_id("same_as", source_id, target_id)


def alias_id(entity_id: str, norm: str) -> str:
    """An Alias node's key (ADR 0250): the same for one entity and normalised name."""
    return derived_id("alias", entity_id, norm)


def new_id() -> str:
    return str(uuid.uuid4())


def new_identifier() -> str:
    """Public memory identity, independent of caller IDs and derived keys."""
    return str(uuid.uuid4())


def new_rev() -> str:
    """Opaque revision identifier. Revisions are ordered by their parents."""
    return uuid.uuid4().hex


def new_origin() -> str:
    """The persistent store identity."""
    return "store:" + str(uuid.uuid4())


STAMP_PROPERTIES = ("stage", "prompt", "model", "principalId", "principalKind")
# Core fields must never enter the caller property map applied after a relationship MERGE.
RESERVED_RELATIONSHIP_PROPERTIES = frozenset({
    "space", "createdByAgent", "id", "predicate", "firstSeenAt", "lastSeenAt",
    "method", "sourceMessages", "mergedMessages", "ontologyRevision", *STAMP_PROPERTIES,
})


def check_by(by: str | None) -> None:
    """Reject a blank actor without changing a supplied identifier."""
    if isinstance(by, str) and not by.strip():
        raise ValueError("by must be a non-empty string")


def mint(stage: str | None = None, prompt: str | None = None, model: str | None = None,
         *, scope: Scope | None = None, by: str | None = None) -> dict:
    """Candidates for a write. Cypher keeps the existing values on replay."""
    check_by(by)
    candidate = {"identifier": new_identifier(), "rev": new_rev()}
    if stage is None:  # Migration cannot infer the writer.
        return {**candidate, "stamp": {}}
    context = getattr(scope, "_session", None)
    if context is not None and by is not None:
        raise ValueError("by cannot be supplied through a session")
    if by is not None and not isinstance(by, str):
        raise TypeError("by must be a string or None")
    return {**candidate, "stamp": {
        "stage": stage, "prompt": prompt, "model": model,
        "principalId": context.principal.id if context else by,
        "principalKind": context.principal.kind if context else None,
    }}


def strip_leading_article(name: str) -> str:
    trimmed = name.strip()
    lower = trimmed.lower()
    for article in _ARTICLES:
        if lower.startswith(article + " "):
            rest = trimmed[len(article) + 1 :].strip()
            return rest if len(rest.split()) >= 2 else trimmed
    return trimmed


def normalise_name(name: str) -> str:
    """NAMS's `Normalize`: lower-case, drop identity-free punctuation, collapse
    whitespace, drop a leading article and one trailing corporate suffix."""
    out: list[str] = []
    space = False
    for ch in name.strip().lower():
        if ch.isspace():
            if not space and out:
                out.append(" ")
            space = True
        elif ch in _STRIPPABLE:
            space = False
        else:
            out.append(ch)
            space = False
    norm = strip_leading_article("".join(out).strip())
    for suffix in _CORPORATE_SUFFIXES:
        if norm.endswith(" " + suffix):
            return norm[: -len(suffix) - 1].strip()
    return norm


def _key_part(part: str) -> str:
    # '%' first, so an escape sequence already in the text stays distinct.
    return part.replace("%", "%25").replace("|", "%7C")


def _unescape(part: str) -> str:
    """`_key_part` undone, in one pass."""
    return _ESCAPED.sub(lambda m: "%" if m.group(1) == "25" else "|", part)


_ENTITY_OWNER_PREFIX = {"user": "p:", "agent": "a:", "org": "w:"}


def entity_owner_prefix(space: str) -> str:
    kind, _, owner = space.partition(":")
    return _key_part(_ENTITY_OWNER_PREFIX[kind] + owner)


def entity_key(scope: Scope, entity_type: str, name: str, *, level: str | None = None) -> str:
    """`Entity.key`: user, lower-cased type and normalised name, joined by '|'.

    Each part has '%' and '|' escaped, so no two (user, type, name) triples
    share a key. Entities are user-level, so the conversation is not part of
    this key; with `extract.key_scope = "conversation"` the extract stage adds
    it with `conversation_key` (ADR 0154). Raises ValueError for a name or type
    that normalises to nothing.
    """
    norm = normalise_name(name)
    kind = entity_type.strip().lower()
    if not norm or not kind:
        raise ValueError(f"an entity needs a name and a type, got name={name!r} type={entity_type!r}")
    if level is None:
        owner = _key_part(scope.user_id)
    elif level == "workspace":
        owner = entity_owner_prefix("org:")
    elif level == "personal":
        owner = entity_owner_prefix("user:" + scope.user_id)
    elif level == "agent" and scope.agent_id is not None:
        owner = entity_owner_prefix("agent:" + scope.agent_id)
    else:
        raise ValueError("an entity key needs a personal, agent or workspace level and its id")
    return "|".join((owner, _key_part(kind), _key_part(norm)))


def qualified_key(key: str, prop: str, value: str) -> str:
    """An `Entity.key` qualified by one identifying property's compared value: the base key
    and one more escaped part, so it never equals a three-part key (ADR 0089)."""
    return f"{key}|{_key_part(f'{prop}={value}')}"


def conversation_key(key: str, conversation_id: str) -> str:
    """`Entity.key` of an extracted entity scoped to its conversation (ADR 0154): the base key and
    one more escaped part, `@c=<conversation id>`. Raises ValueError for an empty id."""
    if not conversation_id:
        raise ValueError("a conversation key needs a conversation id")
    return f"{key}|{_key_part(CONVERSATION_PART + conversation_id)}"


def key_parts(key: str) -> tuple[str, str | None, tuple[str, ...]]:
    """(base key: the first three parts; the conversation id, unescaped, or None; the
    qualifier parts, ADR 0089, unescaped) of an `Entity.key`. A part after the third is the
    conversation part when it begins with `@c=`, and a qualifier otherwise. Splitting on '|'
    is safe, since a '|' inside a part is escaped. Should a key hold two parts beginning with
    `@c=` (no writer makes one), the first is the conversation part."""
    parts = key.split("|")
    conversation: str | None = None
    qualifiers: list[str] = []
    for part in parts[3:]:
        if conversation is None and part.startswith(CONVERSATION_PART):
            conversation = _unescape(part)[len(CONVERSATION_PART):]
        else:
            qualifiers.append(_unescape(part))
    return "|".join(parts[:3]), conversation, tuple(qualifiers)


def sanitise_relation(raw: str) -> str:
    """NAMS's `sanitizeIdent`: an UPPER_SNAKE_CASE identifier, or '' when the
    input holds anything outside letters, digits, '_' and word separators."""
    out: list[str] = []
    underscore = False
    for ch in raw.strip():
        if ("A" <= ch <= "Z") or ("0" <= ch <= "9") or ch == "_":
            out.append(ch)
            underscore = ch == "_"
        elif "a" <= ch <= "z":
            out.append(ch.upper())
            underscore = False
        elif ch in _SEPARATORS:
            if not underscore and out:
                out.append("_")
                underscore = True
        else:
            return ""
    name = "".join(out).strip("_")
    return name if name and not name[0].isdigit() else ""


def relationship_id(source: str, kind: str, predicate: str | None, target: str) -> str:
    return derived_id("relationship", source, kind, predicate or "", target)


def relation_type(raw: str, allowed: tuple[str, ...]) -> tuple[str, str | None]:
    """(stored type, predicate) for a caller's relation name, as NAMS decides it.

    An allowlisted name is stored as that relationship type with no predicate;
    anything else as RELATED_TO with the lower-cased name in `predicate`.
    """
    clean = sanitise_relation(raw)
    if clean and clean in allowed:
        return clean, None
    predicate = raw.strip().lower()
    if not predicate:
        raise ValueError("a relationship needs a type")
    return NAMS_FALLBACK_RELATION, predicate
