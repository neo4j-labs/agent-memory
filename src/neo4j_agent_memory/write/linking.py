"""Links between what the write stages derive.

`(Statement)-[:ABOUT]->(Entity)` says what a statement concerns. A statement is
linked to an entity when both hold:

1. the statement's source message `MENTIONS` the entity's node (the node the
   extracted name keyed, even if it has since been merged away), and
2. the token sequence of the entity's `normName`, or of one of its aliases
   after `normalise_name`, occurs in the tokens of the statement's `text`,
   `subject` or `object`.

The user's own entity (named `user`, of type person) is never linked: every
statement of a user is about the user already, by its scope. Whichever of
distill and extract processes a message second makes the links, so the order the
stages run in does not matter; linking twice changes nothing (`ABOUT_WRITE`
merges). Standard library only.

Mention attribution. Extraction returns entities per window, not
per message, so which TARGET messages name an entity is worked out here, without
a model, over each message's whole stored text: the targets in which the tokens
of its normalised name occur as a run (literal); otherwise the one target holding
the most of its name's significant tokens (partial); otherwise none, and the
entity is attributed to every target of the window as provenance only
(unattributed), with no `MENTIONS`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from neo4j_agent_memory._render import is_user
from neo4j_agent_memory.context import STOPWORDS
from neo4j_agent_memory.keys import normalise_name

_TOKEN = re.compile(r"[^\W_]+")
SIGNIFICANT_CHARS = 3  # a name's token counts towards a partial match from this length


def tokens(text: str | None) -> list[str]:
    """Letters and digits of any script, lower-cased (the pattern `context.query_terms` uses)."""
    return _TOKEN.findall(text.lower()) if text else []


def contains_run(haystack: Sequence[str], needle: Sequence[str]) -> bool:
    """True when `needle` occurs as a contiguous run of `haystack`."""
    n = len(needle)
    if not n or n > len(haystack):
        return False
    first = needle[0]
    return any(haystack[i] == first and list(haystack[i:i + n]) == list(needle) for i in range(len(haystack) - n + 1))


def entity_names(entity: Mapping[str, Any]) -> list[list[str]]:
    """The token sequences an entity is recognised by: its normName and its aliases, normalised."""
    names = [entity.get("normName") or normalise_name(entity.get("name") or "")]
    names += [normalise_name(alias) for alias in entity.get("aliases") or () if isinstance(alias, str)]
    out: list[list[str]] = []
    for name in names:
        seq = tokens(name)
        if seq and seq not in out:
            out.append(seq)
    return out


@dataclass(frozen=True, slots=True)
class Attribution:
    """Where one extracted entity came from in a window. `mentions` are the targets
    that name it (`MENTIONS` and `EXTRACTED_FROM`); `sources` every target it was
    derived from (`EXTRACTED_FROM`); `how` is "literal", "partial" or "unattributed"."""

    mentions: tuple[str, ...]
    sources: tuple[str, ...]
    how: str


def significant_tokens(name: str) -> frozenset[str]:
    """A name's tokens that can carry a partial match: at least three characters, not a
    stopword, and not "user" (so "the user's sister" has the one token "sister")."""
    return frozenset(t for t in tokens(name) if len(t) >= SIGNIFICANT_CHARS and t not in STOPWORDS and t != "user")


def attribute(name: str, targets: Sequence[tuple[str, Sequence[str]]]) -> Attribution:
    """Which of a window's targets name `name`. `targets` are (message id, tokens of the
    message's whole stored text), in window order."""
    run = tokens(normalise_name(name))
    literal = tuple(message for message, words in targets if contains_run(words, run))
    if literal:
        return Attribution(literal, literal, "literal")
    wanted = significant_tokens(name)
    best, most = None, 0
    for message, words in targets:
        held = len(wanted & set(words))
        if held > most:  # ties go to the earliest
            best, most = message, held
    if best is not None:
        return Attribution((best,), (best,), "partial")
    return Attribution((), tuple(message for message, _ in targets), "unattributed")


def about_links(statements: Iterable[Mapping[str, Any]], mentioned: Iterable[Mapping[str, Any]]) -> list[dict[str, str]]:
    """`{statementId, entityId}` rows for `ABOUT_WRITE`.

    `statements` have `id`, `messageId` (the source message), `text`, `subject` and
    `object`; `mentioned` are `Q.MENTIONED_ENTITIES` rows (`messageId`, `entityId`,
    `name`, `normName`, `aliases`, `type`). Rows come out in statement order, then
    entity id order, each pair once."""
    by_message: dict[str, list[Mapping[str, Any]]] = {}
    for row in mentioned:
        by_message.setdefault(row["messageId"], []).append(row)
    links: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for statement in statements:
        fields = [tokens(statement.get(name)) for name in ("text", "subject", "object")]
        for entity in sorted(by_message.get(statement["messageId"], ()), key=lambda e: e["entityId"]):
            pair = (statement["id"], entity["entityId"])
            if pair in seen or is_user(entity):
                continue
            if any(contains_run(field, name) for name in entity_names(entity) for field in fields):
                seen.add(pair)
                links.append({"statementId": pair[0], "entityId": pair[1]})
    return links
