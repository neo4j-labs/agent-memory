"""What the context and the write stages both render from the store, written once: a statement
with its dates and its order, an entity's head (name, type, other names), a relation between two
entities, and a sentence's end. `context` renders these for the reading model; the community
summaries (`write.communities`) render the same for the summarising model, and the graph legs
(`graph_legs`) for their lines. Every stored value is quoted here (`_quote`), so a renderer that
uses these functions cannot forget to.

Nothing here reads the store or imports the read or write path.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Mapping

from neo4j_agent_memory._quote import quote_block, quote_line
from neo4j_agent_memory.keys import normalise_name
from neo4j_agent_memory.schema.v1 import NAMS_FALLBACK_RELATION

USER = "the user"  # how the user's own entity is named in a relation


@dataclass(frozen=True, slots=True)
class Statement:
    """A statement as the context shows it: its distilled kind (fact, preference,
    instruction or decision), text, category, when it was said and the date it is about."""

    id: str
    kind: str
    text: str
    category: str | None
    said_at: datetime | None
    event_date: str | None
    message_index: int | None
    mark: str = ""  # retention: " (archived)" under context.retention = "include"

    @classmethod
    def of(cls, row: Mapping[str, Any]) -> Statement:
        labels = row.get("labels") or ()
        if "Decision" in labels:
            kind, event = "decision", row.get("effectiveDate")
        elif "Rule" in labels:  # a verbatim policy rule `learn` stored (ADR 0099)
            kind, event = "rule", None
        elif "Preference" in labels:
            kind, event = row.get("kind") or "preference", None
        else:
            kind, event = "fact", row.get("eventDate")
        said = row.get("saidAt")
        return cls(row["id"], kind, (row.get("text") or row.get("preference") or "").strip(), row.get("category"),
                   said if isinstance(said, datetime) else None, event if isinstance(event, str) else None,
                   row.get("messageIndex"), row.get("_retentionMark") or "")

    @property
    def key(self) -> tuple[str, str]:
        """Repeats are the same kind and text, lower-cased, white space collapsed."""
        return self.kind, " ".join(self.text.lower().split())


def said_order(statement: Statement) -> tuple:
    """Oldest first by when it was said, then its message's index, then id."""
    said = statement.said_at
    index = statement.message_index if isinstance(statement.message_index, int) else -1
    return (said is None, said.timestamp() if said else 0.0, index, statement.id)


def newest(statement: Statement) -> tuple:
    """Newest first by when it was said, then id."""
    said = statement.said_at
    return (said is None, -said.timestamp() if said else 0.0, statement.id)


def dated(statement: Statement, text: str, label: str = "") -> str:
    """`[YYYY-MM-DD] label: text (event date ...)`: `text` quoted (`quote_block`), after `label`
    when there is one, on one line (`quote_line`: it may hold a stored kind or category), with the
    date it was said before it and the date it is about after it."""
    head = f"[{statement.said_at:%Y-%m-%d}] " if statement.said_at else ""
    body = f"{quote_line(label)}: {quote_block(text)}" if label else quote_block(text)
    if statement.event_date:
        body += f" ({'takes effect' if statement.kind == 'decision' else 'event date'} {quote_line(statement.event_date)})"
    return head + body


def sentence(text: str) -> str:
    """`text` stripped and ended with a full stop unless it ends a sentence already."""
    text = text.strip()
    return text if text.endswith((".", "!", "?")) else text + "."


USER_ENTITY = ("user", "person")  # (normalised name, lower-cased type) of the user's own entity


def is_user(entity: Mapping[str, Any]) -> bool:
    """The user's own entity (extraction's `user`, a person), a hub that is never shown: by its
    stored normalised name (`normName`) when that is a non-empty string, otherwise by its name
    normalised. The one rule for the context, the community stage and entity linking."""
    norm = entity.get("normName")
    if not (isinstance(norm, str) and norm):
        norm = normalise_name(entity.get("name") or "")
    return (norm, str(entity.get("type") or "").strip().lower()) == USER_ENTITY


def entity_head(entity: Mapping[str, Any]) -> str:
    """`Name (type, also called A, B)`: the name, the type in lower case and the other names
    (aliases that differ from the name in more than case), each one line (`quote_line`)."""
    name = str(entity.get("name") or "")
    others = [quote_line(a) for a in dict.fromkeys(entity.get("aliases") or ())
              if isinstance(a, str) and a.lower() != name.lower()]
    kind = quote_line(str(entity.get("type") or "").lower())
    return f"{quote_line(name)} ({kind}{', also called ' + ', '.join(others) if others else ''})"


def end_name(name: Any, user: bool) -> str:
    """One end of a relation: "the user" for the user's own entity, else its name on one line."""
    return USER if user else quote_line(str(name or ""))


def relation_label(relation_type: str, predicate: str | None) -> str:
    """A relation's label on one line: its type, or a RELATED_TO by its predicate in upper case."""
    label = predicate.upper() if relation_type == NAMS_FALLBACK_RELATION and predicate else relation_type
    return quote_line(str(label))


def relation_text(entity: Mapping[str, Any], row: Mapping[str, Any]) -> str:
    """`<start> <RELATION> <end>` for a relation of `entity` read with its other end (`otherName`,
    `otherType`) and its direction (`outgoing`)."""
    other = {"name": row["otherName"], "type": row["otherType"]}
    mine, theirs = end_name(entity.get("name"), is_user(entity)), end_name(other["name"], is_user(other))
    start, end = (mine, theirs) if row["outgoing"] else (theirs, mine)
    return f"{start} {relation_label(row['type'], row['predicate'])} {end}"
