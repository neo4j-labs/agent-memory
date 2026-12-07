"""Entity properties as facts, and how resolution compares them.

A property is one the ontology's node type declares besides `name` and `description`.
Its class decides what agreement and disagreement between two entities mean:

- unique: a `UNIQUENESS` or `KEY` constraint of the `GraphSchema` on that one property.
  Agreement merges. Two value sets that share no value differ: such a pair is never merged on
  its score and goes to the judge (ADR 0124), and extraction keys such a mention apart. An
  entity may still hold several values, so a set that
  shares one value with another agrees.
- identifying: named in `resolve.identifying`. Agreement adds `identifying_weight`;
  disagreement blocks the merge.
- descriptive: any other. Agreement adds `descriptive_weight`, disagreement takes it away.

Two values agree when their compared forms are equal: dates when one begins the other,
anything else by `normalise_name`. Standard library and `keys` only, so resolution can
use this without importing neo4j-graphrag; imported only while property values are on
(`extract.properties`, `resolve.properties`).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from importlib.resources import files
from typing import Any, Iterable, Mapping, Sequence

from neo4j_agent_memory.keys import normalise_name

KIND = "property"  # Statement.kind of a fact made from an entity property (ADR 0088)
GENERAL = "general"
GENERAL_FILE = "general.json"
GENERAL_PROPERTIES_FILE = "general_properties.json"
KEPT = ("name", "description")  # what the entity node itself keeps
MAX_VALUE_CHARS = 200
_DATE = re.compile(r"^\d{4}(-\d{2}(-\d{2})?)?$")

UNIQUE, IDENTIFYING, DESCRIPTIVE = "unique", "identifying", "descriptive"


def schema_text(value: str, properties: bool) -> str:
    """The JSON text of `extract.schema`: the shipped general ontology (with its properties
    when `extract.properties` is on), or the value itself."""
    if value == GENERAL:
        name = GENERAL_PROPERTIES_FILE if properties else GENERAL_FILE
        return files("neo4j_agent_memory.ontologies").joinpath(name).read_text()
    return value


def unique_properties(schema: str | None, properties: bool) -> frozenset[tuple[str, str]]:
    """(lower-cased node label, property) for each single-property UNIQUENESS or KEY
    constraint of the schema, read from its JSON text without neo4j-graphrag."""
    if not schema:
        return frozenset()
    try:
        data = json.loads(schema_text(schema, properties))
    except ValueError:
        return frozenset()
    out = set()
    for constraint in data.get("constraints") or () if isinstance(data, Mapping) else ():
        if not isinstance(constraint, Mapping) or str(constraint.get("type", "")).upper() not in ("UNIQUENESS", "KEY"):
            continue
        names = constraint.get("property_names") or ([constraint["property_name"]] if constraint.get("property_name") else [])
        label = constraint.get("node_type")
        if isinstance(label, str) and label and len(names) == 1 and isinstance(names[0], str):
            out.add((label.lower(), names[0]))
    return frozenset(out)


def compared(value: str) -> str:
    """The form two values are compared in: a date as written, anything else normalised."""
    value = " ".join(value.split())
    return value if _DATE.match(value) else normalise_name(value)


def identifier(value: str) -> str:
    """The form a unique property's values (an email address, a website) are compared in:
    lower-cased with white space removed and nothing else changed, since punctuation is part
    of an identifier ("j.smith@acme.com" and "jsmith@acme.com" are two mailboxes)."""
    return "".join(value.split()).lower()


def agree(a: str, b: str) -> bool:
    """Two compared values agree: equal, or for dates one begins the other ("1990", "1990-05-02")."""
    if a == b:
        return True
    if _DATE.match(a) and _DATE.match(b):
        short, long = sorted((a, b), key=len)
        return long.startswith(short + "-")
    return False


def fact_text(subject: str, prop: str, value: str) -> str:
    return f"{subject}, {prop.replace('_', ' ')}: {value}"


@dataclass
class Classes:
    """Which class each property is in, for one entity type."""

    unique: frozenset[tuple[str, str]]
    identifying_order: tuple[str, ...]

    @property
    def identifying(self) -> frozenset[str]:
        return frozenset(self.identifying_order)

    def of(self, kind: str, prop: str) -> str:
        if (kind.lower(), prop) in self.unique:
            return UNIQUE
        if prop in self.identifying:
            return IDENTIFYING
        return DESCRIPTIVE


def classes(config: Any) -> Classes:
    """The classes the configuration gives: unique from `extract.schema`'s constraints,
    identifying from `resolve.identifying`."""
    return Classes(unique_properties(config.extract.schema, config.extract.properties),
                   tuple(config.resolve.identifying))


def facts_by_entity(rows: Iterable[Mapping[str, Any]], form: Any = None) -> dict[str, dict[str, set[str]]]:
    """`Q.PROPERTY_FACTS_OF_ENTITIES_*` rows as entity id -> property -> values in `form`
    (by default `compared`)."""
    form = form or compared
    out: dict[str, dict[str, set[str]]] = {}
    for row in rows:
        if isinstance(row.get("predicate"), str) and isinstance(row.get("object"), str):
            out.setdefault(row["entityId"], {}).setdefault(row["predicate"], set()).add(form(row["object"]))
    return out


@dataclass
class Comparison:
    """What the facts of two entities say about the pair."""

    blocked: list[str] = field(default_factory=list)  # identifying properties that disagree
    unique: list[str] = field(default_factory=list)  # unique properties that agree
    unique_differs: list[str] = field(default_factory=list)  # unique properties whose sets share no value (ADR 0124)
    identifying: list[str] = field(default_factory=list)  # identifying properties that agree
    descriptive_agree: list[str] = field(default_factory=list)
    descriptive_disagree: list[str] = field(default_factory=list)
    evidence: list[dict[str, Any]] = field(default_factory=list)

    def bonus(self, identifying_weight: float, descriptive_weight: float) -> float:
        return (identifying_weight * len(self.identifying)
                + descriptive_weight * (len(self.descriptive_agree) - len(self.descriptive_disagree)))


def compare(kind: str, a: Mapping[str, set[str]], b: Mapping[str, set[str]], cls: Classes, *,
            identifying_weight: float, descriptive_weight: float,
            exact: tuple[Mapping[str, set[str]], Mapping[str, set[str]]] | None = None) -> Comparison:
    """Every property both have, in name order. A property only one has counts for nothing.
    `exact`: the same facts in `identifier` form, for the unique properties."""
    out = Comparison()
    for prop in sorted(set(a) & set(b)):
        left, right = a[prop], b[prop]
        if not left or not right:
            continue
        which = cls.of(kind, prop)
        if which == UNIQUE and exact is not None:
            left, right = exact[0].get(prop, left), exact[1].get(prop, right)
            same = bool(left & right)
        else:
            same = any(agree(x, y) for x in left for y in right)
        if which == UNIQUE:
            # A shared value agrees (an entity may hold several); none shared differs, which never
            # merges on the score (ADR 0124) and adds nothing to it.
            (out.unique if same else out.unique_differs).append(prop)
            weight = 1.0 if same else 0.0
        elif which == IDENTIFYING:
            (out.identifying if same else out.blocked).append(prop)
            weight = identifying_weight if same else 0.0
        else:
            (out.descriptive_agree if same else out.descriptive_disagree).append(prop)
            weight = descriptive_weight if same else -descriptive_weight
        out.evidence.append({"method": "property", "property": prop, "class": which, "agree": same,
                             "weight": round(weight, 6)})
    return out


def conflicts(kind: str, values: Mapping[str, str], facts: Mapping[str, set[str]], cls: Classes) -> bool:
    """True when a candidate's identifying values disagree with an entity's facts."""
    for prop, value in values.items():
        if cls.of(kind, prop) != IDENTIFYING:
            continue
        known = facts.get(prop)
        if known and not any(agree(compared(value), x) for x in known):
            return True
    return False


def differs(kind: str, values: Mapping[str, str], exact: Mapping[str, set[str]], cls: Classes) -> bool:
    """True when a candidate's value of a unique property is none of an entity's values of it
    (`exact`: the entity's facts in `identifier` form). ADR 0124: such a mention is keyed apart."""
    for prop, value in values.items():
        if cls.of(kind, prop) != UNIQUE:
            continue
        known = exact.get(prop)
        if known and identifier(value) not in known:
            return True
    return False


# --- What extraction keeps ------------------------------------------------------------------


def clean_value(value: Any, kind: str | None) -> tuple[str | None, str | None]:
    """(text, None) for a value that can be stored, or (None, drop reason)."""
    if value is None or isinstance(value, (list, tuple, dict)):
        return None, "property_bad_value"
    if isinstance(value, bool):
        text = "true" if value else "false"
    elif isinstance(value, int):
        text = str(value)
    elif isinstance(value, float):
        text = str(int(value)) if value.is_integer() else repr(value)
    elif isinstance(value, str):
        text = " ".join(value.split())
    else:
        return None, "property_bad_value"
    if not text:
        return None, "property_empty"
    if len(text) > MAX_VALUE_CHARS:
        return None, "property_too_long"
    if kind == "DATE":
        from neo4j_agent_memory.write.distill import valid_date

        if not valid_date(text):
            return None, "property_bad_date"
    elif kind in ("INTEGER", "FLOAT"):
        try:
            float(text)
        except ValueError:
            return None, "property_bad_value"
    return text, None


def declared(schema: Any) -> dict[str, dict[str, str]]:
    """Node label -> property -> declared type, for the properties besides name and description,
    from a neo4j-graphrag GraphSchema."""
    return {nt.label: {p.name: p.type for p in nt.properties if p.name not in KEPT} for nt in schema.node_types}


def source_message(value: str, entity_mentions: Sequence[str], targets: Sequence[tuple[str, Sequence[str]]]) -> tuple[str, bool]:
    """(the message a value came from, whether a target names the value)."""
    from neo4j_agent_memory.write.linking import attribute

    named = attribute(value, targets)
    order = [m for m, _ in targets]
    if named.how != "unattributed":
        both = [m for m in order if m in named.mentions and m in entity_mentions]
        chosen = both or [m for m in order if m in named.mentions]
        return chosen[-1], True
    chosen = [m for m in order if m in entity_mentions] or order
    return chosen[-1], False
