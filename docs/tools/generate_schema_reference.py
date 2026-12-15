"""Generate the graph schema reference from the code.

    uv run python docs/tools/generate_schema_reference.py          # writes the partial and both JSON documents
    uv run python docs/tools/generate_schema_reference.py --check  # exits 1 if any output is stale

What it reads, and from where:

- The labels and relationship types of the current schema version, its indexes and its
  constraints: `neo4j_agent_memory.schema.v2`, the module whose statements `setup()` runs
  (`fresh_store_statements`, sized with the default `embedding.dimensions`).
- What the library writes: every Cypher statement in `neo4j_agent_memory.queries`, read for
  the labels it creates or adds, the properties it sets on each label and relationship type,
  and the relationship types it creates with the labels at each end. A property the queries
  set from a map of the caller's code (`SET n += $props`) is not visible there; the property
  lists that `schema.v1` declares cover part of that, and the notes file the rest.
- Descriptions, the type of each property, when it is present, and which labels and
  relationship types the default configuration writes: `graph_schema_notes.toml`,
  hand-written. A property the code writes that has no note, a note naming a property the
  code never mentions, a label or relationship type with no note, and a note naming one the
  schema does not have, are errors.

`tests/test_docs_schema_reference.py` fails when the committed outputs differ from what this
script writes, and compares them with a real store: it runs `setup()` and workloads on
embedded Relate and checks the indexes, constraints, labels, relationship types, property
types and the properties marked as always present against what the store holds.

The outputs:

- `modules/ROOT/partials/generated/graph-schema.adoc`, included by
  `pages/reference/graph-schema.adoc`;
- `modules/ROOT/attachments/graph-schema.json`, the same model for programs, published with
  the site. The site's schema diagrams draw it (`extensions/live-cypher/schema.js`).
- `src/neo4j_agent_memory/schema/graph-ontology.json`, the database model expressed in the
  Neo4j Ontology Graph Specification.
"""

from __future__ import annotations

import inspect
import json
import re
import sys
import tomllib
from collections import defaultdict
from itertools import product
from pathlib import Path
from typing import Sequence

from neo4j_agent_memory import queries as Q, revisions
from neo4j_agent_memory.config import MemoryConfig
from neo4j_agent_memory.schema import CURRENT_VERSION, v1
from neo4j_agent_memory.schema import v2 as current
from neo4j_agent_memory.scope import Scope
from neo4j_agent_memory.write.curation import LABELS as CURATION_LABELS

HERE = Path(__file__).resolve().parent
NOTES = HERE / "graph_schema_notes.toml"
MODULE = HERE.parent / "modules" / "ROOT"
OUT = MODULE / "partials" / "generated" / "graph-schema.adoc"
JSON_OUT = MODULE / "attachments" / "graph-schema.json"
SOURCE = Path(v1.__file__).resolve().parents[1]
ONTOLOGY_OUT = SOURCE / "schema" / "graph-ontology.json"

# The relationship types written between two entities with the type the caller (or the extract
# stage) gave: those on `long_term.allowed_relations`. The queries write them as `$(row.type)`.
DYNAMIC_TYPE = "$(row.type)"
ENTITY_RELATIONS = MemoryConfig().long_term.allowed_relations

# Statements that copy whatever a snapshot holds back into a store: they write every label and
# relationship type, so they say nothing about what the library itself writes.
# A Statement node also carries one of these labels; a property may be noted under any of them.
STATEMENT_FAMILY = ("Statement", *v1.CORE_LABELS[1:], v1.RULE_LABEL)

_RESTORE = ("snapshot_nodes_write", "snapshot_relationships_write", "SNAPSHOT_CURSORS_WRITE")


# --- The schema module -----------------------------------------------------------------------


def schema_labels() -> tuple[str, ...]:
    return (*v1.NAMS_LABELS, *v1.CORE_LABELS, v1.RULE_LABEL, v1.COMMUNITY_LABEL, v1.ENTITY_PATH_LABEL,
            current.MEMORY_REVISION_LABEL, *current.WORKBENCH_LABELS, current.GUARD_ABORT_LABEL)


def schema_relationship_types() -> tuple[str, ...]:
    types = (*v1.NAMS_RELATIONSHIP_TYPES, *v1.CORE_RELATIONSHIP_TYPES, v1.IN_COMMUNITY, v1.STRUCT_SIMILAR, v1.THROUGH,
             v1.SUGGESTED_RELATION, current.EARLIER_REVISION, *current.WORKBENCH_RELATIONSHIPS, *ENTITY_RELATIONS)
    return tuple(dict.fromkeys(types))


def declared_properties() -> dict[str, set[str]]:
    """The property lists `schema.v1` and `schema.v2` declare, by label or relationship type."""
    found: dict[str, set[str]] = defaultdict(set)
    for label, names in (*v1.CORE_ADDED_PROPERTIES.items(), *current.ADDED_PROPERTIES.items()):
        found[label] |= set(names)
    for label, names in current.REMOVED_PROPERTIES.items():
        found[label].difference_update(names)
    found[v1.META_LABEL] |= {*current.META_PROPERTIES, *v1.STAGE_CURSOR_PROPERTIES, *v1.ANALYSIS_RECORD_PROPERTIES,
                             *v1.RETENTION_RECORD_PROPERTIES}
    found["Entity"].add(v1.ENTITY_ORIGIN_PROPERTY)
    found[v1.COMMUNITY_LABEL] |= set(v1.COMMUNITY_PROPERTIES)
    found[v1.ENTITY_PATH_LABEL] |= set(v1.ENTITY_PATH_PROPERTIES)
    for label in ("Message", "Statement", "Entity"):
        found[label] |= {v1.SALIENCE_PROPERTY, v1.STRUCT_EMBEDDING_PROPERTY}
    found["Entity"] |= {v1.BETWEENNESS_PROPERTY, v1.NEIGHBOURHOOD_EMBEDDING_PROPERTY}
    for label in Q.RETENTION_LABELS:
        found[label] |= set(v1.RETENTION_PROPERTIES)
    found["ReasoningTrace"] |= set(v1.OUTCOME_TRACE_PROPERTIES)
    found["Conversation"] |= set(v1.OUTCOME_CONVERSATION_PROPERTIES)
    found["Skill"] |= set(v1.LEARN_SKILL_PROPERTIES)
    found["SkillVersion"] |= set(v1.LEARN_SKILL_VERSION_PROPERTIES)
    found["Decision"] |= set(v1.LEARN_DECISION_PROPERTIES)
    found["SUPERSEDED_BY"] |= {*v1.RECONCILE_DECISION_PROPERTIES, *v1.SUPERSEDED_BY_ONLY_PROPERTIES}
    found["CONTRADICTS"] |= set(v1.RECONCILE_DECISION_PROPERTIES)
    found[v1.SUGGESTED_RELATION] |= set(v1.SUGGESTED_RELATION_PROPERTIES)
    return found


def schema_objects() -> tuple[list[dict], list[dict]]:
    """The indexes and constraints `setup()` creates on an empty store, in its order, from the
    current version's declarations; vector indexes sized with the default `embedding.dimensions`."""
    dimensions = MemoryConfig().embedding.dimensions
    indexes, constraints = [], []
    for o in current.SCHEMA_OBJECTS:
        entity = "relationship" if o.relationship else "node"
        if o.constraint:
            constraints.append({"name": o.name, "type": "uniqueness", "entity": entity, "on": o.label,
                                "properties": list(o.properties)})
            continue
        indexes.append({"name": o.name, "type": o.kind.value, "entity": entity, "on": o.label,
                        "properties": list(o.properties), "filters": list(o.filters), "options": o.options(dimensions)})
    return indexes, constraints


# --- What the queries write ------------------------------------------------------------------


def query_strings() -> dict[str, str]:
    """Every Cypher statement of the queries module, by the name it is reached under."""
    found: dict[str, str] = {}

    def visit(name: str, value: object, depth: int = 0) -> None:
        if isinstance(value, str):
            found.setdefault(value, name)
        elif isinstance(value, dict):
            for key, item in value.items():
                visit(f"{name}[{key!r}]", item, depth + 1)
        elif isinstance(value, (tuple, list)):
            for i, item in enumerate(value):
                visit(f"{name}[{i}]", item, depth + 1)
        elif inspect.isclass(value) and value.__module__ == Q.__name__ and depth == 0:
            for key, item in vars(value).items():
                if not key.startswith("__"):
                    visit(f"{name}.{key}", item, depth + 1)

    for name, value in vars(Q).items():
        if not name.startswith("__") and name not in _RESTORE and name != "_PROPOSAL_WRITE_TAIL":
            visit(name, value)
    # write.curation._write binds the candidate before appending the shared query tail.
    for label in sorted(set(CURATION_LABELS.values())):
        visit(f"proposal_{label}", f"MATCH (item:{label} {{id:$item}}) " + Q._PROPOSAL_WRITE_TAIL)
    for kind in revisions._CONTENT:
        visit(f"branch_{kind}", revisions._write_revision(kind, replace=False, retiring=False))
    for scope in (Scope("u"), Scope("u", conversation_id="c"), Scope(""), Scope("", conversation_id="c")):
        visit("forget_statements", Q.forget_statements(scope))
        visit("delete_message_statements", Q.delete_message_statements(scope))
    writes = re.compile(r"\b(MERGE|CREATE|SET|REMOVE)\b")
    ddl = re.compile(r"\s*(CREATE (VECTOR |FULLTEXT )?(INDEX|CONSTRAINT)|DROP|SHOW)")
    return {name: text for text, name in found.items() if writes.search(text) and not ddl.match(text)}


_CLAUSE = re.compile(
    r"\b(OPTIONAL MATCH|MATCH|MERGE|CREATE|WITH|UNWIND|RETURN|ON CREATE SET|ON MATCH SET|SET|REMOVE|"
    r"DETACH DELETE|DELETE|FOREACH|CALL|WHERE|ORDER BY|LIMIT|UNION|YIELD)\b"
)
_NODE = re.compile(r"\((\w*)((?:\s*[:|]\s*\w+)*)\s*(\{[^{}]*\})?\s*\)")
_REL = re.compile(
    r"(?=\((\w*)((?::\w+)*)[^()]*\)\s*(<?-)\[(\w*)\s*:\s*(\$\([^)]*\)|\w+)\s*(\{[^{}]*\})?\]\s*(->?)\s*\((\w*)((?::\w+)*))"
)


def _keys(mapping: str | None) -> list[str]:
    return re.findall(r"(\w+)\s*:", mapping or "")


def _labels(text: str) -> frozenset[str]:
    return frozenset(part.strip() for part in re.split(r"[:|]", text) if part.strip())


def scan(text: str) -> tuple[list[tuple[str, frozenset[str] | str, str]], list[tuple[str, frozenset, frozenset]]]:
    """What one statement writes: (kind, owner, name) items, and relationships it creates.

    kind is "node" (owner: the labels of the node, name: a property), "rel" (owner: a
    relationship type), "label" (owner: the labels of a node it adds `name` to) or "map"
    (a `+=` from a map, whose keys the statement does not show). A node's labels are those
    its variable is bound with anywhere in the statement, followed through `x AS y` and
    `coalesce(a, b) AS y`."""
    labels: dict[str, set[str]] = defaultdict(set)
    for var, names, _ in _NODE.findall(text):
        if var and names:
            labels[var] |= _labels(names)
    for args, var in re.findall(r"coalesce\((\w+(?:\s*,\s*\w+)*)\)\s+AS\s+(\w+)", text):
        for arg in re.split(r"\s*,\s*", args):
            labels[var] |= labels.get(arg, set())
    for source, var in re.findall(r"\b(\w+)\s+AS\s+(\w+)", text):
        if source in labels:
            labels[var] |= labels[source]
    rel_vars: dict[str, str] = {}
    items: list[tuple[str, frozenset[str] | str, str]] = []
    created = []
    parts = _CLAUSE.split(text)
    for keyword, body in zip(parts[1::2], parts[2::2]):
        if keyword in ("MERGE", "CREATE"):
            for match in _REL.finditer(f"{keyword} {body}"):
                a, a_labels, left, var, kind, mapping, _, b, b_labels = match.groups()
                start = _labels(a_labels) or frozenset(labels.get(a, ()))
                end = _labels(b_labels) or frozenset(labels.get(b, ()))
                if left == "<-":
                    start, end = end, start
                created.append((kind, start, end))
                for key in _keys(mapping):
                    items.append(("rel", kind, key))
                if var:
                    rel_vars[var] = kind
            for var, names, mapping in _NODE.findall(body):
                if keyword == "CREATE" and names:
                    items.extend(("label", frozenset(), label) for label in _labels(names))
                owner = _labels(names) or frozenset(labels.get(var, ()))
                for key in _keys(mapping):
                    items.append(("node", owner, key))
        if keyword in ("SET", "ON CREATE SET", "ON MATCH SET", "REMOVE"):
            assignment = r"\b(\w+)\.(\w+)\s*(?=,|$)" if keyword == "REMOVE" else r"\b(\w+)\.(\w+)\s*=(?![=~])"
            for var, name in re.findall(assignment, body):
                if var in rel_vars:
                    items.append(("rel", rel_vars[var], name))
                elif var in labels:
                    items.append(("node", frozenset(labels[var]), name))
            for var, source in re.findall(r"\b(\w+)\s*\+=\s*([\w.$]+)", body):
                owner = rel_vars.get(var) or frozenset(labels.get(var, ()))
                items.append(("map", owner, source))
            for var, names in re.findall(r"\b(\w+)((?::\w+)+)(?=\s*(?:,|$))", body):
                items.append(("label", frozenset(labels.get(var, ())), names.strip(":")))
    return items, created


def written() -> dict:
    """What the queries module writes, gathered over all its statements."""
    node_props: dict[frozenset[str], set[str]] = defaultdict(set)
    rel_props: dict[str, set[str]] = defaultdict(set)
    labels: set[str] = set()
    ends: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for name, text in query_strings().items():
        items, created = scan(text)
        for kind, owner, prop in items:
            if kind == "node" and owner:
                node_props[owner].add(prop)
            elif kind == "rel":
                rel_props[owner].add(prop)
            elif kind == "label":
                labels.add(prop)
        for match in re.finditer(r"\b(?:MERGE|CREATE)\s*\(\w*((?::\w+)+)", text):
            labels |= _labels(match.group(1))
        for kind, start, end in created:
            # A bound endpoint may match alternatives such as Reflection|Observation.
            if not start or not end:
                raise SystemExit(f"{name}: cannot determine the endpoints of {kind}")
            ends[kind].update(product(start, end))
    for kind in [k for k in ends if k.startswith("$(")]:
        for relation in ENTITY_RELATIONS:
            ends[relation] |= ends[kind]
        rel_props_dynamic = rel_props.pop(kind, set())
        for relation in ENTITY_RELATIONS:
            rel_props[relation] |= rel_props_dynamic
        del ends[kind]
    return {"node_props": node_props, "rel_props": rel_props, "labels": labels, "ends": ends}


def _mentioned(name: str, source: str) -> bool:
    """Whether the package's code names a property: as a quoted string, a Cypher property
    access or map key, or a keyword argument."""
    pattern = rf"""(["'.]){re.escape(name)}\b|\b{re.escape(name)}\s*[:=]"""
    return re.search(pattern, source) is not None


# --- The model -------------------------------------------------------------------------------


def _noted_in(family: Sequence[str], prop: str, label_notes: dict) -> bool:
    """Whether a note of one of `family`'s labels describes `prop`."""
    return any(prop in label_notes.get(label, {}).get("properties", {}) for label in family)


def _family(label: str) -> tuple[str, ...]:
    """The labels a property set on `label` may be noted under: a statement's, any of the family's."""
    return STATEMENT_FAMILY if label in STATEMENT_FAMILY else (label,)


def _property_rows(where: str, props: dict, source: str, problems: list[str]) -> list[dict]:
    """The rows of a label's or relationship type's noted properties, each checked."""
    rows = []
    for prop, entry in props.items():
        if not _mentioned(prop, source):
            problems.append(f"[{where}.properties] {prop}: the code never names this property")
        for key in ("type", "present", "about"):
            if key not in entry:
                problems.append(f"[{where}.properties] {prop}: no {key}")
        rows.append({"name": prop, "type": entry.get("type", ""), "present": entry.get("present", ""),
                     "always": entry.get("present") == "always", "about": entry.get("about", "")})
    return rows


def _written_by_default(where: str, note: dict, is_written: bool, problems: list[str]) -> bool:
    """A note's `default`, which must be a bool, and true only for what the queries write."""
    default = note.get("default", False)
    if not isinstance(default, bool) or (default and not is_written):
        problems.append(f"[{where}] default: must be true or false, and true only for what the queries write")
    return default is True and is_written


def build() -> dict:
    """The schema as one structure, checked against the notes. Raises SystemExit listing
    every problem."""
    notes = tomllib.loads(NOTES.read_text(encoding="utf-8"))
    label_notes: dict = notes.get("label", {})
    # Reuse the same metadata descriptions on each label that can carry them.
    local = notes.get("local", {}).get("properties", {})
    for label, names in current.LOCAL_PROPERTIES.items():
        if label in label_notes:
            props = label_notes[label].setdefault("properties", {})
            props.update({name: local[name] for name in names if name in local})
    rel_notes: dict = notes.get("relationship", {})
    problems: list[str] = []
    found = written()
    declared = declared_properties()
    source = "\n".join(p.read_text(encoding="utf-8") for p in sorted(SOURCE.rglob("*.py")))
    indexes, constraints = schema_objects()
    labels = schema_labels()
    rel_types = schema_relationship_types()

    for extra in sorted(set(label_notes) - set(labels)):
        problems.append(f"[label.{extra}]: the schema has no such label")
    for extra in sorted(set(rel_notes) - set(rel_types) - {"_entity_relation"}):
        problems.append(f"[relationship.{extra}]: the schema has no such relationship type")
    for label in sorted(found["labels"] - set(labels)):
        problems.append(f"the queries write label {label}, which schema.v1 does not list")
    for kind in sorted(set(found["ends"]) - set(rel_types)):
        problems.append(f"the queries write relationship type {kind}, which schema.v1 does not list")

    # Each property a statement sets goes to the label it is set on; a node with several
    # labels (a Statement that is also a Fact) may hold it under any of them.
    wanted: dict[str, set[str]] = defaultdict(set)
    for owner, props in found["node_props"].items():
        family = tuple(sorted(set(owner) | (set(STATEMENT_FAMILY) if "Statement" in owner else set())))
        for prop in props:
            if not _noted_in(family, prop, label_notes):
                primary = sorted(owner, key=lambda l: (l not in v1.NAMS_LABELS and l != "Statement", l))[0]
                wanted[primary].add(prop)
    for label, props in declared.items():
        if label in labels:
            wanted[label] |= {prop for prop in props if not _noted_in(_family(label), prop, label_notes)}

    out_labels = []
    for label in labels:
        note = label_notes.get(label)
        if note is None:
            problems.append(f"label {label} has no [label.{label}] note")
            continue
        for key in ("about", "written"):
            if key not in note:
                problems.append(f"[label.{label}] has no {key}")
        is_written = label in found["labels"]
        props = note.get("properties", {})
        if not is_written and props:
            problems.append(f"[label.{label}] lists properties, but the queries never write the label")
        for prop in sorted(wanted.get(label, set()) - set(props)):
            problems.append(f"[label.{label}.properties] {prop}: the code writes it and it has no note")
        rows = _property_rows(f"label.{label}", props, source, problems)
        out_labels.append({
            "name": label,
            "about": note.get("about", ""),
            "written": note.get("written", "") if is_written else "",
            "writtenByLibrary": is_written,
            "writtenByDefault": _written_by_default(f"label.{label}", note, is_written, problems),
            "extends": note.get("extends"),
            "properties": rows,
        })

    out_rels = []
    for kind in rel_types:
        note = rel_notes.get(kind)
        dynamic = kind in ENTITY_RELATIONS
        if note is None and dynamic:
            note = rel_notes.get("_entity_relation", {})
        if note is None:
            problems.append(f"relationship type {kind} has no [relationship.{kind}] note")
            continue
        is_written = kind in found["ends"]
        props = note.get("properties", {})
        if not is_written and props:
            problems.append(f"[relationship.{kind}] lists properties, but the queries never write the type")
        missing = (found["rel_props"].get(kind, set()) | declared.get(kind, set())) - set(props)
        for prop in sorted(missing):
            problems.append(f"[relationship.{kind}.properties] {prop}: the code writes it and it has no note")
        rows = _property_rows(f"relationship.{kind}", props, source, problems)
        ends = sorted(found["ends"].get(kind, ()))
        out_rels.append({
            "name": kind,
            "about": note.get("about", ""),
            "written": note.get("written", "") if is_written else "",
            "writtenByLibrary": is_written,
            "writtenByDefault": _written_by_default(f"relationship.{kind}", note, is_written, problems),
            "configurable": dynamic,
            "ends": [{"from": [a], "to": [b]} for a, b in ends],
            "properties": rows,
        })
    for extra in sorted(k for k in rel_notes if k.startswith("_") and k != "_entity_relation"):
        problems.append(f"[relationship.{extra}]: unknown")

    noted = {label["name"]: {p["name"] for p in label["properties"]} for label in out_labels}
    for index in indexes:
        index["writtenByLibrary"] = all(any(p in noted.get(l, set()) for l in _family(index["on"]))
                                        for p in index["properties"]) if index["entity"] == "node" else (
            index["on"] in {r["name"] for r in out_rels if r["writtenByLibrary"]})
    engines = notes.get("engines", {})
    for name in ("relate", "neo4j"):
        engine = engines.get(name, {})
        if not isinstance(engine.get("name"), str) or set(engine) - {"name", "vector", "fulltext"}:
            problems.append(f"[engines.{name}]: needs a name, and only vector and fulltext settings")
    if problems:
        raise SystemExit("graph schema reference:\n  " + "\n  ".join(problems))
    return {
        "schemaVersion": CURRENT_VERSION,
        "embeddingDimensions": MemoryConfig().embedding.dimensions,
        "labels": out_labels,
        "relationshipTypes": out_rels,
        "indexes": indexes,
        "constraints": constraints,
        "entityRelationTypes": list(ENTITY_RELATIONS),
        "engines": engines,
    }


# --- Rendering -------------------------------------------------------------------------------


def cell(text: str) -> str:
    return str(text).replace("|", "\\|")


def anchor(kind: str, name: str) -> str:
    return f"schema-{kind}-" + re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def ends_text(ends: list[dict]) -> str:
    """Pairs of end labels, those with the same set of targets grouped."""
    by_source: dict[str, set[str]] = defaultdict(set)
    for end in ends:
        by_source[" or ".join(f"`{l}`" for l in end["from"]) or "any node"].add(" or ".join(f"`{l}`" for l in end["to"]) or "any node")
    groups: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for source, targets in by_source.items():
        groups[tuple(sorted(targets))].append(source)
    lines = [f"{', '.join(sorted(sources))} → {', '.join(targets)}" for targets, sources in groups.items()]
    return " +\n".join(sorted(lines))


def _names(names: list[str]) -> str:
    quoted = [f"`{name}`" for name in names]
    return ", ".join(quoted[:-1]) + " and " + quoted[-1] if len(quoted) > 1 else "".join(quoted)


def property_table(rows: list[dict]) -> list[str]:
    """A label's or relationship type's properties as an AsciiDoc table."""
    out = ['[cols="3,2,3,6",options="header"]', "|===", "|Property |Type |Present |What it holds", ""]
    for prop in rows:
        out += [f"|`{prop['name']}`", f"|{cell(prop['type'])}", f"|{cell(prop['present'])}", f"|{cell(prop['about'])}", ""]
    return [*out, "|===", ""]


def render(model: dict) -> str:
    out = [
        "// Generated by docs/tools/generate_schema_reference.py from src/neo4j_agent_memory/schema/v1.py and v2.py,",
        "// src/neo4j_agent_memory/queries.py and docs/tools/graph_schema_notes.toml. Do not edit: change those and run the script.",
        "// tag::count[]",
        f":schema-version: {model['schemaVersion']}",
        f":schema-label-count: {len(model['labels'])}",
        f":schema-written-label-count: {sum(1 for l in model['labels'] if l['writtenByLibrary'])}",
        f":schema-relationship-type-count: {len(model['relationshipTypes'])}",
        f":schema-index-count: {len(model['indexes'])}",
        f":schema-constraint-count: {len(model['constraints'])}",
        f":schema-statement-count: {len(model['indexes']) + len(model['constraints'])}",
        f":schema-embedding-dimensions: {model['embeddingDimensions']}",
        f":schema-default-labels: {_names([l['name'] for l in model['labels'] if l['writtenByDefault']])}",
        "// end::count[]",
        "",
    ]

    # Labels at a glance.
    out += ["// tag::labels[]", '[cols="2,5,4",options="header"]', "|===", "|Label |What it is |Written", ""]
    for label in model["labels"]:
        name = f"<<{anchor('label', label['name'])},`{label['name']}`>>" if label["writtenByLibrary"] else f"`{label['name']}`"
        written_text = label["written"] if label["writtenByLibrary"] else "Never: the schema has indexes for it, but this library writes no such node."
        out += [f"|{name}", f"|{cell(label['about'])}", f"|{cell(written_text)}", ""]
    out += ["|===", "// end::labels[]", ""]

    # Properties, one table per label the library writes.
    out += ["// tag::properties[]"]
    for label in model["labels"]:
        if not label["writtenByLibrary"]:
            continue
        out += [f"[#{anchor('label', label['name'])}]", f"=== `{label['name']}`", "", label["about"], ""]
        if label.get("extends"):
            out += [f"A node with this label is also a `{label['extends']}`, and has the properties of `{label['extends']}` as well as these.", ""]
        out += [f"Written: {label['written']}", ""]
        out += property_table(label["properties"]) if label["properties"] else ["No properties of its own.", ""]
    out += ["// end::properties[]", ""]

    # The relationship types as shown: the entity relations the configuration allows are one row,
    # under the first of them.
    relationships = [rel for rel in model["relationshipTypes"]
                     if not rel["configurable"] or rel["name"] == model["entityRelationTypes"][0]]

    # Relationship types.
    out += ["// tag::relationships[]", '[cols="3,4,5,4",options="header"]', "|===",
            "|Type |From → to |What it means |Written", ""]
    for rel in relationships:
        if rel["configurable"]:
            names = ", ".join(f"`{n}`" for n in model["entityRelationTypes"])
            name = f"<<{anchor('rel', 'entity-relations')},{names}>>"
        elif rel["writtenByLibrary"] and rel["properties"]:
            name = f"<<{anchor('rel', rel['name'])},`{rel['name']}`>>"
        else:
            name = f"`{rel['name']}`"
        if not rel["writtenByLibrary"]:
            out += [f"|{name}", "|", f"|{cell(rel['about'])}",
                    "|Never: the schema lists the type, but this library writes no such relationship.", ""]
            continue
        out += [f"|{name}", f"|{ends_text(rel['ends'])}", f"|{cell(rel['about'])}", f"|{cell(rel['written'])}", ""]
    out += ["|===", "// end::relationships[]", ""]

    # Relationship properties.
    out += ["// tag::relationship-properties[]"]
    for rel in relationships:
        if not rel["writtenByLibrary"] or not rel["properties"]:
            continue
        if rel["configurable"]:
            out += [f"[#{anchor('rel', 'entity-relations')}]", "=== Relationships between entities", "", rel["about"], ""]
        else:
            out += [f"[#{anchor('rel', rel['name'])}]", f"=== `{rel['name']}`", "", rel["about"], ""]
        out += property_table(rel["properties"])
    out += ["// end::relationship-properties[]", ""]

    # Indexes.
    def on_text(index: dict) -> str:
        return f"`{index['on']}`" if index["entity"] == "node" else f"`{index['on']}` relationships"

    def written_mark(index: dict) -> str:
        return "" if index["writtenByLibrary"] else " (not written by this library)"

    out += ["// tag::range-indexes[]", '[cols="4,3,4",options="header"]', "|===", "|Name |On |Property", ""]
    for index in (i for i in model["indexes"] if i["type"] == "range"):
        props = ", ".join(f"`{p}`" for p in index["properties"])
        out += [f"|`{index['name']}`", f"|{on_text(index)}", f"|{props}{written_mark(index)}", ""]
    out += ["|===", "// end::range-indexes[]", ""]

    out += ["// tag::fulltext-indexes[]", '[cols="4,3,4",options="header"]', "|===", "|Name |On |Properties", ""]
    for index in (i for i in model["indexes"] if i["type"] == "fulltext"):
        props = ", ".join(f"`{p}`" for p in index["properties"])
        out += [f"|`{index['name']}`", f"|{on_text(index)}", f"|{props}", ""]
    out += ["|===", "// end::fulltext-indexes[]", ""]

    out += ["// tag::vector-indexes[]", '[cols="4,2,2,3,2,2",options="header"]', "|===",
            "|Name |On |Property |Filterable properties |Dimensions |Similarity", ""]
    for index in (i for i in model["indexes"] if i["type"] == "vector"):
        filters = ", ".join(f"`{p}`" for p in index["filters"])
        dims = index["options"].get("vector.dimensions", "")
        out += [f"|`{index['name']}`", f"|{on_text(index)}", f"|`{index['properties'][0]}`{written_mark(index)}",
                f"|{filters}", f"|{dims}", f"|{index['options'].get('vector.similarity_function', '')}", ""]
    out += ["|===", "// end::vector-indexes[]", ""]

    out += ["// tag::constraints[]", '[cols="4,3,4",options="header"]', "|===", "|Name |On |Unique property", ""]
    for constraint in model["constraints"]:
        props = " and ".join(f"`{p}`" for p in constraint["properties"])
        out += [f"|`{constraint['name']}`", f"|`{constraint['on']}`", f"|{props}" + (" together" if len(constraint["properties"]) > 1 else ""), ""]
    out += ["|===", "// end::constraints[]", ""]

    # What each engine reports for the settings the statements leave to it.
    engines = [model["engines"][name] for name in ("relate", "neo4j")]
    out += ["// tag::engine-settings[]", '[cols="2,4,3,3",options="header"]', "|===",
            "|Index type |Setting " + " ".join(f"|{engine['name']}" for engine in engines), ""]
    for kind in ("vector", "fulltext"):
        for key in dict.fromkeys(k for engine in engines for k in engine.get(kind, {})):
            values = [f"`{engine[kind][key]}`" if key in engine.get(kind, {}) else "not reported" for engine in engines]
            out += [f"|{kind}", f"|`{key}`", *(f"|{value}" for value in values), ""]
    out += ["|===", "// end::engine-settings[]"]
    return "\n".join(out) + "\n"


def render_json(model: dict) -> str:
    return json.dumps(model, indent=2, ensure_ascii=False) + "\n"


def _ontology_fields(model: dict, item: dict, entity: str) -> dict:
    """Keep writer guarantees separate from constraints enforced by setup()."""
    properties = {}
    for prop in item["properties"]:
        presence = "Always present." if prop["always"] else f"Present {prop['present']}."
        properties[prop["name"]] = {"type": prop["type"], "description": f"{prop['about']} {presence}"}
    fields = {"description": item["about"]}
    owner = (entity, item["name"])
    constraints = {
        c["name"]: {"type": "UNIQUE", "name": c["name"], "properties": c["properties"]}
        for c in model["constraints"] if (c["entity"], c["on"]) == owner
    }
    indexes = {}
    for index in model["indexes"]:
        if (index["entity"], index["on"]) != owner:
            continue
        kind = index["type"].upper()
        definition = {"type": kind, "name": index["name"], "properties": index["properties"]}
        if entity == "node":
            definition["labels"] = [item["name"]]
        if index["options"]:
            definition["options"] = {"type": kind, **index["options"]}
        if index["filters"]:
            definition["custom"] = {"filterableProperties": index["filters"]}
        indexes[index["name"]] = definition
        # Compatibility indexes can refer to fields the library never writes.
        for name in index["properties"]:
            properties.setdefault(name, {"type": "ANY", "description": "Indexed for hosted service compatibility."})
    if properties:
        fields["properties"] = properties
    if constraints:
        fields["constraints"] = constraints
    if indexes:
        fields["extensions"] = {"indexes": indexes}
    return fields


def ontology(model: dict) -> dict:
    """The shared memory graph in Ontology Graph Spec 1.1.0, supported by the
    pinned Relate package. The model version tracks the store schema."""
    nodes = {}
    for label in model["labels"]:
        labels = {"identifier": label["name"]}
        if label["extends"]:
            labels["implied"] = [label["extends"]]
        nodes[label["name"]] = {"labels": labels, **_ontology_fields(model, label, "node")}

    relationships = {}
    for rel in model["relationshipTypes"]:
        # A relationship definition has one pair of endpoints. Types reserved for
        # compatibility with no library writer have no known ends.
        fields = _ontology_fields(model, rel, "relationship")
        for ends in rel["ends"]:
            source, = ends["from"]
            target, = ends["to"]
            kind = rel["name"]
            relationships[f"{source}_{kind}_{target}"] = {
                "type": kind, "from": {"node": source}, "to": {"node": target}, **fields,
            }

    return {
        "schema": "https://neo4j.com/docs/ontology-graph-spec/1.1.0/schema.json",
        "id": "neo4j-agent-memory",
        "name": "Neo4j Agent Memory",
        "version": str(model["schemaVersion"]),
        "description": (
            "The memory graph shared by Neo4j and Relate, including optional features. "
            "Entity types are values of Entity.type. Entity relationships and vector dimensions "
            "reflect the configuration at initialization. An OntologyRevision holds an agent's extraction schema."
        ),
        "nodes": nodes,
        "relationships": relationships,
    }


def main(argv: list[str]) -> int:
    model = build()
    outputs = {OUT: render(model), JSON_OUT: render_json(model), ONTOLOGY_OUT: render_json(ontology(model))}
    if argv[1:] == ["--check"]:
        stale = [path for path, text in outputs.items() if (path.read_text(encoding="utf-8") if path.exists() else "") != text]
        for path in stale:
            print(f"{path} is stale: run `uv run python docs/tools/generate_schema_reference.py`", file=sys.stderr)
        return 1 if stale else 0
    if argv[1:]:
        print("usage: generate_schema_reference.py [--check]", file=sys.stderr)
        return 2
    for path, text in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
