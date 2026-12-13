"""What every schema version is declared with: the kinds of index and constraint, one declared
object (`SchemaObject`) that renders its own statements, and the names and statements of a
version's objects. A version module (`v1.py`, `v2.py`) holds only its own declarations.

This module imports nothing of the package.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import assert_never

# Every vector index the core creates compares embeddings by cosine similarity.
VECTOR_SIMILARITY = "cosine"

SCOPED_VECTOR_INDEX_TEMPLATE = (
    "CREATE VECTOR INDEX %s IF NOT EXISTS FOR (%s) ON (%s)%s "
    "OPTIONS {indexConfig: {`vector.dimensions`: %d, `vector.similarity_function`: '" + VECTOR_SIMILARITY + "'}}"
)


class SchemaKind(StrEnum):
    """What a SchemaObject is: a range, fulltext or vector index, or a uniqueness constraint."""

    RANGE = "range"
    FULLTEXT = "fulltext"
    VECTOR = "vector"
    UNIQUE = "unique"


@dataclass(frozen=True)
class SchemaObject:
    """One index or constraint of the schema.

    `label` is the node label, or the relationship type when `relationship`.
    `properties` are the properties indexed (one, for RANGE and VECTOR),
    covered (FULLTEXT) or unique together (UNIQUE). `filters` are a VECTOR
    index's filterable properties. `variable` is the pattern variable the
    statement uses, kept so that the statements are exactly NAMS's.
    """

    name: str
    kind: SchemaKind
    label: str
    properties: tuple[str, ...]
    variable: str
    relationship: bool = False
    filters: tuple[str, ...] = ()

    @property
    def constraint(self) -> bool:
        return self.kind == SchemaKind.UNIQUE

    def options(self, dimensions: int | None = None) -> dict[str, int | str]:
        """The index's configuration: a VECTOR index's size and similarity, none for the others."""
        if self.kind != SchemaKind.VECTOR:
            return {}
        if dimensions is None:
            raise ValueError(f"vector index {self.name} needs the embedding dimensions")
        return {"vector.dimensions": dimensions, "vector.similarity_function": VECTOR_SIMILARITY}

    def statement(self, dimensions: int | None = None) -> str:
        """The `CREATE ... IF NOT EXISTS` statement; a VECTOR index needs `dimensions`."""
        v = self.variable
        on = f"()-[{v}:{self.label}]-()" if self.relationship else f"({v}:{self.label})"
        props = [f"{v}.{p}" for p in self.properties]
        match self.kind:
            case SchemaKind.RANGE:
                return f"CREATE INDEX {self.name} IF NOT EXISTS FOR {on} ON ({props[0]})"
            case SchemaKind.FULLTEXT:
                return f"CREATE FULLTEXT INDEX {self.name} IF NOT EXISTS FOR {on} ON EACH [{', '.join(props)}]"
            case SchemaKind.UNIQUE:
                unique = props[0] if len(props) == 1 else f"({', '.join(props)})"
                return f"CREATE CONSTRAINT {self.name} IF NOT EXISTS FOR {on} REQUIRE {unique} IS UNIQUE"
            case SchemaKind.VECTOR:
                size = self.options(dimensions)["vector.dimensions"]
                filters = ", ".join(f"{v}.{f}" for f in self.filters)
                clause = f" WITH [{filters}]" if filters else ""
                return SCOPED_VECTOR_INDEX_TEMPLATE % (self.name, f"{v}:{self.label}", props[0], clause, size)
            case unhandled:
                assert_never(unhandled)

    def drop_statement(self) -> str:
        """The `DROP ... IF EXISTS` statement."""
        return f"DROP {'CONSTRAINT' if self.constraint else 'INDEX'} {self.name} IF EXISTS"


def index_names(objects: tuple[SchemaObject, ...]) -> frozenset[str]:
    """The names of the indexes among `objects` (a constraint's own index is not one)."""
    return frozenset(o.name for o in objects if not o.constraint)


def constraint_names(objects: tuple[SchemaObject, ...]) -> frozenset[str]:
    return frozenset(o.name for o in objects if o.constraint)


def statements_of(objects: tuple[SchemaObject, ...], dimensions: int) -> tuple[str, ...]:
    """Each object's statement, in order, its vector indexes sized to `dimensions`."""
    return tuple(o.statement(dimensions) for o in objects)


# How many rows one write of a migration step's backfill changes.
BACKFILL_BATCH = 10_000


def through_id(path: str, position: str) -> str:
    """Cypher expression shared by the path writer and the schema migration."""
    return f"{path}.id + ':' + toString({position})"


def grounding_id(source: str, target: str, role: str = "''") -> str:
    """Distinguish parallel roles and ids reused across endpoint labels.

    Lengths delimit caller-supplied ids, including those containing colons.
    Statement sublabels are never part of the key. Use the same expression
    when checking a backfill, writing it and linking a newly created item.
    """
    def endpoint(node: str) -> str:
        return (f"CASE WHEN {node}:Statement THEN 'Statement' ELSE labels({node})[0] END + ':' + "
                f"toString(size({node}.id)) + ':' + {node}.id + ':'")

    return f"{endpoint(source)} + {endpoint(target)} + coalesce({role}, '')"
