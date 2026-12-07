"""One rule for "is this entity the user" (decided 2026-12-06): the stored normalised name
(`normName`) when it is a non-empty string, otherwise the name normalised; `_render.is_user`, used by
`context()`, the community stage and entity linking. Before, each had its own rule; these tests
state exactly which rows each place now decides differently."""

from __future__ import annotations

from neo4j_agent_memory._render import is_user
from neo4j_agent_memory.keys import normalise_name


def _context_before(row):  # by the name only
    return (normalise_name(row.get("name") or ""), str(row.get("type") or "").strip().lower()) == ("user", "person")


def _communities_before(row):  # by normName whenever it was a string, even an empty one
    norm = row.get("normName")
    if not isinstance(norm, str):
        norm = normalise_name(row.get("name") or "")
    return (norm, str(row.get("type") or "").strip().lower()) == ("user", "person")


def _linking_before(row):  # by normName whenever it was truthy, even not a string
    norm = row.get("normName") or normalise_name(row.get("name") or "")
    return (norm, str(row.get("type") or "").strip().lower()) == ("user", "person")


ROWS = {
    # Ordinary rows: the library writes normName as the normalised name.
    "user": {"name": "User", "normName": "user", "type": "Person"},
    "alice": {"name": "Alice", "normName": "alice", "type": "person"},
    "user, not a person": {"name": "user", "normName": "user", "type": "concept"},
    "user, no normName": {"name": " User ", "type": "person"},  # rows read from the fulltext index
    "relation end": {"normName": "user", "type": "person"},  # the community stage's relation ends
    # Rows the library does not write.
    "empty normName": {"name": "User", "normName": "", "type": "person"},
    "normName says user, name does not": {"name": "Alice", "normName": "user", "type": "person"},
    "name says user, normName does not": {"name": "User", "normName": "alice", "type": "person"},
    "normName not a string": {"name": "User", "normName": 5, "type": "person"},
}


def test_the_one_rule():
    assert {name for name, row in ROWS.items() if is_user(row)} == {
        "user", "user, no normName", "relation end", "empty normName", "normName says user, name does not",
        "normName not a string"}


def test_the_rows_each_place_now_decides_differently():
    changed = {
        place: {name for name, row in ROWS.items() if before(row) != is_user(row)}
        for place, before in (("context", _context_before), ("communities", _communities_before),
                              ("linking", _linking_before))
    }
    assert changed == {
        # The context read the name only: a stored normName now decides where it disagrees with the name
        # (or there is no name, which no row the context reads lacks).
        "context": {"relation end", "normName says user, name does not", "name says user, normName does not"},
        # The community stage trusted an empty normName: the name now decides.
        "communities": {"empty normName"},
        # Linking trusted a normName that was not a string: the name now decides.
        "linking": {"normName not a string"},
    }
