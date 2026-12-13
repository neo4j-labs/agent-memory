"""Portable Cypher fragments for public identity on in-place writes.

The caller supplies candidate UUIDs outside any property maps. Compute the
change and capture the old revision before changing any content. The same
statement then updates content and, only for a change, revision metadata.
All expressions here come from the library's query definitions.
"""

from __future__ import annotations

from neo4j_agent_memory.revisions import _CONTENT, _STATEMENTS, archive_statement


def differs(old: str, new: str) -> str:
    """Two nulls agree. An explicit null clearing a property is a change."""
    return f"coalesce({old} <> {new}, ({old} IS NULL) <> ({new} IS NULL))"


def update(
    v: str, kind: str, *, changed: str | None = None, row: bool = False, at: str = "$now",
) -> str:
    """Precede the content SET. A partial map only updates keys it contains."""
    prefix = "row." if row else "$"
    if changed is None:
        props = prefix + "props"
        changed = " OR ".join(
            f"('{prop}' IN keys({props}) AND {differs(f'{v}.{prop}', f'{props}.{prop}')})"
            for prop in _CONTENT[kind]
        )
    archive = archive_statement(v, kind, "mint") if kind in _STATEMENTS else ""
    # The self-dependent SET takes Neo4j's write lock before reading the
    # revision. A concurrent edit must link to the version it actually replaces.
    return (
        f"SET {v}.identifier = coalesce({v}.identifier, {prefix}identifier) "
        f"WITH *, {v}.rev AS previousRev, ({v}.rev IS NULL OR ({changed})) AS mint "
        f"{archive} "
        f"FOREACH (_ IN CASE WHEN mint THEN [1] ELSE [] END | "
        f"SET {v} += coalesce({prefix}stamp, {{}}), {v}.rev = {prefix}rev, {v}.revAt = {at}, "
        f"{v}.parentRevs = CASE WHEN previousRev IS NULL THEN null ELSE [previousRev] END) "
    )


def entity(v: str, *, extract: bool) -> str:
    """Explicit writes replace a description. Extraction fills a missing one."""
    description = f"{v}.description IS NULL" if extract else differs(f"{v}.description", "row.description")
    change = (
        f"(row.description IS NOT NULL AND {description}) OR "
        f"(row.name <> {v}.name AND NOT row.name IN coalesce({v}.aliases, []))"
    )
    return update(v, "Entity", changed=change, row=True)
