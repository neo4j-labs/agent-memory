"""Reconciliation's read side: what reconciliation's links mean to a reader of the context.

A statement is superseded when it has an outgoing `SUPERSEDED_BY` with `closed: true`.
Its replacement is the end of its chain of closed links (at most five hops; with several
ends, the one said last), and it was replaced on the earliest `saidAt` among its direct
closed successors. Unclosed links are recorded for audit and are not read here.

Imported by `context.py` only while `context.statements_superseded` or
`context.instructions_superseded` is not "show", or `context.contradictions` is on.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.scope import Scope

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory

CONTRADICTION = "contradiction"  # a Contradictions line's kind (ADR 0092)
DISAGREES = " It disagrees with: "


@dataclass(frozen=True, slots=True)
class Replaced:
    """A superseded statement: when it was replaced, and the row of what replaced it."""

    replaced_on: datetime | None
    replacement: Mapping[str, Any]

    def mark(self) -> str:
        """What a marked line ends with."""
        return f" (replaced on {self.replaced_on:%Y-%m-%d})" if self.replaced_on else " (replaced)"


def _said(row: Mapping[str, Any]) -> tuple:
    said = row.get("saidAt")
    return (isinstance(said, datetime), said.timestamp() if isinstance(said, datetime) else 0.0, row["id"])


async def superseded(memory: Memory, scope: Scope, ids: Sequence[str]) -> dict[str, Replaced]:
    """For each of `ids` that is superseded, when and by what (one read)."""
    if not ids:
        return {}
    rows = await memory.store.read(Q.STATEMENT_SUPERSESSION, {"userId": scope.params()["userId"], "ids": list(dict.fromkeys(ids))})
    out: dict[str, Replaced] = {}
    for row in rows:
        current = out.get(row["supersededId"])
        if current is None or _said(row) > _said(current.replacement):
            out[row["supersededId"]] = Replaced(row["replacedOn"], row)
    return out


async def contradictions(memory: Memory, scope: Scope, ids: Sequence[str]) -> list[tuple[Mapping[str, Any], Mapping[str, Any]]]:
    """The recorded conflicts touching `ids`, neither side superseded: (earlier row, later row)."""
    if not ids:
        return []
    user = scope.params()["userId"]
    links = await memory.store.read(Q.STATEMENT_CONTRADICTIONS, {"userId": user, "ids": list(dict.fromkeys(ids))})
    if not links:
        return []
    wanted = sorted({x for row in links for x in (row["earlierId"], row["laterId"])})
    rows = {row["id"]: row for row in await memory.store.read(Q.CONTEXT_STATEMENTS_BY_ID, {"userId": user, "ids": wanted})}
    return [(rows[row["earlierId"]], rows[row["laterId"]]) for row in links
            if row["earlierId"] in rows and row["laterId"] in rows]
