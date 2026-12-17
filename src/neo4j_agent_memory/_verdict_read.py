"""Verdict history and projections for runs already selected by the caller."""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterable, Sequence

from neo4j_agent_memory._batching import batches
from neo4j_agent_memory._scope_filter import scoped
from neo4j_agent_memory.models import Verdict
from neo4j_agent_memory.queries import VERDICT_HISTORY

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory


def choose(verdicts: Sequence[Verdict]) -> Verdict | None:
    """The records are newest first. A human may deliberately choose cannot_tell."""
    human = next((v for v in verdicts if v.source == "human"), None)
    return human or next((v for v in verdicts if v.value != "cannot_tell"), None)


async def history(memory: Memory, ids: Sequence[str]) -> dict[str, list[Verdict]]:
    """Bulk read for conversation ids already selected through the caller's grants."""
    result: dict[str, list[Verdict]] = {cid: [] for cid in ids}
    for group in batches(ids):
        for row in await memory._read(VERDICT_HISTORY, {"ids": group}):
            result[row["id"]].append(Verdict.from_row(row["verdict"]))
    return result


def verdict_query(field: str) -> str:
    # Same priority as choose(). An inconclusive judge counts as a verdict
    # even if there is no effective verdict.
    value = {"stats": "v.score", "outcome": "v.value",
             "summary": "{value:v.value, score:v.score, source:v.source}",
             "criteria": "{revision:v.criteriaRevisionId, criteria:v.criteria}"}[field]
    count = ", count(v) AS n" if field in ("stats", "summary") else ""
    # Seek the selected conversations first. A single pattern can expand
    # from every verdict for each id in the page.
    return scoped(
        "UNWIND $ids AS id MATCH (c:Conversation {id:id}) WITH DISTINCT c "
        "MATCH (c)-[:HAS_VERDICT]->(v:Verdict) "
        "WITH c, v ORDER BY v.source, v.createdAt DESC, v.id DESC "
        "RETURN c.id AS id, head(collect(CASE WHEN v.source = 'human' OR v.value <> 'cannot_tell' "
        f"THEN {{value:{value}}} END)).value AS effective" + count, exact=True
    )


async def outcomes(memory: Memory, run_ids: Iterable[str]) -> dict[str, str | None]:
    """Include every requested id, even when it has no effective verdict."""
    values: dict[str, str | None] = dict.fromkeys(run_ids)
    for ids in batches(values):
        rows = await memory._read(verdict_query("outcome"), {"ids": ids})
        values.update((row["id"], row["effective"]) for row in rows)
    return values
