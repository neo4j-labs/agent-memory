"""Index searches and graph-assisted retrieval for context assembly."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from neo4j_agent_memory.memory.context_queries import (
    _COMMUNITY_PEERS,
    _ENTITY_SCORES,
    _KEYWORD_COMMUNITIES,
    _MESSAGE_SCORES,
    _VECTOR_COMMUNITIES,
)
from neo4j_agent_memory.memory.context_ranking import RRF_K
from neo4j_agent_memory.memory.context_types import Session

if TYPE_CHECKING:
    from neo4j_agent_memory.memory.context import ContextAssembler

logger = logging.getLogger(__name__)


def deduplicate_threads(
    hits: list[dict[str, Any]], *, limit: int | None = None
) -> list[dict[str, Any]]:
    """Keep at most one community from each parent/child line of descent."""
    chosen: list[dict[str, Any]] = []
    lines_taken: set[str] = set()
    for hit in hits:
        line = {hit["id"], *hit["ancestors"]}
        if hit["id"] in lines_taken or any(c["id"] in line for c in chosen):
            continue
        chosen.append(hit)
        lines_taken.update(line)
        if limit is not None and len(chosen) >= limit:
            break
    return chosen


async def _search(
    self: ContextAssembler, query: str, parameters: dict[str, Any], *, what: str
) -> list[dict[str, Any]]:
    """Run a search over an index that an older database may not have.

    The keyword, summary and community indexes are newer than the rest of
    the schema. A search that fails for want of one is done without.
    """
    try:
        return list(await self._client.execute_read(query, parameters))
    except Exception as exc:  # noqa: BLE001 - a missing index must not fail the context
        logger.warning("Context assembly skipped %s: %s", what, exc)
        return []


async def _message_scores(
    self: ContextAssembler, session: Session, positions: list[int], embedding: list[float]
) -> dict[int, float]:
    """How near each of the given messages is to the question."""
    if not positions:
        return {}
    rows = await self._client.execute_read(
        _MESSAGE_SCORES,
        {"ids": [session.messages[p]["id"] for p in set(positions)], "embedding": embedding},
    )
    return {session.position[r["id"]]: float(r["score"]) for r in rows}


async def _threads(
    self: ContextAssembler,
    session_id: str,
    embedding: list[float],
    words: str,
    limit: int,
) -> list[dict[str, Any]]:
    """The communities nearest the question, at most one per line of descent."""
    hits = await self._search(
        _VECTOR_COMMUNITIES,
        {
            "embedding": embedding,
            "session_id": session_id,
            # The index covers every session, and a session has few communities.
            "fetch": max(limit * 8, 200),
            "limit": max(limit * 4, 12),
        },
        what="vector search over communities",
    )
    if words:
        by_keyword = await self._search(
            _KEYWORD_COMMUNITIES,
            {
                "query": words,
                "session_id": session_id,
                "fetch": max(limit * 8, 200),
                "limit": max(limit * 4, 12),
            },
            what="keyword search over communities",
        )
        if by_keyword:
            fused: dict[str, float] = {}
            rows: dict[str, dict[str, Any]] = {}
            for ranking in (hits, by_keyword):
                for rank, row in enumerate(ranking, start=1):
                    rows.setdefault(row["id"], row)
                    fused[row["id"]] = fused.get(row["id"], 0.0) + 1.0 / (RRF_K + rank)
            hits = sorted(rows.values(), key=lambda r: -fused[r["id"]])
    return deduplicate_threads(hits, limit=limit)


async def _feedback_entities(
    self: ContextAssembler,
    session: Session,
    pairs: list[tuple[int, int]],
    embedding: list[float],
    *,
    limit: int,
    near_match: float,
    exclude: set[str],
    max_share: float = 0.4,
) -> dict[str, float]:
    """The entities the given exchanges mention most, weighted by nearness to the question.

    Entities mentioned in more than ``max_share`` of the conversation are
    left out: they lead everywhere. An entity at ``near_match`` or more
    also brings in the entities of its community, at half its weight.
    """
    count = len(session.messages)
    shown = {p for first, last in pairs for p in range(first, last + 1)}
    counts: dict[str, int] = {}
    for entity_id, entity in session.entities.items():
        mentions = entity["mentions"]
        if entity_id in exclude or not mentions or len(mentions) > max_share * count:
            continue
        hits = len(mentions & shown)
        # An entity that only these exchanges mention leads nowhere new.
        if hits and len(mentions) > hits:
            counts[entity_id] = hits
    candidates = sorted(counts, key=lambda e: (-counts[e], e))[: limit * 3]
    if not candidates:
        return {}
    rows = await self._client.execute_read(
        _ENTITY_SCORES, {"ids": candidates, "embedding": embedding}
    )
    nearness = {r["id"]: float(r["score"]) for r in rows}
    weights = {e: counts[e] * nearness.get(e, 0.5) for e in candidates}
    chosen = dict(sorted(weights.items(), key=lambda kv: (-kv[1], kv[0]))[:limit])
    near = [e for e in chosen if nearness.get(e, 0.0) >= near_match]
    if near:
        rows = await self._client.execute_read(_COMMUNITY_PEERS, {"ids": near})
        for row in rows:
            peer = row["peer"]
            if peer in session.entities and peer not in chosen and peer not in exclude:
                if len(session.entities[peer]["mentions"]) <= max_share * count:
                    chosen[peer] = 0.5 * chosen[row["entity"]]
    return chosen
