"""The salience prior: an after-pass step of `flush()` that writes a score in [0, 1] on each
of a user's messages, statements and live entities, read by `context()`'s `salience` feature
leg.

- `degree` (both backends): how often an item is linked, per label, through tombstones:
  an entity's distinct mentioning messages, distinct statements about it and typed
  relations to other live entities; a statement's restatements, entities and source
  messages; a message's distinct entities and the statements drawn from it. Counted in
  Python from portable reads, scored `ln(1 + links) / ln(1 + L)` with `L` the label's
  largest count for the user.
- `pagerank`, `articlerank` (Neo4j with Graph Data Science): the global rank of each node of
  the user's statement, entity and message graph (typed allowlist, tombstones joined to their
  survivors), normalised per label by its largest score.

No model, no embedding. Imported only while `salience.enabled` is on.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.write import analyse
from neo4j_agent_memory._render import is_user
from neo4j_agent_memory.write.communities import relation_types

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory
    from neo4j_agent_memory.write.stage_run import StageRun

SALIENCE = "salience"
CHUNK = 5000  # rows per write statement
# The relationship types the user's stored graph is projected with, besides the configured
# relation types; SAME_AS, the analytics steps' own outputs and the learn links left out.
ANALYSIS_BASE_TYPES = ("MENTIONS", "ABOUT", "EXTRACTED_FROM")
ANALYSIS_EXTRA_TYPES = ("SUPERSEDED_BY", "RESTATES", "CONTRADICTS", "CHOSE", "REJECTED")


def analysis_types(memory: Memory) -> list[str]:
    return [*ANALYSIS_BASE_TYPES, *relation_types(memory), *ANALYSIS_EXTRA_TYPES]


class SalienceStep:
    """The runner's view of the step: no model, no embedding; GDS for the rank methods."""

    name = SALIENCE
    model = None
    prompt = SALIENCE
    calls_model = False
    structured_output = False
    embeds = False
    portable_alternative = "salience.method to 'degree'"

    def __init__(self, memory: Memory) -> None:
        self.config = memory.config.salience
        self.gds_value = "salience.enabled" if self.config.method in ("pagerank", "articlerank") else None

    def run_config(self, memory: Memory) -> str:
        c = self.config
        values: dict[str, Any] = {"method": c.method, "relations": list(memory.config.long_term.allowed_relations)}
        if c.method != "degree":
            values |= {"damping": c.damping, "iterations": c.iterations}
        return analyse.fingerprint(values)

    async def run(self, run: StageRun, after: analyse.AfterPass) -> None:
        memory = run.memory
        config = self.run_config(memory)

        async def one(user: str, size: int) -> bool:
            if self.config.method == "degree":
                scores = await degree_scores(memory, user)
            else:
                scores = await rank_scores(memory, user, self.config)
            if not await write_scores(memory, user, scores, config, size, fence=run.lease_fence(user)):
                return False
            for label, rows in scores.items():
                run.count(label, len(rows))
            return True

        await analyse.each_user(run, SALIENCE, config, self.config.rerun_fraction, one)


def normalised_log(counts: Mapping[str, int]) -> dict[str, float]:
    """`ln(1 + n) / ln(1 + L)`, L the largest count; 0 for every item when L is 0."""
    top = max(counts.values(), default=0)
    if top <= 0:
        return {item: 0.0 for item in counts}
    scale = math.log1p(top)
    return {item: math.log1p(n) / scale for item, n in counts.items()}


def normalised_max(scores: Mapping[str, float]) -> dict[str, float]:
    top = max(scores.values(), default=0.0)
    return {item: (s / top if top > 0 else 0.0) for item, s in scores.items()}


def degree_links(entities: Sequence[Mapping[str, Any]], mentions: Sequence[Mapping[str, Any]],
                 about: Sequence[Mapping[str, Any]], relations: Sequence[Mapping[str, Any]],
                 statements: Sequence[Mapping[str, Any]], messages: Sequence[Mapping[str, Any]]
                 ) -> dict[str, dict[str, int]]:
    """The `degree` method's link counts per label (`entity`, `statement`, `message`), from the reads."""
    by_id = {row["id"]: row for row in entities}

    def live(entity_id: Any) -> str | None:
        row = by_id.get(entity_id)
        if row is None:
            return None
        target = by_id.get(row["mergedInto"]) if row.get("mergedInto") else row
        if target is None or target.get("mergedInto") or is_user(target):
            return None
        return target["id"]

    entity_messages: dict[str, set[str]] = defaultdict(set)
    message_entities: dict[str, set[str]] = defaultdict(set)
    for row in mentions:
        entity = live(row["entityId"])
        if entity is not None:
            entity_messages[entity].add(row["sourceId"])
            message_entities[row["sourceId"]].add(entity)
    entity_statements: dict[str, set[str]] = defaultdict(set)
    for row in about:
        entity = live(row["entityId"])
        if entity is not None:
            entity_statements[entity].add(row["sourceId"])
    entity_relations: dict[str, int] = defaultdict(int)
    for row in relations:
        a, b = live(row["source"]), live(row["target"])
        if a is not None and b is not None and a != b:
            entity_relations[a] += 1
            entity_relations[b] += 1
    live_entities = sorted(i for i, row in by_id.items() if not row.get("mergedInto") and not is_user(row))
    return {
        "entity": {e: len(entity_messages[e]) + len(entity_statements[e]) + entity_relations[e] for e in live_entities},
        "statement": {row["id"]: int(row["restates"] or 0) + int(row["about"] or 0) + int(row["sources"] or 0)
                      for row in statements},
        "message": {row["id"]: len(message_entities[row["id"]]) + int(row["statements"] or 0) for row in messages},
    }


async def degree_scores(memory: Memory, user: str) -> dict[str, dict[str, float]]:
    params = {"userId": user, "relationTypes": relation_types(memory)}
    if memory.config.agents.enabled:
        if user == "org:":
            links = degree_links(
                await memory._read(Q.COMMUNITY_GRAPH_ENTITIES, params),
                await memory._read(Q.COMMUNITY_MENTION_LINKS, params),
                await memory._read(Q.COMMUNITY_ABOUT_LINKS, params),
                await memory._read(Q.COMMUNITY_RELATIONS, params), [], [])
            return {"entity": normalised_log(links["entity"])}
        rows = await memory._read(Q.SALIENCE_STATEMENT_LINKS, params)
        return {"statement": normalised_log(degree_links([], [], [], [], rows, [])["statement"])}
    links = degree_links(
        await memory._read(Q.COMMUNITY_GRAPH_ENTITIES, params), await memory._read(Q.COMMUNITY_MENTION_LINKS, params),
        await memory._read(Q.COMMUNITY_ABOUT_LINKS, params), await memory._read(Q.COMMUNITY_RELATIONS, params),
        await memory._read(Q.SALIENCE_STATEMENT_LINKS, params), await memory._read(Q.SALIENCE_MESSAGE_STATEMENTS, params))
    return {label: normalised_log(counts) for label, counts in links.items()}


async def rank_scores(memory: Memory, user: str, config: Any) -> dict[str, dict[str, float]]:
    """PageRank or ArticleRank over the user's stored graph, bounded (`analytics`)."""
    from neo4j_agent_memory.analytics import projected_named

    bounds = memory.config.analytics
    cypher = Q.GdsGraph.SALIENCE_PAGERANK if config.method == "pagerank" else Q.GdsGraph.SALIENCE_ARTICLERANK
    raw: dict[str, dict[str, float]] = {"entity": {}, "statement": {}, "message": {}}
    async with projected_named(memory.store, Q.GdsGraph.PROJECT_USER_ANALYSIS,
                               {"userId": user, "types": analysis_types(memory)},
                               timeout=bounds.timeout_seconds, grace=bounds.grace_seconds) as graph:
        if graph is None:
            return raw
        rows = await graph.read(cypher, {"userId": user, "damping": config.damping, "iterations": config.iterations})
    for row in rows:
        if row["mergedInto"] is None and row["id"] is not None:
            raw[row["kind"]][row["id"]] = float(row["score"])
    return {label: normalised_max(scores) for label, scores in raw.items()}


async def write_scores(memory: Memory, user: str, scores: Mapping[str, Mapping[str, float]], config: str,
                       size: int, *, fence=None) -> bool:
    """One transaction for the user: the lock, the scores, the clearing of items no longer
    scored, and the record. False when a whole-user forget won the race."""
    ops: list[tuple[str, Mapping[str, Any]]] = [analyse.lock_op(memory, SALIENCE, user)]
    for label, write, clear in (("message", Q.SALIENCE_WRITE_MESSAGE, Q.SALIENCE_CLEAR_MESSAGE),
                                ("statement", Q.SALIENCE_WRITE_STATEMENT, Q.SALIENCE_CLEAR_STATEMENT),
                                ("entity", Q.SALIENCE_WRITE_ENTITY, Q.SALIENCE_CLEAR_ENTITY)):
        if memory.config.agents.enabled and label != ("entity" if user == "org:" else "statement"):
            continue
        rows = [{"id": i, "salience": round(float(s), 9)} for i, s in sorted(scores.get(label, {}).items())]
        for start in range(0, len(rows), CHUNK):
            ops.append((write, {"userId": user, "rows": rows[start:start + CHUNK]}))
        ops.append((clear, {"userId": user, "ids": [row["id"] for row in rows]}))
    digest = hashlib.sha256(json.dumps({k: sorted(v.items()) for k, v in scores.items()}, sort_keys=True,
                                       default=str).encode()).hexdigest()
    ops.append(analyse.record_op(memory, SALIENCE, user, config, size, digest))
    return bool(await memory._write_for_user(user, ops, fence=fence))
