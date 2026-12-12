"""Link prediction for relations extraction missed: an after-pass step of `flush()`, Neo4j
with Graph Data Science only.

For each user whose graph moved by `link_prediction.rerun_fraction`, the communities step's
entity edge list (relations, co-mentions and co-statements, tombstones read through, the user's own entity left
out, with that step's weights) is projected from integers; FastRP gives each entity a vector from
structure alone, and KNN its most alike. A pair is kept when the two share at least
`min_common` neighbours, have no typed relation between them, and no `SAME_AS` of any status
between them or their tombstones; at most `max_per_entity` per entity and `max_suggestions`
per user, best first. One transaction replaces the user's `SUGGESTED_RELATION` edges (ADR 0105).

A suggested relation is never a fact: its type is not a relation type, so no reader of
relations sees it; only `context()`'s spreading leg steps over it, with `context.spread_suggested`.

Imported only while `link_prediction.enabled` is on; the `graphdatascience` client is never imported.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.keys import derived_id
from neo4j_agent_memory.write import analyse
from neo4j_agent_memory.write.communities import build_graph, relation_types

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory
    from neo4j_agent_memory.write.stage_run import StageRun

LINK_PREDICTION = "link_prediction"


class LinkPredictionStep:
    """The runner's view of the step: no model, no embedding; GDS."""

    name = LINK_PREDICTION
    model = None
    prompt = LINK_PREDICTION
    calls_model = False
    structured_output = False
    embeds = False
    gds_value = "link_prediction.enabled"
    portable_alternative = None

    def __init__(self, memory: Memory) -> None:
        self.config = memory.config.link_prediction

    def run_config(self, memory: Memory) -> str:
        c = self.config
        values = {name: getattr(c, name) for name in c.__dataclass_fields__ if name not in ("enabled", "rerun_fraction")}
        w = memory.config.communities
        values |= {"relations": list(memory.config.long_term.allowed_relations), "weights": [
            w.relation_weight, w.mention_weight, w.statement_weight, w.max_mentions]}
        return analyse.fingerprint(values)

    async def run(self, run: StageRun, after: analyse.AfterPass) -> None:
        memory = run.memory
        config = self.run_config(memory)

        async def one(user: str, size: int) -> bool:
            rows = await suggestions(memory, user, self.config)
            if not await write_suggestions(memory, user, rows, config=config, size=size):
                return False
            run.count("suggestions", len(rows))
            return True

        await analyse.each_user(run, LINK_PREDICTION, config, self.config.rerun_fraction, one)


def choose(nodes: Sequence[str], edges: Sequence[Sequence[float]], knn: Sequence[Mapping[str, Any]],
           related: set[frozenset[str]], same_as: set[frozenset[str]], config: Any) -> list[dict[str, Any]]:
    """A.3, steps 4 and 5, over KNN's rows (integer node ids): the kept pairs, best first."""
    neighbours: dict[int, set[int]] = defaultdict(set)
    for i, j, _ in edges:
        neighbours[int(i)].add(int(j))
        neighbours[int(j)].add(int(i))
    best: dict[tuple[str, str], tuple[float, int]] = {}
    for row in knn:
        i, j = int(row["node1"]), int(row["node2"])
        if i == j or not (0 <= i < len(nodes) and 0 <= j < len(nodes)):
            continue
        a, b = sorted((nodes[i], nodes[j]))
        pair = frozenset((a, b))
        common = len(neighbours[i] & neighbours[j])
        if common < config.min_common or pair in related or pair in same_as:
            continue
        similarity = float(row["similarity"])
        if similarity > best.get((a, b), (-1.0, 0))[0]:
            best[(a, b)] = (similarity, common)
    kept: list[dict[str, Any]] = []
    per: dict[str, int] = defaultdict(int)
    for (a, b) in sorted(best, key=lambda pair: (-best[pair][0], pair)):
        if len(kept) >= config.max_suggestions:
            break
        if per[a] >= config.max_per_entity or per[b] >= config.max_per_entity:
            continue
        per[a] += 1
        per[b] += 1
        kept.append({"a": a, "b": b, "score": round(best[(a, b)][0], 6), "common": best[(a, b)][1]})
    return kept


async def suggestions(memory: Memory, user: str, config: Any) -> list[dict[str, Any]]:
    """The user's suggested relations, with their ids, computed through GDS (bounded by `analytics`)."""
    from neo4j_agent_memory.analytics import projected_edges
    from neo4j_agent_memory.write.node_similarity import live_map

    params = {"userId": user, "relationTypes": relation_types(memory)}
    entities = await memory._read(Q.COMMUNITY_GRAPH_ENTITIES, params)
    relations = await memory._read(Q.COMMUNITY_RELATIONS, params)
    nodes, edges = build_graph(entities, await memory._read(Q.COMMUNITY_MENTION_LINKS, params),
                               await memory._read(Q.COMMUNITY_ABOUT_LINKS, params), relations, memory.config.communities)
    if len(nodes) < 2:
        return []
    assert set(nodes) <= {row["id"] for row in entities}, "an edge reached an entity of another user"
    live = live_map(entities)
    related = {frozenset((live[r["source"]], live[r["target"]])) for r in relations
               if r["source"] in live and r["target"] in live}
    same_as = {frozenset((live[r["a"]], live[r["b"]])) for r in await memory._read(Q.USER_SAME_AS_LINKS, {"userId": user})
               if r["a"] in live and r["b"] in live}
    bounds = memory.config.analytics
    async with projected_edges(memory.store, edges, timeout=bounds.timeout_seconds, grace=bounds.grace_seconds) as graph:
        if graph is None:
            return []
        await graph.read(Q.GdsGraph.LINK_FASTRP, {"dimension": config.dimension, "seed": config.seed})
        knn = await graph.read(Q.GdsGraph.LINK_KNN, {"topK": config.top_k, "cutoff": config.similarity_cutoff,
                                                     "seed": config.seed})
    rows = choose(nodes, edges, knn, related, same_as, config)
    return [{**row, "id": derived_id("suggested-relation", user, row["a"], row["b"])} for row in rows]


async def write_suggestions(memory: Memory, user: str, rows: Sequence[Mapping[str, Any]], *, config: str = "given",
                            size: int = 0) -> bool:
    """One transaction for the user (A.4): the lock, the user's suggestions replaced, the record.
    Also the internal writer the readers' tests use on both backends. False when a whole-user
    forget won the race."""
    memory._writable()
    rows = [{"common": 0, "score": 0.0, **r, "id": r.get("id") or derived_id("suggested-relation", user, r["a"], r["b"])}
            for r in rows]
    digest = hashlib.sha256(json.dumps({"config": config, "rows": [dict(r) for r in rows]}, sort_keys=True,
                                       default=str).encode()).hexdigest()
    ops: list[tuple[str, Mapping[str, Any]]] = [analyse.lock_op(memory, LINK_PREDICTION, user),
                                                (Q.SUGGESTIONS_DELETE, {"userId": user})]
    if rows:
        ops.append((Q.SUGGESTIONS_WRITE, {"userId": user, "rows": [dict(r) for r in rows], "runHash": digest,
                                          "now": memory._now()}))
    ops.append(analyse.record_op(memory, LINK_PREDICTION, user, config, size, digest))
    return await memory._write_for_user(user, ops)
