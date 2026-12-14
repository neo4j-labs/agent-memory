"""Node similarity for duplicate detection: an after-pass step of `flush()`, Neo4j with Graph
Data Science only.

For each user whose graph changed since the step last ran, a bipartite graph is built in Python
from the communities step's reads (`COMMUNITY_*`): each live entity of the user other than
the user's own (label `E`) to its contexts (label `C`): each message that mentions it or a tombstone of it, each statement about
it or a tombstone, and each live entity it has a typed relation with (a context node of its own).
It is projected from integers, `gds.nodeSimilarity.stream` (Jaccard, one thread) gives entity
pairs, and the pairs of one lower-cased type that no decision has settled (the resolver's own
rule for its candidate pairs) are handed, best first, to `resolve_structure` through
`AfterPass.pairs`, which decides them by the cascade's rule. Nothing is written but the
step's analysis record: a pair is offered, never merged on similarity alone.

Imported only while `resolve.node_similarity` is on; the `graphdatascience` client is never imported.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping, Sequence

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.write import analyse
from neo4j_agent_memory._render import is_user
from neo4j_agent_memory.write.communities import relation_types

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory
    from neo4j_agent_memory.write.stage_run import StageRun

NODE_SIMILARITY = "node_similarity"


class NodeSimilarityStep:
    """The runner's view of the step: no model, no embedding; GDS."""

    name = NODE_SIMILARITY
    model = None
    prompt = NODE_SIMILARITY
    calls_model = False
    structured_output = False
    embeds = False
    gds_value = "resolve.node_similarity"
    portable_alternative = None

    def __init__(self, memory: Memory) -> None:
        self.config = memory.config.resolve

    def run_config(self, memory: Memory) -> str:
        c = self.config
        return analyse.fingerprint({"cutoff": c.node_similarity_cutoff, "topK": c.node_similarity_top_k,
                                    "degreeCutoff": c.node_similarity_degree_cutoff, "pairs": c.structure_pairs,
                                    "relations": list(memory.config.long_term.allowed_relations)})

    async def run(self, run: StageRun, after: analyse.AfterPass) -> None:
        memory = run.memory
        config = self.run_config(memory)

        async def one(user: str, size: int) -> analyse.AnalysisResult:
            pairs = await offered_pairs(memory, user, self.config)
            after.pairs[user] = pairs  # the record is written by resolve_structure, after its decisions
            after.pairs_config = config
            run.count("pairs", len(pairs))
            return analyse.AnalysisResult.PREPARED

        # Decisions must not lag: any change of the graph runs the user again.
        await analyse.each_user(run, NODE_SIMILARITY, config, 0.0, one)


def live_map(entities: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """Each of the user's entity ids to its live, non-user survivor (itself when live)."""
    by_id = {row["id"]: row for row in entities}
    out: dict[str, str] = {}
    for entity_id, row in by_id.items():
        target = by_id.get(row["mergedInto"]) if row.get("mergedInto") else row
        if target is None or target.get("mergedInto") or is_user(target):
            continue
        out[entity_id] = target["id"]
    return out


def bipartite(entities: Sequence[Mapping[str, Any]], mentions: Sequence[Mapping[str, Any]],
              about: Sequence[Mapping[str, Any]], relations: Sequence[Mapping[str, Any]]
              ) -> tuple[list[str], list[list[int]]]:
    """The entity nodes (live, non-user, sorted; numbered 0..n-1) and the edges `[entity, context]`,
    the contexts numbered from n in the order of their keys."""
    live = live_map(entities)
    contexts: dict[str, set[tuple[str, str]]] = {}
    for kind, links in (("m", mentions), ("s", about)):
        for row in links:
            entity = live.get(row["entityId"])
            if entity is not None:
                contexts.setdefault(entity, set()).add((kind, row["sourceId"]))
    for row in relations:
        a, b = live.get(row["source"]), live.get(row["target"])
        if a is not None and b is not None and a != b:
            contexts.setdefault(a, set()).add(("e", b))
            contexts.setdefault(b, set()).add(("e", a))
    nodes = sorted(contexts)
    keys = sorted({key for found in contexts.values() for key in found})
    number = {key: len(nodes) + i for i, key in enumerate(keys)}
    edges = sorted([i, number[key]] for i, entity in enumerate(nodes) for key in contexts[entity])
    return nodes, edges


def decided(links: Sequence[Mapping[str, Any]], live: Mapping[str, str]) -> set[frozenset[str]]:
    """The pairs of live entities a decision settled: a confirmed or rejected
    `SAME_AS`, or a pending one carrying a judge's verdict, between them or their tombstones."""
    from neo4j_agent_memory.write.resolve import _judged

    out: set[frozenset[str]] = set()
    for row in links:
        if row["status"] in ("confirmed", "rejected") or (row["status"] == "pending" and _judged(row["evidence"])):
            a, b = live.get(row["a"]), live.get(row["b"])
            if a is not None and b is not None and a != b:
                out.add(frozenset((a, b)))
    return out


async def offered_pairs(memory: Memory, user: str, config: Any) -> list[tuple[str, str, dict[str, Any]]]:
    """The user's pairs for resolve_structure: (smaller id, larger id, {"method": "node_similarity",
    "score": Jaccard}), by similarity descending, then ids, at most `resolve.structure_pairs`."""
    from neo4j_agent_memory.analytics import projected_named

    params = {"userId": user, "relationTypes": relation_types(memory)}
    entities = await memory._read(Q.COMMUNITY_GRAPH_ENTITIES, params)
    nodes, edges = bipartite(entities, await memory._read(Q.COMMUNITY_MENTION_LINKS, params),
                             await memory._read(Q.COMMUNITY_ABOUT_LINKS, params),
                             await memory._read(Q.COMMUNITY_RELATIONS, params))
    if len(nodes) < 2 or not edges:
        return []
    assert set(nodes) <= {row["id"] for row in entities}, "a pair reached an entity of another user"
    bounds = memory.config.analytics
    async with projected_named(memory.store, Q.GdsGraph.PROJECT_BIPARTITE, {"edges": edges},
                               timeout=bounds.timeout_seconds, grace=bounds.grace_seconds) as graph:
        rows = [] if graph is None else await graph.read(Q.GdsGraph.NODE_SIMILARITY_STREAM, {
            "topK": config.node_similarity_top_k, "cutoff": config.node_similarity_cutoff,
            "degreeCutoff": config.node_similarity_degree_cutoff})
    kinds = {row["id"]: str(row.get("type") or "").strip().lower() for row in entities}
    settled = decided(await memory._read(Q.USER_SAME_AS_LINKS, {"userId": user}), live_map(entities))
    best: dict[tuple[str, str], float] = {}
    for row in rows:
        i, j = int(row["node1"]), int(row["node2"])
        if not (0 <= i < len(nodes) and 0 <= j < len(nodes)) or i == j:
            continue
        a, b = sorted((nodes[i], nodes[j]))
        if kinds.get(a) != kinds.get(b) or not kinds.get(a) or frozenset((a, b)) in settled:
            continue
        best[(a, b)] = max(best.get((a, b), 0.0), float(row["similarity"]))
    chosen = sorted(best, key=lambda pair: (-best[pair], pair))[:config.structure_pairs]
    return [(a, b, {"method": "node_similarity", "score": round(best[(a, b)], 6)}) for a, b in chosen]
