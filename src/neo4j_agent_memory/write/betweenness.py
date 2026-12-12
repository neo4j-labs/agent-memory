"""Betweenness for the entities that bridge conversations: an after-pass step of `flush()`,
Neo4j with Graph Data Science only.

"Bridge conversations" is made literal: for each user whose graph moved by
`betweenness.rerun_fraction`, the graph has the user's live entities (not the user's own) and
the user's conversations as nodes, an edge from an entity to each conversation a message of
which mentions it or a tombstone of it, and an edge for each typed relation between two live
entities; undirected and unweighted (GDS reads a weight as a distance). It is projected from
integers (conversations numbered after the entities) and `gds.betweenness.stream` runs, exact
or sampled with a fixed seed, on one thread. Each live entity's score is its centrality
divided by the user's largest entity centrality (0 when that is 0), so scores lie in [0, 1];
one transaction writes `betweenness` on them and clears it from the user's other entities
(ADR 0105). Read by the `betweenness` feature leg.

Imported only while `betweenness.enabled` is on; the `graphdatascience` client is never imported.
"""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.write import analyse
from neo4j_agent_memory.write.communities import relation_types

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory
    from neo4j_agent_memory.write.stage_run import StageRun

BETWEENNESS = "betweenness"
CHUNK = 5000


class BetweennessStep:
    """The runner's view of the step: no model, no embedding; GDS."""

    name = BETWEENNESS
    model = None
    prompt = BETWEENNESS
    calls_model = False
    structured_output = False
    embeds = False
    gds_value = "betweenness.enabled"
    portable_alternative = None

    def __init__(self, memory: Memory) -> None:
        self.config = memory.config.betweenness

    def run_config(self, memory: Memory) -> str:
        c = self.config
        return analyse.fingerprint({"samplingSize": c.sampling_size, "samplingSeed": c.sampling_seed,
                                    "relations": list(memory.config.long_term.allowed_relations)})

    async def run(self, run: StageRun, after: analyse.AfterPass) -> None:
        memory = run.memory
        config = self.run_config(memory)

        async def one(user: str, size: int) -> bool:
            scores = await compute(memory, user, self.config)
            if not await write_betweenness(memory, user, scores, config=config, size=size):
                return False
            run.count("entities", len(scores))
            return True

        await analyse.each_user(run, BETWEENNESS, config, self.config.rerun_fraction, one)


def bridge_graph(entities: Sequence[Mapping[str, Any]], conversations: Sequence[Mapping[str, Any]],
                 relations: Sequence[Mapping[str, Any]]) -> tuple[list[str], list[str], list[list[float]]]:
    """The live entities (sorted, numbered 0..n-1), the conversations (numbered from n) and the
    undirected edge list `[i, j, 1.0]`, `i < j`, each edge once."""
    from neo4j_agent_memory.write.node_similarity import live_map

    live = live_map(entities)
    nodes = sorted(set(live.values()))
    index = {entity: i for i, entity in enumerate(nodes)}
    found = sorted({row["conversationId"] for row in conversations
                    if isinstance(row.get("conversationId"), str) and row["entityId"] in live})
    number = {c: len(nodes) + i for i, c in enumerate(found)}
    edges = set()
    for row in conversations:
        entity = live.get(row["entityId"])
        if entity is not None and row.get("conversationId") in number:
            edges.add((index[entity], number[row["conversationId"]]))
    for row in relations:
        a, b = live.get(row["source"]), live.get(row["target"])
        if a is not None and b is not None and a != b:
            edges.add(tuple(sorted((index[a], index[b]))))
    return nodes, found, [[float(i), float(j), 1.0] for i, j in sorted(edges)]


def scaled(nodes: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Each entity's centrality over the largest entity centrality; 0 for an entity GDS did not
    see (it has no edge), and for every entity when the largest is 0."""
    raw = {nodes[int(row["nodeId"])]: float(row["score"]) for row in rows if 0 <= int(row["nodeId"]) < len(nodes)}
    top = max(raw.values(), default=0.0)
    return {entity: (raw.get(entity, 0.0) / top if top > 0 else 0.0) for entity in nodes}


async def compute(memory: Memory, user: str, config: Any) -> dict[str, float]:
    from neo4j_agent_memory.analytics import projected_edges

    params = {"userId": user, "relationTypes": relation_types(memory)}
    entities = await memory._read(Q.COMMUNITY_GRAPH_ENTITIES, params)
    nodes, _, edges = bridge_graph(entities, await memory._read(Q.BRIDGE_ENTITY_CONVERSATIONS, params),
                                   await memory._read(Q.COMMUNITY_RELATIONS, params))
    if not nodes:
        return {}
    assert set(nodes) <= {row["id"] for row in entities}, "a node reached an entity of another user"
    bounds = memory.config.analytics
    if config.sampling_size is None:
        cypher, values = Q.GdsGraph.BETWEENNESS_STREAM, {}
    else:
        cypher, values = Q.GdsGraph.BETWEENNESS_SAMPLED_STREAM, {"samplingSize": config.sampling_size,
                                                                 "samplingSeed": config.sampling_seed}
    async with projected_edges(memory.store, edges, timeout=bounds.timeout_seconds, grace=bounds.grace_seconds) as graph:
        rows = [] if graph is None else await graph.read(cypher, values)
    return scaled(nodes, rows)


async def write_betweenness(memory: Memory, user: str, scores: Mapping[str, float], *, config: str = "given",
                            size: int = 0) -> bool:
    """One transaction for the user (B.4): the lock, the scores, the clearing of the unscored, the
    record. Also the internal writer the reader's tests use on both backends. False when a
    whole-user forget won the race."""
    memory._writable()
    rows = [{"id": i, "value": round(float(s), 9)} for i, s in sorted(scores.items())]
    digest = hashlib.sha256(json.dumps({"config": config, "rows": rows}, sort_keys=True).encode()).hexdigest()
    ops: list[tuple[str, Mapping[str, Any]]] = [analyse.lock_op(memory, BETWEENNESS, user)]
    for start in range(0, len(rows), CHUNK):
        ops.append((Q.BETWEENNESS_WRITE, {"userId": user, "rows": rows[start:start + CHUNK]}))
    ops.append((Q.BETWEENNESS_CLEAR, {"userId": user, "ids": [row["id"] for row in rows]}))
    ops.append(analyse.record_op(memory, BETWEENNESS, user, config, size, digest))
    return await memory._write_for_user(user, ops)
