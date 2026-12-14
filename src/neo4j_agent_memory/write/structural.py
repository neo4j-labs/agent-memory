"""Structural node embeddings: an after-pass step of `flush()`, Neo4j with Graph Data Science only.

For each user whose graph moved by `structural.rerun_fraction`, the user's statement, entity
and message graph (`GdsGraph.PROJECT_USER_ANALYSIS`, with each node's text embedding as a
feature unless `structural.text_features` is off or there is no embedder) is projected; FastRP,
Node2Vec or HashGNN (`structural.algorithm`) writes a vector per node into the projection; KNN
finds each node's nearest; the vectors and neighbours are streamed out, and one transaction
writes `structEmbedding` on the user's messages, statements and live entities and
`STRUCT_SIMILAR` edges to each node's `structural.neighbours` nearest (ADR 0105). No vector
index: the readers start from nodes and follow the stored edges.

Imported only while `structural.enabled` is on; the `graphdatascience` client is never imported.
"""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory._write_batch import WriteOutcome
from neo4j_agent_memory.queries import primary_label
from neo4j_agent_memory.write import analyse
from neo4j_agent_memory.write.salience import analysis_types

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory
    from neo4j_agent_memory.write.stage_run import StageRun

STRUCTURAL = "structural"
LABELS = ("Message", "Statement", "Entity")
CHUNK = 2000


class StructuralStep:
    """The runner's view of the step: no model, no embedding call; GDS."""

    name = STRUCTURAL
    model = None
    prompt = STRUCTURAL
    calls_model = False
    structured_output = False
    embeds = False
    gds_value = "structural.enabled"
    portable_alternative = None

    def __init__(self, memory: Memory) -> None:
        self.config = memory.config.structural

    def features(self, memory: Memory) -> bool:
        return self.config.text_features and memory.embedder is not None and self.config.algorithm != "node2vec"

    def run_config(self, memory: Memory) -> str:
        c = self.config
        values = {name: getattr(c, name) for name in c.__dataclass_fields__ if name not in ("enabled", "rerun_fraction")}
        values |= {"relations": list(memory.config.long_term.allowed_relations), "features": self.features(memory)}
        return analyse.fingerprint(values)

    async def run(self, run: StageRun, after: analyse.AfterPass) -> None:
        memory = run.memory
        config = self.run_config(memory)
        if self.config.text_features and memory.embedder is None and self.config.algorithm != "node2vec":
            run.notes.append("no embedder: the structural embeddings are computed from the graph alone")

        async def one(user: str, size: int) -> WriteOutcome:
            nodes = 0
            for label in LABELS:
                nodes += int((await memory._read(Q.STRUCT_NODE_COUNT[label], {"userId": user}))[0]["n"])
            too_large = nodes > self.config.max_nodes
            if too_large:
                run.notes.append(f"user {user}: {nodes:,} nodes, above structural.max_nodes")
                vectors, edges = {}, []
            else:
                vectors, edges = await compute(memory, user, self.config, self.features(memory))
            outcome = await run.write_for_user(user, structure_ops(memory, user, vectors, edges, config, size))
            if outcome:
                run.count("users_too_large", int(too_large))
                run.count("vectors", len(vectors))
                run.count("neighbours", len(edges))
            return outcome

        await analyse.each_user(run, STRUCTURAL, config, self.config.rerun_fraction, one)


def _algorithm(config: Any, features: bool) -> tuple[str, dict[str, Any]]:
    if config.algorithm == "node2vec":
        return Q.GdsGraph.STRUCT_NODE2VEC, {"dimension": config.dimension, "walkLength": config.walk_length,
                                             "walksPerNode": config.walks_per_node, "windowSize": config.window_size,
                                             "iterations": config.node2vec_iterations, "seed": config.seed}
    if config.algorithm == "hashgnn":
        common = {"iterations": config.hashgnn_iterations, "density": config.embedding_density,
                  "dimension": config.dimension, "binarize": config.binarize_dimension, "seed": config.seed}
        return (Q.GdsGraph.STRUCT_HASHGNN if features else Q.GdsGraph.STRUCT_HASHGNN_GENERATED), common
    return Q.GdsGraph.STRUCT_FASTRP, {
        "dimension": config.dimension, "iterationWeights": [float(w) for w in config.iteration_weights],
        "features": ["embedding"] if features else [], "propertyRatio": config.property_ratio if features else 0.0,
        "normalizationStrength": config.normalization_strength, "seed": config.seed}


async def compute(memory: Memory, user: str, config: Any, features: bool
                  ) -> tuple[dict[str, tuple[str, list[float]]], list[tuple[str, str, str, str, float]]]:
    """The user's vectors (id to label and vector) and neighbour edges (a, label, b, label, score)."""
    from neo4j_agent_memory.analytics import projected_named

    bounds = memory.config.analytics
    params: dict[str, Any] = {"userId": user, "types": analysis_types(memory)}
    cypher = Q.GdsGraph.PROJECT_USER_ANALYSIS
    if features:
        cypher = Q.GdsGraph.PROJECT_USER_ANALYSIS_FEATURES
        params["zeros"] = [0.0] * memory.config.embedding.dimensions
    algorithm, values = _algorithm(config, features)
    async with projected_named(memory.store, cypher, params, timeout=bounds.timeout_seconds,
                               grace=bounds.grace_seconds) as graph:
        if graph is None:
            return {}, []
        await graph.read(algorithm, values)
        knn = await graph.read(Q.GdsGraph.STRUCT_KNN, {"userId": user, "k": config.neighbours,
                                                       "cutoff": config.similarity_cutoff, "seed": config.seed})
        streamed = await graph.read(Q.GdsGraph.STRUCT_VECTORS, {"userId": user})
    vectors = {row["id"]: (primary_label(row["labels"]), [float(x) for x in row["v"]]) for row in streamed}
    edges = [(row["a"], primary_label(row["aLabels"]), row["b"], primary_label(row["bLabels"]), float(row["similarity"]))
             for row in knn if row["a"] in vectors and row["b"] in vectors and row["a"] != row["b"]]
    return vectors, sorted(edges)


def _labelled(label: str) -> str:
    return label if label in LABELS else "Statement"  # Fact, Preference and Decision are statements


async def write_structure(memory: Memory, user: str, vectors: Mapping[str, tuple[str, Sequence[float]]],
                          edges: Sequence[tuple[str, str, str, str, float]], *, config: str = "given",
                          size: int = 0) -> bool:
    """Seed a structural result outside a scheduled analysis run."""
    return bool(await memory._write_for_user(user, structure_ops(memory, user, vectors, edges, config, size)))


def structure_ops(memory: Memory, user: str, vectors: Mapping[str, tuple[str, Sequence[float]]],
                  edges: Sequence[tuple[str, str, str, str, float]], config: str, size: int) -> list:
    """Replace structural vectors, edges and analysis evidence together."""
    digest = hashlib.sha256(json.dumps({"config": config, "nodes": sorted(vectors), "edges": len(edges)},
                                       sort_keys=True).encode()).hexdigest()
    ops: list[tuple[str, Mapping[str, Any]]] = [analyse.lock_op(memory, STRUCTURAL, user)]
    ops += [(Q.STRUCT_EDGES_DELETE[label], {"userId": user}) for label in LABELS]
    for label in LABELS:
        rows = [{"id": i, "v": [float(x) for x in v]} for i, (l, v) in sorted(vectors.items()) if _labelled(l) == label]
        for start in range(0, len(rows), CHUNK):
            ops.append((Q.STRUCT_VECTORS_WRITE[label], {"userId": user, "rows": rows[start:start + CHUNK]}))
        ops.append((Q.STRUCT_VECTORS_CLEAR[label], {"userId": user, "ids": [row["id"] for row in rows]}))
    by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for a, a_label, b, b_label, score in edges:
        by_pair.setdefault((_labelled(a_label), _labelled(b_label)), []).append({"a": a, "b": b, "score": score})
    for pair, rows in sorted(by_pair.items()):
        for start in range(0, len(rows), CHUNK):
            ops.append((Q.STRUCT_EDGES_WRITE[pair], {"userId": user, "rows": rows[start:start + CHUNK], "runHash": digest}))
    ops.append(analyse.record_op(memory, STRUCTURAL, user, config, size, digest))
    return ops
