"""Structure-aware entity embeddings for resolution: an after-pass step of `flush()`, Neo4j
with Graph Data Science only.

For each user whose graph moved by `resolve.structure_rerun_fraction`, the user's statement,
entity and message graph (`GdsGraph.PROJECT_USER_ANALYSIS`, without `SAME_AS`, so a pending
review edge between two candidates cannot make them alike; with each node's text embedding as a
feature when there is an embedder) is projected, FastRP is streamed for the user's live
entities, and one transaction writes `neighbourhoodEmbedding` on them and clears it from the
user's other entities (ADR 0105). The resolver compares two candidates' vectors
(`resolve_structure`).

Imported only while `resolve.structure` is on; the `graphdatascience` client is never imported.
"""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory._write_batch import WriteOutcome
from neo4j_agent_memory.write import analyse
from neo4j_agent_memory.write.salience import analysis_types

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory
    from neo4j_agent_memory.write.stage_run import StageRun

ENTITY_STRUCTURE = "entity_structure"
CHUNK = 2000
NO_EMBEDDER = "no embedder: the neighbourhood embeddings are computed from the graph alone"


class EntityStructureStep:
    """The runner's view of the step: no model, no embedding call; GDS."""

    name = ENTITY_STRUCTURE
    model = None
    prompt = ENTITY_STRUCTURE
    calls_model = False
    structured_output = False
    embeds = False
    gds_value = "resolve.structure"
    portable_alternative = None

    def __init__(self, memory: Memory) -> None:
        self.config = memory.config.resolve

    def run_config(self, memory: Memory) -> str:
        c = self.config
        return analyse.fingerprint({"dimension": c.structure_dimension, "seed": c.structure_seed,
                                    "ratio": c.structure_property_ratio, "features": memory.embedder is not None,
                                    "relations": list(memory.config.long_term.allowed_relations)})

    async def run(self, run: StageRun, after: analyse.AfterPass) -> None:
        memory = run.memory
        config = self.run_config(memory)
        if memory.embedder is None:
            run.notes.append(NO_EMBEDDER)

        async def one(user: str, size: int) -> WriteOutcome:
            vectors = await compute(memory, user, self.config)
            outcome = await run.write_for_user(user, neighbourhood_ops(memory, user, vectors, config, size))
            if outcome:
                run.count("vectors", len(vectors))
            return outcome

        await analyse.each_user(run, ENTITY_STRUCTURE, config, self.config.structure_rerun_fraction, one)


async def compute(memory: Memory, user: str, config: Any) -> dict[str, list[float]]:
    """The user's live entities' FastRP vectors (id to vector), bounded (`analytics`)."""
    from neo4j_agent_memory.analytics import projected_named

    bounds = memory.config.analytics
    features = memory.embedder is not None
    params: dict[str, Any] = {"userId": user, "types": analysis_types(memory)}
    cypher = Q.GdsGraph.PROJECT_USER_ANALYSIS
    if features:
        cypher = Q.GdsGraph.PROJECT_USER_ANALYSIS_FEATURES
        params["zeros"] = [0.0] * memory.config.embedding.dimensions
    async with projected_named(memory.store, cypher, params, timeout=bounds.timeout_seconds,
                               grace=bounds.grace_seconds) as graph:
        if graph is None:
            return {}
        rows = await graph.read(Q.GdsGraph.ENTITY_STRUCTURE_FASTRP, {
            "userId": user, "dimension": config.structure_dimension, "seed": config.structure_seed,
            "features": ["embedding"] if features else [],
            "propertyRatio": config.structure_property_ratio if features else 0.0})
    return {row["id"]: [float(x) for x in row["embedding"]] for row in rows if row["id"] is not None}


async def write_neighbourhoods(memory: Memory, user: str, vectors: Mapping[str, Sequence[float]], *,
                               config: str = "given", size: int = 0) -> bool:
    """Seed neighbourhood vectors outside a scheduled analysis run."""
    return bool(await memory._write_for_user(user, neighbourhood_ops(memory, user, vectors, config, size)))


def neighbourhood_ops(memory: Memory, user: str, vectors: Mapping[str, Sequence[float]],
                      config: str, size: int) -> list:
    """Replace neighbourhood vectors and analysis evidence together."""
    rows = [{"id": i, "v": [float(x) for x in v]} for i, v in sorted(vectors.items())]
    digest = hashlib.sha256(json.dumps({"config": config, "rows": [[r["id"], [round(x, 6) for x in r["v"]]] for r in rows]},
                                       sort_keys=True).encode()).hexdigest()
    ops: list[tuple[str, Mapping[str, Any]]] = [analyse.lock_op(memory, ENTITY_STRUCTURE, user)]
    for start in range(0, len(rows), CHUNK):
        ops.append((Q.NEIGHBOURHOOD_WRITE, {"userId": user, "rows": rows[start:start + CHUNK]}))
    ops.append((Q.NEIGHBOURHOOD_CLEAR, {"userId": user, "ids": [row["id"] for row in rows]}))
    ops.append(analyse.record_op(memory, ENTITY_STRUCTURE, user, config, size, digest))
    return ops
