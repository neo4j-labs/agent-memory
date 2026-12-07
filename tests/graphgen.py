"""Synthetic per-user memory graphs, in the shape spike S3 used.

Statements clustered by topic, entities (a tenth as many), one message per
statement, and ABOUT, EXTRACTED_FROM and RELATED_TO edges. Used by the
PageRank and analytics tests and by spikes/o7_relate_pagerank/run.py.
"""

from __future__ import annotations

import numpy as np

from neo4j_agent_memory.stores.base import GraphStore


def batches(rows: list, size: int):
    for start in range(0, len(rows), size):
        yield rows[start : start + size]


async def load_user(store: GraphStore, user: str, statements: int, rng: np.random.Generator) -> dict[str, int]:
    topics = max(5, statements // 100)
    entities = max(20, statements // 10)
    statement_topic = rng.integers(0, topics, size=statements)
    entity_topic = rng.integers(0, topics, size=entities)
    by_topic = {t: np.flatnonzero(entity_topic == t) for t in range(topics)}

    for chunk in batches([{"id": f"{user}-s{i}", "topic": int(statement_topic[i])} for i in range(statements)], 2000):
        await store.write(
            "UNWIND $rows AS row CREATE (:Statement:Fact {id: row.id, userId: $user, topic: row.topic})", {"rows": chunk, "user": user}
        )
    for label, prefix, n in (("Entity", "e", entities), ("Message", "m", statements)):
        for chunk in batches([f"{user}-{prefix}{i}" for i in range(n)], 2000):
            await store.write(f"UNWIND $ids AS id CREATE (:{label} {{id: id, userId: $user}})", {"ids": chunk, "user": user})

    edges: dict[tuple[str, str, str], list[dict]] = {("ABOUT", "Statement", "Entity"): [], ("EXTRACTED_FROM", "Statement", "Message"): [], ("RELATED_TO", "Entity", "Entity"): []}
    for i in range(statements):
        pool = by_topic[int(statement_topic[i])]
        pool = pool if len(pool) else np.arange(entities)
        for entity in rng.choice(pool, size=min(2, len(pool)), replace=False):
            edges[("ABOUT", "Statement", "Entity")].append({"s": f"{user}-s{i}", "t": f"{user}-e{int(entity)}"})
        edges[("EXTRACTED_FROM", "Statement", "Message")].append({"s": f"{user}-s{i}", "t": f"{user}-m{i}"})
    for e in range(entities):
        pool = by_topic[int(entity_topic[e])]
        for other in rng.choice(pool, size=min(3, len(pool)), replace=False):
            if int(other) != e:
                edges[("RELATED_TO", "Entity", "Entity")].append({"s": f"{user}-e{e}", "t": f"{user}-e{int(other)}"})
    total = 0
    for (rel, source, target), rows in edges.items():
        for chunk in batches(rows, 4000):
            await store.write(
                f"UNWIND $rows AS row MATCH (s:{source} {{id: row.s}}), (t:{target} {{id: row.t}}) CREATE (s)-[:{rel}]->(t)", {"rows": chunk}
            )
        total += len(rows)
    return {"statements": statements, "entities": entities, "messages": statements, "relationships": total}


async def create_indexes(store: GraphStore) -> None:
    for label in ("Statement", "Entity", "Message"):
        await store.write(f"CREATE INDEX idx_{label.lower()}_id IF NOT EXISTS FOR (n:{label}) ON (n.id)", {})
        await store.write(f"CREATE INDEX idx_{label.lower()}_user IF NOT EXISTS FOR (n:{label}) ON (n.userId)", {})
