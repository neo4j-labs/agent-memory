"""Path embeddings: an after-pass step of `flush()` that samples chains of a user's entities,
writes each out as text from the entities' names and types and the relations between them, embeds it through the core's
embedder (stage `path_embeddings`, metered and cached like every embedding), and stores it as
an `EntityPath` linked to its entities by `THROUGH` (ADR 0105). Read by `context()`'s `path`
leg, which follows the paths through the entities a query names to the turns behind them.

- `random_walk` (Neo4j with Graph Data Science): weighted random walks over the communities
  step's entity edge list (typed relations and co-mentions, tombstones read through), seeded, one thread.
- `shortest` (both backends): for the strongest related or co-mentioned pairs, the shortest
  chain of typed relations between them, in portable Cypher (`queries.connecting_paths`).

At most `max_paths` paths per user and `max_per_entity` through one entity. No message's
words enter a path's text. Imported only while `path_embeddings.enabled` is on.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory._quote import cut
from neo4j_agent_memory.errors import ConfigError
from neo4j_agent_memory.keys import derived_id
from neo4j_agent_memory.schema.v1 import NAMS_FALLBACK_RELATION
from neo4j_agent_memory.write import analyse
from neo4j_agent_memory.write.communities import build_graph, relation_types

if TYPE_CHECKING:
    from neo4j_agent_memory.config import PathEmbeddingsConfig
    from neo4j_agent_memory.memory import Memory
    from neo4j_agent_memory.write.stage_run import StageRun

PATH_EMBEDDINGS = "path_embeddings"
SHORTEST_BATCH = 100


class PathEmbeddingsStep:
    """The runner's view of the step: it embeds, calls no chat model; GDS for `random_walk`."""

    name = PATH_EMBEDDINGS
    model = None
    prompt = PATH_EMBEDDINGS
    calls_model = False
    structured_output = False
    embeds = True
    portable_alternative = "path_embeddings.method to 'shortest'"

    def __init__(self, memory: Memory) -> None:
        self.config = memory.config.path_embeddings
        self.gds_value = "path_embeddings.enabled" if self.config.method == "random_walk" else None

    def check(self, memory: Memory) -> None:
        if memory.embedder is None:
            raise ConfigError("path_embeddings.enabled needs an embedder: the paths are embedded and searched by the "
                              "query's embedding")

    def run_config(self, memory: Memory) -> str:
        c, w = self.config, memory.config.communities
        values: dict[str, Any] = {"method": c.method, "max_paths": c.max_paths, "max_per_entity": c.max_per_entity,
                                  "text_chars": c.text_chars, "relations": list(memory.config.long_term.allowed_relations),
                                  "weights": [w.relation_weight, w.mention_weight, w.statement_weight, w.max_mentions],
                                  "embedding": memory.config.embedding.model}
        values |= ({"walks": c.walks_per_entity, "length": c.walk_length, "seed": c.seed} if c.method == "random_walk"
                   else {"max_hops": c.max_hops})
        return analyse.fingerprint(values)

    async def run(self, run: StageRun, after: analyse.AfterPass) -> None:
        memory = run.memory
        config = self.run_config(memory)

        async def one(user: str, size: int) -> bool:
            result = await user_paths(run, user, self.config, config, size)
            if result is None:
                return False
            written, embedded = result
            run.count("paths", written)
            run.count("embedded", embedded)
            return True

        await analyse.each_user(run, PATH_EMBEDDINGS, config, self.config.rerun_fraction, one)


def simple(walk: Sequence[str]) -> tuple[str, ...]:
    """A walk cut at its first repeated entity, oriented so its first id is the smaller."""
    seen: list[str] = []
    for entity in walk:
        if entity in seen:
            break
        seen.append(entity)
    path = tuple(seen)
    return path if not path or path[0] <= path[-1] else tuple(reversed(path))


def choose(paths: Sequence[tuple[str, ...]], weights: Mapping[tuple[str, str], float], max_paths: int,
           max_per_entity: int) -> list[tuple[tuple[str, ...], float]]:
    """Strongest first (sum of step weights), then shorter, then ids, within both bounds."""
    def weight(path: tuple[str, ...]) -> float:
        return sum(weights.get((min(a, b), max(a, b)), 0.0) for a, b in zip(path, path[1:]))

    kept: list[tuple[tuple[str, ...], float]] = []
    through: dict[str, int] = {}
    for path in sorted(set(paths), key=lambda p: (-weight(p), len(p), p)):
        if len(kept) >= max_paths:
            break
        if len(path) < 2 or any(through.get(e, 0) >= max_per_entity for e in path):
            continue
        kept.append((path, weight(path)))
        for e in path:
            through[e] = through.get(e, 0) + 1
    return kept


def path_text(path: Sequence[str], entities: Mapping[str, Mapping[str, Any]],
              relations: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]], limit: int) -> str:
    """`Ana (person) LIVES_IN Lisbon (location); Lisbon is mentioned with Alfama flat (location).`"""
    named: set[str] = set()

    def name(entity_id: str) -> str:
        row = entities.get(entity_id, {})
        text = str(row.get("name") or "")
        if entity_id not in named:
            named.add(entity_id)
            kind = str(row.get("type") or "").strip().lower()
            text = f"{text} ({kind})" if kind else text
        return text

    clauses = []
    for a, b in zip(path, path[1:]):
        found = sorted(relations.get((min(a, b), max(a, b)), ()), key=_recent)
        if found:
            row = found[0]
            kind = (row["predicate"] or "").upper() if row["type"] == NAMS_FALLBACK_RELATION and row["predicate"] else row["type"]
            start, end = (row["source"], row["target"])
            first, second = (start, end) if start == a else (end, start)
            left, right = name(first), name(second)
            clauses.append(f"{left} {kind} {right}" if start == first else f"{right} {kind} {left}")
        else:
            clauses.append(f"{name(a)} is mentioned with {name(b)}")
    text = "; ".join(clauses) + "."
    return cut(text, limit, within=True)


def _recent(row: Mapping[str, Any]) -> tuple:
    seen = row.get("lastSeenAt")
    stamp = seen.timestamp() if hasattr(seen, "timestamp") else None
    return (stamp is None, -(stamp or 0.0), row["type"])


async def user_paths(run: StageRun, user: str, config: PathEmbeddingsConfig, fingerprint: str, size: int) -> tuple[int, int] | None:
    """Sample, choose, write out, embed and write one user's paths. Returns (paths, embedded),
    or None when a whole-user forget won the write race."""
    memory = run.memory
    params = {"userId": user, "relationTypes": relation_types(memory)}
    entities, mentions, about, relations = await asyncio.gather(*(memory._read(query, params) for query in (
        Q.COMMUNITY_GRAPH_ENTITIES, Q.COMMUNITY_MENTION_LINKS, Q.COMMUNITY_ABOUT_LINKS, Q.COMMUNITY_RELATIONS,
    )))
    nodes, edges = build_graph(entities, mentions, about, relations, memory.config.communities)
    assert set(nodes) <= {row["id"] for row in entities}, "an edge reached an entity of another user"
    weights = {(nodes[int(i)], nodes[int(j)]): float(w) for i, j, w in edges}
    if config.method == "random_walk":
        sampled = await _walks(memory, nodes, edges, config)
    else:
        sampled = await _shortest(memory, user, weights, config)
    chosen = choose([p for p in (simple(walk) for walk in sampled) if len(p) >= 2], weights, config.max_paths,
                    config.max_per_entity)
    ids = sorted({e for path, _ in chosen for e in path})
    names = {row["id"]: row for row in await memory._read(Q.PATH_ENTITY_NAMES, {"userId": user, "ids": ids})} if ids else {}
    by_pair: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    live = {row["id"] for row in entities if not row.get("mergedInto")}
    for row in relations:
        if row["source"] in live and row["target"] in live:
            a, b = row["source"], row["target"]
            by_pair.setdefault((min(a, b), max(a, b)), []).append(row)
    stored = {row["id"]: row for row in await memory._read(Q.PATHS_STORED, {"userId": user})}
    rows: list[dict[str, Any]] = []
    for path, weight in chosen:
        text = path_text(path, names, by_pair, config.text_chars)
        rows.append({"id": derived_id("entity-path", user, config.method, *path), "method": config.method, "text": text,
                     "textHash": hashlib.sha256(text.encode()).hexdigest(), "length": len(path),
                     "entityIds": list(path), "weight": round(weight, 9)})
    fresh = [row for row in rows if (stored.get(row["id"]) or {}).get("textHash") != row["textHash"]
             or (stored.get(row["id"]) or {}).get("embedding") is None]
    vectors = await run.embed([row["text"] for row in fresh])
    for row, vector in zip(fresh, vectors):
        row["embedding"] = vector
    for row in rows:
        if "embedding" not in row:
            row["embedding"] = stored[row["id"]]["embedding"]
    digest = hashlib.sha256(json.dumps({"config": fingerprint, "paths": [(r["id"], r["textHash"]) for r in rows]},
                                       sort_keys=True).encode()).hexdigest()
    unchanged = sorted(stored) == sorted(r["id"] for r in rows) and not fresh
    ops: list[tuple[str, Mapping[str, Any]]] = [analyse.lock_op(memory, PATH_EMBEDDINGS, user)]
    if not unchanged:
        ops.append((Q.PATHS_PRUNE, {"userId": user, "keep": [r["id"] for r in rows]}))
        if rows:
            ops.append((Q.PATHS_WRITE, {"userId": user, "paths": rows, "runHash": digest, "now": memory._now()}))
    ops.append(analyse.record_op(memory, PATH_EMBEDDINGS, user, fingerprint, size, digest))
    if not await memory._write_for_user(user, ops):
        return None
    return len(rows), len(fresh)


async def _walks(memory: Memory, nodes: Sequence[str], edges: Sequence[Sequence[float]], config: PathEmbeddingsConfig) -> list[list[str]]:
    from neo4j_agent_memory.analytics import projected_edges

    bounds = memory.config.analytics
    walks: list[list[str]] = []
    async with projected_edges(memory.store, edges, timeout=bounds.timeout_seconds, grace=bounds.grace_seconds) as graph:
        if graph is None:
            return walks
        for row in await graph.read(Q.GdsGraph.PATH_WALKS, {"walkLength": config.walk_length,
                                                            "walksPerNode": config.walks_per_entity, "seed": config.seed}):
            walks.append([nodes[int(i)] for i in row["nodeIds"]])
    return walks


async def _shortest(memory: Memory, user: str, weights: Mapping[tuple[str, str], float], config: PathEmbeddingsConfig) -> list[list[str]]:
    pairs = [list(pair) for pair in sorted(weights, key=lambda p: (-weights[p], p))[:config.max_paths]]
    found: list[list[str]] = []
    cypher = Q.connecting_paths(config.max_hops)
    for start in range(0, len(pairs), SHORTEST_BATCH):
        rows = await memory._read(cypher, {"pairs": pairs[start:start + SHORTEST_BATCH], "userId": user,
                                           "relationTypes": relation_types(memory), "pool": 1})
        found += [[node["id"] for node in row["nodes"]] for row in rows]
    return found
