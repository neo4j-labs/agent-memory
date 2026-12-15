"""Grouping a scope's completed traces into task families for `learn`.

`families_for(memory, traces, config)` is the one seam: `learn.grouping` chooses the
implementation. `"signature"` is the deterministic leader rule below (`by_signature`, also
`families`), which reads nothing from the store. `"gds"` is task-family clustering with Graph
Data Science (DESIGN.md 5.2, `by_gds`), on Neo4j with GDS only; it imports the analytics module only when chosen.

The leader rule. Traces are taken in the order `learn` reads them (`startedAt`,
then conversation, then id). A trace joins the family whose leader (its first
trace) gives the highest `tools + task` among the families that are not full
(`learn.max_group_traces`) and for which the Jaccard overlap of the two traces'
tool sets is at least `learn.tool_overlap` and the cosine of their task
embeddings at least `learn.task_similarity`; ties go to the earlier family.
With no such family it leads a new one. A trace's family depends only on the
traces before it, so adding later traces never moves an earlier one.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Sequence

from neo4j_agent_memory.errors import ConfigError

GDS_NEEDS_EMBEDDER = "learn.grouping 'gds' needs an embedder: it clusters task embeddings"
GDS_LEIDEN_THETA = 0.01  # Leiden's refinement randomness, the communities step's default
GDS_LEIDEN_MAX_LEVELS = 10


@dataclass
class LearnTrace:
    """A completed trace as `learn` reads it: its row, its steps (each with its calls)
    and its tool chain (distinct tool names in the order of their first call).

    `judged_failed` (`learn.judged_outcomes`): the caller left `success` unset and
    the trace's current judged verdict is "failed"; `learn` then treats it as a failed run, and
    `judged_reason` is the judge's reason. Always False with the switch off."""

    id: str
    conversation_id: str | None
    task: str
    embedding: list[float] | None
    success: bool | None
    outcome: str | None
    started_at: Any
    completed_at: Any
    steps: list[dict[str, Any]] = field(default_factory=list)
    judged_failed: bool = False
    judged_reason: str | None = None
    judged_succeeded: bool = False

    @property
    def tool_chain(self) -> list[str]:
        return tool_chain(self.steps)

    @property
    def failed(self) -> bool:
        return self.success is False or (self.success is None and self.judged_failed)  # a recorded outcome wins


def tool_chain(steps: Sequence[dict[str, Any]]) -> list[str]:
    """The distinct tool names of the steps' calls, in the order of their first call."""
    out: dict[str, None] = {}
    for step in steps:
        for call in step.get("toolCalls") or ():
            name = call.get("toolName")
            if isinstance(name, str):
                out.setdefault(name, None)
    return list(out)


@dataclass
class Family:
    traces: list[LearnTrace]

    @property
    def has_success(self) -> bool:
        return any(t.success is True or (t.success is None and t.judged_succeeded) for t in self.traces)

    @property
    def leader(self) -> LearnTrace:
        return self.traces[0]

    @property
    def ids(self) -> list[str]:
        return [t.id for t in self.traces]


def tool_overlap(a: LearnTrace, b: LearnTrace) -> float:
    """Jaccard overlap of the two traces' tool sets: 1 when neither made a call, 0 when only one did."""
    x, y = set(a.tool_chain), set(b.tool_chain)
    if not x and not y:
        return 1.0
    if not x or not y:
        return 0.0
    return len(x & y) / len(x | y)


def task_similarity(a: LearnTrace, b: LearnTrace) -> float:
    """Cosine of the two task embeddings, 0 when either has none."""
    u, v = a.embedding, b.embedding
    if not u or not v or len(u) != len(v):
        return 0.0
    nu, nv = math.sqrt(sum(x * x for x in u)), math.sqrt(sum(x * x for x in v))
    if not nu or not nv:
        return 0.0
    return sum(x * y for x, y in zip(u, v)) / (nu * nv)


def by_signature(traces: Sequence[LearnTrace], config: Any) -> list[Family]:
    """The leader rule (module docstring)."""
    out: list[Family] = []
    for trace in traces:
        best: tuple[float, int] | None = None
        for n, family in enumerate(out):
            if len(family.traces) >= config.max_group_traces:
                continue
            tools = tool_overlap(family.leader, trace)
            task = task_similarity(family.leader, trace)
            if tools < config.tool_overlap or task < config.task_similarity:
                continue
            score = tools + task
            if best is None or score > best[0]:
                best = (score, n)
        if best is None:
            out.append(Family([trace]))
        else:
            out[best[1]].traces.append(trace)
    return out


def families(traces: Sequence[LearnTrace], config: Any) -> list[Family]:
    """The leader rule's families; `"gds"` needs the store and goes through `families_for`."""
    if config.grouping == "gds":
        raise ConfigError("learn.grouping 'gds' reads the store: call families_for(memory, traces, config)")
    return by_signature(traces, config)


async def families_for(memory: Any, traces: Sequence[LearnTrace], config: Any) -> list[Family]:
    """The scope's families, chosen by `learn.grouping`."""
    if config.grouping == "gds":
        return await by_gds(memory, traces, config)
    return by_signature(traces, config)


def gds_edges(traces: Sequence[LearnTrace], knn: Sequence[Any], config: Any) -> list[list[float]]:
    """For each KNN pair (once per unordered pair, integer positions in `traces`), the kept
    edges `[i, j, weight]`, `i < j`. `task` is the cosine of the two task embeddings, computed
    here as `task_similarity` defines it (not GDS's similarity, whose scale differs from the
    cosine's)."""
    pairs = set()
    for row in knn:
        i, j = int(row["node1"]), int(row["node2"])
        if i != j and 0 <= i < len(traces) and 0 <= j < len(traces):
            pairs.add((min(i, j), max(i, j)))
    edges = []
    for i, j in sorted(pairs):
        tools, task = tool_overlap(traces[i], traces[j]), task_similarity(traces[i], traces[j])
        if tools < config.tool_overlap or task < config.task_similarity:
            continue
        weight = config.gds_task_weight * task + config.gds_tool_weight * tools
        if weight > 0:
            edges.append([float(i), float(j), weight])
    return edges


def gds_families(traces: Sequence[LearnTrace], groups: Sequence[Sequence[int]], config: Any) -> list[Family]:
    """Each group's traces in `learn`'s order, cut into consecutive
    families of at most `max_group_traces`; every trace in no group is a family of its own;
    families ordered by their first trace."""
    out: list[list[int]] = []
    grouped = set()
    for members in groups:
        ordered = sorted(set(members))
        grouped.update(ordered)
        for start in range(0, len(ordered), config.max_group_traces):
            out.append(ordered[start:start + config.max_group_traces])
    out += [[i] for i in range(len(traces)) if i not in grouped]
    return [Family([traces[i] for i in members]) for members in sorted(out)]


async def by_gds(memory: Any, traces: Sequence[LearnTrace], config: Any) -> list[Family]:
    """KNN over the traces' task embeddings, edges weighted by task and tool overlap, then
    Leiden, on two projections from parameters, each dropped and bounded (`analytics.timeout_seconds`).
    Nothing of the stored graph is projected and nothing is written. `learn()` has checked
    that the store has Graph Data Science."""
    from neo4j_agent_memory.analytics import projected_edges, projected_named
    from neo4j_agent_memory.queries import GdsGraph

    embedded = [i for i, trace in enumerate(traces) if trace.embedding]
    # KNN needs one length for every vector. The traces of one store share it (setup() refuses
    # another size), but should they not, the most common length is clustered (ties: the longer)
    # and a trace of another length is a family of its own, as `task_similarity` gives it 0.
    lengths = Counter(len(traces[i].embedding or ()) for i in embedded)
    if lengths:
        size = max(lengths, key=lambda n: (lengths[n], n))
        embedded = [i for i in embedded if len(traces[i].embedding or ()) == size]
    if len(embedded) < 2:
        return gds_families(traces, [], config)
    bounds = memory.config.analytics
    rows = [{"s": n, "t": None, "p": {"task": [float(x) for x in traces[i].embedding or ()]}} for n, i in enumerate(embedded)]
    async with projected_named(memory.store, GdsGraph.PROJECT_EDGES_WITH_NODES, {"rows": rows},
                               timeout=bounds.timeout_seconds, grace=bounds.grace_seconds) as graph:
        knn = [] if graph is None else await graph.read(GdsGraph.TASK_KNN, {
            "topK": config.gds_top_k, "cutoff": config.gds_similarity_cutoff, "seed": config.gds_seed})
    chosen = [traces[i] for i in embedded]
    edges = gds_edges(chosen, knn, config)
    groups: dict[int, list[int]] = {}
    async with projected_edges(memory.store, edges, timeout=bounds.timeout_seconds, grace=bounds.grace_seconds) as graph:
        if graph is not None:
            for row in await graph.read(GdsGraph.LEIDEN_STREAM, {"seed": config.gds_seed, "gamma": config.gds_gamma,
                                                                 "theta": GDS_LEIDEN_THETA,
                                                                 "maxLevels": GDS_LEIDEN_MAX_LEVELS}):
                groups.setdefault(int(row["communityId"]), []).append(embedded[int(row["nodeId"])])
    return gds_families(traces, [members for members in groups.values() if len(members) > 1], config)
