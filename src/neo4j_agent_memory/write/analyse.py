"""The steps `flush()` runs after the window stages, in their fixed order.

    entity_structure, node_similarity, resolve_structure   (write/entity_structure.py,
                                                            write/node_similarity.py, write/resolve_structure.py)
    communities, community_summaries                       (write/communities.py)
    salience                                                (write/salience.py)
    structural, path_embeddings                             (write/structural.py, write/path_embeddings.py)
    link_prediction, betweenness                            (write/link_prediction.py, write/betweenness.py)
    retention                                               (write/retention.py)

`after_pass_steps(memory)` gives the steps the configuration enables, in that order, and
imports a step's module only when its value is on. `preflight` runs once before anything
else is read or written: Graph Data Science is detected when a step needs it (a
`ConfigError` naming the first such value without it), projections named `nam-*` older than
`analytics.stale_projection_seconds` are dropped, and each step's own check runs.

Every after-pass step runs per user and keeps one analysis record per user and step
(`PipelineMeta` with id `analysis:<step>:<userId>`, workspaceId '', ADR 0105). Its `MERGE`
opens every write batch of the step for that user, so it is also the write lock between
two processes (the `(id, workspaceId)` uniqueness constraint of schema version 1 makes the
second wait), and its last statement records what the run was computed from. A user is
computed again when it has no record, its values changed, or its graph's size `S` moved
by the step's `rerun_fraction`.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Mapping, Sequence

from neo4j_agent_memory.write.llm import UserForgotten
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory._write_batch import Op
from neo4j_agent_memory.errors import AnalyticsUnavailableError, ConfigError, ProcessingError
from neo4j_agent_memory.models import StageReport
from neo4j_agent_memory.schema.v1 import ANALYSIS_ID_PREFIX
from neo4j_agent_memory.write.discovery import FlushSelection

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory
    from neo4j_agent_memory.write.stage_run import StageRun


# The after-pass steps in run order.
ORDER = ("entity_structure", "node_similarity", "resolve_structure", "communities", "community_summaries",
         "salience", "structural", "path_embeddings", "link_prediction", "betweenness",
         "retention")  # last: it reads salience


@dataclass
class AfterPass:
    """What the steps of one flush hand on: the users the `communities` step ran, and the
    candidate pairs per user `node_similarity` hands to `resolve_structure`."""

    users_run: set[str] = field(default_factory=set)
    pairs: dict[str, list[tuple[str, str, dict]]] = field(default_factory=dict)
    pairs_config: str = ""  # node_similarity's fingerprint, for the record resolve_structure writes for it


def after_pass_steps(memory: Memory) -> list[Any]:
    """The steps the configuration enables, in ORDER."""
    config = memory.config
    steps: list[Any] = []
    resolve = config.resolve
    if resolve.enabled and resolve.structure:
        from neo4j_agent_memory.write.entity_structure import EntityStructureStep

        steps.append(EntityStructureStep(memory))
    if resolve.enabled and resolve.node_similarity:
        from neo4j_agent_memory.write.node_similarity import NodeSimilarityStep

        steps.append(NodeSimilarityStep(memory))
    if resolve.enabled and (resolve.structure or resolve.clusters or resolve.node_similarity):
        from neo4j_agent_memory.write.resolve_structure import ResolveStructureStep

        steps.append(ResolveStructureStep(memory))
    if config.communities.enabled or config.communities.summaries:
        from neo4j_agent_memory.write import communities

        steps += communities.after_pass_steps(memory)
    if config.salience.enabled:
        from neo4j_agent_memory.write.salience import SalienceStep

        steps.append(SalienceStep(memory))
    if config.structural.enabled:
        from neo4j_agent_memory.write.structural import StructuralStep

        steps.append(StructuralStep(memory))
    if config.path_embeddings.enabled:
        from neo4j_agent_memory.write.path_embeddings import PathEmbeddingsStep

        steps.append(PathEmbeddingsStep(memory))
    if config.link_prediction.enabled:
        from neo4j_agent_memory.write.link_prediction import LinkPredictionStep

        steps.append(LinkPredictionStep(memory))
    if config.betweenness.enabled:
        from neo4j_agent_memory.write.betweenness import BetweennessStep

        steps.append(BetweennessStep(memory))
    if config.retention.enabled:
        from neo4j_agent_memory.write.retention import RetentionStep

        steps.append(RetentionStep(memory))
    names = [s.name for s in steps]
    if names != sorted(names, key=ORDER.index):
        raise RuntimeError(f"analysis steps are out of order: {names}")
    return steps


def check_entities(step: str, nodes: Sequence[str], entities: Sequence[Mapping[str, Any]], *,
                   message: str = "an edge reached an entity of another user") -> None:
    """Reject a graph containing any entity outside the rows read for this user."""
    if not set(nodes) <= {row["id"] for row in entities}:
        raise ProcessingError._for_stage(step, message)


def needs_gds(step: Any) -> str | None:
    """The value that makes `step` need Graph Data Science, or None."""
    if step.name == "communities":
        return "communities.enabled"
    return getattr(step, "gds_value", None)


async def preflight(memory: Memory, steps: Sequence[Any]) -> None:
    """Checks that read the store, before anything else is read or written."""
    from neo4j_agent_memory.analytics import GdsAnalytics, sweep_stale_projections

    gds = [(step, value) for step in steps if (value := needs_gds(step))]
    if gds:
        bounds = memory.config.analytics
        analytics = await GdsAnalytics.detect(memory.store, timeout=bounds.timeout_seconds, grace=bounds.grace_seconds)
        if not analytics.available:
            step, value = gds[0]
            alternative = getattr(step, "portable_alternative", None)
            tail = (f"; set {alternative}, which runs on every store" if alternative else
                    "; communities.summaries and the context's community values need no GDS and read communities "
                    "already written" if value == "communities.enabled" else "")
            raise ConfigError(
                f"{value} needs Graph Data Science, and this store has none ({analytics.reason}). "
                f"Run it on Neo4j with the GDS plugin, or switch it off{tail}."
            ) from AnalyticsUnavailableError(analytics.reason or "no Graph Data Science")
        await sweep_stale_projections(memory.store, bounds.stale_projection_seconds, timeout=bounds.timeout_seconds,
                                      grace=bounds.grace_seconds)
    for step in steps:
        check = getattr(step, "check_store", None)
        if callable(check):
            await check(memory)


async def run_after_pass(memory: Memory, steps: Sequence[Any], semaphore: asyncio.Semaphore,
                         selection: FlushSelection | None = None,
                         budget: Any = None) -> list[StageReport]:
    """Run the after-pass steps for every user, or only a scoped flush's user.

    The same AfterPass hands on communities and node-similarity results to their consumers;
    per-step currentness is still decided by each selected user's own analysis record.
    With a `FlushBudget`, no step starts once a ceiling is reached: its report says so.
    """
    from neo4j_agent_memory.write.stage_run import StageRun

    after = AfterPass()
    reports = []
    for step in steps:
        target = memory
        selected = selection
        if memory.config.agents.enabled and step.name != "retention":
            from neo4j_agent_memory.write.space_graph import SpaceGraph

            target = SpaceGraph(memory)
            selected = FlushSelection()
        run = StageRun(target, step, semaphore, selected, budget)
        if not run.checkpoint():
            reports.append(run.report())
            break
        started = memory._timer()
        # The community steps run through communities.py's own functions.
        if step.name in ("communities", "community_summaries"):
            from neo4j_agent_memory.write import communities

            await (communities._communities if step.name == "communities" else communities._summaries)(run, after)
        else:
            await step.run(run, after)
        reports.append(run.report(started=started))
    return reports


# --- Analysis records, sizes and the lock -------------------------------------------------------


def record_id(step: str, user: str) -> str:
    return f"{ANALYSIS_ID_PREFIX}{step}:{user}"


def fingerprint(values: Mapping[str, Any]) -> str:
    """A hash of the step's own values; a change runs every user again."""
    return hashlib.sha256(json.dumps(values, sort_keys=True, default=str).encode()).hexdigest()[:32]


def lock_op(memory: Memory, step: str, user: str) -> tuple[str, Mapping[str, Any]]:
    """The first statement of every write batch of `step` for `user`."""
    return Q.ANALYSIS_LOCK, {"recordId": record_id(step, user), "step": step, "userId": user, "now": memory._now()}


def record_op(memory: Memory, step: str, user: str, config: str, size: int, digest: str) -> tuple[str, Mapping[str, Any]]:
    """The last statement of the batch: what the run was computed from."""
    return Q.ANALYSIS_RECORD_WRITE, {"recordId": record_id(step, user), "runConfig": config, "runSize": size,
                                     "runHash": digest, "now": memory._now()}


async def user_sizes(memory: Memory, selection: FlushSelection | None = None) -> dict[str, int]:
    """`S` for every selected user: messages, statements, live entities, MENTIONS, ABOUT, typed
    relations, RESTATES and SAME_AS, read once for all of them."""
    from neo4j_agent_memory.write.communities import relation_types

    if memory.config.agents.enabled:
        return {r["userId"]: sum(int(r[k] or 0) for k in ("live", "mentions", "about", "relations"))
                for r in await memory._read(Q.COMMUNITY_USER_SIZES, {"relationTypes": relation_types(memory)})}
    selection = selection or FlushSelection()
    params = selection.params()
    sizes: dict[str, int] = {}

    def add(user: Any, n: Any) -> None:
        if isinstance(user, str):
            sizes[user] = sizes.get(user, 0) + int(n or 0)

    community = selection.query(Q.COMMUNITY_USER_SIZES, Q.COMMUNITY_USER_SIZES_IN_SCOPE)
    for row in await memory._read(community, selection.params({"relationTypes": relation_types(memory)})):
        add(row["userId"], int(row["live"] or 0) + int(row["mentions"] or 0) + int(row["about"] or 0)
            + int(row["relations"] or 0))
    messages = selection.query(Q.ANALYSIS_MESSAGE_COUNTS, Q.ANALYSIS_MESSAGE_COUNTS_IN_SCOPE)
    for row in await memory._read(messages, params):
        add(row["userId"], row["messages"])
    statements = selection.query(Q.ANALYSIS_STATEMENT_COUNTS, Q.ANALYSIS_STATEMENT_COUNTS_IN_SCOPE)
    for row in await memory._read(statements, params):
        add(row["userId"], int(row["statements"] or 0) + int(row["restates"] or 0))
    same_as = selection.query(Q.ANALYSIS_SAME_AS_COUNTS, Q.ANALYSIS_SAME_AS_COUNTS_IN_SCOPE)
    for row in await memory._read(same_as, params):
        add(row["userId"], row["sameAs"])
    return sizes


async def records(memory: Memory, step: str, selection: FlushSelection | None = None) -> dict[str, dict[str, Any]]:
    selection = selection or FlushSelection()
    if selection.scope is not None:
        rows = await memory._read(
            Q.ANALYSIS_RECORD, {"step": step, "recordId": record_id(step, selection.scope.user_id)})
    else:
        rows = await memory._read(Q.ANALYSIS_RECORDS, {"step": step})
    return {row["userId"]: row for row in rows if isinstance(row["userId"], str)}


def is_current(record: Mapping[str, Any] | None, config: str, size: int, fraction: float) -> bool:
    """The rerun rule: the user's record was computed with these values from a graph of about this size."""
    if record is None or record.get("runConfig") != config or not isinstance(record.get("runSize"), int):
        return False
    return abs(size - record["runSize"]) < max(1, fraction * record["runSize"])


@dataclass(frozen=True)
class AnalysisWrite:
    ops: Sequence[Op]
    counts: Mapping[str, int]


@dataclass(frozen=True)
class PreparedAnalysis:
    counts: Mapping[str, int]


AnalysisWork = AnalysisWrite | PreparedAnalysis


async def each_user(run: StageRun, step: str, config: str, fraction: float,
                    body: Callable[[str, int], Awaitable[AnalysisWork]]) -> None:
    """Prepare and commit one user's analysis, or count inputs prepared for a downstream step.
    One user's failure (a GDS timeout among them) is recorded and leaves it as it was; the others
    go on, and `flush()` raises `ProcessingError` at the end (ADR 0076)."""
    memory = run.memory
    try:
        async with asyncio.TaskGroup() as group:
            users = group.create_task(user_sizes(memory, run.selection))
            existing = group.create_task(records(memory, step, run.selection))
            agents = None
            if memory.config.agents.enabled and step in ("salience", "structural"):
                agents = group.create_task(memory._read(Q.ANALYSIS_AGENT_SIZES, {}))
    except ExceptionGroup as errors:
        # All sibling reads have finished. Keep the original store exception.
        raise errors.exceptions[0] from None
    sizes = users.result()
    if agents is not None:
        sizes.update({r["space"]: r["size"] for r in agents.result()})
    known = existing.result()
    for user in run.selection.users(sizes):
        if not run.checkpoint():
            break
        try:
            if is_current(known.get(user), config, sizes[user], fraction):
                run.count("users_current")
                continue
            record = await run.claim_user(user)
            if record is None:
                continue
            if is_current(record, config, sizes[user], fraction):
                run.count("users_current")
                continue
            with run.user_work(user):
                work = await body(user, sizes[user])
                if isinstance(work, AnalysisWrite) and not await run.write_for_user(user, work.ops):
                    continue
            for label, count in work.counts.items():
                run.count(label, count)
            run.windows += 1
            run.count("users_run")
        except UserForgotten:
            run.drop("the user is being forgotten")
        except Exception as error:  # noqa: BLE001 - one user's failure leaves it as it was; the others go on
            run.fail_user(user, error)
