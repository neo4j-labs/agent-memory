"""Graph analytics connection (DESIGN.md section 5.2). No algorithms yet.

`GdsAnalytics` talks to the Graph Data Science plugin through the store's own
connection (`CALL gds.*`). The `graphdatascience`
client is never imported here. A job gets a filtered Cypher projection of one
user's subgraph, runs against it, and the projection is dropped afterwards,
whether the job succeeded or not.

    analytics = await GdsAnalytics.detect(store)
    result = await analytics.run(AnalyticsJob("pagerank", body), scope)
"""

from __future__ import annotations

import asyncio
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Awaitable, Callable, Mapping, Protocol, Sequence, runtime_checkable

from neo4j_agent_memory.errors import AnalyticsUnavailableError, NotFoundError
from neo4j_agent_memory.queries import Gds
from neo4j_agent_memory.scope import Scope
from neo4j_agent_memory.stores.base import GraphStore

CAPABILITY_GDS = "gds"
DEFAULT_GRACE = 5.0
DROP_AFTER_TIMEOUT = 10.0  # the bound on the drop that follows a projection's timeout


class GdsTimeout(AnalyticsUnavailableError):
    """A GDS statement passed its bound."""


def _timed_out(error: BaseException) -> bool:
    code = str(getattr(error, "code", "") or "")
    if code.startswith("Neo.ClientError.Transaction.TransactionTimedOut") or "TransactionTerminated" in code:
        return True
    return code == "Neo.ClientError.Procedure.ProcedureCallFailed" and "terminat" in str(error).lower()


async def gds_read(store: GraphStore, cypher: str, params: Mapping[str, Any], *, timeout: float | None = None,
                   grace: float = DEFAULT_GRACE) -> list[dict[str, Any]]:
    """Run one GDS statement, bounded: the server ends the transaction at `timeout` (through the
    store's private `_read_bounded`, which Neo4jStore and wrappers that forward it have), and the
    client gives up `grace` seconds later. Either raises `GdsTimeout`. With `timeout` None it is
    `store.read`, unbounded."""
    if timeout is None:
        return await store.read(cypher, params)
    bounded = getattr(store, "_read_bounded", None)
    call = bounded(cypher, params, timeout) if callable(bounded) else store.read(cypher, params)
    try:
        return await asyncio.wait_for(call, timeout + grace)
    except asyncio.TimeoutError:
        raise GdsTimeout(f"the GDS call timed out after {timeout:g} s: {cypher[:80]}") from None
    except Exception as error:
        if _timed_out(error):
            raise GdsTimeout(f"the GDS call timed out after {timeout:g} s: {cypher[:80]}") from error
        raise


async def gds_write(store: GraphStore, cypher: str, params: Mapping[str, Any], *, timeout: float | None = None,
                    grace: float = DEFAULT_GRACE) -> None:
    """Run one GDS statement for its effect, bounded as `gds_read` is: through the store's private
    `_write_bounded` when it has one (Neo4jStore), and abandoned by the client `grace` seconds
    after `timeout`. With `timeout` None it is `store.write`, unbounded."""
    if timeout is None:
        await store.write(cypher, params)
        return
    bounded = getattr(store, "_write_bounded", None)
    call = bounded(cypher, params, timeout) if callable(bounded) else store.write(cypher, params)
    try:
        await asyncio.wait_for(call, timeout + grace)
    except asyncio.TimeoutError:
        raise GdsTimeout(f"the GDS call timed out after {timeout:g} s: {cypher[:80]}") from None
    except Exception as error:
        if _timed_out(error):
            raise GdsTimeout(f"the GDS call timed out after {timeout:g} s: {cypher[:80]}") from error
        raise


async def _drop(store: GraphStore, name: str, timeout: float | None, grace: float, failing: bool) -> None:
    """Drop a projection, bounded; a failure is never raised over the error that caused it."""
    try:
        await gds_read(store, Gds.DROP, {"name": name}, timeout=timeout, grace=grace)
    except Exception:
        if not failing:
            raise


async def sweep_stale_projections(store: GraphStore, age: float, *, timeout: float | None = None,
                                  grace: float = DEFAULT_GRACE) -> list[str]:
    """Drop the `nam-*` projections older than `age` seconds; the names dropped."""
    from neo4j_agent_memory.queries import GdsGraph

    dropped = []
    for row in await gds_read(store, GdsGraph.STALE_PROJECTIONS, {"age": float(age)}, timeout=timeout, grace=grace):
        try:
            await gds_read(store, Gds.DROP, {"name": row["graphName"]}, timeout=timeout, grace=grace)
            dropped.append(row["graphName"])
        except Exception:  # noqa: BLE001 - another process may have dropped it first
            continue
    return dropped


@dataclass(frozen=True, slots=True)
class ProjectedGraph:
    """One user's projection, as seen by a running job."""

    name: str
    node_count: int
    relationship_count: int
    store: GraphStore = field(repr=False)
    timeout: float | None = None  # the bound on each statement; None: unbounded
    grace: float = DEFAULT_GRACE

    async def read(self, cypher: str, params: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
        """Run a `CALL gds.*` statement that returns rows. `$name` is the projection's name."""
        return await gds_read(self.store, cypher, {**(params or {}), "name": self.name}, timeout=self.timeout,
                              grace=self.grace)

    async def write(self, cypher: str, params: Mapping[str, Any] | None = None) -> None:
        """Run a `CALL gds.*` statement for its effect, such as a write-back mode, bounded as `read` is."""
        await gds_write(self.store, cypher, {**(params or {}), "name": self.name}, timeout=self.timeout, grace=self.grace)


@dataclass(frozen=True, slots=True)
class AnalyticsJob:
    """Work to run against one user's projection.

    `body` receives the `ProjectedGraph`. With `label` set, only that label's
    nodes are projected, with `properties`, and no relationships; otherwise the
    topology of Statements, Entities and Messages is projected.
    """

    name: str
    body: Callable[[ProjectedGraph], Awaitable[Any]]
    requires: str = CAPABILITY_GDS
    label: str | None = None
    properties: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class AnalyticsResult:
    job: str
    value: Any
    nodes: int
    relationships: int
    seconds: float


@runtime_checkable
class GraphAnalytics(Protocol):
    def supports(self, capability: str) -> bool: ...

    async def run(self, job: AnalyticsJob, scope: Scope) -> AnalyticsResult: ...


@asynccontextmanager
async def projected_user_graph(
    store: GraphStore, scope: Scope, *, label: str | None = None, properties: tuple[str, ...] = (),
    timeout: float | None = None, grace: float = DEFAULT_GRACE,
) -> AsyncIterator[ProjectedGraph]:
    """Project one user's subgraph, yield it, and drop it afterwards. With `timeout`, every
    statement, the projection and the drop included, is bounded (`gds_read`)."""
    if scope.shared:
        raise ValueError("analytics run per user; a shared scope (user_id='') has no subgraph to project")
    name = f"nam-{uuid.uuid4().hex}"
    cypher = Gds.PROJECT_TOPOLOGY if label is None else Gds.project_nodes(label, properties)
    rows = await _project(store, cypher, {"userId": scope.user_id, "name": name}, name, timeout, grace)
    summary = rows[0]["g"] if rows else None
    if summary is None:  # nothing matched (no row, or the aggregation over no rows), so no projection exists
        raise NotFoundError(f"user {scope.user_id!r} has no {label or 'Statement, Entity or Message'} nodes to project")
    failing = False
    try:
        yield ProjectedGraph(name, summary["nodeCount"], summary["relationshipCount"], store, timeout, grace)
    except BaseException:
        failing = True
        raise
    finally:
        if timeout is None:
            await store.read(Gds.DROP, {"name": name})
        else:
            await _drop(store, name, timeout, grace, failing)


async def _project(store: GraphStore, cypher: str, params: Mapping[str, Any], name: str, timeout: float | None,
                   grace: float) -> list[dict[str, Any]]:
    """The projection statement, bounded. When it times out, the projection is dropped by its
    name at once, in case the server finished it after the client gave up; one the server
    finishes later still is left to the stale sweep. The drop has a
    bound of its own, at most DROP_AFTER_TIMEOUT seconds, so a timeout does not wait twice as long."""
    try:
        return await gds_read(store, cypher, params, timeout=timeout, grace=grace)
    except GdsTimeout:
        await _drop(store, name, min(timeout or DROP_AFTER_TIMEOUT, DROP_AFTER_TIMEOUT), grace, failing=True)
        raise


@asynccontextmanager
async def projected_edges(store: GraphStore, edges: Sequence[Sequence[float]], *, timeout: float | None = None,
                          grace: float = DEFAULT_GRACE) -> AsyncIterator[ProjectedGraph | None]:
    """Project an undirected, weighted graph from `[source, target, weight]` rows of plain
    integers, yield it, and drop it
    afterwards. Yields None, and projects nothing, for an empty list. With `timeout`, every
    statement on it is bounded (`gds_read`)."""
    from neo4j_agent_memory.queries import GdsGraph

    if not edges:
        yield None
        return
    async with projected_named(store, GdsGraph.PROJECT_EDGES,
                               {"edges": [[int(e[0]), int(e[1]), float(e[2])] for e in edges]},
                               timeout=timeout, grace=grace) as graph:
        yield graph


@asynccontextmanager
async def projected_named(store: GraphStore, cypher: str, params: Mapping[str, Any], *, timeout: float | None = None,
                          grace: float = DEFAULT_GRACE) -> AsyncIterator[ProjectedGraph | None]:
    """Project with a `gds.graph.project` statement of the caller's (`$name` is filled in), yield
    the projection, or None when nothing matched, and drop it afterwards. With `timeout`, every
    statement, the projection and the drop included, is bounded (`gds_read`)."""
    name = f"nam-{uuid.uuid4().hex}"
    rows = await _project(store, cypher, {**params, "name": name}, name, timeout, grace)
    summary = rows[0]["g"] if rows else None
    if summary is None:
        yield None
        return
    failing = False
    try:
        yield ProjectedGraph(name, summary["nodeCount"], summary["relationshipCount"], store, timeout, grace)
    except BaseException:
        failing = True
        raise
    finally:
        await _drop(store, name, timeout, grace, failing)


class GdsAnalytics:
    """Graph Data Science on the database the store points at.

    Build it with `await GdsAnalytics.detect(store)`. When the plugin is absent
    `available` is False, `reason` says why, `supports()` is False for every
    capability, and `run()` raises `AnalyticsUnavailableError`.
    """

    def __init__(self, store: GraphStore, version: str | None, reason: str | None = None, *,
                 timeout: float | None = None, grace: float = DEFAULT_GRACE) -> None:
        self.store = store
        self.version = version
        self.reason = reason
        self.timeout = timeout  # the bound detect() was given, kept for run()
        self.grace = grace

    @classmethod
    async def detect(cls, store: GraphStore, *, timeout: float | None = None, grace: float = DEFAULT_GRACE) -> GdsAnalytics:
        try:
            rows = await gds_read(store, Gds.VERSION, {}, timeout=timeout, grace=grace)
        except Exception as error:
            # Only "this function does not exist" means the plugin is absent.
            # A dropped connection or a permission error is a different problem.
            text = str(error).lower()
            if "gds.version" in text and ("unknown function" in text or "unknownfunction" in text):
                return cls(store, None, f"Graph Data Science is not installed on this database ({type(error).__name__}: gds.version() is unknown)",
                           timeout=timeout, grace=grace)
            raise
        return cls(store, str(rows[0]["version"]), timeout=timeout, grace=grace)

    @property
    def available(self) -> bool:
        return self.version is not None

    def supports(self, capability: str) -> bool:
        return self.available and capability == CAPABILITY_GDS

    def require(self, capability: str = CAPABILITY_GDS) -> None:
        if not self.supports(capability):
            raise AnalyticsUnavailableError(self.reason or f"analytics capability {capability!r} is not supported")

    async def run(self, job: AnalyticsJob, scope: Scope) -> AnalyticsResult:
        self.require(job.requires)
        start = time.perf_counter()
        async with projected_user_graph(self.store, scope, label=job.label, properties=job.properties,
                                        timeout=self.timeout, grace=self.grace) as graph:
            value = await job.body(graph)
        return AnalyticsResult(job.name, value, graph.node_count, graph.relationship_count, time.perf_counter() - start)
