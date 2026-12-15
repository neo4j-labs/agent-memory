"""Neo4jStore: Neo4j 2026.x over Bolt with the async driver.

`neo4j` is imported only when a driver is created here, so importing this
module costs nothing on the embedded Relate path.

Each of the query module's scoped statements is bound to its equality form for the parameters
it is sent with before it runs (`_scope_filter.text_to_run`, in `_run`), so a scoped read can use
the `userId` and `conversationId` indexes. Any other statement, a caller's own Cypher included,
runs exactly as sent.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Awaitable, Callable, Mapping, Sequence, TypeVar

from neo4j_agent_memory._scope_filter import text_to_run
from neo4j_agent_memory.errors import ReadOnlyError, StoreError
from neo4j_agent_memory.stores.base import FULLTEXT_CLAUSES, require_guard, to_native

if TYPE_CHECKING:
    from neo4j import AsyncDriver

T = TypeVar("T")

_SCHEMA_RECORD = "MATCH (m:PipelineMeta {id: 'schema', workspaceId: ''}) "


class Neo4jStore:
    """One database on one Neo4j server.

    Pass a driver you own, or use `Neo4jStore.connect()` to have the store
    create and close one. Writes run in managed transactions, which the driver
    retries only on errors the server marks as transient. Every session shares
    one bookmark manager, so on a cluster a read sees the store's earlier writes
    even when it is routed to another member.

    With `read_only=True` (ADR 0251) every session is opened in read access mode
    (`read()` is a read transaction either way), and `write()` and `write_batch()`
    raise ReadOnlyError before anything is sent. It binds this store only: the
    driver and the credentials can still write through any other session.
    """


    def __init__(
        self, driver: AsyncDriver, database: str = "neo4j", *, owns_driver: bool = False, read_only: bool = False
    ) -> None:
        from neo4j import READ_ACCESS, WRITE_ACCESS, AsyncGraphDatabase

        self._driver = driver
        self._read_only = bool(read_only)
        self._access_mode = READ_ACCESS if self._read_only else WRITE_ACCESS
        self._bookmarks = AsyncGraphDatabase.bookmark_manager()
        self._database = database
        self._owns_driver = owns_driver
        self._closed = False

    @classmethod
    def connect(
        cls, uri: str, auth: tuple[str, str], database: str = "neo4j", *, read_only: bool = False, **driver_options: Any
    ) -> Neo4jStore:
        from neo4j import AsyncGraphDatabase

        driver_options.setdefault("notifications_min_severity", "OFF")
        driver = AsyncGraphDatabase.driver(uri, auth=auth, **driver_options)
        return cls(driver, database, owns_driver=True, read_only=read_only)

    @property
    def database(self) -> str:
        return self._database

    @property
    def read_only(self) -> bool:
        return self._read_only

    def fulltext_limits(self, properties: int) -> tuple[int, int]:
        """The most terms, and the most distinct terms, one fulltext query may hold over an
        index of `properties` properties (ADR 0245; the `GraphStore` member of ADR 0253). Neo4j's query
        parser refuses more than 1,024 terms, repeats included; its search then counts one
        clause per distinct term per indexed property against the same 1,024 (measured on
        Neo4j 2026.10 with default settings, 2026-12-05: 512 distinct terms over a
        two-property index run, 513 raise `maxClauseCount is set to 1024`)."""
        return FULLTEXT_CLAUSES, FULLTEXT_CLAUSES // max(1, properties)

    async def read(self, cypher: str, params: Mapping[str, Any]) -> list[dict[str, Any]]:
        return await self._read(cypher, params)

    async def _read_database_ontology(self) -> str | None:
        rows = await self.read(_SCHEMA_RECORD + "RETURN m.graphOntology AS ontology", {})
        return rows[0]["ontology"] if rows else None

    async def _ensure_database_ontology(self, document: Callable[[], str]) -> None:
        # Neo4j Community has no db.ontology catalog. Use the existing schema
        # record and coalesce under its write lock to preserve a concurrent install.
        self._refuse_if_read_only()
        if await self.read(_SCHEMA_RECORD + "WHERE m.graphOntology IS NULL RETURN true AS missing", {}):
            await self.write(_SCHEMA_RECORD + "SET m.graphOntology = coalesce(m.graphOntology, $doc)",
                             {"doc": document()})

    async def _read_bounded(self, cypher: str, params: Mapping[str, Any], timeout: float) -> list[dict[str, Any]]:
        """`read`, with the transaction ended by the server after `timeout` seconds. Private: for
        `analytics.gds_read`, which bounds each GDS statement; not on GraphStore."""
        return await self._read(cypher, params, timeout)

    async def write(self, cypher: str, params: Mapping[str, Any]) -> None:
        await self._write([(cypher, params)])

    async def write_batch(self, ops: Sequence[tuple[str, Mapping[str, Any]]]) -> None:
        await self._write(ops)

    async def _write_bounded(self, cypher: str, params: Mapping[str, Any], timeout: float) -> None:
        """`write`, with the transaction ended by the server after `timeout` seconds. Private: for
        `analytics.gds_write` (a GDS statement run for its effect); not on GraphStore."""
        await self._write([(cypher, params)], timeout)

    async def _write_returning(self, cypher: str, params: Mapping[str, Any]) -> list[dict[str, Any]]:
        """An atomic flush claim, including the cursor read in that statement."""
        self._refuse_if_read_only()
        return await self._read(cypher, params, write=True)

    async def _read(self, cypher: str, params: Mapping[str, Any], timeout: float | None = None, *,
                    write: bool = False) -> list[dict[str, Any]]:
        async def work(tx: Any) -> list[dict[str, Any]]:
            result = await self._run(tx, cypher, params)
            return await result.data()

        async with self._session() as session:
            execute = session.execute_write if write else session.execute_read
            rows = await execute(_ended_after(work, timeout))
        return [to_native(row) for row in rows]

    async def write_guarded(self, guards: Sequence[tuple[str, Mapping[str, Any]]],
                            ops: Sequence[tuple[str, Mapping[str, Any]]]) -> None:
        """Check each guard and commit the batch in the same transaction."""
        await self._write_guarded(guards, ops)

    async def _write_guarded(self, guards, ops) -> None:
        await self._write(ops, guards=guards)

    async def _write(self, ops: Sequence[tuple[str, Mapping[str, Any]]], timeout: float | None = None, *,
                     guards: Sequence[tuple[str, Mapping[str, Any]]] = ()) -> None:
        """Every statement in one transaction, which the server ends after `timeout` seconds if given."""
        self._refuse_if_read_only()
        ops = list(ops)

        async def work(tx: Any) -> None:
            for index, (cypher, params) in enumerate(guards):
                result = await self._run(tx, cypher, params)
                require_guard(index, await result.data())
            for cypher, params in ops:
                result = await self._run(tx, cypher, params)
                await result.consume()

        async with self._session() as session:
            await session.execute_write(_ended_after(work, timeout))

    @staticmethod
    async def _run(tx: Any, cypher: str, params: Mapping[str, Any]) -> Any:
        """The one place the store runs a statement: one of the query module's scoped statements
        as bound for its parameters, anything else as sent."""
        return await tx.run(text_to_run(cypher, params), dict(params))

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._owns_driver:
            await self._driver.close()

    def _refuse_if_read_only(self) -> None:
        if self._read_only:
            raise ReadOnlyError(f"Neo4jStore on database {self._database!r} is open read-only")

    def _session(self) -> Any:
        if self._closed:
            raise StoreError("Neo4jStore is closed")
        return self._driver.session(
            database=self._database, bookmark_manager=self._bookmarks, default_access_mode=self._access_mode
        )


def _ended_after(work: Callable[[Any], Awaitable[T]], timeout: float | None) -> Callable[[Any], Awaitable[T]]:
    """A transaction function, given the server-side timeout when there is one."""
    if timeout is None:
        return work
    from neo4j import unit_of_work

    return unit_of_work(timeout=timeout)(work)
