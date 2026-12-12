"""The Memory facade (DESIGN.md section 9). Its three CRUD namespaces and `retention` are in
`neo4j_agent_memory.namespaces`, one module each, and are importable from here too.

Every call takes a Scope, and every query filters on it. Writes are
idempotent `UNWIND ... MERGE ... SET +=` statements with client-generated ids;
a write never depends on rows it returns. Where a write can match nothing
(a conversation owned by another user, a trace that does not exist), the
call reads back what it wrote and raises instead of returning quietly.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from types import MappingProxyType
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Callable, Mapping, Sequence

from neo4j_agent_memory import context as _context
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory import search as _search
from neo4j_agent_memory.checks import check_count, check_embeddings
from neo4j_agent_memory.config import MemoryConfig, any_flush_work
from neo4j_agent_memory.embedding import check_embedder, embed_texts
from neo4j_agent_memory.errors import ConfigError, ReadOnlyError, ScopeError
from neo4j_agent_memory.model_calls import ModelCaller
from neo4j_agent_memory.models import Context, FlushResult, Message, SearchResult
from neo4j_agent_memory.schema import SchemaStatus
from neo4j_agent_memory.schema import manager as _schema
from neo4j_agent_memory.scope import Scope
from neo4j_agent_memory.stores.base import GraphStore, is_read_only, supports_forget_jobs

# The namespace classes live in `neo4j_agent_memory.namespaces`, one module per namespace; they,
# and the public constants of two of them, are importable from here too.
from neo4j_agent_memory.namespaces.long_term import LongTermMemory
from neo4j_agent_memory.namespaces.reasoning import TOOL_CALL_STATUSES, ReasoningMemory
from neo4j_agent_memory.namespaces.retention import RetentionMemory
from neo4j_agent_memory.namespaces.short_term import MESSAGE_ROLES, ShortTermMemory

__all__ = [
    "LongTermMemory", "MESSAGE_ROLES", "Memory", "ReasoningMemory", "RetentionMemory", "ShortTermMemory",
    "TOOL_CALL_STATUSES",
]


class Memory:
    """Agent memory over one injected GraphStore.

    `embedder` is anything with the neo4j-graphrag Embedder shape
    (`embed_query`, and `async_embed_query` when present); with one, writes
    store embeddings and search adds a vector leg. `llm` is anything with the
    neo4j-graphrag LLM shape (`ainvoke`, with structured output), or a mapping
    from model names to such LLMs, each stage using the entry its
    `<stage>.model` names (ADR 0075); the write stages `flush()` runs call it.
    Key each LLM by its own model's name: the key is the name a stage's calls
    are cached and ledgered under. With `read_only=True` every write, and every
    processing stage, is refused before it reaches the store; a store opened
    read-only (`RelateStore(path, read_only=True)`, `Neo4jStore(..., read_only=True)`)
    makes the Memory read-only whatever `read_only` says, and refuses writes itself.
    """

    def __init__(
        self,
        store: GraphStore,
        embedder: Any = None,
        config: MemoryConfig | None = None,
        read_only: bool = False,
        *,
        llm: Any = None,
        calls: ModelCaller | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if not isinstance(store, GraphStore):
            raise TypeError(f"store must implement GraphStore, got {type(store).__name__}")
        if embedder is not None:
            check_embedder(embedder)
        if llm is not None:
            llm = _check_llm(llm)
        self.store = store
        self._forget_jobs = supports_forget_jobs(store)
        self.embedder = embedder
        self.config = config if config is not None else MemoryConfig()
        # A store opened read-only makes the Memory read-only too.
        self.read_only = bool(read_only) or is_read_only(store)
        self.calls = calls
        self.llm = llm
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        # Held by flush(), learn() and forget(), so they never overlap. One per event loop
        # (`_flush_lock`): an asyncio.Lock is bound to the loop that first waits on it, and a
        # Memory may be used from more than one asyncio.run.
        self._lock: tuple[asyncio.AbstractEventLoop, asyncio.Lock] | None = None
        # Set while no delayed flush write is in flight. Whole-user forget waits for every current
        # write, never for the flush lock or a model call, before its confirming pass. The count is
        # per event loop: one writer finishing must not release the barrier while another is blocked.
        self._window_write: tuple[asyncio.AbstractEventLoop, asyncio.Event, int] | None = None
        # Users a whole-user forget hid during this Memory's current flush. The job may already
        # be gone by the time a delayed model call returns; its window is still dropped. The
        # depth gives the set its flush lifetime, so a later run_stage() is not suppressed.
        self._forgotten_during_flush: set[str] = set()
        self._flush_depth = 0
        # Writes whose MERGE has no uniqueness constraint behind it (a conversation and its
        # message indexes, a trace's step numbers, the shared Tool registry) are serialised
        # per key within this Memory (`_serial`), so concurrent calls on one Memory never
        # duplicate a node on Neo4j. The statements sent are unchanged; writers in other
        # Memory objects or processes are not covered (DESIGN.md section 6.5).
        self._keyed: tuple[asyncio.AbstractEventLoop, dict[str, list[Any]]] | None = None
        # Retention (ADR 0113): the retrievals context()
        # recorded since the last flush, per user, made only while retention.record_retrievals and
        # retention.enabled are on; the retention step of the next flush writes them.
        self._retrievals: dict[str, Any] | None = None
        self._retrievals_dropped = 0
        self.short_term = ShortTermMemory(self)
        self.long_term = LongTermMemory(self)
        self.reasoning = ReasoningMemory(self)
        self.retention = RetentionMemory(self)  # ADR 0114; imports nothing until it is used

    async def setup(self) -> SchemaStatus:
        """Create the schema on an empty store, or verify it (schema.setup)."""
        return await _schema.setup(self.store, self.config, read_only=self.read_only)

    async def remember(self, scope: Scope, messages: Sequence[Mapping[str, Any]]) -> list[Message]:
        """Store messages in the scope's conversation. No model is called
        beyond the embedder; processing is a later, separate step."""
        return await self.short_term.add_messages(scope, messages)

    async def flush(self, scope: Scope | None = None) -> FlushResult:
        """Run every enabled write stage until nothing is pending: the "processing
        complete" barrier. `None` processes the whole store; a Scope processes one
        user's conversations, one conversation, or the shared scope. A conversation
        scope must name an existing conversation of its user. After-pass analyses are
        per user, so a conversation scope only reports them with a note. With every
        stage off (the default) it returns an empty FlushResult at once without touching
        the store. Raises ProcessingError, after doing what it can, when a window failed
        or some messages in the selected scope cannot be processed (`neo4j_agent_memory.write`)."""
        self._writable()
        if scope is not None and not isinstance(scope, Scope):
            raise TypeError(f"scope must be a Scope or None, got {type(scope).__name__}")
        if scope is not None:
            await self._refuse_forgetting(scope)
        if not any_flush_work(self.config):
            return FlushResult((), 0, 0)
        from neo4j_agent_memory.write import runner  # nothing of the write path is imported otherwise

        async with self._flush_lock():
            if scope is None:
                return await runner.flush(self)
            return await runner.flush(self, scope=scope)

    async def search(
        self,
        query: str,
        scope: Scope,
        *,
        kinds: Sequence[str] = _search.DEFAULT_KINDS,
        k: int = 10,
        threshold: float | None = None,
    ) -> SearchResult:
        """Hits per kind and leg; `result.legs` names any leg that did not run."""
        _search.validate_search(kinds, k)
        forgotten = await self._forgetting(scope)
        return await _search.search(
            self.store, self.embedder, self.config, query, scope, kinds, k, threshold,
            calls=self.calls, forgotten=forgotten,
        )

    async def context(self, query: str, scope: Scope, token_budget: int | None = None) -> Context:
        """The memory relevant to `query`, assembled into named sections and
        rendered as text (DESIGN.md 8.2), within `token_budget` estimated tokens
        (default: `context.token_budget`). How it is assembled is the `context`
        section of the configuration (`neo4j_agent_memory.context`). No model is
        called beyond the query embedding."""
        return await _context.assemble(self, query, scope, token_budget)

    async def learn(self, scope: Scope) -> FlushResult:
        """Distil skills, offline, from the scope's completed traces (the user's, or with
        user '' the shared scope's), one metered model call per task family that needs
        one (shapes of ADR 0097). With
        `learn.enabled` off (the default) it returns an empty FlushResult without touching
        the store. `flush()` does not run it. Raises ProcessingError carrying the result,
        after doing everything else, when a family failed."""
        if scope.conversation_id is not None:
            raise ValueError("learn() reads a user's traces across conversations: pass a Scope without a conversation_id")
        self._writable()
        if not self.config.learn.enabled:
            return FlushResult((), 0, 0)
        from neo4j_agent_memory.write import learn as _learn  # imported only when learn is on

        _learn.check(self)
        if self.config.learn.grouping == "gds":
            await _learn.require_gds(self)
        await self._refuse_forgetting(scope)
        async with self._flush_lock():
            async with self._flush_scope():
                return await _learn.learn(self, scope)

    async def recall_procedures(self, task: str, scope: Scope, k: int = 3, char_budget: int | None = None) -> Context:
        """The learned skills and verbatim rules that fit `task` (DESIGN.md 8.3): matched on
        the task signature with the namespace filter inside the index query, slots reserved
        by kind (`procedures.slots`), each item within `char_budget` characters (default
        `procedures.char_budget`). One section, `procedures`, or none when nothing is found.
        No model is called beyond the query embedding."""
        from neo4j_agent_memory import recall  # no heavy import

        return await recall.recall_procedures(self, task, scope, k, char_budget)

    async def recall_traces(self, task: str, scope: Scope, k: int = 3, char_budget: int | None = None) -> Context:
        """The past runs most similar to `task` (ADR 0143; DESIGN.md 8.3): the scope
        user's completed reasoning traces matched on their task's words and, with an embedder, its
        embedding, successful ones first, then those with no recorded outcome (with
        `outcome.enabled`, ADR 0144, a trace the caller recorded no outcome for is placed by the
        verdict a model judged, and its line says so), at most `k` and at most what the legs'
        `context.traces_pool` hits (default 20) hold; then up to `context.traces_warnings`
        failed ones as warnings, not counted in `k`, while `context.traces_failed` is "warn".
        A scope with a conversation still reads all the user's traces. Each line is rendered as
        `context()`'s Traces section renders it and cut to `char_budget` characters (default
        `context.traces_chars`), with no floor: `char_budget=1` gives lines of just "…". One
        section, `traces`, or none when nothing is found; with no embedder the vector leg is
        reported skipped and the fulltext leg still runs. No model is called beyond the query
        embedding, and nothing is written."""
        from neo4j_agent_memory import recall  # no heavy import

        return await recall.recall_traces(self, task, scope, k, char_budget)

    async def forget(self, scope: Scope) -> None:
        """Delete the scope's memory: one conversation and everything recorded in it, or,
        with no conversation in the scope, all of the user's memory. For the shared scope
        (user '') that is every item stored with no userId. Whatever the configuration says,
        and whether or not the feature that wrote it is on now (ADR 0100), it removes what any
        stage or `learn` wrote for the scope: messages, traces with their steps and calls,
        statements, observations and reflections (with a conversation, the user-level
        reflections drawn from it, ADR 0101), stage cursors, learned skills (with a
        conversation, those with a version distilled from one of its runs) and the verbatim
        rules copied only from what goes; it repairs `validUntil` and clears the user's
        community summaries; and what the graph analytics computed for the scope's user (analysis
        records, salience, structural vectors and `STRUCT_SIMILAR` edges, entity paths), so
        the next flush computes them again without what went. Entities, their aliases and relations, and communities are
        user-level and go only with the whole user (ADR 0078, rejected); forgetting a
        conversation recounts their `mentionCount` and removes its message ids from the
        relations' `sourceMessages`. Tool nodes are a shared registry and are kept. NAMS's
        skills (no `origin`) are never touched. One fixed list of statements per shape of
        scope (`queries.forget_statements`). A conversation is still forgotten in one transaction
        under the flush lock. A whole user is hidden at once by a job, then deleted in resumable
        transactions of at most `forget.batch_nodes` nodes per label, without that lock. When
        the store holds nothing of a scope's conversation (it never existed, was forgotten
        already or is another user's), the statements that reset something of the whole user
        (community summaries, the graph analytics' results) do nothing. The verb's name is
        ADR 0080's."""
        self._writable()
        if not self._forget_jobs:
            # A minimal third-party GraphStore has no engine capability marker. Keep its original
            # one-transaction contract; both shipped engines and their wrappers support jobs.
            async with self._flush_lock():
                await self._write(await self._forget_ops(scope))
                if self._retrievals is not None:
                    self._retrievals.pop(scope.user_id, None)
            return
        if scope.conversation_id is not None:
            async with self._flush_lock():
                await self._refuse_forgetting(scope)
                await self._write(await self._forget_ops(scope))
                if self._retrievals is not None:  # a forgotten id is never written by a later flush
                    self._retrievals.pop(scope.user_id, None)
            return
        await self._forget_user(scope)

    async def close(self) -> None:
        await self.store.close()

    # --- internals -----------------------------------------------------------------

    @staticmethod
    def _forget_job_id(scope: Scope) -> str:
        return f"forget:{scope.user_id}"

    async def _forgetting(self, scope: Scope) -> bool:
        """Whether the scope's whole-user forget job exists, through its unique key."""
        if not self._forget_jobs:
            return False
        rows = await self.store.read(Q.FORGET_JOB, {"jobId": self._forget_job_id(scope)})
        return bool(rows)

    async def _refuse_forgetting(self, scope: Scope) -> None:
        if await self._forgetting(scope):
            raise ScopeError("this user is being forgotten; write again after forget() returns")

    async def _forget_user(self, scope: Scope) -> None:
        """Hide a whole user, then finish its bounded, resumable delete job."""
        job = {"jobId": self._forget_job_id(scope)}
        await _schema.require_schema_record(self.store)
        await self.store.write_batch([(Q.FORGET_JOB_START, job)])
        self._forgotten_during_flush.add(scope.user_id)
        try:
            if self._retrievals is not None:
                self._retrievals.pop(scope.user_id, None)
            statements = Q.forget_statements(scope)
            params: dict[str, Any] = {
                **scope.params(), "conversationFound": True, "batchNodes": self.config.forget.batch_nodes,
            }
            passes = 0
            while True:
                start = 0
                if passes == 0:
                    rows = await self.store.read(Q.FORGET_JOB, job)
                    start = int(rows[0]["nextStatement"]) if rows else 0
                changed = False
                for index in range(start, len(statements)):
                    statement = statements[index]
                    remaining = Q.bounded_forget_statement(statement, remaining=True)
                    bounded = Q.bounded_forget_statement(statement)
                    while True:
                        found = bool((await self.store.read(remaining, params))[0]["n"])
                        changed = changed or found
                        await self.store.write_batch([(bounded, params)])
                        if not found:
                            break
                    await self.store.write_batch([(Q.FORGET_JOB_ADVANCE, {**job, "nextStatement": index + 1})])
                passes += 1
                if passes >= 2 and not changed:
                    break
                # Let every delayed write that is in flight finish, then confirm that its user's
                # rows go too. A delayed model call holds no barrier and does not make forget wait.
                await self._wait_for_window_write()
            await self.store.write_batch([(Q.FORGET_JOB_DELETE, job)])
        finally:
            # Without an active flush there is no later owner of this marker. The pending job
            # remains the source of truth after a failure, and reclaim() retries it.
            if not self._flush_depth:
                self._forgotten_during_flush.discard(scope.user_id)

    async def _reclaim_forgets(self) -> int:
        if not self._forget_jobs:
            return 0
        rows = await self.store.read(Q.FORGET_JOBS, {})
        for row in rows:
            await self._forget_user(Scope(row["id"][len("forget:"):]))
        return len(rows)

    def _window_write_event(self) -> asyncio.Event:
        loop = asyncio.get_running_loop()
        if self._window_write is None or self._window_write[0] is not loop:
            event = asyncio.Event()
            event.set()
            self._window_write = (loop, event, 0)
        return self._window_write[1]

    @asynccontextmanager
    async def _writing_window(self) -> AsyncIterator[None]:
        loop = asyncio.get_running_loop()
        event = self._window_write_event()
        assert self._window_write is not None
        _, _, count = self._window_write
        self._window_write = (loop, event, count + 1)
        event.clear()
        try:
            yield
        finally:
            assert self._window_write is not None and self._window_write[0] is loop
            _, _, count = self._window_write
            self._window_write = (loop, event, count - 1)
            if count == 1:
                event.set()

    async def _wait_for_window_write(self) -> None:
        await self._window_write_event().wait()

    async def _forget_ops(self, scope: Scope) -> list[tuple[str, Mapping[str, Any]]]:
        """forget()'s statements with their parameters: the fixed list for the scope's shape,
        each with `conversationFound` (FORGET_CONVERSATION_FOUND, true without a conversation)."""
        params: dict[str, Any] = dict(scope.params())
        found = True
        if scope.conversation_id is not None:
            found = int((await self._read(Q.FORGET_CONVERSATION_FOUND, params))[0]["n"]) > 0
        params["conversationFound"] = found
        return [(statement, params) for statement in Q.forget_statements(scope)]

    def _flush_lock(self) -> asyncio.Lock:
        """The flush lock of the running event loop."""
        loop = asyncio.get_running_loop()
        if self._lock is None or self._lock[0] is not loop:
            self._lock = (loop, asyncio.Lock())
        return self._lock[1]

    @asynccontextmanager
    async def _flush_scope(self) -> AsyncIterator[None]:
        """Own the forget markers for one flush, including a direct runner.flush() call."""
        self._flush_depth += 1
        try:
            yield
        finally:
            self._flush_depth -= 1
            if not self._flush_depth:
                self._forgotten_during_flush.clear()

    @asynccontextmanager
    async def _serial(self, key: str) -> AsyncIterator[None]:
        """Hold this Memory's lock for `key` (on the running event loop) while the block runs."""
        loop = asyncio.get_running_loop()
        if self._keyed is None or self._keyed[0] is not loop:
            self._keyed = (loop, {})
        locks = self._keyed[1]
        entry = locks.get(key)
        if entry is None:
            entry = locks[key] = [asyncio.Lock(), 0]
        entry[1] += 1
        try:
            async with entry[0]:
                yield
        finally:
            entry[1] -= 1
            if entry[1] == 0 and locks.get(key) is entry:
                del locks[key]

    def _now(self) -> datetime:
        now = self._clock()
        if now.tzinfo is None:
            raise ValueError("the clock must return timezone-aware datetimes")
        return now

    def _writable(self) -> None:
        if self.read_only:
            raise ReadOnlyError("this Memory is read-only")

    async def _write(self, ops: Sequence[tuple[str, Mapping[str, Any]]], *, user_id: str | None = None) -> bool:
        self._writable()
        for _, params in ops:
            check_embeddings(params, self.config.embedding.dimensions)
        await _schema.require_schema_record(self.store)
        if user_id is None:
            await self.store.write_batch(ops)
            return True
        async with self._writing_window():
            if user_id in self._forgotten_during_flush or await self._forgetting(Scope(user_id)):
                return False
            await self.store.write_batch(ops)
            return True

    async def _write_for_user(self, user_id: str, ops: Sequence[tuple[str, Mapping[str, Any]]]) -> bool:
        """Write one user's delayed work unless its whole-user forget has started; hold the write barrier."""
        return await self._write(ops, user_id=user_id)

    async def _read(self, cypher: str, params: Mapping[str, Any]) -> list[dict[str, Any]]:
        return await self.store.read(cypher, params)

    async def _embed(self, texts: Sequence[str | None]) -> list[list[float] | None]:
        """Embeddings for the non-empty texts, None for the rest or without an embedder."""
        if self.embedder is None:
            return [None] * len(texts)
        wanted = [i for i, text in enumerate(texts) if text]
        vectors = await embed_texts(
            self.embedder, [texts[i] for i in wanted], self.config.embedding.dimensions,
            calls=self.calls, model=self.config.embedding.model, stage="ingest",
            max_bytes=self.config.embedding.max_input_bytes, timeout=self.config.embedding.timeout_seconds,
        )
        out: list[list[float] | None] = [None] * len(texts)
        for i, vector in zip(wanted, vectors):
            out[i] = vector
        return out

    async def _search(
        self,
        kind: str,
        query: str,
        scope: Scope,
        *,
        limit: int,
        threshold: float | None = None,
        category: str | None = None,
        success_only: bool = False,
    ) -> SearchResult:
        """One kind's search, the namespaces' and `get_precedents`' seam: the kind's own options
        (`threshold`, `category`, `success_only`) are passed by the caller that has them."""
        check_count(limit, "limit")
        if await self._forgetting(scope):
            return SearchResult((), tuple(_search.forgetting_reports((kind,))))
        embedding = await _search.query_embedding(self.embedder, self.config, query, self.calls)
        hits, reports = await _search.search_kind(
            self.store, self.config, query, scope, kind, limit, embedding,
            threshold=threshold, category=category, success_only=success_only,
        )
        return SearchResult(tuple(hits), tuple(reports))


def _check_llm(llm: Any) -> Any:
    """One LLM with the neo4j-graphrag shape, or a mapping of model names to such LLMs
    (ADR 0075), checked by duck typing so nothing is imported. Returns what Memory keeps:
    the LLM itself, or a read-only copy of the mapping, so a caller's later change to its
    dictionary cannot change the models of a Memory in use."""
    if isinstance(llm, Mapping):
        if not llm:
            raise ConfigError("llm is an empty mapping: give each model name its LLM (ADR 0075)")
        for name, entry in llm.items():
            if not isinstance(name, str) or not name:
                raise ConfigError(f"llm's keys must be model names (non-empty strings), got {name!r}")
            if not callable(getattr(entry, "ainvoke", None)):
                raise ConfigError(
                    f"llm[{name!r}] must have an async ainvoke (the neo4j-graphrag LLM shape), got {type(entry).__name__}"
                )
        return MappingProxyType(dict(llm))
    if not callable(getattr(llm, "ainvoke", None)):
        raise ConfigError(f"llm must have an async ainvoke (the neo4j-graphrag LLM shape), got {type(llm).__name__}")
    return llm
