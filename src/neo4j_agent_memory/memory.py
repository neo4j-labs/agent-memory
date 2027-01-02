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
import time
from contextlib import asynccontextmanager
from dataclasses import replace
from types import MappingProxyType
from functools import partial
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Awaitable, Callable, Mapping, Sequence, TYPE_CHECKING, TypeVar, cast

from neo4j_agent_memory import context as _context
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory import search as _search
from neo4j_agent_memory._forget import ForgetJobs
from neo4j_agent_memory._local_policy import (
    check_conversation, local_messages, local_maintenance, local_read, local_unsupported, local_write,
)
from neo4j_agent_memory._write_batch import Commit as _Commit
from neo4j_agent_memory._write_batch import (
    CommitCondition, Op, Purpose, WriteEffects, WriteOutcome, augment as _augment_batch, commit_guarded,
)
from neo4j_agent_memory.checks import check_count, check_embeddings
from neo4j_agent_memory.config import MemoryConfig, any_flush_work
from neo4j_agent_memory.embedding import check_embedder, embed_texts
from neo4j_agent_memory.errors import ConfigError, ProcessingError, ReadOnlyError, ScopeError
from neo4j_agent_memory.model_calls import ModelCaller
from neo4j_agent_memory.models import Counts, Context, FlushResult, LookupResult, Message, SearchResult
from neo4j_agent_memory.schema import SchemaStatus
from neo4j_agent_memory.schema import manager as _schema
from neo4j_agent_memory.scope import Scope, SessionContext, _SessionScope
from neo4j_agent_memory.session import MemorySession, _session_scope
from neo4j_agent_memory.stores.base import GraphStore, is_read_only

# The namespace classes live in `neo4j_agent_memory.namespaces`, one module per namespace; they,
# and the public constants of two of them, are importable from here too.
from neo4j_agent_memory.namespaces.long_term import LongTermMemory
from neo4j_agent_memory.namespaces.reasoning import TOOL_CALL_STATUSES, ReasoningMemory
from neo4j_agent_memory.namespaces.retention import RetentionMemory
from neo4j_agent_memory.namespaces.short_term import MESSAGE_ROLES, ShortTermMemory

if TYPE_CHECKING:
    from neo4j_agent_memory._forget import _WriteIntent
    from neo4j_agent_memory.write.leases import LeaseFence

__all__ = [
    "LongTermMemory", "MESSAGE_ROLES", "Memory", "ReasoningMemory", "RetentionMemory", "ShortTermMemory",
    "TOOL_CALL_STATUSES",
]


_T = TypeVar("_T")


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
        self.origin: str | None = None
        # Only local deletes are known to synchronous session(). A snapshot at
        # setup would reject ids that a peer subsequently wipes and recreates.
        self._retired_agents: set[str] = set()
        self.embedder = embedder
        self.config = config if config is not None else MemoryConfig()
        self._forget = ForgetJobs(lambda: self.store, self.config.forget.batch_nodes, self._now)
        # A store opened read-only makes the Memory read-only too.
        self.read_only = bool(read_only) or is_read_only(store)
        self.calls = calls
        self.llm = llm
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._timer = time.monotonic  # elapsed processing time, independent of stored timestamps
        # Serializes flush(), learn() and transactional forget(). One lock per event loop
        # (`_flush_lock`): an asyncio.Lock is bound to the loop that first waits on it, and a
        # Memory may be used from more than one asyncio.run.
        self._lock: tuple[asyncio.AbstractEventLoop, asyncio.Lock] | None = None
        # Writes whose MERGE has no uniqueness constraint behind it (a conversation and its
        # message indexes, a trace's step numbers, the shared Tool registry) are serialised
        # per key within this Memory (`_serial`), so concurrent calls on one Memory never
        # duplicate a node on Neo4j. The statements sent are unchanged; writers in other
        # Memory objects or processes are not covered (DESIGN.md section 6.5).
        self._keyed: tuple[asyncio.AbstractEventLoop, dict[str, list[Any]]] | None = None
        self._pagerank_gds: tuple[bool, str | None] | None = None
        self._warned_schema = False
        # Retention (ADR 0113): the retrievals context()
        # recorded since the last flush, per user, made only while retention.record_retrievals and
        # retention.enabled are on; the retention step of the next flush writes them.
        self._retrievals: dict[str, Any] | None = None
        self._retrievals_dropped = 0
        self.short_term = ShortTermMemory(self)
        self.long_term = LongTermMemory(self)
        self.reasoning = ReasoningMemory(self)
        self.retention = RetentionMemory(self)  # ADR 0114; imports nothing until it is used
        if self.config.local.enabled:
            from neo4j_agent_memory.local import install

            install(self)

    def _workbench(self, name, namespace):
        if self.config.local.enabled:
            from neo4j_agent_memory.local import protect

            return protect(self, name, namespace)
        return namespace

    @property
    def slices(self):
        """Export an authorized slice or refresh a local store from a slice file."""
        if not self.config.agents.enabled:
            raise ConfigError("slices requires agents.enabled")
        from neo4j_agent_memory.slices import Slices

        return Slices(self)

    @property
    def curation(self):
        """Manage the lifecycle of curated memories."""
        if not self.config.curation.enabled:
            raise ConfigError("curation requires curation.enabled")
        from neo4j_agent_memory.namespaces.curation import CurationMemory

        return self._workbench("curation", CurationMemory(self))

    @property
    def review(self):
        """Review entity matches and release bound statements."""
        from neo4j_agent_memory.namespaces.review import ReviewMemory

        return self._workbench("review", ReviewMemory(self))

    @property
    def ontologies(self):
        """Store and assign ontology revisions."""
        if not self.config.agents.enabled:
            raise ConfigError("ontologies requires agents.enabled")
        from neo4j_agent_memory.namespaces.ontologies import OntologiesMemory

        return self._workbench("ontologies", OntologiesMemory(self))

    @property
    def skills(self):
        """Distil, review and publish skills from runs."""
        if not self.config.agents.enabled:
            raise ConfigError("skills requires agents.enabled")
        from neo4j_agent_memory.namespaces.skills import SkillsMemory

        return self._workbench("skills", SkillsMemory(self))

    @property
    def verdicts(self):
        """Record or request an assessment of a conversation run."""
        if not self.config.agents.enabled:
            raise ConfigError("verdicts requires agents.enabled")
        from neo4j_agent_memory.namespaces.verdicts import VerdictsMemory

        return self._workbench("verdicts", VerdictsMemory(self))

    @property
    def run_sets(self):
        """Create, compare and export frozen sets of runs."""
        if not self.config.agents.enabled:
            raise ConfigError("run_sets requires agents.enabled")
        from neo4j_agent_memory.namespaces.run_sets import RunSetsMemory
        return self._workbench("run_sets", RunSetsMemory(self))

    @property
    def runs(self):
        """Inspect and manage conversation runs when agents are enabled."""
        if not self.config.agents.enabled:
            raise ConfigError("runs requires agents.enabled")
        from neo4j_agent_memory.namespaces.runs import RunsMemory

        return self._workbench("runs", RunsMemory(self))

    @property
    def outbox(self):
        """Manage journal entries in a local cache."""
        if not self.config.outbox.enabled:
            raise ConfigError("outbox requires outbox.enabled")
        from neo4j_agent_memory.outbox import Outbox

        return Outbox(self)

    @property
    def agents(self):
        """Access the workspace's agent records and success criteria."""
        if not self.config.agents.enabled:
            raise ConfigError("agents requires agents.enabled")
        from neo4j_agent_memory.namespaces.agents import AgentsMemory

        return self._workbench("agents", AgentsMemory(self))

    def session(self, context: SessionContext) -> MemorySession:
        """Bind scoped calls to the identity and conversation supplied by the application."""
        if not isinstance(context, SessionContext):
            raise TypeError("context must be a SessionContext")
        return MemorySession(self, _session_scope(self, context, context.session_id))

    async def setup(self) -> SchemaStatus:
        """Create the schema on an empty store, or verify it (schema.setup)."""
        status = await _schema.setup(self.store, self.config, read_only=self.read_only)
        self.origin = await _schema.current.read_origin(self.store)
        if self.config.local.enabled:
            from neo4j_agent_memory._expiry import check

            await check(self, maintenance=True)
        if self._retired_agents:
            retired = await self._read(Q.RETIRED_AGENTS, {"agentIds": sorted(self._retired_agents)})
            self._retired_agents = {row["id"] for row in retired}
        return status

    @local_unsupported
    async def reset(self) -> None:
        """Clear library data and schema for a new setup. Requires exclusive application access.

        The store must already be set up: on a store with no schema record, such as a new empty
        database, it raises `SchemaError` and writes nothing. Call `setup()` there instead."""
        from neo4j_agent_memory import _workspace

        self._writable()
        async with self._flush_lock():
            if not await _schema.reset_pending(self.store):
                await _schema.require_schema_record(self.store)
                await _workspace.clear(self, keep_workbench=False)
            await _schema.reset(self.store)
            self.origin = None

    @local_messages
    async def remember(self, scope: Scope, messages: Sequence[Mapping[str, Any]]) -> list[Message]:
        """Store messages in the scope's conversation. No model is called
        beyond the embedder; processing is a later, separate step."""
        return await self.short_term._add_messages(scope, messages)

    def _check_agent_stages(self, stage: str | None = None) -> None:
        """Check the settings for a flush or one directly requested stage before any model or store access."""
        if not self.config.agents.enabled:
            return
        if stage in (None, "extract") and self.config.extract.key_scope == "conversation":
            raise ConfigError("extract.key_scope = 'conversation' is incompatible with agents.enabled")
        if stage == "distill" or (stage is None and self.config.distill.enabled):
            if self.config.distill.prompt != "distill-v3":
                raise ConfigError("distillation with agents.enabled requires distill.prompt = 'distill-v3'")

    @local_maintenance
    async def flush(self, scope: Scope | None = None) -> FlushResult:
        """Run the enabled stages. Repeat with the same scope while the result is
        `deferred`, waiting between calls when `held` lists work leased by a peer.
        `None` processes the whole store; a Scope processes one
        user's conversations, one conversation, or the shared scope. A conversation
        scope must name an existing conversation of its user. After-pass analyses are
        per user, so a conversation scope only reports them with a note. With agents
        enabled a wide scope runs only pending skill jobs. With every stage and agents
        off (the default) it returns an empty FlushResult at once without touching
        the store. Raises ProcessingError, after doing what it can, when a window or skill job failed
        or some messages in the selected scope cannot be processed (`neo4j_agent_memory.write`)."""
        started = self._timer()
        self._writable()
        if scope is not None and not isinstance(scope, Scope):
            raise TypeError(f"scope must be a Scope or None, got {type(scope).__name__}")
        self._check_agent_stages()
        if scope is not None:
            scope._check_enabled(self.config)
            if not scope._wide:
                await self._refuse_forgetting(scope)
        if not any_flush_work(self.config):
            return FlushResult((), 0, 0)
        from neo4j_agent_memory.write import runner, telemetry  # lazy when every stage is off

        def complete(result: FlushResult) -> FlushResult:
            timed = replace(result, elapsed_seconds=self._timer() - started)
            telemetry.flush_finished(timed)
            return timed

        try:
            async with self._flush_lock():
                result = await runner.flush(self) if scope is None else await runner.flush(self, scope=scope)
        except ProcessingError as error:
            error.result = complete(error.result)
            raise
        return complete(result)

    @local_read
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
        reader = self._reader(scope, kinds)
        return await self._read_scope(
            scope, lambda: _search.search(
                reader.store, self.embedder, self.config, query, scope, kinds, k, threshold, calls=self.calls,
            ),
            hidden=SearchResult((), tuple(_search.forgetting_reports(kinds))),
        )

    @local_read
    async def lookup(self, scope: Scope, identifier: str, *, rev: str | None = None,
                     origin: str | None = None) -> list[LookupResult]:
        """Read a memory's visible heads or one held revision by public identifier."""
        from neo4j_agent_memory._lookup import lookup

        return await lookup(self, scope, identifier, rev=rev, origin=origin)

    @local_read
    async def context(self, query: str, scope: Scope, token_budget: int | None = None) -> Context:
        """The memory relevant to `query`, assembled into named sections and
        rendered as text (DESIGN.md 8.2), within `token_budget` estimated tokens
        (default: `context.token_budget`). How it is assembled is the `context`
        section of the configuration (`neo4j_agent_memory.context`). No model is
        called beyond the query embedding."""
        return await _context.assemble(self._reader(scope), query, scope, token_budget)

    @local_maintenance
    async def learn(self, scope: Scope) -> FlushResult:
        """Distil skills, offline, from the scope's completed traces (the user's, or with
        user '' the shared scope's), one metered model call per task family that needs
        one (shapes of ADR 0097). With
        `learn.enabled` off (the default) it returns an empty FlushResult without touching
        the store. `flush()` does not run it. Raises ProcessingError carrying the result,
        after doing everything else, when a family failed."""
        if self.config.agents.enabled:
            raise ConfigError("learn() is unavailable with agents.enabled; use skills.distill()")
        scope._check_write(self.config)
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
            async with self._forget.flush():
                return await _learn.learn(self, scope)

    @local_read
    async def recall_procedures(self, task: str, scope: Scope, k: int = 3, char_budget: int | None = None) -> Context:
        """The learned skills and verbatim rules that fit `task` (DESIGN.md 8.3): matched on
        the task signature with user and status filters after the index query, slots reserved
        by kind (`procedures.slots`), each item within `char_budget` characters (default
        `procedures.char_budget`). One section, `procedures`, or none when nothing is found.
        No model is called beyond the query embedding."""
        from neo4j_agent_memory import recall  # no heavy import

        return await recall.recall_procedures(self._reader(scope, ("statement",)), task, scope, k, char_budget)

    @local_read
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

        return await recall.recall_traces(self._reader(scope, ("trace",)), task, scope, k, char_budget)

    @local_read
    async def counts(self, scope: Scope) -> Counts:
        """Count workspace records and indexes, excluding bookkeeping nodes."""
        from neo4j_agent_memory import _workspace
        return await _workspace.counts(self, scope)

    @local_unsupported
    async def wipe(self, scope: Scope, *, keep_workbench: bool = True) -> int:
        """Remove workspace data in batches, preserving deletion records and the store origin."""
        from neo4j_agent_memory import _workspace
        return await _workspace.wipe(self, scope, keep_workbench)

    @local_write(deletes=True)
    async def forget_memory(self, scope: Scope, identifier: str, *, reason: str, rev: str | None = None,
                            by: str | None = None) -> None:
        """Forget one readable memory or revision and retain a content-free deletion record."""
        from neo4j_agent_memory import forgetting
        await forgetting.forget_memory(self, scope, identifier, reason=reason, rev=rev, by=by)

    @local_write(deletes=True, check=check_conversation)
    async def forget(self, scope: Scope, *, reason: str = "user_request", by: str | None = None) -> None:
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
        under the flush lock. A whole-user job hides the user, waits for other workers'
        live flush leases for that user, then deletes in resumable transactions of at
        most `forget.batch_nodes` nodes per label, without that lock. When
        the store holds nothing of a scope's conversation (it never existed, was forgotten
        already or is another user's), the statements that reset something of the whole user
        (community summaries, the graph analytics' results) do nothing. The verb's name is
        ADR 0080's."""
        self._writable()
        from neo4j_agent_memory import forgetting
        from neo4j_agent_memory.errors import VisibilityError
        from neo4j_agent_memory._erase_levels import erase_agent

        scope._check_enabled(self.config)
        if self.config.agents.enabled:
            if scope._wide == "agent":
                context = await forgetting.deletion_context(self, scope, reason, by)
                async with self._flush_lock():
                    await erase_agent(self, cast(str, scope.agent_id), context)
                return
            if not scope.user_id:
                raise VisibilityError("use wipe to empty the workspace")
            if not scope.conversation_id and (scope.agent_id or scope.team_id):
                raise ValueError("use Scope(user_id) to erase a user, or name a conversation")
        scope._check_write(self.config)
        context = await forgetting.deletion_context(self, scope, reason, by)
        if scope.conversation_id is None:
            await self._erase_user(scope, context)
        else:
            async with self._flush_lock():
                async with self._scoped_write(scope) as commit:
                    while True:
                        condition = await forgetting.flush_progress(self, scope, scope.conversation_id)
                        if await commit(await self._forget_transaction_ops(scope, context), condition=condition):
                            break
                    self._clear_retrievals(scope.user_id)

    def _clear_retrievals(self, user: str) -> None:
        if self._retrievals is not None:
            self._retrievals.pop(user, None)

    async def _erase_user(self, scope: Scope, context: dict | None = None, *, generation: int | None = None) -> bool:
        from neo4j_agent_memory import forgetting
        from neo4j_agent_memory._erase_levels import across_levels
        from neo4j_agent_memory.schema.erasure_records import erasure_id
        if context is None:
            context = await forgetting.deletion_context(self, scope, "user_request", None)

        async def erase() -> bool:
            async with self._serial(erasure_id(scope.user_id)):
                return await self._forget.erase(
                    scope, context, lambda: self._clear_retrievals(scope.user_id),
                    self._forget_transaction_ops, partial(across_levels, self),
                    partial(self._prepare_batch, purpose="metadata"), generation=generation,
                )

        if self._forget.batch_nodes is None:
            async with self._flush_lock():
                return await erase()
        return await erase()

    async def _forget_transaction_ops(self, scope: Scope, context: dict | None = None) -> list[tuple[str, Mapping[str, Any]]]:
        params: dict[str, Any] = dict(scope.params())
        found = True
        if scope.conversation_id is not None:
            found = int((await self._read(Q.FORGET_CONVERSATION_FOUND, params))[0]["n"]) > 0
        params["conversationFound"] = found
        from neo4j_agent_memory import forgetting
        from neo4j_agent_memory._erase_levels import across_levels
        ops: list[Op] = [
            (statement, {**params, "rows": []} if statement == Q.CLEAR_SCOPE_COMMUNITY_SUMMARIES else params)
            for statement in Q.forget_statements(scope)
        ]
        if context is None:
            context = await forgetting.deletion_context(self, scope, "user_request", None)
        # An explicit entity contribution can name a conversation without
        # having written a message or created a Conversation node.
        if found or scope.user_id:
            extra = [op for batch in await across_levels(self, scope, context) for op in batch]
            ops = extra + ops
        if found:
            ops += await forgetting.transaction_records(self, ops, context)
        return ops

    async def close(self) -> None:
        await self.store.close()

    async def __aenter__(self) -> Memory:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    # --- internals -----------------------------------------------------------------

    async def _refuse_forgetting(self, scope: Scope, supplied: datetime | None = None) -> None:
        self._check_write_admitted(not await self._forget.hidden(scope.user_id, supplied))

    @staticmethod
    def _check_write_admitted(admitted: bool | WriteOutcome) -> None:
        if not admitted:
            raise ScopeError("this user is being forgotten; write again after forget() returns")

    def _reader(self, scope: Scope, kinds: Sequence[str] = ()) -> Memory:
        """A per-call view shared by all legs and provenance reads. Never change the caller's store."""
        scope._check_enabled(self.config)
        if not self.config.agents.enabled:
            return self
        from copy import copy

        from neo4j_agent_memory._levels import SpaceReader

        reader = copy(self)
        reader.store = SpaceReader(self.store, self._forget, scope, kinds, curated=self.config.curation.enabled)
        return reader

    async def _read_scope(self, scope: Scope, read: Callable[[], Awaitable[_T]], *, hidden: _T) -> _T:
        return await self._forget.read(scope.user_id, read, hidden)

    async def _read_scoped(self, scope: Scope, cypher: str, params: Mapping[str, Any]) -> list[dict[str, Any]]:
        kind = "message" if cypher in (Q.CONVERSATION_GET, Q.CONVERSATIONS_LIST) else (
            "trace" if cypher in (Q.TRACES_LIST, Q.TOOL_STATS) else "entity")
        reader = self._reader(scope, (kind,))
        return await self._read_scope(scope, lambda: reader._read(cypher, params), hidden=[])

    def _flush_lock(self) -> asyncio.Lock:
        """The flush lock of the running event loop."""
        loop = asyncio.get_running_loop()
        if self._lock is None or self._lock[0] is not loop:
            self._lock = (loop, asyncio.Lock())
        return self._lock[1]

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

    async def _entity_key_spec(self, scope: Scope, *, workspace: bool = False) -> tuple[str | None, str]:
        """Return the level and UUID domain for new entities.

        A level prefix may itself be part of a version 1 user id. Reusing
        the old UUID domain after key rewriting can therefore alias two
        owners. The existing entity keeps its id when a merge finds it.
        """
        migrated = await _schema.uses_level_keys(self.store)
        level = "workspace" if workspace else None
        if migrated and not workspace:
            level = "personal" if scope.user_id else "workspace"
        return level, "entity-v2" if migrated else "entity"

    def _writable(self) -> None:
        if self.read_only:
            raise ReadOnlyError("this Memory is read-only")

    async def _prepare_write(self, ops: Sequence[tuple[str, Mapping[str, Any]]]) -> None:
        self._writable()
        for _, params in ops:
            check_embeddings(params, self.config.embedding.dimensions)
        await _schema.require_schema_record(self.store)

    async def _prepare_batch(self, ops: Sequence[Op], purpose: Purpose,
                             effects: WriteEffects | None = None) -> Sequence[Op]:
        batch = await _augment_batch(self, ops, purpose, effects)
        await self._prepare_write(batch)
        return batch

    async def _write_metadata(self, ops: Sequence[tuple[str, Mapping[str, Any]]]) -> None:
        """Write internal metadata with no user ownership, such as stage model evidence."""
        ops = await self._prepare_batch(ops, "metadata")
        await self.store.write_batch(ops)

    async def _write_guarded_metadata(self, ops: Sequence[Op], condition: CommitCondition) -> WriteOutcome:
        """Commit internal metadata and its bookkeeping under one condition."""
        batch = await self._prepare_batch(ops, "metadata")
        return await commit_guarded(self.store, batch, condition)

    @asynccontextmanager
    async def _scoped_write(self, scope: Scope, supplied: datetime | None = None) -> AsyncIterator[_Commit]:
        """Admit a direct operation before preparation and bind its commit to that admission."""
        self._writable()
        scope._check_write(self.config)
        if scope.agent_id and not (isinstance(scope, _SessionScope) and scope._retired is not None):
            from neo4j_agent_memory.spaces import _check_agents

            await _check_agents(self.store, scope.agent_id)
        if scope.agent_id and scope.conversation_id:
            from neo4j_agent_memory.namespaces._conversations import check_agent

            await check_agent(self._read, scope, Q.CONVERSATION_AGENT, scope.params())
        with self._forget.intent(scope.user_id) as intent:
            self._check_write_admitted(await self._forget.admit(
                scope.user_id, intent, supplied, guarded=not self.config.local.enabled,
            ))

            async def commit(ops: Sequence[Op], *, effects: WriteEffects | None = None,
                             condition: CommitCondition | None = None) -> WriteOutcome:
                batch = await self._prepare_batch(ops, "direct", effects)
                outcome = await self._commit_for_user(scope.user_id, batch, delayed=False, intent=intent,
                                                      condition=condition)
                if outcome is not WriteOutcome.PRECONDITION_FAILED:
                    self._check_write_admitted(outcome)
                return outcome

            yield commit

    async def _write_for_user(self, user_id: str, ops: Sequence[tuple[str, Mapping[str, Any]]], *,
                              fence: LeaseFence | None = None, condition: CommitCondition | None = None) -> WriteOutcome:
        """Commit delayed user work while holding the erase job's write barrier."""
        batch = await self._prepare_batch(ops, "derived")
        return await self._commit_for_user(user_id, batch, delayed=True, fence=fence, condition=condition)

    async def _commit_for_user(self, user_id: str, ops: Sequence[Op], *, delayed: bool,
                               intent: _WriteIntent | None = None, fence: LeaseFence | None = None,
                               condition: CommitCondition | None = None) -> WriteOutcome:
        if self.config.agents.enabled and self.config.agents.max_items_per_day is not None:
            from neo4j_agent_memory.write.quota import charged

            async with charged(self, ops) as batch:
                return await self._forget.write(user_id, batch, delayed=delayed, intent=intent, fence=fence, condition=condition)
        return await self._forget.write(user_id, ops, delayed=delayed, intent=intent, fence=fence, condition=condition)

    async def _read(self, cypher: str, params: Mapping[str, Any]) -> list[dict[str, Any]]:
        if self.config.local.enabled:
            from neo4j_agent_memory._local_stages import READS

            cypher = READS.get(cypher, cypher)
        return await self.store.read(cypher, params)

    async def _embed(self, texts: Sequence[str | None]) -> list[list[float] | None]:
        """Embeddings for the non-empty texts, None for the rest or without an embedder."""
        if self.embedder is None:
            return [None] * len(texts)
        wanted = [i for i, text in enumerate(texts) if text]
        vectors = await embed_texts(
            self.embedder, [cast(str, texts[i]) for i in wanted], self.config.embedding.dimensions,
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
        reader = self._reader(scope, (kind,))

        async def search() -> SearchResult:
            embedding = await _search.query_embedding(self.embedder, self.config, query, self.calls)
            hits, reports = await _search.search_kind(
                reader.store, self.config, query, scope, kind, limit, embedding,
                threshold=threshold, category=category, success_only=success_only,
            )
            return SearchResult(tuple(hits), tuple(reports))

        return await self._read_scope(
            scope, search, hidden=SearchResult((), tuple(_search.forgetting_reports((kind,)))),
        )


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
