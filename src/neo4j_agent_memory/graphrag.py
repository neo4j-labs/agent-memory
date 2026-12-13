"""The core presented to neo4j-graphrag (DESIGN.md section 4; ADR 0110).

- `MemoryMessageHistory`: a `MessageHistory` over a conversation, for
  `GraphRAG.search(message_history=...)`.
- `MemoryContextRetriever`: a `Retriever` whose results are the lines of the assembled
  context (`Memory.context`), so a `GraphRAG` pipeline answers from memory.
- `MemorySearchRetriever`: a `Retriever` over `Memory.search` hits.
- `MemoryKGWriter`: a `KGWriter` that writes a KG-builder pipeline's graph into the memory
  graph as one user's entities and relationships.
- `MemoryEntityResolver`: an `EntityResolver` that runs the core's resolve stage.

The history and the retrievers work over any synchronous memory (`SyncMemoryAPI`,
`neo4j_agent_memory.sync.SyncMemory`); the writer and the resolver use the core's own
queries and need its `Memory` (or a `SyncMemory` over one).

Importing this module loads neo4j-graphrag's base classes, and with them `neo4j`,
`neo4j_graphrag.llm`, numpy, pandas and pyarrow; `neo4j_agent_memory/__init__.py` does
not import it. No model is called here: a `GraphRAG` pipeline's LLM is the caller's, and
the resolver's judge (with `resolve.judge` on) is the resolve stage's own metered call.
"""

import asyncio
from collections import Counter
from typing import Any, Optional, Sequence

import neo4j
from neo4j_graphrag.components.kg_writer import KGWriter, KGWriterModel
from neo4j_graphrag.components.resolver import EntityResolver
from neo4j_graphrag.components.types import LexicalGraphConfig, Neo4jGraph, ResolutionStats
from neo4j_graphrag.message_history import MessageHistory
from neo4j_graphrag.retrievers.base import Retriever
from neo4j_graphrag.types import LLMMessage, RawSearchResult, RetrieverResultItem
from pydantic import validate_call

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.api import _require_sync
from neo4j_agent_memory.checks import check_count
from neo4j_agent_memory.config import any_stage_enabled
from neo4j_agent_memory.keys import derived_id, entity_key, normalise_name, relation_type, mint
from neo4j_agent_memory.memory import Memory
from neo4j_agent_memory.scope import Scope
from neo4j_agent_memory.search import shown_reason
from neo4j_agent_memory.sync import SyncMemory
from neo4j_agent_memory.tools import render_hit

__all__ = [
    "MemoryContextRetriever",
    "MemoryEntityResolver",
    "MemoryKGWriter",
    "MemoryMessageHistory",
    "MemorySearchRetriever",
]

_HISTORY_ROLES = ("user", "assistant", "system")
# Relationship properties the core keeps itself, never taken from a graph.
_RESERVED_EDGE_PROPERTIES = frozenset({"id", "predicate", "firstSeenAt", "lastSeenAt", "method"})


def _check_scope(scope: Any, who: str) -> Scope:
    if not isinstance(scope, Scope):
        raise TypeError(f"{who} needs a neo4j_agent_memory.Scope, got {type(scope).__name__}")
    return scope


def _check_window(window: Any) -> Optional[int]:
    check_count(window, "window", optional=True)
    return window


def _user_level(scope: Scope, who: str) -> Scope:
    if scope.conversation_id is not None:
        raise ValueError(f"{who} writes user-level entities: pass a Scope without a conversation_id")
    return scope


def _core_memory(memory: Any, who: str) -> "tuple[Memory, Optional[SyncMemory]]":
    if isinstance(memory, Memory):
        return memory, None
    if isinstance(memory, SyncMemory) and isinstance(memory.memory, Memory):
        return memory.memory, memory
    raise TypeError(f"{who} writes through the core's own queries and needs neo4j_agent_memory.Memory, or a SyncMemory over one")


# --- The message history ------------------------------------------------------------


class MemoryMessageHistory(MessageHistory):
    """A conversation of memory as a neo4j-graphrag `MessageHistory`.

    `messages` reads the conversation (its last `window` stored messages when given;
    messages of role `tool` are left out, so fewer than `window` may come back).
    `add_messages` stores all of its messages in one write, or none. `clear()` calls
    `forget` on the conversation: it removes the conversation's messages and everything
    recorded in it (its traces, steps, tool calls and statements), not only messages.

    `GraphRAG.search(message_history=...)` reads `messages` once, asks its own LLM for a
    summary of them (one extra call of the caller's LLM), and sends the retriever the
    summary with the question in place of the question alone. It does not store the new
    question or answer; call `add_messages` for that.
    """

    def __init__(self, memory: Any, scope: Scope, *, window: Optional[int] = None) -> None:
        _require_sync(memory, "MemoryMessageHistory")
        scope = _check_scope(scope, "MemoryMessageHistory")
        if scope.conversation_id is None:
            raise ValueError("MemoryMessageHistory needs a Scope with a conversation_id")
        self.memory = memory
        self.scope = scope
        self.window = _check_window(window)

    @property
    def messages(self) -> list[LLMMessage]:
        conversation = self.memory.short_term.get_conversation(self.scope, limit=self.window)
        if conversation is None:
            return []
        return [
            LLMMessage(role=message.role, content=message.content)
            for message in conversation.messages
            if message.role in _HISTORY_ROLES
        ]

    def add_message(self, message: LLMMessage) -> None:
        self.add_messages([message])

    def add_messages(self, messages: list[LLMMessage]) -> None:
        rows = []
        for message in messages:
            if not hasattr(message, "get") or message.get("role") not in _HISTORY_ROLES:
                role = message.get("role") if hasattr(message, "get") else message
                raise ValueError(f"a history message's role must be one of {list(_HISTORY_ROLES)}, got {role!r}")
            if not isinstance(message.get("content"), str):
                raise TypeError(f"a history message's content must be a string, got {type(message.get('content')).__name__}")
            rows.append({"role": message["role"], "content": message["content"]})
        if rows:
            self.memory.remember(self.scope, rows)

    def clear(self) -> None:
        """Forget the conversation: its messages and everything recorded in it."""
        self.memory.forget(self.scope)


# --- The retrievers -------------------------------------------------------------------
#
# Neither calls Retriever.__init__, which needs a neo4j.Driver; neither has a
# `driver`. tests/test_graphrag.py pins that the base class's other methods work so.


class MemoryContextRetriever(Retriever):
    """Memory's assembled context as a neo4j-graphrag retriever: one result item per
    context line, in reading order, with its section, kind and the ids of the stored
    items behind it. `GraphRAG` joins the items with single newlines, so its prompt holds
    the context's lines with other separators than `Context.text`."""

    VERIFY_NEO4J_VERSION = False

    def __init__(self, memory: Any, scope: Scope, *, token_budget: Optional[int] = None) -> None:
        _require_sync(memory, "MemoryContextRetriever")
        self.memory = memory
        self.scope = _check_scope(scope, "MemoryContextRetriever")
        self.token_budget = token_budget

    def get_search_results(self, query_text: str, token_budget: Optional[int] = None) -> RawSearchResult:
        """The memory relevant to `query_text`, within `token_budget` estimated tokens
        (default: the retriever's, then the memory's configured budget)."""
        budget = token_budget if token_budget is not None else self.token_budget
        ctx = self.memory.context(query_text, self.scope, budget)
        rows = [
            {"content": line.text, "section": section.name, "kind": line.kind,
             "sources": list(line.sources), "whole": line.whole}
            for section in ctx.sections
            for line in section.lines
        ]
        metadata = {
            "tokens": ctx.tokens,
            "token_budget": ctx.token_budget,
            "sections": [section.name for section in ctx.sections],
            # Never a leg's application-only state (ADR 0228; search.shown_reason): the crowded and
            # cut flags, and the reason of a leg that carries either.
            "legs": [{"kind": leg.kind, "leg": leg.leg, "status": leg.status, "hits": leg.hits,
                      "reason": shown_reason(leg)} for leg in ctx.legs],
        }
        return RawSearchResult(records=[neo4j.Record(row) for row in rows], metadata=metadata)

    def default_record_formatter(self, record: neo4j.Record) -> RetrieverResultItem:
        return RetrieverResultItem(
            content=record["content"],
            metadata={"section": record["section"], "kind": record["kind"],
                      "sources": record["sources"], "whole": record["whole"]},
        )


class MemorySearchRetriever(Retriever):
    """Memory's search hits as a neo4j-graphrag retriever: one item per hit, best first,
    its text rendered as `neo4j_agent_memory.tools.render_hit` renders it. The result's
    metadata names any leg that could not run (`status == "skipped"`)."""

    VERIFY_NEO4J_VERSION = False

    def __init__(self, memory: Any, scope: Scope, *, kinds: Optional[Sequence[str]] = None, top_k: int = 10) -> None:
        _require_sync(memory, "MemorySearchRetriever")
        check_count(top_k, "top_k")
        self.memory = memory
        self.scope = _check_scope(scope, "MemorySearchRetriever")
        self.kinds = tuple(kinds) if kinds is not None else None
        self.top_k = top_k

    def get_search_results(self, query_text: str, top_k: Optional[int] = None) -> RawSearchResult:
        """The best `top_k` matches for `query_text` in memory."""
        if top_k is None:
            top_k = self.top_k
        else:
            check_count(top_k, "top_k")
        options: dict[str, Any] = {"k": top_k}
        if self.kinds is not None:
            options["kinds"] = self.kinds
        result = self.memory.search(query_text, self.scope, **options)
        rows = [
            {"content": render_hit(hit), "kind": hit.kind, "id": hit.id, "legs": list(hit.legs), "scores": dict(hit.scores)}
            for hit in result.hits
        ]
        skipped = [{"kind": leg.kind, "leg": leg.leg, "status": leg.status, "reason": leg.reason}
                   for leg in result.legs if leg.status == "skipped"]
        return RawSearchResult(records=[neo4j.Record(row) for row in rows], metadata={"skipped": skipped})

    def default_record_formatter(self, record: neo4j.Record) -> RetrieverResultItem:
        return RetrieverResultItem(
            content=record["content"],
            metadata={"kind": record["kind"], "id": record["id"], "legs": record["legs"], "scores": record["scores"]},
        )


# --- The KG writer --------------------------------------------------------------------


def _edge_value(value: Any) -> bool:
    scalar = (str, int, float, bool)
    return isinstance(value, scalar) or (isinstance(value, list) and all(isinstance(v, scalar) for v in value))


class MemoryKGWriter(KGWriter):
    """Writes a neo4j-graphrag KG-builder graph into memory as one user's entities and
    relationships, with exactly `long_term.add_entity`'s and `add_relationship`'s writes.

    - The lexical graph (documents, chunks and their relationships) is skipped: schema
      version 1 has no node for them. Build the pipeline with `create_lexical_graph=False`
      to send none.
    - A node's `label` is the entity type and its `name` property the name, checked as the
      extract stage checks them (empty names, over-long names and pronouns are refused;
      the type is lower-cased); its `description` is kept. Other properties and the
      pipeline's embeddings are dropped and counted.
    - The entities are explicit (stored by the caller, no extract-stage origin marker), so
      one of them survives a merge with an extracted entity (ADR 0082).
    - A relationship type on `long_term.allowed_relations` is written as that type, any
      other as `RELATED_TO` with the name in `predicate`.
    - Running it twice with the same graph writes the same nodes and edges.

    The result's metadata has neo4j-graphrag's `statistics`, the live id of each entity
    sent (`entity_ids`, for `MemoryEntityResolver.run`), and what was skipped by reason.
    """

    def __init__(self, memory: Any, scope: Scope) -> None:
        self._memory, self._sync = _core_memory(memory, "MemoryKGWriter")
        self.scope = _user_level(_check_scope(scope, "MemoryKGWriter"), "MemoryKGWriter")

    @validate_call
    async def run(
        self,
        graph: Neo4jGraph,
        lexical_graph_config: LexicalGraphConfig = LexicalGraphConfig(),
    ) -> KGWriterModel:
        if self._sync is not None:
            return await self._sync._arun(self._write, graph, lexical_graph_config)
        return await self._write(graph, lexical_graph_config)

    async def _write(self, graph: Neo4jGraph, lexical: LexicalGraphConfig) -> KGWriterModel:
        from neo4j_agent_memory.write.extract import ExtractOutput  # the extract stage's own checks

        memory, scope = self._memory, self.scope
        memory._writable()
        skipped: Counter = Counter()
        lexical_labels = set(lexical.lexical_graph_node_labels)
        lexical_types = set(lexical.lexical_graph_relationship_types)
        lexical_ids: set[str] = set()
        checked = ExtractOutput(max_entities=max(1, len(graph.nodes)))
        by_node: dict[str, Any] = {}
        for node in graph.nodes:
            if node.label in lexical_labels:
                lexical_ids.add(node.id)
                skipped["lexical_nodes"] += 1
                continue
            name, description = node.properties.get("name"), node.properties.get("description")
            candidate = checked.add(name, node.label, description if isinstance(description, str) else None, None)
            if candidate is None:
                continue
            by_node[node.id] = candidate
            skipped["properties"] += sum(
                1 for key, value in node.properties.items()
                if key != "name" and not (key == "description" and isinstance(value, str))
            )
            skipped["embedding_properties"] += len(node.embedding_properties)
        for reason, n in checked.dropped.items():
            skipped[reason] += n

        candidates = checked.candidates
        key_level, domain = await memory._entity_key_spec(scope)
        keys = [entity_key(scope, c.type, c.name, level=key_level) for c in candidates]
        async with memory._scoped_write(scope) as commit:
            vectors = await memory._embed([f"{c.name}: {c.description}" if c.description else c.name for c in candidates])
            rows = [
                {**mint("explicit"), "key": key, "id": derived_id(domain, key), "name": c.name, "normName": normalise_name(c.name),
                 "type": c.type, "description": c.description, "embedding": vector}
                for key, c, vector in zip(keys, candidates, vectors)
            ]
            live: dict[str, str] = {}
            if rows:
                params = {**scope.params(), "now": memory._now(), "entities": rows}
                ops = [(Q.ENTITIES_WRITE, params)]
                if any_stage_enabled(memory.config):
                    ops.append((Q.ENTITY_EXPLICIT_WRITE, params))  # stored by the caller: explicit (ADR 0084)
                await commit(ops)
                for row in await memory._read(Q.ENTITIES_BY_KEYS, {**scope.params(), "keys": keys}):
                    live[row["key"]] = row["mergedInto"] or row["id"]
            key_of = {id(c): key for c, key in zip(candidates, keys)}

            allowed = memory.config.long_term.allowed_relations
            edges: dict[str, tuple[str, str, str, Optional[str], str, dict[str, Any]]] = {}
            for rel in graph.relationships:
                if rel.type in lexical_types or rel.start_node_id in lexical_ids or rel.end_node_id in lexical_ids:
                    skipped["lexical_relationships"] += 1
                    continue
                start, end = by_node.get(rel.start_node_id), by_node.get(rel.end_node_id)
                source = live.get(key_of[id(start)]) if start is not None else None
                target = live.get(key_of[id(end)]) if end is not None else None
                if source is None or target is None:
                    skipped["relationship_unknown_node"] += 1
                    continue
                if source == target:
                    skipped["relationship_self"] += 1
                    continue
                try:
                    kind, predicate = relation_type(rel.type, allowed)
                except ValueError:
                    skipped["relationship_type"] += 1
                    continue
                props = {}
                for key, value in rel.properties.items():
                    if key in _RESERVED_EDGE_PROPERTIES or not _edge_value(value):
                        skipped["relationship_properties"] += 1
                    else:
                        props[key] = value
                skipped["embedding_properties"] += len(rel.embedding_properties)
                edge_id = derived_id("relationship", source, kind, predicate or "", target)
                edges.setdefault(edge_id, (source, target, kind, predicate, "explicit", props))
            if edges:
                await memory.long_term._write_relationships(scope, commit, list(edges.values()))

        nodes_per_label = Counter(c.type for c in candidates)
        rel_per_type = Counter(edge[2] for edge in edges.values())  # the stored type: RELATED_TO for the fallback
        entity_ids = list(dict.fromkeys(live[key] for key in keys if key in live))
        metadata = {
            "statistics": {
                "node_count": len(rows),
                "relationship_count": len(edges),
                "nodes_per_label": dict(nodes_per_label),
                "rel_per_type": dict(rel_per_type),
                "input_files_count": 0,
                "input_files_total_size_bytes": 0,
            },
            "entity_ids": entity_ids,
            "skipped": {reason: n for reason, n in sorted(skipped.items()) if n > 0},
        }
        return KGWriterModel(status="SUCCESS", metadata=metadata)


# --- The entity resolver --------------------------------------------------------------


class MemoryEntityResolver(EntityResolver):
    """Runs the core's resolve stage (`write.resolve`) over one user's entities: the given
    `entity_ids` (for example a `MemoryKGWriter` result's `metadata["entity_ids"]`), or,
    with none, every live entity of the user, which is slow on a large store.

    It runs with whatever `resolve.*` values the memory's configuration holds, with
    `resolve.enabled` on or off: constructing and running it is the choice to resolve.
    Warning: with a default configuration those are the stage's default thresholds, whose
    effect depends on the data and has not been measured for yours, and the merges they
    decide are written. With `resolve.judge` on, the judge is the stage's own metered model
    call.

    It never overlaps a `flush()` or `forget()` of the same memory (it holds the flush
    lock), reads and writes no stage cursor, and keeps each merge within the user.
    `last_report` is the stage's report of the last run.
    """

    def __init__(self, memory: Any, scope: Scope) -> None:
        # EntityResolver.__init__ needs a neo4j.Driver and is not called; filter_query
        # (a Cypher fragment for neo4j-graphrag's own resolvers) is not supported.
        self._memory, self._sync = _core_memory(memory, "MemoryEntityResolver")
        self.scope = _user_level(_check_scope(scope, "MemoryEntityResolver"), "MemoryEntityResolver")
        self.filter_query = None
        self.last_report: Any = None

    async def run(self, entity_ids: Optional[list[str]] = None) -> ResolutionStats:
        if entity_ids is not None and (
            isinstance(entity_ids, str) or not all(isinstance(i, str) and i for i in entity_ids)
        ):
            raise ValueError("entity_ids must be a list of entity ids (non-empty strings) or None")
        if self._sync is not None:
            return await self._sync._arun(self._resolve, entity_ids)
        return await self._resolve(entity_ids)

    async def _resolve(self, entity_ids: Optional[list[str]]) -> ResolutionStats:
        from neo4j_agent_memory.write import runner
        from neo4j_agent_memory._render import is_user
        from neo4j_agent_memory.write.llm import UserForgotten
        from neo4j_agent_memory.write.resolve import ResolveStage
        from neo4j_agent_memory.write.stage_run import StageRun

        memory, scope = self._memory, self.scope
        memory._writable()
        stage = ResolveStage(memory)
        runner.check_stages(memory, [stage])  # ConfigError before any store access, as flush() raises
        async with memory._flush_lock(), memory._forget.flush():
            await memory._refuse_forgetting(scope)
            run = StageRun(memory, stage, asyncio.Semaphore(memory.config.flush.concurrency))
            if entity_ids is not None:
                wanted = list(dict.fromkeys(entity_ids))
                rows = await memory._read(Q.RESOLVE_ENTITIES_BY_IDS, {**scope.params(), "entityIds": wanted})
                by_id = {row["id"]: row for row in rows}
                work = [by_id[i] for i in wanted if i in by_id]
            else:
                work = await memory._read(Q.RESOLVE_USER_ENTITIES, scope.params())
            work = [row for row in work if not row["mergedInto"] and not is_user(row)]
            try:
                with run.user_work(scope.user_id):
                    await stage.examine_all(run, scope, work)
            except UserForgotten:
                run.drop("the user is being forgotten")
            self.last_report = run.report()
        merges = run.written.get("merges", 0)
        return ResolutionStats(number_of_nodes_to_resolve=len(work), number_of_created_nodes=len(work) - merges)
