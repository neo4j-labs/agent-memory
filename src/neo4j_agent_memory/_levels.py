"""One read's visibility, shared by search, context, recall and all namespace reads.

The public entry point checks *kinds* before reading content. An implicit leg of
a composite read (context, procedure recall) with no readable spaces contributes
nothing. Every leg, including a follow-up fetch by id, uses this same view.

Every targeted Cypher rewrite goes through _rewrite. If a canned statement
changes under a guard, fail before executing an under-filtered read.
"""

from __future__ import annotations

import asyncio
import re
from typing import Any, Mapping, Sequence

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory._forget import ForgetJobs
from neo4j_agent_memory._scope_filter import (
    PERSONAL_ENTITY, SUMMARY_VECTORS, SpaceFilter, _rewrite, distinct_spaces, seek_ids, vector_label,
)
from neo4j_agent_memory.errors import VisibilityError
from neo4j_agent_memory.scope import Scope, _SessionScope
from neo4j_agent_memory.search import _used
from neo4j_agent_memory.spaces import ReadableSpace, _check_agents, readable
from neo4j_agent_memory.stores.base import GraphStore


def _keys(spaces: tuple[ReadableSpace, ...], excluded: set[str], *, curated: bool = False) -> dict[str, tuple[str, ...]]:
    """Apply the isolation table to exact keys and to grants that cover a whole level."""
    keys = [s for s in spaces if s.part != "numbers" and not (
        (s.space.startswith("user:") and s.space[5:] in excluded) or (s.space == "org:" and "" in excluded))]
    runs = tuple(s.space for s in keys if s.space.startswith("user:"))
    agents = tuple(s.space for s in keys if s.space.startswith("agent:"))
    personal = tuple(s.space for s in keys if s.part is None and s.space.startswith(("user:", "org:")))
    statements = tuple(s.space for s in keys if s.part is None)
    return {
        **dict.fromkeys(("Conversation", "Message", "ReasoningTrace", "AgentStep", "ToolCall"), runs),
        **dict.fromkeys(("Entity", "Community", "EntityPath"), personal),
        **dict.fromkeys(("Observation", "Reflection"), tuple(s for s in statements if not s.startswith("user:")) if curated else agents),
        "Statement": statements,
        "Skill": personal + agents,
    }


_LABEL = {
    "message": "Message", "trace": "ReasoningTrace", "entity": "Entity", "observation": "Observation",
    "fact": "Statement", "preference": "Statement", "decision": "Statement", "statement": "Statement",
}


class SpaceReader:
    """Call-local GraphStore view. Discard it after the read, including its wildcard cache."""

    def __init__(self, store: GraphStore, forget: ForgetJobs, scope: Scope, kinds: Sequence[str], *,
                 curated: bool = False):
        self.curated = curated
        self.store = store
        self._forget = forget
        self._spaces = readable(scope)
        self._kinds = kinds
        self._lock = asyncio.Lock()
        retired = scope._retired if isinstance(scope, _SessionScope) else None
        self._checked = retired is not None
        keys = self._check_spaces(retired)
        self._excluded: set[str] | None = None
        self._vectors: dict[str, tuple[str, ...]] = {}
        # A workspace session's own session id isn't one of the runs it reviews.
        self.conversation = None if "user:*" in keys["Message"] else scope.conversation_id

    def __getattr__(self, name: str) -> Any:
        return getattr(self.store, name)

    def _check_spaces(self, retired: frozenset[str] | None) -> dict[str, tuple[str, ...]]:
        if retired:
            self._spaces = tuple(s for s in self._spaces if not (
                s.space.startswith("agent:") and s.space[6:] in retired))
        keys = _keys(self._spaces, set(), curated=self.curated)
        for kind in self._kinds:
            if not keys[_LABEL[kind]]:
                raise VisibilityError(f"no read permission for {kind} content")
        return keys

    async def spaces(self) -> tuple[ReadableSpace, ...]:
        """Concurrent recall legs share the first status read. Sessions checked at dispatch."""
        if not self._checked:
            async with self._lock:
                if not self._checked:
                    retired = await _check_agents(self.store, None, self._spaces)
                    if retired:
                        self._check_spaces(retired)
                    self._checked = True
        return self._spaces

    async def visibility(self) -> SpaceFilter:
        spaces = await self.spaces()
        if self._excluded is None:
            self._excluded = await self._forget.excluded_users()
        return filters(spaces, self._excluded, self.conversation, curated=self.curated)

    async def _expand(self, label: str, visibility: SpaceFilter) -> tuple[str, ...]:
        """One vector equality per distinct readable space; always exclude pending users."""
        if label not in self._vectors:
            keys: dict[str, None] = {}
            for key in visibility.keys[label]:
                if key.endswith(":*"):
                    rows = await self.store.read(distinct_spaces(label), {"prefix": key[:-1]})
                    for row in rows:
                        space = row["space"]
                        if not (space.startswith("user:") and space[5:] in visibility.excluded):
                            keys[space] = None
                elif label != "Entity" or not key.startswith("user:") or await self.store.read(
                    PERSONAL_ENTITY, {"userId": key[5:], "space": key}
                ):
                    keys[key] = None
            self._vectors[label] = tuple(keys)
        return self._vectors[label]

    async def read(self, cypher: str, params: Mapping[str, Any]) -> list[dict[str, Any]]:
        return await self._read_bounded(cypher, params, None)

    async def _read_bounded(self, cypher: str, params: Mapping[str, Any], timeout: float | None) -> list[dict[str, Any]]:
        """GDS projections use the same spaces, including when the query has a timeout."""
        visibility = await self.visibility()
        vector_keys: tuple[str, ...] = ()
        if label := vector_label(cypher):
            vector_keys = await self._expand(label, visibility)
            if not vector_keys:
                return [{"pageSize": 0, "rows": []}] if " AS pageSize" in cypher else []
        text = variant(visibility, cypher, vector_keys)
        values = {**params, **visibility.params}
        bounded = getattr(self.store, "_read_bounded", None)
        if timeout is not None and callable(bounded):
            return await bounded(text, _used(text, values), timeout)
        rows = await self.store.read(text, _used(text, values))
        if cypher in (Q.SUMMARY_NODES_USER, Q.SUMMARY_NODES_SHARED, Q.OUTLINE_USER_SUMMARIES, *SUMMARY_VECTORS.values()):
            await self._filter_sources(rows, visibility)
        return rows

    async def _filter_sources(self, rows: list[dict[str, Any]], visibility: SpaceFilter) -> None:
        """An outline stores ids, not just edges. Do not return ids from unreadable runs."""
        for field, labels in (("sourceMsgIds", ("Message",)), ("sourceObsIds", ("Observation",)),
                              ("sourceIds", ("Observation", "Reflection"))):
            ids = sorted({source for row in rows for source in row.get(field) or ()})
            if not ids:
                continue
            allowed: set[str] = set()
            for label in labels:
                if not visibility.keys[label]:
                    continue
                text = visibility.visible_ids(label)
                found = await self.store.read(text, _used(text, {"ids": ids, **visibility.params}))
                allowed.update(r["id"] for r in found)
            for row in rows:
                if row.get(field):
                    row[field] = [source for source in row[field] if source in allowed]


def filters(spaces: tuple[ReadableSpace, ...], excluded: set[str], conversation: str | None, *,
            curated: bool = False) -> SpaceFilter:
    bound = next((s.bound_to for s in spaces if s.space.startswith("agent:")), ())
    return SpaceFilter(_keys(spaces, excluded, curated=curated), tuple(u for u in bound if u not in excluded), excluded, conversation)


def variant(f: SpaceFilter, query: str, vectors: tuple[str, ...] = ()) -> str:
    """Add guards on traversals whose original single-partition query could trust its source."""
    visible = f.visible
    if query in (Q.GdsGraph.PROJECT_USER_GRAPH, Q.GdsGraph.PAGERANK_STREAM):
        def node(var: str) -> str:
            return "(" + " OR ".join(f"({var}:{label} AND {visible(var, label)})"
                                      for label in ("Message", "Statement", "Entity")) + ")"
        if query == Q.GdsGraph.PAGERANK_STREAM:
            text = _rewrite(query, "e.userId = $userId", visible("e", "Entity"))
            return _rewrite(text, "n.userId = $userId", node("n"))
        text = _rewrite(query, " {userId: $userId}) WHERE NOT", f") WHERE {node('s')} AND NOT")
        return _rewrite(text, "t.userId = $userId", node("t"))
    text = f.bind(query, vectors)
    if query in (Q.SUMMARY_NODES_USER, Q.SUMMARY_NODES_SHARED):
        return _rewrite(query, re.compile(r"^MATCH \(c:Conversation\) .+? RETURN "),
                        "MATCH (c:Conversation)-[:HAS_OBSERVATION|HAS_REFLECTION]->(x) WHERE "
                        + visible("x", "Observation") + " AND x.supersededById IS NULL RETURN ")
    if query == Q.OUTLINE_USER_SUMMARIES:
        outline = _rewrite(query, re.compile(r"^MATCH \(c:Conversation .+? RETURN "),
                           "MATCH (r:Reflection) WHERE r.conversationId IS NULL AND "
                           + visible("r", "Reflection") + " RETURN ")
        return f.seek_spaces(outline, "r", "Reflection")
    if query == Q.RETENTION_OF_OBSERVATIONS:
        return _rewrite(text, visible("c", "Conversation"), visible("o", "Observation"))
    if query == Q.RETENTION_LIST["Observation"]:
        return _rewrite(text, visible("c", "Conversation"), visible("n", "Observation"))
    if query == Q.RECALL_DECISIONS:
        text = _rewrite(text, "RETURN s.id AS id,", "RETURN s.curated AS curated, s.promotedFrom AS agent, s.id AS id,")
    if query == Q.STATEMENT_SOURCE_MESSAGES:
        text = _rewrite(text, " RETURN ", f" AND {visible('m', 'Message')} RETURN ")
    if query in (Q.RECALL_STATEMENT_LINKS, Q.DECISION_FULLTEXT_PAGED, Q.DECISION_VECTOR_SEARCH_USER,
                 Q.DECISION_VECTOR_SEARCH_SHARED) or "COLLECT { MATCH (s)-[r]->(x)" in query:
        # A decision can link to text in another space. Check the target before returning
        # either the text or its id, including inside the paged search's COLLECT subquery.
        target = (f"((x:Statement AND {visible('x', 'Statement')}) OR "
                  f"((x:Message OR x:AgentStep OR x:ToolCall) AND {visible('x', 'Message')}) OR "
                  f"(x:Entity AND {visible('x', 'Entity')}))")
        text = _rewrite(text, "type(r) IN ", f"{target} AND type(r) IN ")
        # RECALL_STATEMENT_LINKS returns columns, only the paged variants return maps.
        if query != Q.RECALL_STATEMENT_LINKS:
            text = _rewrite(text, "targetText: x.text,", "targetText: x.text, curated: x.curated, agent: x.promotedFrom,")
    if query == Q.RECALL_SKILL_MEMBERS:
        text = _rewrite(text, "WHERE sv.id", f"WHERE {visible('rt', 'ReasoningTrace')} AND sv.id")
    if query == Q.RECALL_SKILL_STEPS:
        for var in ("a", "b"):
            text = _rewrite(text, f"({var}:AgentStep) WITH", f"({var}:AgentStep) WHERE {visible(var, 'AgentStep')} WITH")
    if query == Q.STATEMENT_SUPERSESSION:
        text = _rewrite(text, "WHERE o.id", f"WHERE {visible('n', 'Statement')} AND o.id")
        text = _rewrite(text, "WHERE all(r", f"WHERE {visible('s', 'Statement')} AND all(r")
    # Reconciliation stages already name their successor t and use stage_space.
    successor = query in (Q.STATEMENT_SUPERSESSION, Q.STATEMENT_CONTRADICTIONS, Q.CURRENT_STATEMENT_FULLTEXT_PAGED,
                          Q.STATEMENT_VECTOR_SEARCH_CURRENT_USER, Q.STATEMENT_VECTOR_SEARCH_CURRENT_SHARED)
    if (successor or "[:SUPERSEDED_BY]" in text or "[x:SUPERSEDED_BY]" in text) and query not in (
        Q.RECONCILE_KIND_CANDIDATES_USER, Q.RECONCILE_KIND_CANDIDATES_SHARED,
        Q.RECONCILE_KIND_CANDIDATES_OF_IDS_USER, Q.RECONCILE_KIND_CANDIDATES_OF_IDS_SHARED,
    ):
        text = _rewrite(text, "[x:SUPERSEDED_BY]->(:Statement) WHERE x.closed",
                        f"[x:SUPERSEDED_BY]->(later:Statement) WHERE {visible('later', 'Statement')} AND x.closed",
                        count=2 if query == Q.STATEMENT_CONTRADICTIONS else 1)
    if query in (Q.CONVERSATION_GET, Q.CONVERSATIONS_LIST):
        text = _rewrite(text, "RETURN c.id AS id", "RETURN c.agentId AS agentId, c.id AS id")
        text = _rewrite(text, "COUNT { (c)-[:HAS_MESSAGE]->(:Message) }",
                        "COUNT { (c)-[:HAS_MESSAGE]->(m:Message) WHERE m.space = c.space }")
    if query == Q.CONVERSATION_JUDGEMENTS:
        text = _rewrite(text, "MATCH (c:Conversation) WHERE c.id IN $ids",
                        seek_ids("c", "Conversation") + " WHERE " + visible("c", "Conversation"))
    for var, label, param in (("e", "Entity", "entityIds"), ("s", "Statement", "ids"), ("m", "Message", "ids"),
                              ("c", "Community", "communityIds")):
        membership = f"MATCH ({var}:{label}) WHERE {var}.id IN ${param} AND "
        if text.startswith(membership):
            text = _rewrite(text, membership, seek_ids(var, label, param) + " WHERE ")
    if text.startswith("MATCH (x:Entity) WHERE ") and "x.mergedInto IN $entityIds" in text:
        # A reference may point to the live node or a merged alias. Seek both indexes and
        # remove duplicate nodes before checking the candidate's space and continuing the path.
        anchor = f"MATCH (x:Entity) WHERE {visible('x', 'Entity')} AND (x.id IN $entityIds OR x.mergedInto IN $entityIds)"
        text = _rewrite(text, anchor,
                        "CALL () { UNWIND $entityIds AS eid MATCH (x:Entity {id: eid}) RETURN x UNION "
                        "UNWIND $entityIds AS eid MATCH (x:Entity {mergedInto: eid}) RETURN x } "
                        "WITH x WHERE " + visible("x", "Entity"))
    if query in (Q.STANDING_KIND_PAGE_SHARED, Q.STANDING_STATEMENTS_SHARED, Q.STANDING_UNDATED_PAGE_SHARED,
                 Q.STANDING_KIND_PAGE_USER, Q.STANDING_STATEMENTS_USER, Q.STANDING_UNDATED_PAGE_USER):
        text = f.seek_spaces(text, "s", "Statement")
    if query == Q.RETENTION_LIST["Statement"]:
        text = f.seek_spaces(text, "n", "Statement")
    if query == Q.ENTITIES_BY_NAME:
        text = f.seek_spaces(text, "e", "Entity")
    if query == Q.ANCHOR_NORM_ENTITIES:
        text = f.seek_spaces(text, "x", "Entity")
    if query == Q.COMMUNITY_LARGEST:
        text = f.seek_spaces(text, "c", "Community")
    if query in (Q.CONVERSATION_MESSAGES, Q.CONVERSATION_RECENT_MESSAGES, Q.CONVERSATION_STARTS):
        text = _rewrite(text, "(m:Message) WHERE ", f"(m:Message) WHERE {visible('m', 'Message')} AND ")
    if query in (Q.TRACE_STEPS, Q.TRACES_STEPS):
        text = _rewrite(text, "(s:AgentStep) WHERE ", f"(s:AgentStep) WHERE {visible('s', 'AgentStep')} AND ")
        text = _rewrite(text, "(tc:ToolCall) WITH", f"(tc:ToolCall) WHERE {visible('tc', 'ToolCall')} WITH")
    if query == Q.TOOL_STATS:
        text = _rewrite(text, "(tc:ToolCall) WHERE ", f"(tc:ToolCall) WHERE {visible('tc', 'ToolCall')} AND ")
    if query in (Q.STATEMENT_ENTITIES, Q.MESSAGE_ENTITIES):
        source = visible("s", "Statement") if query == Q.STATEMENT_ENTITIES else visible("m", "Message")
        text = _rewrite(text, "(x:Entity) WHERE ", f"(x:Entity) WHERE {source} AND ")
    if query in (Q.BRIDGE_OF_MESSAGES, Q.BRIDGE_OF_STATEMENTS):
        text = _rewrite(text, "(x:Entity) WHERE ", f"(x:Entity) WHERE {visible('x', 'Entity')} AND ")
        source_var = "m" if query == Q.BRIDGE_OF_MESSAGES else "s"
        text = _rewrite(text, f" WITH {source_var},", f" WHERE {visible('t', 'Entity')} WITH {source_var},")
    if query in (Q.ENTITY_LINK_COUNTS_SHARED, Q.ENTITY_LINK_COUNTS_USER):
        for var, label in (("m", "Message"), ("s", "Statement")):
            text = _rewrite(text, f"(:{label}) }}", f"({var}:{label}) WHERE {visible(var, label)} }}")
    return text
