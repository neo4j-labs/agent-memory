"""`memory.long_term`: entities and their relationships, facts and preferences (moved from
`neo4j_agent_memory.memory`)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping, Sequence

from neo4j_agent_memory._write_batch import WriteEffects
from neo4j_agent_memory._local_policy import local_read, local_unsupported, local_write
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.checks import check_count
from neo4j_agent_memory.config import any_stage_enabled
from neo4j_agent_memory.errors import AgentMemoryError, NotFoundError, ScopeError, VisibilityError
from neo4j_agent_memory.keys import derived_id, entity_key, normalise_name, relation_type, sanitise_relation, mint
from neo4j_agent_memory.models import Entity, Fact, Preference, Relationship, SearchResult
from neo4j_agent_memory.namespaces._conversations import ensure_conversation
from neo4j_agent_memory.namespaces._ids import FACT, PREFERENCE, IdRule, RecordIO, Values, caller_id, write_once
from neo4j_agent_memory.schema.v1 import NAMS_FALLBACK_RELATION
from neo4j_agent_memory.scope import Scope

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory, _Commit


# Kept by the core on every entity relationship; callers cannot set them.
_RESERVED_RELATIONSHIP_PROPERTIES = frozenset({"space", "createdByAgent", "id", "predicate", "firstSeenAt", "lastSeenAt"})


def fact_content(subject: str, predicate: str, obj: str) -> dict[str, str]:
    text = f"{subject} {predicate.replace('_', ' ').lower()} {obj}"
    return dict(subject=subject, predicate=predicate, object=obj, text=text)


def preference_content(category: str, preference: str, context: str | None) -> dict[str, str | None]:
    return dict(category=category, preference=preference, context=context, kind="preference", text=preference)


def relationship_row(source: str, target: str, kind: str, predicate: str | None, method: str,
                     props: Mapping[str, Any], *, agent: str | None) -> dict[str, Any]:
    return {
        "sourceId": source, "targetId": target, "type": kind, "predicate": predicate,
        "id": derived_id("relationship", source, kind, predicate or "", target), "method": method,
        **({"createdByAgent": agent} if agent is not None else {}), "props": props,
    }


def relationship_batch(scope: Scope, now, rows: Sequence[dict]) -> list[tuple[str, dict]]:
    typed, fallback = [], []
    for row in rows:
        (fallback if row["type"] == NAMS_FALLBACK_RELATION else typed).append(row)
    return [
        (statement, {**scope.params(), "now": now, "relationships": group})
        for statement, group in ((Q.RELATIONSHIPS_WRITE, typed), (Q.RELATED_TO_WRITE, fallback))
        if group
    ]


class LongTermMemory:
    """Entities and their relationships, facts and preferences."""

    def __init__(self, memory: Memory) -> None:
        self._m = memory
        self._io = RecordIO(memory._read, memory._serial)

    @property
    def _allowed(self) -> tuple[str, ...]:
        return self._m.config.long_term.allowed_relations

    def _workspace_write(self, scope: Scope) -> bool:
        """Keep trusted program calls subject to the same workspace opt-in as sessions."""
        admin = self._m.config.agents.enabled and scope.shared and not scope.agent_id
        if admin and not self._m.config.curation.direct_writes:
            raise VisibilityError("workspace writes require curation.direct_writes")
        return admin

    @local_write(check="add_entity")
    async def add_entity(self, scope: Scope, name: str, entity_type: str, *,
                         description: str | None = None, by: str | None = None) -> Entity:
        """With agents enabled, create or replace the calling agent's contribution.
        The returned entity shows the chosen description, possibly another agent's.

        By default create the entity, or update the one with the same type and
        normalised name. A different surface form is kept as an alias. While a
        write stage is enabled, an entity the extract stage created becomes one
        stored explicitly, which survives a merge with an extracted one (ADR 0082).

        With `extract.key_scope = 'conversation'`, this updates only the
        three-part entity of that type and normalised name, which is the one
        stored by `add_entity` or, on a store switched from user keys, one
        extracted before the switch: entities the extract stage writes under that
        name are separate until resolution's judge finds evidence that they are
        this one (ADR 0154)."""
        self._m._writable()
        admin = self._workspace_write(scope)
        async with self._m._scoped_write(scope) as commit:
            level = "workspace" if self._m.config.agents.enabled else None
            key_level, domain = await self._m._entity_key_spec(scope, workspace=level is not None)
            key = entity_key(scope, entity_type, name, level=key_level)
            agent = scope.agent_id
            writer = scope
            if level:
                scope = Scope("", workspace_id=scope.workspace_id)
            text = f"{name}: {description}" if description else name
            async with self._m._serial(f"entity:{key}"):  # the check and the write, as ADR 0255 has them
                await self._check_merge_target(scope, key)  # before the embedding, too
                row = {
                    **mint("explicit", scope=writer, by=by),
                    "key": key,
                    **({"createdByAgent": agent or ""} if level else {}),
                    "id": derived_id(domain, key),
                    "name": name,
                    "normName": normalise_name(name),
                    "type": entity_type,
                    "description": description,
                }
                contributions = []
                if level:
                    from neo4j_agent_memory.write.contributions import prepare

                    now = self._m._now()
                    contributions = await prepare(self._m, [row], agent or "", now, admin=admin)
                    canonical = row.pop("canonical", name)
                    text = f"{canonical}: {row['description']}" if row["description"] else canonical
                row["embedding"] = (await self._m._embed([text]))[0]
                params = {**scope.params(), "now": now if level else self._m._now(), "entities": [row]}
                ops = [(Q.ENTITIES_WRITE, params), *contributions]
                if any_stage_enabled(self._m.config):
                    ops.append((Q.ENTITY_EXPLICIT_WRITE, params))  # stored by the caller: explicit (ADR 0084)
                marks = {"EntityContribution": [item["id"] for _, data in contributions
                                                for item in data["contributions"]]} if contributions else {}
                await commit(ops, effects=WriteEffects(revision=("Entity", row), marks=marks))
                stored = await self._m._read(Q.ENTITY_BY_KEY, {**scope.params(), "key": key})
        if not stored:
            raise ScopeError(f"entity {key!r} was not written")
        entity = Entity.from_row(stored[0])
        if entity.merged_into:
            # ENTITIES_WRITE updated the entity this one was merged into, which is live.
            entity = await self._get_entity(scope, entity.merged_into)
        return entity

    async def _check_merge_target(self, scope: Scope, key: str) -> None:
        """Refuses, before ENTITIES_WRITE, an update that would reach no live entity: the keyed
        entity was merged into one that is not in the scope, or that was itself merged again."""
        rows = await self._m._read(Q.ENTITY_MERGE_TARGET, {**scope.params(), "key": key})
        merged_into = rows[0]["mergedInto"] if rows else None
        if not merged_into:
            return
        if rows[0]["targetId"] is None:
            raise NotFoundError(f"no entity {merged_into} in this scope")
        if rows[0]["targetMergedInto"]:
            raise AgentMemoryError(
                f"entity {key!r} was merged into {merged_into}, which was itself merged into "
                f"{rows[0]['targetMergedInto']}; the update would reach a merged-away entity. Merge chains are not followed."
            )

    @local_read
    async def get_entity(self, scope: Scope, entity_id: str) -> Entity:
        rows = await self._m._read_scoped(scope, Q.ENTITY_BY_ID, {**scope.params(), "entityId": entity_id})
        return self._entity_row(rows, entity_id)

    async def _get_entity(self, scope: Scope, entity_id: str) -> Entity:
        rows = await self._m._read(Q.ENTITY_BY_ID, {**scope.params(), "entityId": entity_id})
        return self._entity_row(rows, entity_id)

    @staticmethod
    def _entity_row(rows: Sequence[Mapping[str, Any]], entity_id: str) -> Entity:
        if not rows:
            raise NotFoundError(f"no entity {entity_id} in this scope")
        return Entity.from_row(rows[0])

    @local_read
    async def get_entity_by_name(self, scope: Scope, name: str) -> Entity | None:
        """The live entity with this exact name (or alias), or None."""
        rows = await self._m._read_scoped(scope, Q.ENTITIES_BY_NAME, {**scope.params(), "name": name})
        return Entity.from_row(rows[0]) if rows else None

    @local_read
    async def search_entities(self, scope: Scope, query: str, *, limit: int = 10) -> SearchResult:
        return await self._m._search("entity", query, scope, limit=limit)

    @local_write(check="add_relationship")
    async def add_relationship(
        self,
        scope: Scope,
        source_id: str,
        target_id: str,
        relationship_type: str,
        *,
        properties: Mapping[str, Any] | None = None,
    ) -> Relationship:
        """A typed edge when the type is on `long_term.allowed_relations`,
        otherwise RELATED_TO with the name in `predicate`."""
        self._m._writable()
        self._workspace_write(scope)
        async with self._m._scoped_write(scope) as commit:
            agent = scope.agent_id
            if self._m.config.agents.enabled:
                scope = Scope("", workspace_id=scope.workspace_id, agent_id=agent)
            props = dict(properties or {})
            reserved = sorted(_RESERVED_RELATIONSHIP_PROPERTIES & props.keys())
            if reserved:
                raise ValueError(f"relationship properties {reserved} are set by the core")
            kind, predicate = relation_type(relationship_type, self._allowed)
            for entity_id in (source_id, target_id):
                # The write skips a merged-away end, where the edge would be invisible; say why instead.
                merged_into = (await self._get_entity(scope, entity_id)).merged_into
                if merged_into:
                    raise ValueError(f"entity {entity_id} was merged into {merged_into}; relate {merged_into} instead")
            await self._write_relationships(scope, commit, [(source_id, target_id, kind, predicate, "explicit", props)])
            rows = await self._m._read(
                Q.RELATIONSHIP_GET,
                {**scope.params(), "sourceId": source_id, "targetId": target_id, "type": kind, "predicate": predicate},
            )
            if not rows:
                raise NotFoundError(f"entity {source_id} or {target_id} is not a live entity in this scope")
            row = rows[0]
            extra = {k: v for k, v in row["properties"].items() if k not in ("id", "predicate", "space", "createdByAgent")}
            if self._m.config.local.enabled:
                extra.pop("journalId", None)
                extra.pop("syncState", None)
            return Relationship(row["id"], row["sourceId"], row["targetId"], row["type"], row["predicate"], extra)

    @local_read
    async def get_related_entities(
        self, scope: Scope, entity_id: str, *, relationship_type: str | None = None, depth: int = 1
    ) -> list[Entity]:
        """Live entities within `depth` hops over entity relationships, in either
        direction. With `relationship_type`, only over edges of that relation."""
        check_count(depth, "depth", maximum=Q.MAX_RELATION_DEPTH)
        params = {
            **scope.params(),
            "entityId": entity_id,
            "depth": depth,
            "relationTypes": [*self._allowed, NAMS_FALLBACK_RELATION],
            **self._relation_filter(relationship_type),
        }
        return [Entity.from_row(row) for row in await self._m._read_scoped(scope, Q.RELATED_ENTITIES, params)]

    def _relation_filter(self, relationship_type: str | None) -> dict[str, str | None]:
        """RELATED_ENTITIES's filter, one of three: every relation (both None), one relationship
        type (`relationType`), or the RELATED_TO edges with one predicate (`predicate`)."""
        if relationship_type is None:
            return {"relationType": None, "predicate": None}
        if sanitise_relation(relationship_type) == NAMS_FALLBACK_RELATION:
            return {"relationType": NAMS_FALLBACK_RELATION, "predicate": None}
        kind, predicate = relation_type(relationship_type, self._allowed)
        if predicate is not None:
            return {"relationType": None, "predicate": predicate}
        return {"relationType": kind, "predicate": None}

    @local_unsupported
    async def merge_duplicate_entities(
        self, scope: Scope, source_id: str, target_id: str, *, canonical_name: str | None = None, by: str | None = None
    ) -> Entity:
        """Merge source into target: the target gains the source's relationships
        and names. The merged-away entity points to the target via `mergedInto`."""
        self._m._writable()
        self._workspace_write(scope)
        async with self._m._scoped_write(scope) as commit:
            writer = scope
            if self._m.config.agents.enabled:
                scope = Scope("", workspace_id=scope.workspace_id, agent_id=scope.agent_id)
            if source_id == target_id:
                raise ValueError("cannot merge an entity into itself")
            for entity_id in (source_id, target_id):
                if (await self._get_entity(scope, entity_id)).merged_into:
                    raise ValueError(f"entity {entity_id} has already been merged")
            rows = await self._m._read(
                Q.ENTITY_RELATIONSHIPS,
                {**scope.params(), "entityId": source_id, "relationTypes": [*self._allowed, NAMS_FALLBACK_RELATION]},
            )
            copies = []
            for row in rows:
                if row["otherId"] == target_id:
                    continue
                ends = (target_id, row["otherId"]) if row["outgoing"] else (row["otherId"], target_id)
                props = {k: v for k, v in row["properties"].items() if k not in _RESERVED_RELATIONSHIP_PROPERTIES}
                props.pop("method", None)
                copies.append((*ends, row["type"], row["predicate"], "merge", props))
            merge = (
                Q.ENTITY_MERGE,
                {
                    **scope.params(),
                    **mint("explicit", scope=writer, by=by),
                    "sourceId": source_id,
                    "targetId": target_id,
                    "canonicalName": canonical_name,
                    "now": self._m._now(),
                },
            )
            await self._write_relationships(scope, commit, copies, extra=[merge, (Q.ENTITY_MERGE_REPOINT, merge[1])])
            return await self._get_entity(scope, target_id)

    async def _write_relationships(
        self,
        scope: Scope,
        commit: _Commit,
        edges: Sequence[tuple[str, str, str, str | None, str, dict[str, Any]]],
        *,
        extra: Sequence[tuple[str, Mapping[str, Any]]] = (),
    ) -> None:
        rows = []
        agent = (scope.agent_id or "") if self._m.config.agents.enabled else None
        for source, target, kind, predicate, method, props in edges:
            if kind != NAMS_FALLBACK_RELATION and kind not in self._allowed:
                raise ValueError(f"relationship type {kind!r} is not on long_term.allowed_relations")
            rows.append(relationship_row(source, target, kind, predicate, method, props, agent=agent))
        ops = relationship_batch(scope, self._m._now(), rows)
        await commit([*ops, *extra], effects=WriteEffects(marks={"relationship": [row["id"] for row in rows]}))

    @local_write(target=("Statement", "statement_id"), generated=("statement_id", None))
    async def add_fact(
        self, scope: Scope, subject: str, predicate: str, obj: str, *, statement_id: str | None = None,
        level: str | None = None, by: str | None = None,
    ) -> Fact:
        """Store a subject-predicate-object fact as a Statement:Fact. Rules of `statement_id` and of
        the scope's conversation: `_add_statement`."""
        props = fact_content(subject, predicate, obj)
        return Fact.from_row(await self._add_statement(scope, FACT, props, statement_id, level, by))

    @local_write(target=("Statement", "statement_id"), generated=("statement_id", None))
    async def add_preference(
        self,
        scope: Scope,
        category: str,
        preference: str,
        *,
        context: str | None = None,
        statement_id: str | None = None,
        level: str | None = None, by: str | None = None,
    ) -> Preference:
        """Store a preference as a Statement:Preference. Rules of `statement_id` and of the scope's
        conversation: `_add_statement`."""
        props = preference_content(category, preference, context)
        return Preference.from_row(await self._add_statement(scope, PREFERENCE, props, statement_id, level, by))

    @local_read
    async def search_preferences(
        self, scope: Scope, query: str, *, category: str | None = None, limit: int = 10
    ) -> SearchResult:
        return await self._m._search("preference", query, scope, limit=limit, category=category)

    @local_read
    async def search_facts(self, scope: Scope, query: str, *, limit: int = 10) -> SearchResult:
        return await self._m._search("fact", query, scope, limit=limit)

    async def _add_statement(
        self, scope: Scope, rule: IdRule, props: dict[str, Any], statement_id: str | None, level: str | None, by: str | None
    ) -> dict[str, Any]:
        """Write one fact or preference (`rule`: FACT or PREFERENCE). With `statement_id`, a
        statement of the scope of that kind, with these values and conversation, is returned as
        stored and nothing is written; one with other values raises IdConflictError, and an id
        another scope holds raises ScopeError, before anything is written (`_ids.write_once`).
        With a conversation in the scope, the conversation is created on first use, and one of
        another scope is refused before anything is written."""
        self._m._writable()
        space = scope._statement_space(self._m.config, level, preference=rule is PREFERENCE)
        placement = scope._statement_properties(space) if self._m.config.agents.enabled else {}
        statement_id = caller_id(statement_id, "statement_id")
        async with self._m._scoped_write(scope) as commit:
            given = {**props, "conversationId": scope.conversation_id}

            async def send(statement: str, new_id: str) -> None:
                now = self._m._now()
                conversation = await ensure_conversation(self._m._read, scope, now, agents=self._m.config.agents.enabled)
                stored = {**given, **placement, "saidAt": now, "embedding": (await self._m._embed([props["text"]]))[0]}
                statements = [{**mint("explicit", scope=scope, by=by), "id": new_id, "props": stored}]
                params = {**scope.params(), "statements": statements}
                if placement:
                    params["userId"] = None
                await commit([*conversation, (statement, params)], effects=WriteEffects(revision=("Statement", statements[0])))

            async def read_back(new_id: str) -> dict[str, Any] | None:
                if placement:
                    rows = await self._m._read(Q.STATEMENT_WRITTEN, {"id": new_id, "space": space, "boundUserId": scope.user_id})
                else:
                    rows = await self._m._read(Q.STATEMENTS_BY_ID, {**scope.params(), "ids": [new_id]})
                return rows[0] if rows else None

            new_id, row = await write_once(self._io, scope, rule, statement_id, Values(given), send, read_back, space=space)
            if row is None:
                raise ScopeError(f"statement {new_id} was not written: the id belongs to another scope or kind")
            return row
