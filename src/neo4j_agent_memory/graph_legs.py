"""Graph retrieval for `Memory.context`: legs fused with the
first round's, and the Communities section. Imported by `context.assemble` only when
its leg plan has graph work to do.

Every leg starts from the first round of fusion (`ranked0`): the entities the query
names (the anchors) and the live entities its first hits mention, the user's own entity
never among them.

- `community` (`context.community_leg`): the other members of the seeds' communities,
  as the communities write stage records them, and the messages (and statements) that mention them.
- `spread` (`context.spread_leg`): typed-edge spreading over two hops in portable
  Cypher, gated to queries that name or reach `expansion_min_entities` entities.
- `pagerank` (`context.pagerank_leg`): seeded PageRank through Graph Data Science over
  the user's Statement, Entity and Message graph, without the user's own entity, with the
  same gate; Neo4j only, and the projection is dropped whatever happens.
- The Communities section (`context.communities`): community summaries (`summarize.communities`), for a
  query the router judges broad from the spread of its first hits over communities, no
  word of the query being looked at.

Nothing here calls a model or embeds. Only the PageRank leg calls GDS; the community leg
and section read ids and summaries already written, so they run on embedded Relate too.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping, Sequence

from neo4j_agent_memory import _leg_gates
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory._quote import quote_block, quote_line
from neo4j_agent_memory._render import end_name, is_user, relation_label, sentence
from neo4j_agent_memory.config import ContextConfig
from neo4j_agent_memory.errors import ConfigError
from neo4j_agent_memory.models import ContextLine, ContextSection, Hit, LegReport
from neo4j_agent_memory.schema.v1 import NAMS_FALLBACK_RELATION
from neo4j_agent_memory.scope import Scope

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory

COMMUNITY = "community"  # the local leg, and a community line's kind
SPREAD = "spread"
PAGERANK = "pagerank"
ROUTE = "route"
COMMUNITIES = "communities"  # the section
MESSAGE = "message"
STATEMENT = "statement"
NAMED_MEMBERS = 3


any_on = _leg_gates.any_on


async def require_gds(memory: Memory) -> None:
    """The PageRank leg's check, once per Memory, before any other read of the call."""
    known = memory._pagerank_gds
    if known is None:
        from neo4j_agent_memory.analytics import GdsAnalytics

        bounds = memory.config.analytics
        analytics = await GdsAnalytics.detect(memory.store, timeout=bounds.query_timeout_seconds, grace=bounds.grace_seconds)
        known = (analytics.available, analytics.reason)
        memory._pagerank_gds = known
    if not known[0]:
        raise ConfigError(
            f"context.pagerank_leg needs Graph Data Science, and this store has none ({known[1]}); "
            "context.spread_leg is the alternative that runs on every store"
        )




def _shared_partition(memory: Memory, scope: Scope) -> bool:
    """Only the agents-off shared partition lacks graph analysis.

    With agents on, a scope with no end user can still read workspace
    analyses. The space filter limits graph queries to the caller's grants.
    """
    return scope.shared and not memory.config.agents.enabled


async def _read(memory: Memory, cypher: str, params: Mapping[str, Any]) -> list[dict[str, Any]]:
    from neo4j_agent_memory.search import _used

    return await memory.store.read(cypher, _used(cypher, params))


def _plural(n: int) -> str:
    return f"{n} entity" if n == 1 else f"{n} entities"


class GraphRead:
    """One `context()` call's graph legs and section, over the first round's hits."""

    def __init__(self, memory: Memory, scope: Scope, config: ContextConfig, anchors: Sequence[str],
                 ranked: Sequence[Hit]) -> None:
        self.memory = memory
        self.scope = scope
        self.config = config
        self.anchors = list(anchors)
        self.ranked = list(ranked)
        self.params = scope.params()
        self.hit_entities: dict[str, list[str]] = {}
        self._communities: dict[str, str] = {}  # entity to community, for the entities read so far
        self._members: list[str] | None = None
        self._local_reason: str | None = None
        self._spread: dict[str, float] | None = None
        self._spread_reason: str | None = None
        self._pagerank: dict[str, list[dict[str, Any]]] | None = None
        self._pagerank_reason: str | None = None
        self.embedding: list[float] | None = None  # the query's, for the path leg (set by context.assemble)
        self.statement_ranked: list[Hit] = []  # the Statements section's first round, for the structural leg's seeds

    async def prepare(self) -> None:
        """Each of the first hits' live entities, the user's own entity left out."""
        config = self.config
        depth = max([config.community_from_hits if config.community_leg else 0,
                     config.communities_pool if config.communities else 0,
                     config.expansion_from_hits if (config.spread_leg or config.pagerank_leg) else 0])
        ids = [hit.id for hit in self.ranked[:depth]]
        if not ids:
            return
        linked: dict[str, set[str]] = {}
        for row in await _read(self.memory, Q.MESSAGE_ENTITIES, {**self.params, "messageIds": ids}):
            linked.setdefault(row["sourceId"], set()).add(row["entityId"])
        every = sorted({e for found in linked.values() for e in found})
        if not every:
            return
        rows = await _read(self.memory, Q.CONTEXT_ENTITIES, {**self.params, "entityIds": every})
        keep = {row["id"] for row in rows if not is_user(row)}
        self.hit_entities = {hit: sorted(e for e in found if e in keep) for hit, found in linked.items()}

    def seeds(self, hits: int) -> list[str]:
        """The anchors, then the entities of the first `hits` hits, each once."""
        order = list(self.anchors)
        for hit in self.ranked[:hits]:
            order += self.hit_entities.get(hit.id, [])
        return list(dict.fromkeys(order))

    async def communities_of(self, entities: Sequence[str]) -> dict[str, str]:
        wanted = [e for e in entities if e not in self._communities]
        if wanted and not _shared_partition(self.memory, self.scope):
            for row in await _read(self.memory, Q.ENTITY_COMMUNITIES, {**self.params, "entityIds": wanted}):
                self._communities[row["entityId"]] = row["communityId"]
        return {e: self._communities[e] for e in entities if e in self._communities}

    async def legs(self, kind: str, reports: list[LegReport]) -> list[tuple[str, list[dict[str, Any]]]]:
        """The enabled graph search legs for `kind`, in their planned order, with a report each."""
        out: list[tuple[str, list[dict[str, Any]]]] = []
        enabled = _leg_gates.graph_legs(self.config)
        for leg, build in ((COMMUNITY, self._community_leg), (SPREAD, self._spread_leg),
                           (PAGERANK, self._pagerank_leg), (STRUCTURAL, self._structural_leg),
                           (PATH, self._path_leg)):
            if leg not in enabled:
                continue
            rows, reason = await build(kind)
            if reason is not None:
                reports.append(LegReport(kind, leg, "skipped", reason=reason))
            else:
                reports.append(LegReport(kind, leg, "ran", len(rows)))
                out.append((leg, rows))
        return out

    # --- The local leg ---------------------------------------------------------------------------

    async def _local_members(self) -> list[str]:
        if self._members is not None:
            return self._members
        self._members = []
        if _shared_partition(self.memory, self.scope):
            self._local_reason = "a shared scope has no communities"
            return self._members
        seeds = self.seeds(self.config.community_from_hits)
        if not seeds:
            self._local_reason = "no hit mentions an entity"
            return self._members
        found = await self.communities_of(seeds)
        order = list(dict.fromkeys(found[e] for e in seeds if e in found))
        if not order:
            self._local_reason = "no seed entity is in a community"
            return self._members
        rows = await _read(self.memory, Q.COMMUNITY_OTHER_MEMBERS,
                           {**self.params, "communityIds": order, "seedIds": seeds})
        by_community: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            if not is_user(row):
                by_community.setdefault(row["communityId"], []).append(row)
        members: list[str] = []
        for community in order:
            ranked = sorted(by_community.get(community, ()),
                            key=lambda r: (-int(r.get("mentionCount") or 0), str(r.get("name") or ""), r["id"]))
            members += [row["id"] for row in ranked[:self.config.community_members]]
        self._members = list(dict.fromkeys(members))
        if not self._members:
            self._local_reason = "the seeds' communities have no other member"
        return self._members

    async def _community_leg(self, kind: str) -> tuple[list[dict[str, Any]], str | None]:
        members = await self._local_members()
        if not members:
            return [], self._local_reason
        if kind == MESSAGE:
            cypher = Q.for_user(self.scope, user=Q.ANCHORED_MESSAGES_USER, shared=Q.ANCHORED_MESSAGES_SHARED)
            k = self.config.leg_depth
        else:
            cypher = Q.for_user(self.scope, user=Q.ANCHORED_STATEMENTS_USER, shared=Q.ANCHORED_STATEMENTS_SHARED)
            k = self.config.statements_depth
        return await _read(self.memory, cypher, {**self.params, "entityIds": members, "k": k}), None

    # --- The gate ------------------------------------------------------------------------------

    def _gate(self) -> tuple[list[str], str | None]:
        seeds = self.seeds(self.config.expansion_from_hits)
        need = self.config.expansion_min_entities
        if len(seeds) < need:
            return seeds, f"the query names or reaches {_plural(len(seeds))}; the expansion needs {need}"
        return seeds, None

    # --- Typed-edge spreading, both backends --------------------------------------------------

    async def _activation(self) -> dict[str, float]:
        """Each seed's activation (1) and its kept neighbours'."""
        if self._spread is not None:
            return self._spread
        seeds, reason = self._gate()
        self._spread_reason = reason
        self._spread = {}
        if reason is not None:
            return self._spread
        types = [*self.memory.config.long_term.allowed_relations, NAMS_FALLBACK_RELATION]
        if self.config.spread_suggested:  # also over the relations link prediction suggested
            types.append(SUGGESTED_RELATION)
        rows = [row for row in await _read(self.memory, Q.SPREAD_NEIGHBOURS,
                                           {**self.params, "seedIds": seeds, "relationTypes": types})
                if not is_user(row)]
        neighbours: dict[str, set[str]] = {}
        for row in rows:
            neighbours.setdefault(row["seedId"], set()).add(row["entityId"])
        activation: dict[str, float] = {}
        for seed, found in neighbours.items():
            for other in found:
                activation[other] = activation.get(other, 0.0) + self.config.spread_decay / len(found)
        kept = sorted(activation, key=lambda e: (-activation[e], e))[:self.config.spread_neighbours]
        self._spread = {**{seed: 1.0 for seed in seeds}, **{e: activation[e] for e in kept}}
        return self._spread

    async def _spread_leg(self, kind: str) -> tuple[list[dict[str, Any]], str | None]:
        activation = await self._activation()
        if self._spread_reason is not None:
            return [], self._spread_reason
        entities = sorted(activation)
        counts_query = Q.for_user(self.scope, user=Q.ENTITY_LINK_COUNTS_USER, shared=Q.ENTITY_LINK_COUNTS_SHARED)
        counts = {row["entityId"]: row for row in await _read(self.memory, counts_query,
                                                                {**self.params, "entityIds": entities})}
        field = "messages" if kind == MESSAGE else "statements"
        spreading = [e for e in entities if 0 < int((counts.get(e) or {}).get(field) or 0) <= self.config.spread_max_links]
        if not spreading:
            return [], None  # it ran: every entity of the spread is a hub or linked to nothing
        if kind == MESSAGE:
            links_query = Q.for_user(self.scope, user=Q.SPREAD_MESSAGE_LINKS_USER, shared=Q.SPREAD_MESSAGE_LINKS_SHARED)
            depth = self.config.leg_depth
        else:
            links_query = Q.for_user(self.scope, user=Q.SPREAD_STATEMENT_LINKS_USER, shared=Q.SPREAD_STATEMENT_LINKS_SHARED)
            depth = self.config.statements_depth
        score: dict[str, float] = {}
        when: dict[str, Any] = {}
        for row in await _read(self.memory, links_query, {**self.params, "entityIds": spreading}):
            entity = row["entityId"]
            if entity not in activation or entity not in spreading:
                continue
            score[row["id"]] = score.get(row["id"], 0.0) + activation[entity] / int(counts[entity][field])
            when[row["id"]] = row.get("createdAt")

        def order(item: str) -> tuple:
            at = when.get(item)
            stamp = at.timestamp() if at is not None and hasattr(at, "timestamp") else None
            return (-score[item], stamp is None, -(stamp or 0.0), item)

        chosen = sorted(score, key=order)[:depth]
        return await self._rows(kind, chosen, score), None

    async def _rows(self, kind: str, ids: Sequence[str], score: Mapping[str, float]) -> list[dict[str, Any]]:
        """A leg's rows for ids it ranked itself, in its own order, with its score."""
        if not ids:
            return []
        cypher = Q.LEG_MESSAGES_BY_ID if kind == MESSAGE else Q.LEG_STATEMENTS_BY_ID
        found = {row["id"]: row for row in await _read(self.memory, cypher, {**self.params, "ids": list(ids)})}
        return [{**found[i], "score": float(score[i])} for i in ids if i in found]

    # --- Seeded PageRank, Neo4j with GDS ------------------------------------------------------

    async def _ranks(self) -> dict[str, list[dict[str, Any]]]:
        if self._pagerank is not None:
            return self._pagerank
        self._pagerank = {MESSAGE: [], STATEMENT: []}
        if _shared_partition(self.memory, self.scope):
            self._pagerank_reason = "a shared scope has no per-user graph"
            return self._pagerank
        seeds, reason = self._gate()
        if reason is not None:
            self._pagerank_reason = reason
            return self._pagerank
        from neo4j_agent_memory.analytics import GdsTimeout, projected_named

        config = self.config
        params = {"seedIds": seeds, "userId": self.scope.user_id, "damping": config.pagerank_damping,
                  "iterations": config.pagerank_iterations, "limit": 4 * max(config.leg_depth, config.statements_depth)}
        bounds = self.memory.config.analytics  # a call past its bound skips the leg
        try:
            async with projected_named(self.memory.store, Q.GdsGraph.PROJECT_USER_GRAPH, {"userId": self.scope.user_id},
                                       timeout=bounds.query_timeout_seconds, grace=bounds.grace_seconds) as graph:
                if graph is None:
                    self._pagerank_reason = "the user has nothing to project"
                    return self._pagerank
                rows = await graph.read(Q.GdsGraph.PAGERANK_STREAM, params)
        except GdsTimeout:
            self._pagerank_reason = f"the GDS call timed out after {bounds.query_timeout_seconds:g} s"
            return self._pagerank
        from neo4j_agent_memory._levels import SpaceReader

        # A workspace session's ID identifies the reviewer session. Use the
        # same conversation restriction as the projection and the row fetch.
        store = self.memory.store
        conversation = store.conversation if isinstance(store, SpaceReader) else self.scope.conversation_id
        for row in rows:
            if row["kind"] == MESSAGE and conversation is not None and row["conversationId"] != conversation:
                continue
            self._pagerank[row["kind"]].append(row)
        return self._pagerank

    async def _pagerank_leg(self, kind: str) -> tuple[list[dict[str, Any]], str | None]:
        ranks = await self._ranks()
        if self._pagerank_reason is not None:
            return [], self._pagerank_reason
        depth = self.config.leg_depth if kind == MESSAGE else self.config.statements_depth
        chosen = ranks[kind][:depth]
        return await self._rows(kind, [row["id"] for row in chosen], {row["id"]: row["score"] for row in chosen}), None

    async def _structural_leg(self, kind: str) -> tuple[list[dict[str, Any]], str | None]:
        """The structural leg: the seeds' stored nearest neighbours (`structural_leg`)."""
        statements = self.statement_ranked if kind == STATEMENT else ()
        return await structural_leg(self.memory, self.scope, self.config, kind,
                                    structural_seeds(self.anchors, self.ranked, self.config, statements))

    async def _path_leg(self, kind: str) -> tuple[list[dict[str, Any]], str | None]:
        """The path-embedding leg for `kind` (`path_leg`), from this object's named entities
        and query embedding."""
        return await path_leg(self.memory, self.scope, self.config, kind, self.anchors, self.embedding)

    # --- The Communities section (global) ----------------------------------------------------------

    async def section(self, budget: Any, reports: list[LegReport]) -> ContextSection:
        """The summaries of the communities a broad query's first hits touch."""
        from neo4j_agent_memory.context import _annotations, _share

        config = self.config
        if _shared_partition(self.memory, self.scope):
            reports.append(LegReport(COMMUNITY, ROUTE, "skipped", reason="a shared scope has no communities"))
            return ContextSection(COMMUNITIES, ())
        pool = self.ranked[:config.communities_pool]
        found = await self.communities_of(sorted({e for hit in pool for e in self.hit_entities.get(hit.id, [])}))
        touched: dict[str, int] = {}
        hits = 0
        for hit in pool:
            communities = {found[e] for e in self.hit_entities.get(hit.id, []) if e in found}
            hits += bool(communities)
            for community in communities:
                touched[community] = touched.get(community, 0) + 1
        largest = max(touched.values(), default=0)
        if hits == 0:
            broad, why = False, "no hit in the pool is in a community"
        else:
            share = largest / hits
            why = f"{len(touched)} communities in the pool, the largest holds {share:.2f} of {hits} hits"
            broad = len(touched) >= config.communities_broad_min and share <= config.communities_broad_share
        if config.communities_route == "always":
            broad, why = True, f"always ({why})"
        if not broad:
            reports.append(LegReport(COMMUNITY, ROUTE, "skipped", reason=f"not broad: {why}"))
            return ContextSection(COMMUNITIES, ())
        if touched:
            rows = await _read(self.memory, Q.COMMUNITY_SUMMARIES_READ, {**self.params, "communityIds": sorted(touched)})
            rows.sort(key=lambda r: (-touched[r["id"]], -int(r.get("size") or 0), r["id"]))
        else:
            rows = await _read(self.memory, Q.COMMUNITY_LARGEST, {**self.params, "limit": config.communities_max})
        rows = rows[:config.communities_max]
        names: dict[str, list[dict[str, Any]]] = {}
        if rows:
            for row in await _read(self.memory, Q.COMMUNITY_MEMBERS, {**self.params, "communityIds": [r["id"] for r in rows]}):
                if not is_user(row):
                    names.setdefault(row["communityId"], []).append(row)
        annotate = await _annotations(self.memory, Community=(row["id"] for row in rows))
        community_budget = _share(budget, config.communities_share)
        lines: list[ContextLine] = []
        for row in rows:
            named = sorted(names.get(row["id"], ()), key=lambda m: (-int(m.get("mentionCount") or 0),
                                                                     str(m.get("name") or ""), m["id"]))[:NAMED_MEMBERS]
            text = render_community(row, [str(m.get("name") or "") for m in named])
            line = annotate(ContextLine(text, (row["id"], *(m["id"] for m in named)), kind=COMMUNITY))
            if not budget.admit(COMMUNITIES, line.text, community_budget):
                break
            lines.append(line)
        reports.append(LegReport(COMMUNITY, ROUTE, "ran", len(lines), reason=f"broad: {why}"))
        return ContextSection(COMMUNITIES, tuple(lines))


def render_community(row: Mapping[str, Any], names: Sequence[str]) -> str:
    """`[topic] <name>: <summary> Includes <names>.`: the names one line each, the summary quoted."""
    text = f"[topic] {quote_line(str(row.get('name') or '').strip())}: {quote_block(sentence(str(row.get('summary') or '')))}"
    return text + (f" Includes {', '.join(quote_line(name) for name in names)}." if names else "")


# --- The salience feature leg and connecting paths ----------------------------------------------------

SALIENCE = "salience"  # the feature leg
PATH = "path"  # a connecting path line's kind, and the kind of the section's report
CONNECT = "connect"  # the section's report
PATHS = "paths"  # the section
SHARED_SCOPE = "a shared scope has no per-user analysis"


features_on = _leg_gates.features_on


async def feature_legs(memory: Memory, scope: Scope, config: ContextConfig, kind: str,
                       legs: Sequence[tuple[str, list[dict[str, Any]]]], reports: list[LegReport],
                       anchors: Sequence[str] = (), ranked: Sequence[Hit] = (), *,
                       statements: Sequence[Hit] = ()) -> list[tuple[str, list[dict[str, Any]]]]:
    """The feature legs that are on, in this order (salience, structural_feature, then
    betweenness): the candidates the other legs found (each id once), those with a value
    ordered by it, highest first, then id."""
    enabled = _leg_gates.feature_legs(config)
    out = await _salience_leg(memory, scope, config, kind, legs, reports) if SALIENCE in enabled else []
    if STRUCTURAL_FEATURE in enabled:
        if _shared_partition(memory, scope):
            reports.append(LegReport(kind, STRUCTURAL_FEATURE, "skipped", reason=SHARED_SCOPE))
        else:
            ids = list(dict.fromkeys(row["id"] for _, rows in legs for row in rows))
            seeds = structural_seeds(anchors, ranked, config, statements if kind == STATEMENT else ())
            rows, reason = await structural_feature(memory, scope, config, kind, ids, seeds)
            if reason is not None:
                reports.append(LegReport(kind, STRUCTURAL_FEATURE, "skipped", reason=reason))
            else:
                reports.append(LegReport(kind, STRUCTURAL_FEATURE, "ran", len(rows)))
                out.append((STRUCTURAL_FEATURE, rows))
    if BETWEENNESS in enabled:
        out += await _betweenness_leg(memory, scope, kind, legs, reports)
    return out


# --- The betweenness feature leg ----------------------------------------------------------------------

BETWEENNESS = "betweenness"
SUGGESTED_RELATION = "SUGGESTED_RELATION"  # what link prediction writes; never a relation type


async def _betweenness_leg(memory: Memory, scope: Scope, kind: str, legs: Sequence[tuple[str, list[dict[str, Any]]]],
                           reports: list[LegReport]) -> list[tuple[str, list[dict[str, Any]]]]:
    """Each candidate's largest `betweenness` among the entities it names, through tombstones."""
    if _shared_partition(memory, scope):
        reports.append(LegReport(kind, BETWEENNESS, "skipped", reason=SHARED_SCOPE))
        return []
    ids = list(dict.fromkeys(row["id"] for _, rows in legs for row in rows))
    if not ids:
        reports.append(LegReport(kind, BETWEENNESS, "skipped", reason="no candidate to reorder"))
        return []
    cypher = Q.BRIDGE_OF_MESSAGES if kind == MESSAGE else Q.BRIDGE_OF_STATEMENTS
    values = {row["id"]: float(row["value"]) for row in await _read(memory, cypher, {**scope.params(), "ids": ids})}
    rows = [{"id": i, "score": values[i]} for i in sorted(values, key=lambda i: (-values[i], i))]
    if not rows:
        reports.append(LegReport(kind, BETWEENNESS, "skipped", reason="no candidate names an entity with a betweenness score"))
        return []
    reports.append(LegReport(kind, BETWEENNESS, "ran", len(rows)))
    return [(BETWEENNESS, rows)]


async def _salience_leg(memory: Memory, scope: Scope, config: ContextConfig, kind: str,
                        legs: Sequence[tuple[str, list[dict[str, Any]]]], reports: list[LegReport]
                        ) -> list[tuple[str, list[dict[str, Any]]]]:
    out: list[tuple[str, list[dict[str, Any]]]] = []
    if _shared_partition(memory, scope):
        reports.append(LegReport(kind, SALIENCE, "skipped", reason=SHARED_SCOPE))
        return out
    ids = list(dict.fromkeys(row["id"] for _, rows in legs for row in rows))
    if not ids:
        reports.append(LegReport(kind, SALIENCE, "skipped", reason="no candidate to reorder"))
        return out
    cypher = Q.SALIENCE_OF_MESSAGES if kind == MESSAGE else Q.SALIENCE_OF_STATEMENTS
    values = {row["id"]: float(row["value"]) for row in await _read(memory, cypher, {**scope.params(), "ids": ids})}
    rows = [{"id": i, "score": values[i]} for i in sorted(values, key=lambda i: (-values[i], i))]
    if not rows:
        reports.append(LegReport(kind, SALIENCE, "skipped", reason="no candidate has a salience score"))
        return out
    reports.append(LegReport(kind, SALIENCE, "ran", len(rows)))
    out.append((SALIENCE, rows))
    return out


def _step_text(rel: Mapping[str, Any], names: Mapping[str, str]) -> str:
    """`<start> <TYPE> <end>` in the relation's stored direction; a RELATED_TO by its predicate."""
    start, end = (end_name(names.get(rel[side], ""), False) for side in ("from", "to"))  # names as stored, never "the user"
    return f"{start} {relation_label(rel['type'], rel.get('predicate'))} {end}"


def render_path(nodes: Sequence[Mapping[str, Any]], rels: Sequence[Mapping[str, Any]]) -> str:
    """`[path] <start> to <end>: <step>; ...`, every name and relation one line (`quote_line`)."""
    names = {node["id"]: quote_line(str(node.get("name") or "")) for node in nodes}
    steps = []
    for i, rel in enumerate(rels):
        ends = (nodes[i]["id"], nodes[i + 1]["id"])
        other = ends[1] if rel["from"] == ends[0] else ends[0]
        steps.append(_step_text({**rel, "to": other}, names))
    return f"[path] {names[nodes[0]['id']]} to {names[nodes[-1]['id']]}: " + "; ".join(steps) + "."


async def connecting_paths(memory: Memory, scope: Scope, config: ContextConfig, anchors: Sequence[str], budget: Any,
                           reports: list[LegReport]) -> ContextSection:
    """The `paths` section: typed shortest paths between the entities the query names."""
    from neo4j_agent_memory.context import _share

    if _shared_partition(memory, scope):
        reports.append(LegReport(PATH, CONNECT, "skipped", reason=SHARED_SCOPE))
        return ContextSection(PATHS, ())
    named = list(dict.fromkeys(anchors))[:config.paths_max_anchors]
    if len(named) < 2:
        reports.append(LegReport(PATH, CONNECT, "skipped", reason=f"the query names {_plural(len(named))}; paths need 2"))
        return ContextSection(PATHS, ())
    # Paired in the order of their names (then ids), not of the entity index, whose scores differ
    # between engines: the same data gives the same lines on Neo4j and on Relate.
    known = {row["id"]: str(row.get("name") or "").lower()
             for row in await _read(memory, Q.CONTEXT_ENTITIES, {**scope.params(), "entityIds": named})}
    named = sorted(named, key=lambda e: (known.get(e, ""), e))
    pairs = [[named[i], named[j]] for i in range(len(named)) for j in range(i + 1, len(named))]
    types = [*memory.config.long_term.allowed_relations, NAMS_FALLBACK_RELATION]
    rows = await _read(memory, Q.connecting_paths(config.paths_max_hops),
                       {"pairs": pairs, "userId": scope.user_id, "relationTypes": types, "pool": config.paths_pool})
    found: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        found.setdefault((row["fromId"], row["toId"]), []).append(row)
    seen: set[tuple[str, ...]] = set()
    chosen: list[dict[str, Any]] = []
    for a, b in pairs:
        kept = 0
        for row in sorted(found.get((a, b), ()), key=lambda r: (len(r["rels"]), [n["id"] for n in r["nodes"]])):
            sequence = tuple(n["id"] for n in row["nodes"])
            if sequence in seen or tuple(reversed(sequence)) in seen:
                continue
            seen.add(sequence)
            chosen.append(row)
            kept += 1
            if kept >= config.paths_per_pair:
                break
    share = _share(budget, config.paths_share)
    lines: list[ContextLine] = []
    for row in chosen[:config.paths_max]:
        text = render_path(row["nodes"], row["rels"])
        if not budget.admit(PATHS, text, share):
            break
        sources = (*(n["id"] for n in row["nodes"]), *(r["id"] for r in row["rels"] if r.get("id")))
        lines.append(ContextLine(text, tuple(dict.fromkeys(sources)), kind=PATH))
    if lines:
        reports.append(LegReport(PATH, CONNECT, "ran", len(lines)))
    elif chosen:
        reports.append(LegReport(PATH, CONNECT, "ran", 0, reason="no path fits the section's share"))
    else:
        reports.append(LegReport(PATH, CONNECT, "skipped",
                                 reason=f"no path within {config.paths_max_hops} hops between the named entities"))
    return ContextSection(PATHS, tuple(lines))


# --- The structural leg and feature ------------------------------------------------------------------

STRUCTURAL = "structural"  # the search leg
STRUCTURAL_FEATURE = "structural_feature"  # the feature leg


def structural_seeds(anchors: Sequence[str], ranked: Sequence[Hit], config: ContextConfig,
                     statements: Sequence[Hit] = ()) -> dict[str, list[str]]:
    """The seeds by label: the anchors (entities), then the first `structural_from_hits` hits (messages),
    and, for the statement leg and feature, the first `structural_from_hits` of the Statements
    section's own first round."""
    seeds = {"Entity": list(dict.fromkeys(anchors)),
             "Message": list(dict.fromkeys(hit.id for hit in ranked[:config.structural_from_hits]))}
    if statements:
        seeds["Statement"] = list(dict.fromkeys(hit.id for hit in statements[:config.structural_from_hits]))
    return seeds


async def structural_leg(memory: Memory, scope: Scope, config: ContextConfig, kind: str, seeds: Mapping[str, list[str]]
                         ) -> tuple[list[dict[str, Any]], str | None]:
    """The seeds' stored nearest neighbours, scored by the sum of their similarities."""
    if _shared_partition(memory, scope):
        return [], SHARED_SCOPE
    target = MESSAGE if kind == MESSAGE else STATEMENT
    score: dict[str, float] = {}
    for label, ids in seeds.items():
        if not ids:
            continue
        for row in await _read(memory, Q.STRUCT_NEIGHBOURS[(label, target)], {**scope.params(), "seedIds": ids}):
            score[row["id"]] = score.get(row["id"], 0.0) + float(row["score"])
    if not score:
        return [], "the seeds have no structural neighbours"
    depth = config.leg_depth if kind == MESSAGE else config.statements_depth
    chosen = sorted(score, key=lambda i: (-score[i], i))[:depth]
    cypher = Q.LEG_MESSAGES_BY_ID if kind == MESSAGE else Q.LEG_STATEMENTS_BY_ID
    found = {row["id"]: row for row in await _read(memory, cypher, {**scope.params(), "ids": chosen})}
    return [{**found[i], "score": score[i]} for i in chosen if i in found], None


def _unit(vector: Sequence[float]) -> list[float] | None:
    norm = sum(x * x for x in vector) ** 0.5
    return [x / norm for x in vector] if norm > 0 else None


async def _vectors(memory: Memory, scope: Scope, label: str, ids: Sequence[str]) -> dict[str, list[float]]:
    if not ids:
        return {}
    rows = await _read(memory, Q.STRUCT_VECTORS_OF[label], {**scope.params(), "ids": list(ids)})
    return {row["id"]: [float(x) for x in row["v"]] for row in rows}


async def structural_feature(memory: Memory, scope: Scope, config: ContextConfig, kind: str, ids: Sequence[str],
                             seeds: Mapping[str, list[str]]) -> tuple[list[dict[str, Any]], str | None]:
    """Each candidate's cosine with the centroid of the seeds' normalised vectors."""
    seed_vectors = [v for label, found in seeds.items() for v in (await _vectors(memory, scope, label, found)).values()]
    units = [u for u in (_unit(v) for v in seed_vectors) if u is not None]
    if not units:
        return [], "no seed has a structural embedding"
    size = len(units[0])
    centroid = _unit([sum(u[i] for u in units if len(u) == size) / len(units) for i in range(size)])
    if centroid is None:
        return [], "no seed has a structural embedding"
    candidates = await _vectors(memory, scope, "Message" if kind == MESSAGE else "Statement", ids)
    value: dict[str, float] = {}
    for item, vector in candidates.items():
        unit = _unit(vector)
        if unit is not None and len(unit) == size:
            value[item] = sum(a * b for a, b in zip(unit, centroid))
    if not value:
        return [], "no candidate has a structural embedding"
    return [{"id": i, "score": value[i]} for i in sorted(value, key=lambda i: (-value[i], i))], None


# --- The path leg -------------------------------------------------------------------------------------


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    na = sum(x * x for x in a) ** 0.5
    nb = sum(x * x for x in b) ** 0.5
    return sum(x * y for x, y in zip(a, b)) / (na * nb) if na > 0 and nb > 0 and len(a) == len(b) else 0.0


async def path_leg(memory: Memory, scope: Scope, config: ContextConfig, kind: str, anchors: Sequence[str],
                   embedding: Sequence[float] | None) -> tuple[list[dict[str, Any]], str | None]:
    """The turns (or statements) naming both ends of a step of the stored paths closest to the
    query among those through at least `path_min_anchors` of the named entities."""
    if _shared_partition(memory, scope):
        return [], SHARED_SCOPE
    named = list(dict.fromkeys(anchors))
    need = config.path_min_anchors
    if len(named) < need:
        return [], f"the query names {_plural(len(named))}; the path leg needs {need}"
    if embedding is None:
        return [], "no query embedding"
    rows = [row for row in await _read(memory, Q.PATHS_THROUGH_ANCHORS,
                                       {**scope.params(), "anchorIds": named, "minAnchors": need})
            if row.get("embedding") is not None]
    if not rows:
        return [], f"no stored path passes through {need} of the named entities"
    scored = sorted(((_cosine(row["embedding"], embedding), row["id"], row["entityIds"]) for row in rows),
                    key=lambda t: (-t[0], t[1]))[:config.path_top]
    best: dict[tuple[str, str], float] = {}
    for similarity, _, ids in scored:
        for a, b in zip(ids, ids[1:]):
            best[(a, b)] = max(best.get((a, b), -2.0), similarity)
    cypher = Q.PATH_STEP_MESSAGES if kind == MESSAGE else Q.PATH_STEP_STATEMENTS
    score: dict[str, float] = {}
    when: dict[str, Any] = {}
    for row in await _read(memory, cypher, {**scope.params(), "steps": [list(step) for step in best]}):
        value = best.get((row["a"], row["b"]), -2.0)
        if value > score.get(row["id"], -3.0):
            score[row["id"]] = value
        when[row["id"]] = row.get("createdAt")

    def order(item: str) -> tuple:
        at = when.get(item)
        stamp = at.timestamp() if at is not None and hasattr(at, "timestamp") else None
        return (-score[item], stamp is None, -(stamp or 0.0), item)

    depth = config.leg_depth if kind == MESSAGE else config.statements_depth
    chosen = sorted(score, key=order)[:depth]
    if not chosen:
        return [], None
    by_id = Q.LEG_MESSAGES_BY_ID if kind == MESSAGE else Q.LEG_STATEMENTS_BY_ID
    found = {row["id"]: row for row in await _read(memory, by_id, {**scope.params(), "ids": chosen})}
    return [{**found[i], "score": float(score[i])} for i in chosen if i in found], None
