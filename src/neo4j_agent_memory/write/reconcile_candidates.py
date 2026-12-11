"""Candidate discovery for statement reconciliation.

The candidate lanes and their per-flush state live apart from reconciliation's decisions and
writes. Every lane only reads; `ReconcileStage` decides and writes the pairs returned here.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from itertools import chain, islice
from typing import TYPE_CHECKING, Any, Iterator, Literal, Mapping, Sequence

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.keys import normalise_name
from neo4j_agent_memory.schema.v1 import LEARN_ORIGIN
from neo4j_agent_memory.scope import Scope
from neo4j_agent_memory.search import keyword_query, lookup_fetch

if TYPE_CHECKING:
    from neo4j_agent_memory.config import ReconcileConfig

KNN_SEED = 7
KNN_OVERFETCH = 4  # KNN's topK multiplier while `reconcile.exclude_same_conversation` is on


def family(row: Mapping[str, Any]) -> str | None:
    """Statements are compared only within a family."""
    labels = row.get("labels") or ()
    if "Decision" in labels:
        return "decision"
    if "Preference" in labels:
        return "preference"
    if "Fact" in labels:
        return "property" if row.get("kind") == "property" else "fact"
    return None


@dataclass
class Item:
    row: dict[str, Any]

    @property
    def id(self) -> str:
        return self.row["id"]

    @property
    def family(self) -> str | None:
        return family(self.row)

    @property
    def said_at(self) -> datetime | None:
        said = self.row.get("saidAt")
        return said if isinstance(said, datetime) else None

    @property
    def source_id(self) -> str | None:
        return self.row.get("sourceId")

    def order(self) -> tuple:
        """When it was said, then its conversation, then its place in it, then its id."""
        said = self.said_at
        index = self.row.get("sourceIndex")
        return (said is not None, said.timestamp() if said else 0.0, self.row.get("sourceConversationId") or "",
                index if isinstance(index, int) else -1, self.id)

    def text_key(self) -> str:
        return " ".join((self.row.get("text") or self.row.get("preference") or "").lower().split())

    def slot(self) -> tuple[str, str, str, bool]:
        return (normalise_name(self.row.get("subject") or ""), normalise_name(self.row.get("predicate") or ""),
                normalise_name(self.row.get("object") or ""), bool(self.row.get("denial")))


@dataclass(frozen=True, slots=True)
class Lane:
    """The lane a candidate came by: its name, and the similarity the vector and KNN lanes scored
    (None in the others)."""

    name: Literal["slot", "knn", "vector", "fulltext", "kind", "property"]
    similarity: float | None = None


@dataclass
class Pair:
    new: Item
    candidate: Item
    lane: Lane

    @property
    def ordered(self) -> tuple[Item, Item]:
        return tuple(sorted((self.new, self.candidate), key=Item.order))  # type: ignore[return-value]


def _same_conversation(item: Item, other: Item) -> bool:
    """Both derived from messages of one conversation (`reconcile.exclude_same_conversation`)."""
    conversation = item.row.get("sourceConversationId")
    return conversation is not None and other.row.get("sourceConversationId") == conversation


def _slot_order(row: Mapping[str, Any]) -> tuple[float, str]:
    """A slot candidate's rank: the most recently said first, then by id. `saidAt` must be a
    datetime: anything else is a broken row and raises, rather than sorting as the oldest."""
    said = row["saidAt"]
    if not isinstance(said, datetime):
        raise TypeError(f"a slot candidate's saidAt must be a datetime, got {said!r}")
    return (-said.timestamp(), row["id"])


class _Standing:
    """The same-kind lane's statements of one user (or the shared ones) for one flush (section
    22): each category normalised once, and each kind's statements, and each kind and
    category's, kept in the lane's order (the most recently said first, then by id)."""

    def __init__(self, items: Sequence[Item]) -> None:
        self.items: dict[str, Item] = {}
        self.category: dict[str, str] = {}
        self._order: dict[tuple[str, ...], list[Item]] | None = None
        self.add(items)

    def add(self, items: Sequence[Item]) -> None:
        for item in items:
            if item.id not in self.items:
                self.items[item.id] = item
                self.category[item.id] = normalise_name(item.row.get("category") or "")
                self._order = None

    def of(self, kind: str, category: str | None = None) -> list[Item]:
        if self._order is None:
            def rank(c: Item) -> tuple:
                said = c.said_at
                return (said is None, -said.timestamp() if said else 0.0, c.id)

            self._order = {}
            for c in sorted(self.items.values(), key=rank):
                k = c.row.get("kind") or "preference"
                self._order.setdefault((k,), []).append(c)
                self._order.setdefault((k, self.category[c.id]), []).append(c)
        return self._order.get((kind,) if category is None else (kind, category), [])

    def drop(self, ids: set[str]) -> None:
        """Statements found deleted since the read."""
        for statement_id in ids & set(self.items):
            del self.items[statement_id], self.category[statement_id]
            self._order = None

    def linked(self, cleared: Sequence[tuple[str, str]], closed: Sequence[tuple[str, str]]) -> None:
        """What `_write` did: the links between each cleared pair deleted (either direction),
        then each closed supersession (earlier, later) written."""
        for a, b in cleared:
            for x, y in ((a, b), (b, a)):
                if x in self.items and y in (self.items[x].row.get("closedBy") or ()):
                    self.items[x].row["closedBy"] = [t for t in self.items[x].row["closedBy"] if t != y]
        for earlier, later in closed:
            if earlier in self.items and later not in (self.items[earlier].row.get("closedBy") or ()):
                self.items[earlier].row["closedBy"] = [*(self.items[earlier].row.get("closedBy") or ()), later]


class CandidateDiscovery:
    """Reconciliation's candidate lanes and their state for one flush."""

    def __init__(self, config: ReconcileConfig, prompt: str) -> None:
        self.config = config
        self.prompt = prompt
        self._knn: dict[str | None, dict[str, dict[str, float]]] = {}
        self._standing: dict[tuple[bool, str | None], _Standing] = {}
        self._gds = False

    def use_knn(self) -> None:
        """Use the GDS KNN lane for this flush after the stage's availability check."""
        self._gds = True

    async def pairs(self, run: Any, scope: Scope, batch: Sequence[Item], position: Mapping[str, int],
                    cursors: Mapping[str, Mapping[str, Any]] | None) -> tuple[list[Pair], list[Pair]]:
        """The pairs to decide, and those of them that carry a link this stage wrote under
        another prompt (decided again now, so that link is cleared whatever the new answer)."""
        memory, config = run.memory, self.config
        user = scope.params()["userId"]
        found: dict[str, dict[str, Lane]] = {item.id: {} for item in batch}
        # Slot lane: facts with the same subject and predicate, the most recently said; none,
        # and no read, with `reconcile.slot_candidates` at 0.
        if config.slot_candidates:
            await self._slot_lane(memory, scope, batch, found)
        # Similarity lanes for facts, preferences and decisions.
        await self._similarity_lane(run, scope, batch, found)
        # Same-kind lane (`reconcile.kind_candidates`), after the similarity lanes: its N go to
        # statements no other lane found and pairs not yet decided.
        kinds = [item for item in batch if item.family == "preference"] if config.kind_candidates else []
        if kinds:
            standing = await self.standing_for(run, scope, kinds)
            ranked = {item.id: self._same_kind(item, standing, position, cursors, found[item.id]) for item in kinds}
            for item_id, others in (await self._kind_choice(run, user, ranked, standing)).items():
                for other in others:
                    found[item_id].setdefault(other.id, Lane("kind"))
        # Property lane: facts about the same live entity with the same property.
        await self._property_lane(memory, scope, batch, found)
        # What each candidate is: source, family, superseded, and (for facts) its entities.
        candidate_ids = sorted({c for lanes in found.values() for c in lanes})
        if not candidate_ids:
            return [], []
        rows = await memory._read(Q.RECONCILE_STATEMENTS, {"userId": user, "ids": candidate_ids})
        details = {item.id: item for item in _distinct([Item(dict(row)) for row in rows])}
        fact_ids = sorted({i.id for i in batch if i.family == "fact"}
                          | {c for i in batch if i.family == "fact" for c, lane in found[i.id].items()
                             if lane.name != "slot"})
        about: dict[str, set[str]] = {}
        if fact_ids:
            for row in await memory._read(Q.STATEMENT_ENTITIES, {"userId": user, "ids": fact_ids}):
                about.setdefault(row["sourceId"], set()).add(row["entityId"])
        decided, linked = await self._decided(run, user, found)
        pairs: list[Pair] = []
        for item in batch:
            kept: list[Pair] = []
            for other, lane in found[item.id].items():
                c = details.get(other)
                if c is None or c.id == item.id or c.family != item.family:
                    continue
                if c.row.get("origin") == LEARN_ORIGIN:
                    continue  # a decision learn() drew from an agent's run, not one the user stated
                if c.row.get("superseded") and (item.id, c.id) not in linked:
                    continue  # a pair whose own link is another prompt's is decided again
                if item.source_id is not None and c.source_id == item.source_id:
                    continue  # statements of one message are one reading of one turn
                if config.exclude_same_conversation and _same_conversation(item, c):
                    continue  # no candidate from the new statement's own conversation
                if not self._processed(c, item, position, cursors):
                    continue
                if (item.id, c.id) in decided:
                    continue
                if item.family == "fact" and lane.name != "slot":
                    same_subject = item.slot()[0] and c.slot()[0] == item.slot()[0]
                    if not same_subject and not (about.get(item.id, set()) & about.get(c.id, set())):
                        continue
                kept.append(Pair(item, c, lane))
            slot = [p for p in kept if p.lane.name == "slot"][:config.slot_candidates]
            rest = sorted((p for p in kept if p.lane.name not in ("slot", "kind")),
                          key=lambda p: (-(p.lane.similarity if p.lane.similarity is not None else 0.0),
                                         p.candidate.id))
            # The kind lane only fills what the slot and similarity lanes leave.
            same_kind = [p for p in kept if p.lane.name == "kind"][:config.kind_candidates]  # none while the value is 0
            pairs.extend([*slot, *rest, *same_kind][:config.max_candidates])
        return pairs, [p for p in pairs if (p.new.id, p.candidate.id) in linked]

    async def _slot_lane(self, memory: Any, scope: Scope, batch: Sequence[Item],
                         found: Mapping[str, dict[str, Lane]]) -> None:
        """The slot lane's candidates, by id, on each new fact: the user's earlier facts with the
        same normalised subject and predicate, the most recently said first. A candidate whose
        `saidAt` is not a datetime is a broken row and raises, rather than sorting as the oldest."""
        facts = [item for item in batch if item.family == "fact"]
        if not facts:
            return
        user = scope.params()["userId"]
        predicates = sorted({(item.row.get("predicate") or "").strip().lower() for item in facts} - {""})
        cypher = Q.for_user(scope, user=Q.RECONCILE_SLOT_CANDIDATES_USER, shared=Q.RECONCILE_SLOT_CANDIDATES_SHARED)
        slots = await memory._read(cypher, {"userId": user, "predicates": predicates}) if predicates else []
        for item in facts:
            subject, predicate = item.slot()[:2]
            same = [row for row in slots if row["id"] != item.id
                    and normalise_name(row["subject"] or "") == subject
                    and normalise_name(row["predicate"] or "") == predicate]
            same.sort(key=_slot_order)
            for row in same:
                found[item.id].setdefault(row["id"], Lane("slot"))

    async def _similarity_lane(self, run: Any, scope: Scope, batch: Sequence[Item],
                               found: Mapping[str, dict[str, Lane]]) -> None:
        """The vector, KNN and fulltext lanes for facts, preferences and decisions."""
        memory, config = run.memory, self.config
        user = scope.params()["userId"]
        knn = await self._knn_for(run, scope) if self._gds and not scope.shared else None
        for item in batch:
            if item.family not in ("fact", "preference", "decision"):
                continue
            if knn is not None:
                for other, similarity in sorted(knn.get(item.id, {}).items(), key=lambda kv: (-kv[1], kv[0])):
                    found[item.id].setdefault(other, Lane("knn", similarity))
            elif memory.embedder is not None:
                vector = item.row.get("embedding")
                if vector is None:
                    continue
                cypher = Q.for_user(scope, user=Q.CONTEXT_STATEMENT_VECTOR_SEARCH_USER,
                                    shared=Q.CONTEXT_STATEMENT_VECTOR_SEARCH_SHARED)
                if config.exclude_same_conversation:
                    rows = await other_conversations(config, memory, cypher, user, vector, item)
                else:
                    rows = await memory._read(cypher, {"userId": user, "embedding": vector, "k": config.pool,
                                                       "fetch": lookup_fetch(config.pool, memory.config)})
                for row in rows:
                    if family(row) == item.family and float(row["score"]) >= config.similarity_floor:
                        found[item.id].setdefault(row["id"], Lane("vector", float(row["score"])))
            else:
                text = keyword_query(memory.store, memory.config, Q.CONTEXT_STATEMENT_FULLTEXT_SEARCH,
                                     item.row.get("text") or item.row.get("preference") or "")
                if not text:
                    continue
                fetch = lookup_fetch(config.pool, memory.config)
                for row in await memory._read(Q.CONTEXT_STATEMENT_FULLTEXT_SEARCH,
                                              {"userId": user, "text": text, "k": fetch, "fetch": fetch}):
                    if family(row) == item.family:
                        found[item.id].setdefault(row["id"], Lane("fulltext"))

    async def _property_lane(self, memory: Any, scope: Scope, batch: Sequence[Item],
                             found: Mapping[str, dict[str, Lane]]) -> None:
        """The property lane's candidates: facts about the same live entity with the same property."""
        props = [item for item in batch if item.family == "property"]
        if not props:
            return
        user = scope.params()["userId"]
        entity_of: dict[str, list[str]] = {}
        for row in await memory._read(Q.STATEMENT_ENTITIES, {"userId": user, "ids": [i.id for i in props]}):
            entity_of.setdefault(row["sourceId"], []).append(row["entityId"])
        ids = sorted({e for es in entity_of.values() for e in es})
        query = Q.PROPERTY_FACTS_OF_ENTITIES_SHARED if scope.shared else Q.PROPERTY_FACTS_OF_ENTITIES_USER
        facts_of = await memory._read(query, {"userId": user, "entityIds": ids}) if ids else []
        for item in props:
            mine = set(entity_of.get(item.id, ()))
            for row in facts_of:
                if (row["entityId"] in mine and row["factId"] != item.id
                        and normalise_name(row["predicate"] or "") == normalise_name(item.row.get("predicate") or "")):
                    found[item.id].setdefault(row["factId"], Lane("property"))

    async def standing_for(self, run: Any, scope: Scope, kinds: Sequence[Item]) -> _Standing:
        """The user's (or the shared) preferences and instructions, read once per user per flush
        and kept current: a statement of this batch the first read did not see is
        read by id, and every link this stage writes or clears is applied (`_write`). A stated
        limit: the read is a snapshot, so a statement another writer adds during the flush, and
        that is not one this flush reconciles, is not offered to the statements reconciled in
        this flush; the next flush offers it."""
        key = (scope.shared, scope.params()["userId"])
        user = {"userId": scope.params()["userId"]}
        standing = self._standing.get(key)
        if standing is None:
            cypher = Q.for_user(scope, user=Q.RECONCILE_KIND_CANDIDATES_USER, shared=Q.RECONCILE_KIND_CANDIDATES_SHARED)
            standing = self._standing[key] = _Standing(_distinct([Item(dict(r)) for r in await run.memory._read(cypher, user)]))
        unseen = sorted({item.id for item in kinds} - set(standing.items))
        if unseen:
            cypher = Q.for_user(scope, user=Q.RECONCILE_KIND_CANDIDATES_OF_IDS_USER,
                                shared=Q.RECONCILE_KIND_CANDIDATES_OF_IDS_SHARED)
            standing.add(_distinct([Item(dict(r)) for r in await run.memory._read(cypher, {**user, "ids": unseen})]))
        return standing

    def _same_kind(self, item: Item, standing: _Standing, position: Mapping[str, int],
                   cursors: Mapping[str, Mapping[str, Any]] | None, found: Mapping[str, Any] = ()) -> Iterator[Item]:
        """The same-kind lane's candidates of a new preference or instruction, best first: the
        user's statements of the same kind (a preference's preferences, an instruction's
        instructions; a missing kind counts as a preference) that the other lanes' filters
        would keep (not itself, not of its message, processed, not superseded unless by this
        very statement, not drawn by `learn`, and with `reconcile.exclude_same_conversation` not
        of its conversation), and that no other lane found for it (`found`), whatever their
        similarity; the same category first, then the most recently said, then by id. Never a
        statement of another kind, so the lane never decides across kinds."""
        kind = item.row.get("kind") or "preference"
        category = normalise_name(item.row.get("category") or "")
        exclude = self.config.exclude_same_conversation
        first = standing.of(kind, category) if category else []
        rest = (c for c in standing.of(kind) if not category or standing.category[c.id] != category)
        for c in chain(first, rest):
            if (c.id != item.id and c.id not in found and c.family == "preference" and c.row.get("origin") != LEARN_ORIGIN
                    and not (item.source_id is not None and c.source_id == item.source_id)
                    and not (c.row.get("closedBy") and item.id not in c.row["closedBy"])
                    and not (exclude and _same_conversation(item, c))
                    and self._processed(c, item, position, cursors)):
                yield c

    async def _kind_choice(self, run: Any, user: str | None, ranked: Mapping[str, Iterator[Item]],
                           standing: _Standing) -> dict[str, list[Item]]:
        """`reconcile.kind_candidates` of each new statement's ranked candidates whose pair is not
        decided yet (by a rule, or under this prompt) and that still exist: taken in rank order,
        the decided ones and those deleted since the flush's read (then also dropped from it) read
        for each round and replaced by the next, until each has its number or none is left."""
        want = self.config.kind_candidates
        chosen: dict[str, list[Item]] = {item_id: [] for item_id in ranked}
        pending = dict(ranked)
        while pending:
            asked: dict[str, tuple[int, list[Item]]] = {}
            for item_id, others in pending.items():
                need = want - len(chosen[item_id])
                taken = list(islice(others, need))
                if taken:
                    asked[item_id] = (need, taken)
            if not asked:
                break
            decided, _ = await self._decided(run, user, {item_id: [c.id for c in taken] for item_id, (_, taken) in asked.items()})
            wanted = sorted({c.id for item_id, (_, taken) in asked.items() for c in taken if (item_id, c.id) not in decided})
            there = {row["id"] for row in await run.memory._read(Q.RECONCILE_STATEMENTS, {"userId": user, "ids": wanted})}
            standing.drop(set(wanted) - there)
            again = {}
            for item_id, (need, taken) in asked.items():
                kept = [c for c in taken if (item_id, c.id) not in decided and c.id in there]
                chosen[item_id] += kept
                if len(taken) == need and len(kept) < need:  # some were decided, and more may follow
                    again[item_id] = pending[item_id]
            pending = again
        return chosen

    def _processed(self, c: Item, item: Item, position: Mapping[str, int],
                   cursors: Mapping[str, Mapping[str, Any]] | None) -> bool:
        """Whether `c` counts as already processed: explicit, or behind reconcile's own cursor in its
        conversation, or a new statement of this unit earlier in its order."""
        if c.id in position:
            return position[c.id] < position[item.id]
        if cursors is None or c.source_id is None:
            return True
        cursor = cursors.get(c.row.get("sourceConversationId") or "")
        index = c.row.get("sourceIndex")
        if cursor is None or cursor["throughIndex"] is None or not isinstance(index, int):
            return False
        created = c.row.get("conversationCreatedAt")
        stored = cursor["conversationCreatedAt"]
        if (created is None) != (stored is None) or (created is not None and created != stored):
            return False  # a cursor left by an earlier conversation with this id
        return (index, c.source_id) <= (cursor["throughIndex"], cursor["throughId"])

    async def _decided(self, run: Any, user: str | None,
                       found: Mapping[str, Mapping[str, Any]]) -> tuple[set[tuple[str, str]], set[tuple[str, str]]]:
        """Pairs this stage already decided by a rule, or under the same prompt; and the pairs
        that carry only links decided under another prompt."""
        pairs = [{"a": a, "b": b} for a, lanes in found.items() for b in sorted(lanes)]
        if not pairs:
            return set(), set()
        out: set[tuple[str, str]] = set()
        linked: set[tuple[str, str]] = set()
        for row in await run.memory._read(Q.RECONCILE_DECIDED_BETWEEN, {"userId": user, "statementPairs": pairs}):
            linked.add((row["a"], row["b"]))
            if (row["method"] or "").startswith("rule:") or row["prompt"] == self.prompt:
                out.add((row["a"], row["b"]))
        return out, linked - out

    async def _knn_for(self, run: Any, scope: Scope) -> dict[str, dict[str, float]]:
        """One KNN job per user per flush; each statement's neighbours, both directions."""
        user = scope.user_id
        if user in self._knn:
            return self._knn[user]
        from neo4j_agent_memory.write.reconcile_knn import neighbours

        bounds = run.memory.config.analytics
        # With the conversation filter, a statement's own conversation could fill its topK, so
        # KNN is asked KNN_OVERFETCH times as many; off, it is asked for `pool`.
        top_k = self.config.pool * (KNN_OVERFETCH if self.config.exclude_same_conversation else 1)
        self._knn = {user: await neighbours(run.memory.store, user, top_k, self.config.similarity_floor, KNN_SEED,
                                            timeout=bounds.timeout_seconds, grace=bounds.grace_seconds)}
        return self._knn[user]

    def linked(self, scope: Scope, cleared: Sequence[tuple[str, str]], closed: Sequence[tuple[str, str]]) -> None:
        """Keep the standing-candidate snapshot in step with the stage's writes."""
        standing = self._standing.get((scope.shared, scope.params()["userId"]))
        if standing is not None:
            standing.linked(cleared, closed)


async def other_conversations(config: ReconcileConfig, memory: Any, cypher: str, user: str | None, vector: Any,
                              item: Item) -> list[Mapping[str, Any]]:
    """The vector lane with `reconcile.exclude_same_conversation`: up to `pool`
    rows of the item's family, above the floor and not of its own conversation. The query is
    asked again with twice the rows while its own conversation's rows crowd those out, and
    stops when it has them, when the index has no more, or when the last row is under the
    floor (the rows come best first, so no later row can pass)."""
    own = item.row.get("sourceConversationId")
    k = config.pool
    # The read path's ceiling for a paged vector read (`search.vector_max_fetch`), applied to
    # the index rows the query is asked for: `None`, the default, is no ceiling.
    ceiling = memory.config.search.vector_max_fetch
    max_k = None if ceiling is None else max(k, ceiling // lookup_fetch(1, memory.config))
    while True:
        rows = await memory._read(cypher, {"userId": user, "embedding": vector, "k": k,
                                           "fetch": lookup_fetch(k, memory.config)})
        other = [r for r in rows if own is None or r.get("conversationId") != own]
        passing = [r for r in other if family(r) == item.family and float(r["score"]) >= config.similarity_floor]
        if (len(passing) >= config.pool or len(rows) < k
                or (rows and float(rows[-1]["score"]) < config.similarity_floor)):
            return passing[:config.pool]
        deeper = k * 2 if max_k is None else min(k * 2, max_k)
        if deeper <= k:
            return passing[:config.pool]
        k = deeper


def _distinct(items: Sequence[Item]) -> list[Item]:
    """The first row of each statement (a statement with several source rows keeps its first)."""
    seen: dict[str, Item] = {}
    for item in items:
        seen.setdefault(item.id, item)
    return list(seen.values())
