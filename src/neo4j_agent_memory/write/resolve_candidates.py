"""Candidate gathering and scoring for the entity-resolution cascade.

Candidates keep their lane order: exact and alias matches, fulltext matches, property matches,
then semantic matches. Semantic scores are tri-state: None when the semantic step did not run,
an empty mapping when it ran and found nothing, and otherwise scores by candidate id.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Sequence

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory._render import is_user
from neo4j_agent_memory.keys import key_parts, normalise_name
from neo4j_agent_memory.scope import Scope
from neo4j_agent_memory.search import keyword_query, lookup_fetch

if TYPE_CHECKING:
    from neo4j_agent_memory.config import ResolveConfig
    from neo4j_agent_memory.write.properties import Classes


NAME_EMBEDDING_BATCH = 100
# The number of agreeing identifying facts that can take a candidate beyond the name rule.
MERGE_IDENTIFYING = 2


def _norms(names: Iterable[object], *, exclude: str = "") -> list[str]:
    """Each name that is a string, normalised, once each and in order, leaving out an empty one and
    `exclude`."""
    return list(dict.fromkeys(n for n in (normalise_name(x) for x in names if isinstance(x, str)) if n and n != exclude))


def _norm_name(row: Mapping[str, Any]) -> str:
    """An entity row's normalised name: the stored `normName`, or `normalise_name` of the name."""
    return row.get("normName") or normalise_name(row.get("name") or "")


def fold(text: str) -> str:
    """Accents removed: NFKD, then the combining marks dropped."""
    return "".join(ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch))


def same_words(a: str, b: str) -> bool:
    """True when two normalised names have the same words once accents are folded, in any
    order, or differ only in where the spaces fall ("open ai", "openai"). A pair that is not
    exact can be merged without the judge only then: the name embedding sees the name alone,
    so it cannot tell "maria garcia" from "mario garcia" any better than difflib can."""
    a_words, b_words = fold(a).split(), fold(b).split()
    return sorted(a_words) == sorted(b_words) or "".join(a_words) == "".join(b_words)


def fuzzy(a: str, b: str) -> float:
    """The higher of the plain and the token-sorted `difflib` ratio of two folded names."""
    a, b = fold(a), fold(b)
    plain = SequenceMatcher(None, a, b, autojunk=False).ratio()
    ordered = SequenceMatcher(None, " ".join(sorted(a.split())), " ".join(sorted(b.split())), autojunk=False).ratio()
    return max(plain, ordered)


def keyed_by_conversation(row: Mapping[str, Any]) -> bool:
    """True when an entity's own `Entity.key` has a conversation part (ADR 0154)."""
    key = row.get("key")
    return isinstance(key, str) and key_parts(key)[1] is not None


def holds(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    """The same-name rule (ADR 0154), for a pair matched as exact (equal normName, an alias, or an
    Alias node) or whose names have the same words (`same_words`): held for the judge when at
    least one of the two keys has a conversation part. It reads the keys only, not the
    configuration, so a store keeps holding its pairs after `extract.key_scope` is set back to
    "user"."""
    return keyed_by_conversation(a) or keyed_by_conversation(b)


@dataclass
class Scored:
    row: dict[str, Any]
    combined: float
    method: str  # "exact", "fuzzy", "semantic", or "property" (a unique property agrees)
    evidence: list[dict[str, Any]] = field(default_factory=list)
    unique: bool = False  # a unique property agrees (`resolve.properties`)
    identifying: int = 0  # identifying properties that agree (`resolve.properties`)
    structure: float | None = None  # the cosine of the two neighbourhood embeddings, when both have one
    # ADR 0124: the unique properties whose value sets share no value. Such a pair is never merged
    # on its score; it goes to the judge, or is held for review.
    unique_differs: tuple[str, ...] = ()
    # ADR 0154: matched as exact, or with the same words, with a conversation part on either key.
    # Merged only on the judge's confident "yes".
    held: bool = False

    @property
    def id(self) -> str:
        return self.row["id"]


@dataclass(frozen=True)
class Candidates:
    """What one examination gathers before scoring: the candidate rows by id, those matched
    exactly, the semantic scores when the name-embedding step ran (None when it did not, empty
    when it ran and found nothing), and the entity's own property facts."""

    rows: dict[str, dict[str, Any]]
    exact: set[str]
    semantic: dict[str, float] | None
    own_facts: list[dict[str, Any]]


def _round(value: float) -> float:
    return round(float(value), 6)


def _cosine(a: Sequence[float], b: Sequence[float]) -> float | None:
    na = sum(x * x for x in a) ** 0.5
    nb = sum(x * x for x in b) ** 0.5
    if na == 0 or nb == 0 or len(a) != len(b):
        return None
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


def candidate_order(s: Scored) -> tuple[float, bool, int, str]:
    """Best first: combined score, exact before other methods, mention count, then id."""
    return (-s.combined, s.method != "exact", -(s.row.get("mentionCount") or 0), s.id)


def score_candidate(config: ResolveConfig, e: Mapping[str, Any], norm: str, row: Mapping[str, Any], exact: bool,
                    semantic: dict[str, float] | None) -> Scored:
    """Score one gathered candidate by exact, fuzzy and semantic name evidence."""
    if exact:
        return Scored(dict(row), 1.0, "exact", [{"method": "exact", "score": 1.0}], held=holds(e, row))
    other = _norm_name(row)
    held = holds(e, row) and same_words(norm, other)  # the same words, held like an exact pair
    short = min(len(norm), len(other)) < config.min_fuzzy_chars
    f = 0.0 if short else fuzzy(norm, other)
    f = 0.0 if f < config.fuzzy_min else f
    evidence = [{"method": "fuzzy", "score": _round(f)}] if f else []
    if semantic is None:
        return Scored(dict(row), f, "fuzzy", evidence, held=held)
    s = 0.0 if short else semantic.get(row["id"], 0.0)
    s = 0.0 if s < config.semantic_min else s
    if s:
        evidence.append({"method": "semantic", "score": _round(s)})
    w = config.embedding_weight
    combined = w * s + (1 - w) * f
    return Scored(dict(row), combined, "semantic" if w * s >= (1 - w) * f else "fuzzy", evidence, held=held)


def with_structure(config: ResolveConfig, s: Scored, cos: float | None, similarity: float | None) -> Scored:
    """The name score `n` moved by the structural terms, within [0, 1]. An exact
    or unique pair keeps its 1, and a pair whose name score is below the review band keeps it,
    so no pair is decided on structure alone. The terms' items join the evidence."""
    evidence = list(s.evidence)
    if cos is not None:
        evidence.append({"method": "structure", "score": _round(cos)})
    if similarity is not None:
        evidence.append({"method": "node_similarity", "score": _round(similarity)})
    combined = s.combined
    if s.method != "exact" and not s.unique and s.combined >= config.review:
        struct = 0.0
        if cos is not None:
            struct = max(-1.0, min(1.0, (cos - config.structure_floor) / (1 - config.structure_floor)))
        combined = min(1.0, max(0.0, s.combined + config.structure_weight * struct
                                + config.node_similarity_weight * (similarity or 0.0)))
    return Scored(s.row, combined, s.method, evidence, unique=s.unique, identifying=s.identifying, structure=cos,
                  unique_differs=s.unique_differs, held=s.held)


async def with_structural_scores(config: ResolveConfig, memory: Any, scope: Scope, entity_id: str,
                                 scored: list[Scored], similarity: Mapping[str, float] | None = None) -> list[Scored]:
    """Add neighbourhood cosine and, when given, node similarity to each candidate's score."""
    if not scored:
        return scored
    vectors: dict[str, list[float]] = {}
    if config.structure:
        ids = sorted({entity_id, *(s.id for s in scored)})
        vectors = {row["id"]: row["v"] for row in await memory._read(Q.NEIGHBOURHOOD_OF, {**scope.params(), "ids": ids})}
    mine = vectors.get(entity_id)
    out = []
    for s in scored:
        theirs = vectors.get(s.id)
        cos = _cosine(mine, theirs) if mine is not None and theirs is not None else None
        out.append(with_structure(config, s, cos, (similarity or {}).get(s.id)))
    return out


class CandidateScorer:
    """Collect and score resolver candidates before applying any merge or review policy."""

    def __init__(self, config: ResolveConfig, classes: Classes | None) -> None:
        self.config = config
        self.classes = classes

    async def name_embeddings(self, run: Any, scope: Scope, rows: Sequence[Mapping[str, Any]]) -> dict[str, list[float]]:
        """`nameEmbedding` for entities that lack one, in batches; returns them by id."""
        out: dict[str, list[float]] = {}
        if run.memory.embedder is None:
            return out
        rows = list({row["id"]: row for row in rows if row.get("name")}.values())
        for start in range(0, len(rows), NAME_EMBEDDING_BATCH):
            batch = rows[start:start + NAME_EMBEDDING_BATCH]
            vectors = await run.embed([row["name"] for row in batch])
            written = [{"id": row["id"], "nameEmbedding": v} for row, v in zip(batch, vectors) if v is not None]
            if written and await run.write_for_user(
                    scope.user_id, [(Q.NAME_EMBEDDINGS_WRITE, {**scope.params(), "nameEmbeddings": written})],
                    n=len(written)):
                run.count("name_embeddings", len(written))
                out.update({row["id"]: row["nameEmbedding"] for row in written})
        return out

    async def gather(self, run: Any, scope: Scope, e: Mapping[str, Any], kind: str,
                                norm: str) -> Candidates:
        """The candidate rows of one examination, in the order the lanes found them: exact and
        alias, then the name fulltext index, then (`resolve.properties`) the property lane, then
        the name-embedding index. The fulltext lookup is built by `search.keyword_query`: nothing
        is read when `search.fulltext` is off or the name sanitises to nothing."""
        memory = run.memory
        params = scope.params()
        base = {**params, "entityType": kind, "entityId": e["id"]}
        candidates: dict[str, dict[str, Any]] = {}
        exact: set[str] = set()
        norms = list(dict.fromkeys([norm, *_norms(e["aliases"] or ())]))
        for row in [*await memory._read(Q.RESOLVE_ALIAS_CANDIDATES, {**base, "norm": norm}),
                    *await memory._read(Q.RESOLVE_NORM_CANDIDATES, {**base, "norms": norms})]:
            candidates[row["id"]] = row
            exact.add(row["id"])
        k = self.config.candidates
        text = keyword_query(memory.store, memory.config, Q.RESOLVE_FULLTEXT_CANDIDATES, e["name"] or "")
        if text:
            for row in await memory._read(Q.RESOLVE_FULLTEXT_CANDIDATES,
                                          {**base, "text": text, "k": k, "fetch": lookup_fetch(k, memory.config)}):
                candidates.setdefault(row["id"], row)
        own_facts: list[dict[str, Any]] = []
        if self.classes is not None:  # entities sharing a unique or identifying value
            own_facts = await self.facts(memory, scope, [e["id"]])
            for row in await self._property_candidates(memory, scope, base, kind, own_facts):
                candidates.setdefault(row["id"], row)
        candidates = {i: row for i, row in candidates.items() if not is_user(row)}
        semantic: dict[str, float] | None = None
        if memory.embedder is not None:
            lacking = [row for row in (e, *candidates.values()) if not row.get("hasNameEmbedding")]
            made = await self.name_embeddings(run, scope, lacking)
            vector = e.get("nameEmbedding") or made.get(e["id"])
            if vector is not None:
                semantic = {}
                search = Q.for_user(scope, user=Q.ENTITY_NAME_VECTOR_SEARCH_USER, shared=Q.ENTITY_NAME_VECTOR_SEARCH_SHARED)
                # Its own fetch: the vector read is a different lookup from the keyword one above.
                for row in await memory._read(search, {**base, "embedding": vector, "k": k,
                                                       "fetch": lookup_fetch(k, memory.config)}):
                    candidates.setdefault(row["id"], row)
                    semantic[row["id"]] = float(row["score"])
        return Candidates({i: row for i, row in candidates.items() if not is_user(row)}, exact, semantic, own_facts)


    async def score_pair(self, run: Any, scope: Scope, e: Mapping[str, Any], x: Mapping[str, Any]
                         ) -> tuple[Scored | None, bool]:
        """The cascade's own score for one candidate `x` of the examined entity `e`
        (rows of `Q.RESOLVE_ENTITY`), as `examine` scores it: exact or alias, else the fuzzy and
        semantic scores (the semantic one from the two name embeddings, on the vector index's
        `(1 + cos) / 2` scale), and with `resolve.properties` the property facts' adjustments. None
        when those facts block the pair. The second value says whether the semantic step ran."""
        memory = run.memory
        params = scope.params()
        kind = (e["type"] or "").strip().lower()
        norm = _norm_name(e)
        base = {**params, "entityType": kind, "entityId": e["id"]}
        norms = [n for n in dict.fromkeys([norm, *(normalise_name(a) for a in e["aliases"] or () if isinstance(a, str))]) if n]
        exact = any(row["id"] == x["id"] for row in [
            *await memory._read(Q.RESOLVE_ALIAS_CANDIDATES, {**base, "norm": norm}),
            *await memory._read(Q.RESOLVE_NORM_CANDIDATES, {**base, "norms": norms})])
        semantic: dict[str, float] | None = None
        if memory.embedder is not None:
            made = await self.name_embeddings(run, scope, [row for row in (e, x) if not row.get("nameEmbedding")])
            a, b = e.get("nameEmbedding") or made.get(e["id"]), x.get("nameEmbedding") or made.get(x["id"])
            if a is not None:
                cos = _cosine(a, b) if b is not None else None
                semantic = {} if cos is None else {x["id"]: (1 + cos) / 2}
        scored = [score_candidate(self.config, e, norm, x, exact, semantic)]
        if self.classes is not None:
            own = await self.facts(memory, scope, [e["id"]])
            scored = await self.with_properties(run, scope, kind, e["id"], own, scored, set(), semantic is not None)
        return (scored[0] if scored else None), semantic is not None

    # --- `resolve.properties`: the facts about each entity --------------------------------

    @staticmethod
    async def facts(memory: Any, scope: Scope, ids: Sequence[str]) -> list[dict[str, Any]]:
        query = Q.PROPERTY_FACTS_OF_ENTITIES_SHARED if scope.shared else Q.PROPERTY_FACTS_OF_ENTITIES_USER
        return await memory._read(query, {**scope.params(), "entityIds": list(ids)})

    async def _property_candidates(self, memory: Any, scope: Scope, base: Mapping[str, Any], kind: str,
                                   facts: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        from neo4j_agent_memory.write.properties import DESCRIPTIVE

        assert self.classes is not None  # read only with `resolve.properties`, which sets it
        pairs = sorted({(row["predicate"], " ".join(row["object"].split()).lower()) for row in facts
                        if isinstance(row.get("predicate"), str) and isinstance(row.get("object"), str)
                        and self.classes.of(kind, row["predicate"]) != DESCRIPTIVE})
        if not pairs:
            return []
        query = Q.RESOLVE_PROPERTY_CANDIDATES_SHARED if scope.shared else Q.RESOLVE_PROPERTY_CANDIDATES_USER
        return [row for row in await memory._read(query, {**base, "pairs": [{"predicate": p, "value": v} for p, v in pairs]})
                if not is_user(row)]

    async def with_properties(self, run: Any, scope: Scope, kind: str, entity_id: str, own: Sequence[Mapping[str, Any]],
                               scored: list[Scored], judged: set[str], semantic_ran: bool) -> list[Scored]:
        """Blocked pairs left out; a unique agreement scores 1; the rest adjusted."""
        from neo4j_agent_memory.write.properties import compare, facts_by_entity, identifier

        if not scored:
            return scored
        assert self.classes is not None  # read only with `resolve.properties`, which sets it
        config = self.config
        rows = [*own, *await self.facts(run.memory, scope, sorted(s.id for s in scored))]
        facts = facts_by_entity(rows)
        exact = facts_by_entity(rows, identifier)  # a unique property's values, punctuation kept
        mine = facts.get(entity_id, {})
        out: list[Scored] = []
        for s in scored:
            theirs = facts.get(s.id, {})
            if mine and theirs:
                c = compare(kind, mine, theirs, self.classes, identifying_weight=config.identifying_weight,
                            descriptive_weight=config.descriptive_weight,
                            exact=(exact.get(entity_id, {}), exact.get(s.id, {})))
                if c.blocked:
                    # Once per unordered pair per flush, however often it is examined.
                    seen = run.__dict__.setdefault("blocked_pairs", set())
                    pair = frozenset((entity_id, s.id))
                    if pair not in seen:
                        seen.add(pair)
                        run.count("blocked_by_conflict")
                    continue
                differ = tuple(c.unique_differs)
                if c.unique:
                    s = Scored(s.row, 1.0, "property", [*s.evidence, *c.evidence], unique=True, unique_differs=differ,
                               held=s.held)
                elif c.evidence:
                    combined = min(1.0, max(0.0, s.combined + c.bonus(config.identifying_weight, config.descriptive_weight)))
                    s = Scored(s.row, combined, s.method, [*s.evidence, *c.evidence], identifying=len(c.identifying),
                               unique_differs=differ, held=s.held)
            if s.id in judged and (s.unique_differs or not (s.unique or (semantic_ran
                                                                         and s.identifying >= MERGE_IDENTIFYING
                                                                         and s.combined >= config.auto_merge))):
                continue  # a judged pending pair is reconsidered only when its facts now merge it
            out.append(s)
        return out
