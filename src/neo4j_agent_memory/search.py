"""Search: a fulltext leg and, with an embedder, a vector leg per kind (DESIGN.md 8.1).

Both legs use the `SEARCH` clause and both are scoped. The vector leg filters
on the scope inside the index; the fulltext leg over-fetches by
`search.fulltext_overfetch` and filters afterwards (neither engine allows `WHERE`
inside a fulltext `SEARCH`). The vector leg over-fetches by the same value, for the
filters some kinds apply after the index and so that rows tied on score are cut
after the index, older first, on both engines (ADR 0271; `queries._by_score`).
Every read-path fulltext leg goes through `fulltext_leg`: its query is cut to
`search.fulltext_max_terms` terms (ADR 0245), its statement returns the index's
page size with the kept rows, and a leg that kept fewer than `k` rows from a full
page is reported `crowded` (ADR 0228), after retrying deeper up to
`search.fulltext_max_fetch` when that is set (ADR 0229). Recall's vector leg over skills has a
statement of the same paged shape, and reads deeper and is flagged by the same rule (ADR 0258).

In `search()` each leg keeps its own ranking, and the legs are merged rank
by rank (every leg's first hit, then every leg's second, ...), de-duplicated,
and cut to `k`. A hit found by both legs carries both scores. `run_legs`
returns each leg's rows before any merge, so that `Memory.context()` can fuse
deeper legs by reciprocal rank (`reciprocal_rank_fusion`) or interleave them
exactly as `search()` does (`interleave`).
`search()` returns a fulltext hit's reciprocal rank in its leg as its score
(`public_legs`, ADR 0230); `context()` and `recall` read the raw scores.
`threshold` applies to vector scores, which both engines report on the same
0..1 cosine scale. Fulltext scores have no fixed scale, so a hit the vector
leg never saw is not thresholded; but a hit the vector leg saw and the
threshold removed is dropped from the fulltext leg too, and the vector leg's
report counts it under `thresholded`.

Scope: messages are searched within the scope's conversation when it has one;
facts, preferences, entities and traces are user-level and searched across
the user's conversations.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterable, Mapping, Sequence

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.checks import TermLimits, capped_terms, check_count, check_fetch, sanitise_fulltext, term_limits
from neo4j_agent_memory.config import MemoryConfig
from neo4j_agent_memory.embedding import embed_texts
from neo4j_agent_memory.errors import StoreError
from neo4j_agent_memory.models import (Decision, Entity, Fact, Hit, LegReport, Message, Preference, SearchResult, Trace,
                                       _LegState, _LegStatus, _leg_report)
from neo4j_agent_memory.scope import Scope
from neo4j_agent_memory.stores.base import GraphStore

VECTOR = "vector"
FULLTEXT = "fulltext"
# The reason a leg that reads the query's words gives when it has none (`checks.sanitise_fulltext`).
NO_TERMS = "the query has no letters or digits"
FORGET_REASON = "the user is being forgotten"


def forgetting_reports(kinds: Sequence[str], legs: Sequence[str] = (VECTOR, FULLTEXT)) -> list[LegReport]:
    """The requested legs of these kinds skipped while the scope's whole-user forget job exists."""
    return [LegReport(kind, leg, "skipped", reason=FORGET_REASON)
            for kind in dict.fromkeys(kinds) for leg in legs]


@dataclass(frozen=True)
class _Kind:
    vector: Callable[[Scope], str]
    fulltext: str | None
    build: Callable[[Mapping[str, Any]], Any]
    # Declared, for the documentation's generator: the item class, the vector index the leg
    # queries, whether that index filters on the scope's conversation, and whether a filter runs
    # after it.
    item: str
    vector_index: str | None
    conversation: bool = False
    post_filter: bool = False
    params: Mapping[str, Any] = field(default_factory=dict)
    no_fulltext: str | None = None
    # `True` for a vector statement in the paged shape (`pageSize` and `rows`, as the fulltext
    # legs' statements return them): its leg reads ten times deeper while crowded
    # (`page_crowded`). False, the vector statement returns its rows, read once.
    vector_paged: bool = False
    # The most index rows either leg of this kind reads when it can read deeper (`page_crowded`),
    # whichever leg it is: the one policy for the skill legs' depth (ADR 0258). None, a leg's
    # depth is `search.fulltext_max_fetch` (the fulltext legs' own configuration).
    max_fetch: int | None = None


def _messages(scope: Scope) -> str:
    return Q.for_scope(
        scope,
        user=Q.MESSAGE_VECTOR_SEARCH_USER,
        shared=Q.MESSAGE_VECTOR_SEARCH_SHARED,
        user_conversation=Q.MESSAGE_VECTOR_SEARCH_USER_CONVERSATION,
        shared_conversation=Q.MESSAGE_VECTOR_SEARCH_SHARED_CONVERSATION,
    )


def _statements(scope: Scope) -> str:
    return Q.for_user(scope, user=Q.STATEMENT_VECTOR_SEARCH_USER, shared=Q.STATEMENT_VECTOR_SEARCH_SHARED)


def _decisions(scope: Scope) -> str:
    return Q.for_user(scope, user=Q.DECISION_VECTOR_SEARCH_USER, shared=Q.DECISION_VECTOR_SEARCH_SHARED)


def _decision(row: Mapping[str, Any]) -> Decision:
    """A decision leg's row as its hit's item: the row holds the decision's precedent and rule
    edges (`links`), so nothing is read after the search (ADR 0256)."""
    return Decision.from_row(row, row["links"])


KINDS: dict[str, _Kind] = {
    "message": _Kind(_messages, Q.MESSAGE_FULLTEXT_PAGED, Message.from_row, item="Message",
                     vector_index="idx_message_embedding", conversation=True),
    "fact": _Kind(_statements, Q.STATEMENT_FULLTEXT_PAGED, Fact.from_row, item="Fact",
                  vector_index="idx_statement_embedding", post_filter=True,
                  params={"label": "Fact"}),
    "preference": _Kind(_statements, Q.STATEMENT_FULLTEXT_PAGED, Preference.from_row, item="Preference",
                        vector_index="idx_statement_embedding", post_filter=True,
                        params={"label": "Preference"}),
    "entity": _Kind(
        lambda scope: Q.for_user(scope, user=Q.ENTITY_VECTOR_SEARCH_USER, shared=Q.ENTITY_VECTOR_SEARCH_SHARED),
        Q.ENTITY_FULLTEXT_PAGED,
        Entity.from_row,
        item="Entity",
        vector_index="idx_entity_embedding",
        post_filter=True,
    ),
    "trace": _Kind(
        lambda scope: Q.for_user(scope, user=Q.TRACE_VECTOR_SEARCH_USER, shared=Q.TRACE_VECTOR_SEARCH_SHARED),
        Q.TRACE_FULLTEXT_PAGED,
        Trace.from_row,
        item="Trace",
        vector_index="idx_reasoningtrace_task_embedding",
        post_filter=True,
    ),
}

DEFAULT_KINDS = ("message", "fact", "preference", "entity")
# The most index rows a skill leg reads when other rows crowd the scope's out of the first page,
# each retry asking for ten times as many: both legs' ceiling, declared here, on the kind.
MAX_SKILL_FETCH = 10_000
ARCHIVED_KINDS = ("message", "fact", "preference")  # what `search.exclude_archived` applies to

# Kinds only the core's own readers use: `Memory.context`'s Statements section reads every
# statement kind with its time fields. `search()`
# does not accept them; a hit's item is the row as a dict.
INTERNAL_KINDS: dict[str, _Kind] = {
    "statement": _Kind(
        lambda scope: Q.for_user(scope, user=Q.CONTEXT_STATEMENT_VECTOR_SEARCH_USER,
                                 shared=Q.CONTEXT_STATEMENT_VECTOR_SEARCH_SHARED),
        Q.CONTEXT_STATEMENT_FULLTEXT_PAGED,
        dict,
        item="dict",
        vector_index="idx_statement_embedding",
    ),
    # `recall_procedures`: skills, with
    # the namespace filter inside the index and the user and status filters after it, and
    # the verbatim rules and the decisions, through the statement legs with their label. The decision
    # legs return each Decision whole (`reasoning.get_precedents`, ADR 0256). The skill kind's
    # `max_fetch` is both legs' depth: the index filters on `namespace` only, so many users holding
    # similar skills can fill either page.
    "skill": _Kind(lambda scope: Q.RECALL_SKILL_VECTOR_PAGED, Q.RECALL_SKILL_FULLTEXT_PAGED, dict,
                   item="dict", vector_index="idx_skill_embedding", post_filter=True,
                   vector_paged=True, max_fetch=MAX_SKILL_FETCH),
    "rule": _Kind(_statements, Q.STATEMENT_FULLTEXT_PAGED, dict, item="dict",
                  vector_index="idx_statement_embedding", post_filter=True, params={"label": "Rule"}),
    "decision": _Kind(_decisions, Q.DECISION_FULLTEXT_PAGED, _decision, item="Decision",
                      vector_index="idx_statement_embedding", post_filter=True, params={"label": "Decision"}),
}


# With `search.exclude_superseded` on, the fact and preference legs leave out statements a later
# one superseded. Off, KINDS' own constants are sent.
def _current_statements(scope: Scope) -> str:
    return Q.for_user(scope, user=Q.STATEMENT_VECTOR_SEARCH_CURRENT_USER, shared=Q.STATEMENT_VECTOR_SEARCH_CURRENT_SHARED)


CURRENT_KINDS: dict[str, _Kind] = {
    "fact": _Kind(_current_statements, Q.CURRENT_STATEMENT_FULLTEXT_PAGED, Fact.from_row, item="Fact",
                  vector_index="idx_statement_embedding", post_filter=True, params={"label": "Fact"}),
    "preference": _Kind(_current_statements, Q.CURRENT_STATEMENT_FULLTEXT_PAGED, Preference.from_row,
                        item="Preference", vector_index="idx_statement_embedding", post_filter=True,
                        params={"label": "Preference"}),
}


def _spec(kind: str) -> _Kind:
    return KINDS[kind] if kind in KINDS else INTERNAL_KINDS[kind]


def validate_search(kinds: Sequence[str], k: int) -> None:
    """The public search arguments, checked before any store access."""
    if isinstance(kinds, str):
        raise TypeError("kinds must be a sequence of kind names, not a string")
    unknown = sorted(set(kinds) - KINDS.keys())
    if unknown:
        raise ValueError(f"unknown search kinds {unknown}; known: {sorted(KINDS)}")
    check_count(k, "k")


async def search(
    store: GraphStore,
    embedder: Any,
    config: MemoryConfig,
    query: str,
    scope: Scope,
    kinds: Sequence[str] = DEFAULT_KINDS,
    k: int = 10,
    threshold: float | None = None,
    *,
    category: str | None = None,
    success_only: bool = False,
    calls: Any = None,
    forgotten: bool = False,
) -> SearchResult:
    """Run the legs for each kind; `k` and `threshold` apply per kind.

    `category` filters preferences and `success_only` filters traces.
    """
    validate_search(kinds, k)
    if forgotten:
        return SearchResult((), tuple(forgetting_reports(kinds)))
    embedding = await query_embedding(embedder, config, query, calls)
    hits: list[Hit] = []
    reports: list[LegReport] = []
    for kind in dict.fromkeys(kinds):
        kind_hits, kind_reports = await search_kind(store, config, query, scope, kind, k, embedding, threshold=threshold,
                                                    category=category, success_only=success_only)
        reports.extend(kind_reports)
        hits.extend(kind_hits)
    return SearchResult(tuple(hits), tuple(reports))


async def search_kind(
    store: GraphStore, config: MemoryConfig, query: str, scope: Scope, kind: str, k: int, embedding: list[float] | None,
    *, threshold: float | None = None, category: str | None = None, success_only: bool = False,
) -> tuple[list[Hit], list[LegReport]]:
    """`search()`'s work for one kind, with the query's embedding already made: the legs, archived
    items left out where `search.exclude_archived` applies, and the public merge (`public_hits`).
    It serves any kind of `_spec`: `reasoning.get_precedents` runs it for decisions."""
    # Archived items left out (`search.exclude_archived`).
    archived_off = config.search.exclude_archived and kind in ARCHIVED_KINDS
    legs, reports = await run_legs(
        store, config, query, scope, kind, k * config.search.archived_overfetch if archived_off else k, embedding,
        threshold=threshold, category=category, success_only=success_only,
    )
    if archived_off:
        from neo4j_agent_memory import retention as _retention

        gone = await _retention.archived_ids(store, scope, kind, [row["id"] for _, rows in legs for row in rows])
        legs = [(leg, [row for row in rows if row["id"] not in gone][:k]) for leg, rows in legs]
        reports.append(_leg_report(kind, "retention", _LegState(_LegStatus.RAN), len(gone)))
    return public_hits(kind, legs, k), reports


Legs = list[tuple[str, list[dict[str, Any]]]]


async def query_embedding(embedder: Any, config: MemoryConfig, query: str, calls: Any = None) -> list[float] | None:
    """The query's embedding for the vector legs, or None when they cannot run."""
    if not config.search.vector or embedder is None:
        return None
    return (await embed_texts(embedder, [query], config.embedding.dimensions, calls=calls, model=config.embedding.model,
                              stage="search", max_bytes=config.embedding.max_input_bytes,
                              timeout=config.embedding.timeout_seconds))[0]


async def run_legs(
    store: GraphStore,
    config: MemoryConfig,
    query: str,
    scope: Scope,
    kind: str,
    k: int,
    embedding: list[float] | None,
    *,
    threshold: float | None = None,
    category: str | None = None,
    success_only: bool = False,
    fulltext_off: str | None = None,
    vector_k: int | None = None,
) -> tuple[Legs, list[LegReport]]:
    """Each leg's rows for one kind in the leg's own rank order, at most `k`
    each, and a report per leg. `fulltext_off` gives the caller's reason for
    not running the fulltext leg, which is then reported as off. `vector_k`
    asks the vector leg for that many rows instead of `k` (the context's timeline)."""
    spec = _spec(kind)
    check_fetch(k, config.search.fulltext_overfetch)  # before any read: the engines' own limit (checks.check_fetch)
    if config.search.exclude_superseded and kind in CURRENT_KINDS:
        spec = CURRENT_KINDS[kind]
    base = {
        **scope.params(),
        "k": k,
        "fetch": lookup_fetch(k, config),
        "label": None,
        "category": category,
        "successOnly": success_only,
        **spec.params,
    }
    legs: Legs = []
    reports: list[LegReport] = []
    rejected: set[str] = set()

    if not config.search.vector:
        reports.append(_leg_report(kind, VECTOR, _LegState(_LegStatus.OFF, ("search.vector is off",))))
    elif embedding is None:
        reports.append(_leg_report(kind, VECTOR, _LegState(_LegStatus.SKIPPED, ("no embedder is configured",))))
    else:
        depth = k if vector_k is None else vector_k
        # Every vector leg asks its index for more rows than it returns: for the filters some kinds
        # apply after the index, and for the order of tied rows (ADR 0271).
        fetch = lookup_fetch(depth, config)
        cypher = spec.vector(scope)
        params = {**base, "embedding": embedding}
        crowded, reason = False, None
        if not spec.vector_paged:
            rows = await store.read(cypher, _used(cypher, {**params, "k": depth, "fetch": fetch}))
        else:
            ceiling = _fetch_ceiling(depth, spec.max_fetch)
            rows, fetch, crowded = await _paged_rows(store, cypher, params, depth, fetch, ceiling)
            reason = _crowding_note(len(rows), fetch) if crowded else None
        if threshold is not None:
            rejected = {row["id"] for row in rows if row["score"] < threshold}
            rows = [row for row in rows if row["id"] not in rejected]
        legs.append((VECTOR, rows))
        reports.append(_leg_report(kind, VECTOR, _LegState(_LegStatus.RAN, (reason,) if reason else (),
                                                           crowded=crowded), len(rows),
                                   thresholded=len(rejected)))

    if spec.fulltext is None:
        reports.append(_leg_report(kind, FULLTEXT, _LegState(_LegStatus.SKIPPED, (spec.no_fulltext,))))
    else:
        # The kind's own ceiling, where it declares one, with the configuration's if that is deeper:
        # one policy for both legs (ADR 0258).
        ceiling = spec.max_fetch
        if ceiling is not None and config.search.fulltext_max_fetch:
            ceiling = max(ceiling, config.search.fulltext_max_fetch)
        rows, report = await fulltext_leg(store, config, kind, spec.fulltext, base, query, k, off=fulltext_off,
                                          ceiling=ceiling)
        if report.status == "ran":
            rows = [row for row in rows if row["id"] not in rejected]
            legs.append((FULLTEXT, rows))
            report = replace(report, hits=len(rows))
        reports.append(report)
    return legs, reports


async def fulltext_leg(
    store: GraphStore, config: MemoryConfig, kind: str, cypher: str, params: Mapping[str, Any], query: str, k: int,
    *, off: str | None = None, ceiling: int | None = None,
) -> tuple[list[dict[str, Any]], LegReport]:
    """Every read-path fulltext leg (a `*_FULLTEXT_PAGED` statement): at most `k` rows in the
    index's order, and its report. `off` gives the caller's reason for not running it;
    `ceiling`, the kind's own limit on how deep the leg reads, in place of
    `search.fulltext_max_fetch`.

    The leg is `off` when `search.fulltext` is or the caller says so, and `skipped` when the
    query has no letter or digit. Otherwise the query is cut to `search.fulltext_max_terms`
    terms, or fewer where the statement's index accepts fewer on the store's engine
    (`_term_limits`), and the report says so. The leg asks for `k * search.fulltext_overfetch`
    index rows; when it keeps fewer than `k` of a full page, other rows may have crowded the
    scope's out. With a ceiling set it asks again for ten times as many, up
    to that many; a leg still short of `k` from a full page at the last fetch is reported
    `crowded`, its status `ran` and its `hits` the rows it kept."""
    if not config.search.fulltext:
        return [], _leg_report(kind, FULLTEXT, _LegState(_LegStatus.OFF, ("search.fulltext is off",)))
    if off is not None:
        return [], _leg_report(kind, FULLTEXT, _LegState(_LegStatus.OFF, (off,)))
    check_fetch(k, config.search.fulltext_overfetch)  # before any read: the engines' own limit (checks.check_fetch)
    sent = keyword_query(store, config, cypher, query)
    if sent is None:  # the query has no letter or digit
        return [], _leg_report(kind, FULLTEXT, _LegState(_LegStatus.SKIPPED, (NO_TERMS,)))
    text = sanitise_fulltext(query)
    fetch = lookup_fetch(k, config)
    # The kind's own ceiling, when it declares one; otherwise the configuration's, and when neither
    # is set the first fetch (`_paged_rows` reads no deeper).
    limit = config.search.fulltext_max_fetch if ceiling is None else ceiling
    rows, fetch, crowded = await _paged_rows(store, cypher, {**params, "text": sent}, k, fetch,
                                             fetch if limit is None else limit)
    # Two separate facts, each a flag on the report the application reads, and each a note in its
    # readable reason: the cut, which depends on the caller's query alone (ADR 0259), and the
    # crowding, which depends on how many other rows match (ADR 0228). Outputs for a model or an
    # end user show neither (`shown_reason`).
    cut = sent != text
    notes = ()
    if cut:
        notes += (f"query cut to {len(sent.split())} of {len(text.split())} terms",)
    if crowded:
        notes += (_crowding_note(len(rows), fetch),)
    state = _LegState(_LegStatus.RAN, notes, crowded=crowded, cut=cut)
    return rows, _leg_report(kind, FULLTEXT, state, len(rows))


def _fetch_ceiling(depth: int, max_fetch: int | None) -> int:
    """The deepest multiple of `depth` within `max_fetch` index rows: the ceiling a paged leg
    whose kind declares one reads to."""
    return depth * max(1, (max_fetch or depth) // depth)


async def _paged_rows(store: GraphStore, cypher: str, params: Mapping[str, Any], k: int, fetch: int,
                      ceiling: int) -> tuple[list[dict[str, Any]], int, bool]:
    """A statement in the paged shape (`pageSize` and `rows`) read for `k` rows of `fetch` index
    rows, and while the page was crowded (`page_crowded`) again with ten times the fetch, up to
    `ceiling`: the rows, the last fetch, and whether the leg was still crowded there. A paged
    statement always returns one row (`queries._paged`); a store that returns none is not an
    empty page but a statement the store cannot run, and raises."""
    while True:
        found = await store.read(cypher, _used(cypher, {**params, "k": k, "fetch": fetch}))
        if not found:
            raise StoreError(f"the paged statement returned no row: {cypher[:120]}...")
        page, rows = found[0]["pageSize"], found[0]["rows"]
        crowded = page_crowded(len(rows), k, page, fetch)
        deeper = min(fetch * 10, ceiling)
        if not crowded or deeper <= fetch:
            return rows, fetch, crowded
        fetch = deeper


def page_crowded(kept: int, k: int, page: int, fetch: int) -> bool:
    """The one rule for a leg that filters after its index: it may have been crowded when it kept
    fewer than `k` rows although the index returned every one of the `fetch` rows it was asked for
    (`page` of them). Every fulltext leg (ADR 0228) and recall's vector skill leg (ADR 0258) report it."""
    return kept < k and page >= fetch


def _crowding_note(kept: int, fetch: int) -> str:
    """The reason a crowded leg gives (for the application only; `shown_reason`)."""
    return f"possibly crowded: {kept} of the index's first {fetch} rows are in scope"


def _term_limits(store: GraphStore, config: MemoryConfig, cypher: str) -> TermLimits:
    """The most terms and the most distinct terms the statement's query may hold: at most
    `search.fulltext_max_terms`, and at most what the statement's index accepts on the store's
    engine (`checks.term_limits`)."""
    return term_limits(store, Q.FULLTEXT_INDEX_OF[cypher], config.search.fulltext_max_terms)


def keyword_query(store: GraphStore, config: MemoryConfig, cypher: str, text: str) -> str | None:
    """A keyword lookup's query text, for a fulltext statement of `queries.FULLTEXT_INDEX_OF`
    (`cypher`): the raw text sanitised and cut to the statement's index's term limits. `None`
    when `search.fulltext` is off or the text sanitises to nothing. The limits are read only
    when a query will be sent: with `search.fulltext` off, a store whose `fulltext_limits()`
    raises is never asked."""
    if not config.search.fulltext:
        return None
    text = sanitise_fulltext(text)
    if not text:
        return None
    limits = _term_limits(store, config, cypher)
    return capped_terms(text, limits.terms, limits.distinct)


def lookup_fetch(k: int, config: MemoryConfig) -> int:
    """A keyword or vector lookup's fetch size: `k` rows asked of the index, read
    `search.fulltext_overfetch` times as deep, for the filters that run after it."""
    return k * config.search.fulltext_overfetch


def shown_reason(report: LegReport) -> str | None:
    """A leg report's reason as it may be shown to a model or an end user: the one rule the
    report's own state follows (`LegReport.shown_reason`). A crowded leg's reason says it may have
    been crowded, which, with the query and `k` in a caller's hands, tells how many rows of other
    users match (ADR 0228); a cut leg's says how its query was cut (ADR 0259). Both flags, and the
    reason of a leg that carries either, are for the application only and are not shown; every
    other reason is."""
    # `LegReport.__post_init__` sets it from the report's state (`_LegState.shown`).
    return report._shown


def public_hits(kind: str, legs: Legs, k: int) -> list[Hit]:
    """`search()`'s merge of one kind's legs as a public result returns them: fulltext scores
    as reciprocal ranks (`public_legs`), merged rank by rank and cut to `k` (`interleave`)."""
    return interleave(kind, public_legs(legs), k)


def public_legs(legs: Legs) -> Legs:
    """The legs as `search()` returns their scores (ADR 0230): each fulltext row's score is
    its reciprocal rank in its leg, 1 / r, r counted from 1, because a raw BM25 score reflects
    every user's text in the index. Vector scores are unchanged."""
    return [(leg, [{**row, "score": 1.0 / rank} for rank, row in enumerate(rows, start=1)] if leg == FULLTEXT else rows)
            for leg, rows in legs]


def interleave(kind: str, legs: Legs, k: int) -> list[Hit]:
    """`search()`'s merge: every leg's first hit, then every leg's second, ...,
    de-duplicated and cut to `k`."""
    return _merge(kind, _spec(kind), legs, k)


def reciprocal_rank_fusion(kind: str, legs: Legs, rrf_k: int, weights: Mapping[str, float]) -> list[Hit]:
    """Every hit of every leg, ordered by the sum over legs of weight / (rrf_k + rank),
    ranks counted from 1 (a leg not in `weights` weighs 1). Ties go to the better
    vector rank, then the id."""
    spec = _spec(kind)
    fused: dict[str, Hit] = {}
    score: dict[str, float] = {}
    vector_rank: dict[str, int] = {}
    for leg, rows in legs:
        weight = weights.get(leg, 1.0)
        for rank, row in enumerate(rows, start=1):
            hit = fused.get(row["id"])
            if hit is None:
                fused[row["id"]] = Hit(kind, row["id"], spec.build(row), {leg: row["score"]})
                score[row["id"]] = 0.0
            else:
                hit.scores[leg] = row["score"]
            score[row["id"]] += weight / (rrf_k + rank)
            if leg == VECTOR:
                vector_rank[row["id"]] = rank
    unranked = 1 << 30
    order = sorted(fused, key=lambda i: (-score[i], vector_rank.get(i, unranked), i))
    return [fused[i] for i in order]


def _interleaved_ids(legs: Legs) -> Iterable[str]:
    """Every leg's first hit, then every leg's second, and so on, de-duplicated."""
    seen: set[str] = set()
    depth = max((len(rows) for _, rows in legs), default=0)
    for rank in range(depth):
        for _, rows in legs:
            if rank < len(rows) and rows[rank]["id"] not in seen:
                seen.add(rows[rank]["id"])
                yield rows[rank]["id"]


def _merge(kind: str, spec: _Kind, legs: list[tuple[str, list[dict[str, Any]]]], k: int) -> list[Hit]:
    merged: dict[str, Hit] = {}
    for leg, rows in legs:
        for row in rows:
            hit = merged.get(row["id"])
            if hit is None:
                merged[row["id"]] = Hit(kind, row["id"], spec.build(row), {leg: row["score"]})
            else:
                hit.scores[leg] = row["score"]
    return [merged[id_] for id_ in _interleaved_ids(legs)][:k]


def _used(cypher: str, params: Mapping[str, Any]) -> dict[str, Any]:
    """Only the parameters a statement names, so no engine sees unused ones."""
    named = set(re.findall(r"\$([A-Za-z_][A-Za-z0-9_]*)", cypher))
    return {name: value for name, value in params.items() if name in named}
