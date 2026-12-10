"""Pure ranking and question-analysis helpers for context assembly."""

from __future__ import annotations

import math
import re
from datetime import date
from typing import Any

from neo4j_agent_memory.memory.context_types import Breadth, Relation

#: Constant of reciprocal rank fusion (Cormack et al., 2009).
RRF_K = 60
#: Depth of each ranking that enters the fusion.
CANDIDATES = 30


def entities_named_in(question: str, names: dict[str, str]) -> set[str]:
    """Ids of the entities whose name appears in the question as whole words.

    Names shorter than three characters are ignored: they match too much to be
    evidence of anything.
    """
    text = question.lower()
    found: set[str] = set()
    for entity_id, name in names.items():
        name = (name or "").strip().lower()
        if len(name) < 3:
            continue
        if re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text):
            found.add(entity_id)
    return found


def graph_message_scores(
    entity_relevance: dict[str, float],
    entity_mentions: dict[str, set[int]],
    message_count: int,
) -> dict[int, float]:
    """Score each message by the question entities it mentions.

    An entity contributes its relevance times an inverse-document-frequency
    weight, so an entity mentioned in three messages points at them far more
    strongly than one mentioned in half the conversation.
    """
    scores: dict[int, float] = {}
    for entity_id, relevance in entity_relevance.items():
        mentions = entity_mentions.get(entity_id, set())
        if not mentions:
            continue
        idf = math.log(1 + message_count / len(mentions))
        for position in mentions:
            scores[position] = scores.get(position, 0.0) + relevance * idf
    return scores


def walk_message_scores(
    seeds: dict[str, float],
    entity_mentions: dict[str, set[int]],
    related: dict[str, set[str]],
    *,
    restart: float = 0.5,
    steps: int = 6,
) -> dict[int, float]:
    """Score each message by a random walk that keeps returning to the seeds.

    The walk moves over the session's graph: from an entity to a message that
    mentions it or to an entity it is related to, and from a message to an
    entity it mentions. With probability ``restart`` it goes back to a seed
    entity (in proportion to the seed's weight). A message scores by how much
    of the walk passes through it, so it can score without mentioning any seed,
    by mentioning things that the seeds' messages mention too.

    This is personalized PageRank with the question's entities as the
    personalization. An entity mentioned everywhere spreads its share thin,
    which does here what the inverse-frequency weight does for a single hop.
    """
    total = sum(weight for weight in seeds.values() if weight > 0)
    if total <= 0:
        return {}
    start = {entity: weight / total for entity, weight in seeds.items() if weight > 0}
    message_entities: dict[int, list[str]] = {}
    for entity, positions in entity_mentions.items():
        for position in positions:
            message_entities.setdefault(position, []).append(entity)
    at_entities = dict(start)
    at_messages: dict[int, float] = {}
    for _ in range(steps):
        to_entities: dict[str, float] = {}
        to_messages: dict[int, float] = {}
        for entity, mass in at_entities.items():
            mentions = entity_mentions.get(entity, set())
            neighbours = related.get(entity, set())
            degree = len(mentions) + len(neighbours)
            if degree == 0:
                continue
            share = mass / degree
            for position in mentions:
                to_messages[position] = to_messages.get(position, 0.0) + share
            for other in neighbours:
                to_entities[other] = to_entities.get(other, 0.0) + share
        for position, mass in at_messages.items():
            entities = message_entities.get(position, [])
            if not entities:
                continue
            share = mass / len(entities)
            for entity in entities:
                to_entities[entity] = to_entities.get(entity, 0.0) + share
        at_entities = {e: (1 - restart) * mass for e, mass in to_entities.items()}
        for entity, weight in start.items():
            at_entities[entity] = at_entities.get(entity, 0.0) + restart * weight
        at_messages = {m: (1 - restart) * mass for m, mass in to_messages.items()}
    return at_messages


def expand_entities(
    hops: dict[str, int],
    relations: list[Relation],
    *,
    one_hop_paths: int = 20,
    two_hop_paths: int = 40,
) -> tuple[list[str], list[Relation]]:
    """Walk each seed breadth-first, up to its requested depth and path budget.

    Depth zero keeps the seed alone. Depth one visits only its relationships;
    depth two advances the depth-one frontier rather than recursively following
    an unbounded path. Relationships are ordered by support and walked once.
    """
    touching: dict[str, list[Relation]] = {}
    for relation in relations:
        touching.setdefault(relation.a, []).append(relation)
        touching.setdefault(relation.b, []).append(relation)
    for of_entity in touching.values():
        of_entity.sort(key=lambda r: (-r.support, r.a, r.b, r.type))

    def key(relation: Relation) -> tuple[str, str, str]:
        return relation.a, relation.type, relation.b

    entities: dict[str, None] = dict.fromkeys(hops)
    walked: dict[tuple[str, str, str], Relation] = {}
    for seed, depth in hops.items():
        budget = two_hop_paths if depth >= 2 else one_hop_paths
        frontier = [seed]
        seen = {seed}
        for _ in range(min(depth, 2)):
            next_frontier: list[str] = []
            for entity in frontier:
                for relation in touching.get(entity, []):
                    other = relation.b if relation.a == entity else relation.a
                    relation_key = key(relation)
                    if relation_key not in walked:
                        if budget <= 0:
                            continue
                        walked[relation_key] = relation
                        budget -= 1
                    entities.setdefault(other)
                    if other not in seen:
                        seen.add(other)
                        next_frontier.append(other)
            frontier = next_frontier
            if not frontier:
                break
    return list(entities), list(walked.values())


def kind_of(label: str) -> str:
    """The name a reader would use for an entity type: ``OBJECT:TECHNOLOGY`` is ``technology``."""
    return label.rsplit(":", 1)[-1].replace("_", " ").lower()


def pair_of(position: int, roles: list[str]) -> tuple[int, int]:
    """The user/assistant exchange a message belongs to, as (first, last)."""
    role = roles[position]
    if role == "user" and position + 1 < len(roles) and roles[position + 1] == "assistant":
        return position, position + 1
    if role == "assistant" and position > 0 and roles[position - 1] == "user":
        return position - 1, position
    return position, position


def to_pair_ranking(positions: list[int], roles: list[str]) -> list[tuple[int, int]]:
    """A ranking of messages as a ranking of exchanges, each at its best rank."""
    ranking: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for position in positions:
        pair = pair_of(position, roles)
        if pair not in seen:
            seen.add(pair)
            ranking.append(pair)
    return ranking


def fuse_rows(rankings: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Reciprocal rank fusion of rows, keyed by id with deterministic ties."""
    rows: dict[str, dict[str, Any]] = {}
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, row in enumerate(ranking, start=1):
            row_id = row["id"]
            rows.setdefault(row_id, row)
            scores[row_id] = scores.get(row_id, 0.0) + 1.0 / (RRF_K + rank)
    return sorted(rows.values(), key=lambda row: (-scores[row["id"]], row["id"]))


def fuse_rankings(
    rankings: dict[str, list[tuple[int, int]]],
    weights: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Reciprocal rank fusion; best first, with each exchange's rank per source.

    ``weights`` counts a source more than once: a ranking with weight 2 adds
    twice what the others add at the same rank.
    """
    fused: dict[tuple[int, int], dict[str, Any]] = {}
    for source, ranking in rankings.items():
        weight = (weights or {}).get(source, 1.0)
        for rank, pair in enumerate(ranking, start=1):
            entry = fused.setdefault(pair, {"pair": pair, "score": 0.0, "ranks": {}})
            entry["score"] += weight / (RRF_K + rank)
            entry["ranks"][source] = rank
    # Ties fall to the earlier exchange, which keeps the order deterministic.
    return sorted(fused.values(), key=lambda e: (-e["score"], e["pair"]))


def select_pairs(
    ranked: list[dict[str, Any]],
    always: list[tuple[int, int]],
    recent: list[tuple[int, int]],
    pair_tokens: Any,
    *,
    top_k: int,
    budget: float,
) -> list[dict[str, Any]]:
    """Choose the exchanges to show, within the budget, in conversation order.

    ``always`` (the best vector hits) are taken first, then the fused ranking
    until ``top_k`` exchanges are chosen, then the most recent exchanges. An
    exchange that would overflow the budget is skipped and the next is tried.
    """
    by_pair = {entry["pair"]: entry for entry in ranked}
    chosen: dict[tuple[int, int], dict[str, Any]] = {}
    used = 0.0

    def take(pair: tuple[int, int], *, recent_pair: bool = False) -> None:
        nonlocal used
        if pair in chosen:
            chosen[pair]["recent"] = chosen[pair]["recent"] or recent_pair
            return
        cost = pair_tokens(pair)
        if used + cost >= budget:
            return
        entry = by_pair.get(pair, {"pair": pair, "score": 0.0, "ranks": {}})
        chosen[pair] = {**entry, "recent": recent_pair}
        used += cost

    for pair in always:
        if len(chosen) < top_k:
            take(pair)
    for entry in ranked:
        if len(chosen) >= top_k:
            break
        take(entry["pair"])
    for pair in recent:
        take(pair, recent_pair=True)
    return sorted(chosen.values(), key=lambda e: e["pair"])


# fmt: off
_STOPWORDS = frozenset({
    "a", "about", "after", "again", "all", "also", "am", "an", "and", "any", "are", "as",
    "at", "be", "been", "before", "being", "between", "both", "but", "by", "can", "could",
    "did", "do", "does", "doing", "done", "during", "each", "for", "from", "had", "has",
    "have", "having", "he", "her", "here", "hers", "him", "his", "how", "i", "if", "in",
    "into", "is", "it", "its", "just", "like", "me", "more", "most", "my", "no", "nor",
    "not", "now", "of", "off", "on", "once", "only", "or", "other", "our", "out", "over",
    "own", "same", "she", "should", "so", "some", "such", "tell", "than", "that", "the",
    "their", "them", "then", "there", "these", "they", "this", "those", "through", "to",
    "too", "under", "until", "up", "us", "very", "was", "we", "were", "what", "when",
    "where", "which", "while", "who", "whom", "why", "will", "with", "would", "you", "your",
    "yours", "give", "list", "mention", "mentioned", "please", "say", "said",
})
# fmt: on


def keyword_query(question: str, *, limit: int = 24) -> str:
    """The question as a full-text (Lucene) query: its content words, any of them.

    Each word is quoted, so that nothing in it is read as query syntax, and
    the words are alternatives: the index ranks by how many of them a text has
    and how rare they are. Empty when the question has no content words.
    """
    terms: list[str] = []
    seen: set[str] = set()
    for token in re.findall(r"[^\W_][\w.,'/-]*", question):
        token = token.strip(".,'/-")
        lowered = token.lower()
        if len(token) < 2 or lowered in _STOPWORDS or lowered in seen:
            continue
        seen.add(lowered)
        terms.append(token)
    return " ".join('"' + term.replace('"', "") + '"' for term in terms[:limit])


def interleave(rankings: list[list[int]], *, limit: int) -> list[int]:
    """One ranking from several, taking the best of each in turn, without repeats."""
    merged: list[int] = []
    seen: set[int] = set()
    for depth in range(max((len(r) for r in rankings), default=0)):
        for ranking in rankings:
            if depth < len(ranking) and ranking[depth] not in seen:
                seen.add(ranking[depth])
                merged.append(ranking[depth])
    return merged[:limit]


def clauses_of(question: str, *, limit: int = 3) -> list[str]:
    """The parts of a multi-part question, to be searched for one by one.

    "How long between when I rejected the raise and when I rescheduled the
    meeting?" is about two things, and its embedding sits between them. Its
    parts are split at commas and conjunctions; parts shorter than four words
    are dropped, and a question with a single part has no clauses.
    """
    parts = re.split(r"\s*(?:[,;]|\band\b|\bor\b|\bversus\b|\bvs\b)\s*", question)
    kept = [part.strip(" ?.!") for part in parts]
    kept = [part for part in kept if len(part.split()) >= 4]
    return kept[:limit] if len(kept) > 1 else []


_ELAPSED = re.compile(
    r"\bhow (?:long|much time|many (?:day|week|month|year)s?)\b"
    r"|\b(?:day|week|month|year)s? (?:between|from|after|before|until|since|passed|elapsed)\b"
    r"|\btime (?:between|from)\b",
    re.IGNORECASE,
)


def asks_for_elapsed_time(question: str) -> bool:
    """Whether the question asks how much time lies between two things."""
    return bool(_ELAPSED.search(question))


_COUNTING = re.compile(
    r"\bhow many\b"
    r"|\blist (?:all|the|every|each)\b"
    r"|\bwhich (?:\w+ ){0,4}(?:have|did|do|am|was|were) i\b"
    r"|\bwhat (?:are|were) (?:all )?(?:the|my)\b"
    r"|\ball (?:of )?the (?:\w+ ){0,3}(?:i|that i)\b",
    re.IGNORECASE,
)


def asks_to_count_or_list(question: str) -> bool:
    """Whether the question wants things counted or listed, and not time measured.

    A wide net on purpose: it only decides whether the judge is asked at all.
    "How many days between ..." is a question about elapsed time, not a count
    of things.
    """
    return bool(_COUNTING.search(question)) and not asks_for_elapsed_time(question)


_ORDER = re.compile(
    r"\border (?:in which|that|of (?:the |my |our )?\w+)\b|\bin (?:what|which) order\b"
    r"|\b(?:list|go through|walk me through)\b.{0,20}\bin order\b"
    r"|\bchronolog\w+|\bsequence of\b",
    re.IGNORECASE,
)
_SUMMARY = re.compile(
    r"\bsummar(?:y|ies|i[sz]e|i[sz]ing)\b|\brecap\b|\boverview\b"
    r"|\bhow (?:has|have|did) (?:i|my|our|we|the|this|things)\b.{0,100}?"
    r"\b(?:progress|evolv|develop|chang|unfold)\w*\b.{0,60}?"
    r"\b(?:over time|throughout|so far|across)\b",
    re.IGNORECASE,
)


def breadth_of(question: str) -> Breadth | None:
    """Whether a question is about a whole thread of the conversation, and how.

    ``"order"``: it asks in what order things came up. ``"summary"``: it asks
    for a summary of how something went. None: it asks for something in
    particular, which is the usual case.
    """
    if _ORDER.search(question):
        return "order"
    if _SUMMARY.search(question):
        return "summary"
    return None


def describe_span(days: int) -> str:
    """A number of days in the units a person would use for it."""
    days = abs(days)
    text = f"{days} day{'s' if days != 1 else ''}"
    if days >= 14:
        weeks, rest = divmod(days, 7)
        text += f" ({weeks} weeks" + (
            f" and {rest} day{'s' if rest != 1 else ''})" if rest else ")"
        )
    return text


def _days_between(earlier: str, later: str) -> int | None:
    try:
        return (date.fromisoformat(later) - date.fromisoformat(earlier)).days
    except ValueError:
        return None
