"""The embedding check the core makes before a write (neither engine refuses an embedding
of the wrong length), the one rule for the counts a caller passes, and the shaping of
fulltext queries."""

from __future__ import annotations

import math
from typing import AbstractSet, Any, Mapping, NamedTuple, Sequence

from neo4j_agent_memory._counts import is_count
from neo4j_agent_memory.errors import EmbeddingLengthError
from neo4j_agent_memory.schema import v1, v2
from neo4j_agent_memory.stores.base import GraphStore, fulltext_limits_of

# Every property a vector index covers, read from schema version 1.
EMBEDDING_PROPERTIES = frozenset(
    spec[2].split(".", 1)[1] for spec in (*v1.NAMS_VECTOR_INDEX_SPECS, *v1.CORE_VECTOR_INDEX_SPECS)
)


def check_count(
    value: Any, name: str, *, minimum: int = 1, maximum: int | None = None, optional: bool = False
) -> None:
    """The one rule for every count a caller passes (`k`, `limit`, `top_k`, `depth`, a budget): an
    integer, not a bool, of at least `minimum` and at most `maximum` when one is given; with
    `optional`, None passes too. Checked before any query runs; the error names the argument as the
    caller named it."""
    if optional and value is None:
        return
    if is_count(value, minimum, maximum):
        return
    if maximum is not None:
        rule = f"between {minimum} and {maximum}"
    else:
        rule = {0: "a non-negative integer", 1: "a positive integer"}.get(minimum, f"an integer of at least {minimum}")
    raise ValueError(f"{name} must be {rule}{' or None' if optional else ''}, got {value!r}")


# The most rows either engine asks an index for: past it, Neo4j refuses the parameter and Relate its
# own, each with an error of its own, after the query has reached the store.
MAX_INDEX_ROWS = 2_147_483_647


def check_fetch(count: int, overfetch: int, *, name: str = "k") -> None:
    """That a leg's fetch, `count` times `search.fulltext_overfetch` index rows, stays within
    `MAX_INDEX_ROWS`: past it each engine raises its own error, so this raises a plain `ValueError`
    before any query is sent (`search.run_legs`, `search.fulltext_leg`)."""
    if count * overfetch > MAX_INDEX_ROWS:
        raise ValueError(f"{name} * search.fulltext_overfetch must be at most {MAX_INDEX_ROWS:,} index rows, "
                         f"got {count:,} * {overfetch:,}")


def check_embedding(embedding: Sequence[float], dimensions: int) -> list[float]:
    """Return the embedding as a list of floats, or raise EmbeddingLengthError.

    Both engines store a wrong-length embedding without complaint, and the node
    then silently drops out of vector search, so this runs before every write.
    """
    # A mapping or a set iterates without error, but its keys or its arbitrary
    # order are not an embedding.
    if embedding is None or isinstance(embedding, (str, bytes, Mapping, AbstractSet)):
        raise EmbeddingLengthError(f"expected an embedding of {dimensions} floats, got {embedding!r}")
    try:
        values = [float(x) for x in embedding]
    except (TypeError, ValueError) as error:
        raise EmbeddingLengthError(f"expected an embedding of {dimensions} floats, got {embedding!r}") from error
    if len(values) != dimensions:
        raise EmbeddingLengthError(f"embedding has {len(values)} dimensions; the store is configured for {dimensions}")
    if not all(math.isfinite(x) for x in values):
        raise EmbeddingLengthError("embedding contains NaN or infinite values")
    return values


def check_embeddings(params: Mapping[str, Any], dimensions: int) -> None:
    """Check every embedding anywhere in a write's parameters.

    Walks maps and lists and checks each value stored under a property name
    that a vector index covers (`embedding`, `nameEmbedding`, `taskEmbedding`).
    A None value is allowed: it removes the property rather than storing one.
    """
    stack: list[Any] = [params]
    while stack:
        value = stack.pop()
        if isinstance(value, Mapping):
            for key, item in value.items():
                if key in EMBEDDING_PROPERTIES and item is not None:
                    check_embedding(item, dimensions)
                elif isinstance(item, (Mapping, list, tuple)):
                    stack.append(item)
        elif isinstance(value, (list, tuple)):
            stack.extend(item for item in value if isinstance(item, (Mapping, list, tuple)))


def sanitise_fulltext(text: str) -> str:
    """Make user text safe as a fulltext query on both engines.

    Letters and digits are kept, everything else becomes a space, and the
    result is lower-cased so AND, OR and NOT are not read as operators. An
    empty result means the fulltext leg must be skipped, and the caller says so.
    """
    return " ".join("".join(ch if ch.isalnum() else " " for ch in text).split()).lower()


def capped_terms(text: str, cap: int, distinct: int) -> str:
    """A sanitised fulltext query of at most `cap` terms and at most `distinct` distinct terms
    (ADR 0245; `search.fulltext_max_terms`, and the limits of the index the query is sent to).

    A query within both limits is returned as it is. Any other keeps the first occurrence of
    each term, in order, and then its first `min(cap, distinct)` terms. Each engine refuses a
    query past its number of clauses (`search.fulltext_leg` asks the store how it counts), so
    cutting at those limits keeps every query a caller can write runnable and leaves every
    query an engine would run unchanged. The cut depends on the query and the index alone,
    never on what the store holds, so the note a leg reports about it tells the caller
    nothing about other users."""
    terms = text.split()
    most = min(cap, distinct)
    if len(terms) <= cap and len(set(terms)) <= most:
        return text
    return " ".join(list(dict.fromkeys(terms))[:most])


def fulltext_index_properties(index: str) -> int:
    """How many properties the fulltext index named `index` covers, from the schema's declared
    indexes (KeyError for an unknown one)."""
    return len(v2.FULLTEXT_PROPERTIES[index])


class TermLimits(NamedTuple):
    """The (terms, distinct terms) a fulltext query may hold."""

    terms: int
    distinct: int


def term_limits(store: GraphStore, index: str, max_terms: int) -> TermLimits:
    """The most terms and the most distinct terms one query of the fulltext index `index` may hold:
    at most `max_terms` (`search.fulltext_max_terms`), and at most what the index accepts on the
    store's engine, the store's declared `fulltext_limits` for the index's number of properties or
    the default (`stores.base.fulltext_limits_of`). Every keyword query is cut to them by
    `capped_terms`: the read path's legs (ADR 0245) and the write stages' lookups."""
    terms, distinct = fulltext_limits_of(store, fulltext_index_properties(index))
    return TermLimits(min(max_terms, terms), min(max_terms, distinct))
