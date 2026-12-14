"""The GraphStore protocol (DESIGN.md section 5.1) and boundary conversion."""

from __future__ import annotations

import reprlib
from typing import Any, Callable, Mapping, Protocol, Sequence, runtime_checkable

from neo4j_agent_memory._counts import is_count
from neo4j_agent_memory.errors import StoreError

_PLAIN = (str, int, float, bool, bytes, type(None))


class GuardRefused(Exception):
    """An in-transaction guard declined a batch before its writes started."""

    def __init__(self, index: int, reason: str) -> None:
        super().__init__(reason)
        self.index = index
        self.reason = reason


def require_guard(index: int, rows: Sequence[dict[str, Any]]) -> None:
    if len(rows) != 1 or not isinstance(rows[0].get("outcome"), str) or not rows[0]["outcome"]:
        raise StoreError("Invalid write guard result")
    if rows[0]["outcome"] != "committed":
        raise GuardRefused(index, rows[0]["outcome"])

# The clauses one fulltext query may make on either engine, as measured on embedded Relate and on
# Neo4j 2026.10 with default settings (2026-12-05). It also bounds `search.fulltext_max_terms`.
FULLTEXT_CLAUSES = 1024


@runtime_checkable
class GraphStore(Protocol):
    """The only thing in the core that touches a database.

    Rows come back as plain dicts with `datetime` values, whichever engine
    is underneath. `write_batch` runs every statement in one transaction.

    Besides the four coroutines, a store may declare (ADR 0253):

    - `read_only: bool`: whether the store refuses writes (ADR 0251). A `Memory` over a
      read-only store is read-only, and `setup()`, `migrate()` and `restore_graph()` write
      nothing to it. A store that does not declare it is writable.
    - `fulltext_limits(properties: int) -> tuple[int, int]`: the most terms, repeats included,
      and the most distinct terms, that one fulltext query over an index of `properties`
      properties may hold on its engine, two positive integers. A long query is cut to them
      (ADR 0245). A store that does not declare it gets `DEFAULT_FULLTEXT_LIMITS` on every
      index; one that returns anything else, or raises, makes the search raise StoreError.
    - `write_guarded(guards, ops)`: run guard queries before the writes in the same transaction.
      Each guard returns one outcome, either "committed" to permit the writes or an opaque
      refusal reason. Abort with GuardRefused on refusal and preserve other store errors.

    These are not required members, so any object with the four coroutines is still a store.
    """

    async def read(self, cypher: str, params: Mapping[str, Any]) -> list[dict[str, Any]]: ...

    async def write(self, cypher: str, params: Mapping[str, Any]) -> None: ...

    async def write_batch(self, ops: Sequence[tuple[str, Mapping[str, Any]]]) -> None: ...

    async def close(self) -> None: ...


# Only a refused guard can violate this constraint. The two nodes are rolled back.
GUARD_ABORT_KEY = "write_guard_abort_key"
GUARD_ABORT_LABEL = "WriteGuardAbort"
ENSURE_GUARD_ABORT = (
    f"CREATE CONSTRAINT {GUARD_ABORT_KEY} IF NOT EXISTS FOR (g:{GUARD_ABORT_LABEL}) REQUIRE g.id IS UNIQUE"
)


def abort_on_refusal(query: str) -> str:
    prefix, outcome = query.rsplit(" RETURN outcome", 1)
    if outcome:
        raise ValueError("A batch guard must return its outcome")
    return prefix + (
        " FOREACH (_ IN CASE WHEN outcome = 'committed' THEN [] ELSE [1] END | "
        f"CREATE (:{GUARD_ABORT_LABEL} {{id:'refused'}}), (:{GUARD_ABORT_LABEL} {{id:'refused'}}))"
    )


def guard_aborted(error: Exception) -> bool:
    if getattr(error, "committed", False):
        return False
    message = str(error).lower()
    return "constraintvalidationfailed" in message and (
        GUARD_ABORT_KEY in message or (GUARD_ABORT_LABEL.lower() in message and "refused" in message)
    )


# What a store that does not declare `fulltext_limits` is held to: FULLTEXT_CLAUSES terms, repeats
# included, on every index, which is what embedded Relate accepts. Over Neo4j it is too many for
# an index of two properties; a store wrapping Neo4jStore declares the method (by passing it on)
# or the caller lowers `search.fulltext_max_terms`.
DEFAULT_FULLTEXT_LIMITS = (FULLTEXT_CLAUSES, FULLTEXT_CLAUSES)


_UNDECLARED = object()


def _declared(store: Any, name: str, default: Any, valid: Callable[[Any], bool], expected: str,
              call_with: tuple[Any, ...] | None = None) -> Any:
    """A member of the `GraphStore` contract that a store may declare (ADR 0253): `default` when
    the store does not have it; otherwise its value, or what it returns when called with
    `call_with`. A member that raises, or gives a value `valid` refuses, raises StoreError naming
    the store's class, the member, what was expected and what it gave: a store that declares a
    member wrongly is told so rather than silently given the default."""
    owner = type(store).__name__
    try:
        member = getattr(store, name, _UNDECLARED)
        if member is _UNDECLARED:
            return default
        value = member(*call_with) if call_with is not None else member
    except Exception as error:
        raise StoreError(f"{owner}.{name} raised {type(error).__name__}: {error}") from error
    if not valid(value):
        raise StoreError(f"{owner}.{name} must be {expected}, got {reprlib.repr(value)}")
    return value


def is_read_only(store: Any) -> bool:
    """The store's declared `read_only`, which Memory, the schema functions and restore_graph read
    here. A store that declares nothing is writable; a value that is not a bool is a StoreError
    naming the store, never a silent fallback."""
    return _declared(store, "read_only", False, lambda value: isinstance(value, bool), "a bool")


def fulltext_limits_of(store: Any, properties: int) -> tuple[int, int]:
    """The store's declared `fulltext_limits(properties)`, which the keyword legs read here: a
    pair of positive integers, the most terms and the most distinct terms. A store that declares
    nothing gets DEFAULT_FULLTEXT_LIMITS; anything else, or a member that raises, is a
    StoreError naming the store, never a silent fallback."""
    limits = _declared(store, "fulltext_limits", DEFAULT_FULLTEXT_LIMITS,
                       lambda v: isinstance(v, (tuple, list)) and len(v) == 2 and all(map(is_count, v)),
                       "a pair of positive integers (terms, distinct terms)", call_with=(properties,))
    return limits[0], limits[1]


def to_native(value: Any) -> Any:
    """Convert engine temporal types to the standard library's, recursively.

    Neo4j returns `neo4j.time.DateTime`, `Date` and `Time`, each with a
    `to_native()`; Relate already returns `datetime` objects.
    """
    if isinstance(value, _PLAIN):
        return value
    if isinstance(value, dict):
        return {key: to_native(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_native(item) for item in value]
    convert = getattr(value, "to_native", None)
    return convert() if callable(convert) else value
