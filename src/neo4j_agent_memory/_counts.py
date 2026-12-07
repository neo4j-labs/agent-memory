"""The one test of a count: an integer, not a bool, within bounds. Configuration values, the
counts a caller passes (`checks.check_count`) and what a store declares (`stores.base`) all use
it. It imports nothing, so any module can."""

from __future__ import annotations

from typing import Any


def is_count(value: Any, minimum: int = 1, maximum: int | None = None) -> bool:
    """Whether `value` is an integer (a bool is not) of at least `minimum` and, when `maximum`
    is given, at most `maximum`."""
    return (isinstance(value, int) and not isinstance(value, bool) and value >= minimum
            and (maximum is None or value <= maximum))
