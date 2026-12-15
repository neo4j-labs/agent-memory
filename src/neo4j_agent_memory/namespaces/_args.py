"""Argument checks the namespaces share, moved from `neo4j_agent_memory.memory`."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Sequence

from neo4j_agent_memory import keys
from neo4j_agent_memory.scope import Scope


def _conversation(scope: Scope) -> str:
    if scope.conversation_id is None:
        raise ValueError("this call needs a Scope with a conversation_id")
    return scope.conversation_id


def _text_arg(value: Any, name: str) -> str | None:
    """A string argument, stripped; an empty one is None."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string, got {type(value).__name__}")
    return value.strip() or None


def _by_arg(by: str | None) -> str | None:
    """Keep the workbench's trimming rule, but never turn a blank actor into an omission."""
    keys.check_by(by)
    return _text_arg(by, "by")


def _list_arg(values: Any, name: str, *, fold: bool = False) -> tuple[str, ...]:
    """A sequence of strings, not a string: each stripped, empty ones and repeats dropped
    (repeats by case-folded text when `fold`), the first kept."""
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a sequence of strings, not {type(values).__name__}")
    out: dict[str, str] = {}
    for value in values:
        if not isinstance(value, str):
            raise TypeError(f"{name} must hold strings, got {type(value).__name__}")
        value = value.strip()
        if value:
            out.setdefault(value.casefold() if fold else value, value)
    return tuple(out.values())


def _aware(value: datetime | None, name: str) -> None:
    if value is not None and (not isinstance(value, datetime) or value.tzinfo is None):
        raise ValueError(f"{name} must be a timezone-aware datetime, got {value!r}")
