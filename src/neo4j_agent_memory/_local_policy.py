"""Declare how each public operation participates in a local cache."""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class LocalOperation:
    mode: Literal["read", "maintenance", "write", "unsupported"]
    name: str = ""
    target: tuple[str, str] | None = None
    generated: tuple[str | None, str | None] = (None, None)
    message: bool = False
    message_batch: bool = False
    deletes: bool = False
    check: str | None = None


def _declare(policy: LocalOperation):
    def declare(method):
        method._local_operation = policy
        return method
    return declare


local_read = _declare(LocalOperation("read"))
local_maintenance = _declare(LocalOperation("maintenance"))
local_unsupported = _declare(LocalOperation("unsupported"))


def local_write(**fields):
    return _declare(LocalOperation("write", **fields))
