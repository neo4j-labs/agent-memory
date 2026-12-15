"""Identities and durable fields for the local sync protocol's metadata."""

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class SyncRecord:
    prefix: str
    fields: tuple[str, ...]

    def key(self, suffix: str = "") -> str:
        return self.prefix + suffix

    def matches(self, key: str) -> bool:
        return key.startswith(self.prefix) if self.prefix.endswith(":") else key == self.prefix

    def properties(self, values: Mapping[str, Any]) -> dict:
        return {field: values[field] for field in self.fields if field in values}

    def predicate(self, variable: str) -> str:
        comparison = "STARTS WITH" if self.prefix.endswith(":") else "="
        return f"{variable}.id {comparison} '{self.prefix}'"


SLICE = SyncRecord("slice:", ("sliceId", "issuedAt", "expiresAt", "expired", "applying",
                              "origin", "agent", "users", "spaces"))
JOURNAL_COUNTER = SyncRecord("journal:seq", ("seq",))
REPLAY_RECEIPT = SyncRecord("replay:", ("digest",))
REFRESH_LINK = SyncRecord("refresh-link:", ("applying",))
SYNC_RECORDS = (SLICE, JOURNAL_COUNTER, REPLAY_RECEIPT, REFRESH_LINK)
