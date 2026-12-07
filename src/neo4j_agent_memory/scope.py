"""Scope: whose memory a read or write is about (DESIGN.md section 6.1)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class Scope:
    """A required argument on every read and write.

    `user_id` is NAMS's per-user partition; an empty string means shared, and
    shared items are stored with no `userId` at all, as NAMS stores them.
    The workspace is chosen by which database the store points at;
    `workspace_id` is also written where NAMS writes it. `namespace` is
    reserved for procedural memory (DESIGN.md section 8); no query filters on
    it yet, so a Scope with one is refused rather than ignored.
    """

    user_id: str
    conversation_id: str | None = None
    workspace_id: str | None = None
    namespace: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.user_id, str):
            raise TypeError(f"Scope.user_id must be a string ('' for shared), got {type(self.user_id).__name__}")
        for name in ("conversation_id", "workspace_id", "namespace"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError(f"Scope.{name} must be a non-empty string or None, got {value!r}")
        if self.namespace is not None:
            raise ValueError("Scope.namespace is not enforced by any query yet (it comes with procedural memory); leave it None")

    @property
    def shared(self) -> bool:
        return self.user_id == ""

    def params(self) -> dict[str, Any]:
        """Query parameters under the stored (camelCase) names."""
        return {
            "userId": self.user_id or None,
            "conversationId": self.conversation_id,
            "workspaceId": self.workspace_id,
        }
